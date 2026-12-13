"""Synthetic tests for causality and accounting. Run: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import backtest as bt  # noqa: E402
from src import config as cfg  # noqa: E402
from src.costs import ibkr_commission  # noqa: E402
from src.data import causal_liquidity_filter  # noqa: E402
from src.evaluation import forward_returns, ic_by_horizon  # noqa: E402
from src.signals import causal_zscore, market_features, CORE_SIGNALS  # noqa: E402


def minutes(start, n):
    return pd.date_range(start, periods=n, freq="1min", tz="UTC")


class TestCausality(unittest.TestCase):
    def test_zscore_excludes_current_point(self):
        idx = minutes("2025-01-01", 500)
        s = pd.Series(np.r_[np.zeros(499), 1e6], index=idx)
        s.iloc[:499] = np.random.default_rng(0).normal(size=499)
        z = causal_zscore(s, window="7D", min_periods=50)
        # the spike is scored against the past only, so it is extreme
        self.assertGreater(z.iloc[-1], 1e4)
        # changing a future value never changes past z-scores
        s2 = s.copy()
        s2.iloc[-1] = -1e6
        z2 = causal_zscore(s2, window="7D", min_periods=50)
        pd.testing.assert_series_equal(z.iloc[:-1], z2.iloc[:-1])

    def test_market_features_use_past_only(self):
        idx = minutes("2025-01-01", 100)
        pm = pd.DataFrame({"condition_id": "m", "minute_ts": idx,
                           "p": np.linspace(0.2, 0.8, 100), "volume": 1.0})
        f1 = market_features(pm, CORE_SIGNALS)
        pm.loc[99, ["p", "volume"]] = [0.01, 1e9]
        f2 = market_features(pm, CORE_SIGNALS)
        pd.testing.assert_frame_equal(f1.iloc[:99], f2.iloc[:99])

    def test_forward_returns_stop_at_split_end(self):
        idx = minutes("2025-01-02 14:30", 400)
        close = pd.Series(np.exp(np.arange(400) / 1000), index=idx)
        fwd = forward_returns(close, idx[0], idx[199])
        self.assertTrue(fwd["5m"].iloc[:195].notna().all())
        self.assertTrue(fwd["5m"].iloc[195:].isna().all())
        self.assertTrue(fwd["1d"].isna().all())          # 390 bars do not fit in 200

    def test_liquidity_filter_uses_previous_days_only(self):
        rows = []
        for d in range(4):
            for m in range(20):
                rows.append(("a", pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=d, minutes=m),
                             0.5, 1.0, 1, 100.0))
        pm = pd.DataFrame(rows, columns=["condition_id", "minute_ts", "p", "volume", "trades", "notional"])
        out = causal_liquidity_filter(pm)
        # eligible only from day 3 (two past active days with 20 trades and 2000 USDC each)
        self.assertEqual(out["minute_ts"].dt.day.min(), 3)

    def test_ic_detects_a_genuinely_predictive_signal(self):
        idx = minutes("2025-01-02 14:30", 3000)
        rng = np.random.default_rng(1)
        r = rng.normal(0, 1e-3, 3000)
        close = pd.Series(np.exp(np.cumsum(r)), index=idx)
        fwd = forward_returns(close, idx[0], idx[-1])
        signal = fwd["5m"] + rng.normal(0, 1e-3, 3000)    # noisy look at the future
        res = ic_by_horizon(signal.dropna(), fwd).set_index("horizon")
        self.assertGreater(res.loc["5m", "ic"], 0.5)


class TestBacktestAccounting(unittest.TestCase):
    def setUp(self):
        idx = minutes("2025-11-03 14:30", 120)
        mid = np.r_[np.full(60, 100.0), np.full(60, 101.0)]
        self.quotes = {"XYZ": pd.DataFrame({"bid": mid - 0.01, "ask": mid + 0.01,
                                            "bid_size": 10_000, "ask_size": 10_000}, index=idx)}
        self.idx = idx

    def run_one(self, z_value, direction):
        t = self.idx[30]
        sig = {("tag", "S"): pd.Series([z_value], index=[t])}
        rule = bt.Rule("tag", "S", "XYZ", "1h", direction)
        return bt.run_backtest([rule], sig, self.quotes, self.idx[0], self.idx[-1])

    def test_long_trade_pnl_and_costs(self):
        res = self.run_one(z_value=3.0, direction=1)
        tr = res.trades.iloc[0]
        shares = int(cfg.TRADE_NOTIONAL // 100.01)
        self.assertEqual(tr["shares"], shares)
        self.assertAlmostEqual(tr["entry_price"], 100.01)            # filled at the ask
        self.assertEqual(tr["entry_time"], self.idx[31])             # latency of 1 minute
        self.assertEqual(tr["exit_time"], self.idx[91])              # 60 RTH minutes later
        self.assertAlmostEqual(tr["exit_price"], 100.99)             # sold at the bid
        comm = ibkr_commission(shares, 100.01) + ibkr_commission(shares, 100.99)
        self.assertAlmostEqual(tr["commission"], comm)
        self.assertAlmostEqual(tr["net_pnl"], shares * 0.98 - comm)
        self.assertAlmostEqual(tr["mid_pnl"], shares * 1.0)
        self.assertAlmostEqual(res.equity.iloc[-1], cfg.INITIAL_CAPITAL + tr["net_pnl"])

    def test_negative_signal_with_positive_direction_shorts(self):
        res = self.run_one(z_value=-3.0, direction=1)
        tr = res.trades.iloc[0]
        self.assertEqual(tr["side"], -1)
        self.assertAlmostEqual(tr["entry_price"], 99.99)             # short at the bid
        self.assertAlmostEqual(tr["exit_price"], 101.01)             # cover at the ask
        self.assertLess(tr["net_pnl"], 0)

    def test_weak_signal_does_not_trade(self):
        res = self.run_one(z_value=0.5, direction=1)
        self.assertEqual(len(res.trades), 0)

    def test_depth_clip(self):
        self.quotes["XYZ"]["ask_size"] = 30
        res = self.run_one(z_value=3.0, direction=1)
        self.assertEqual(res.trades.iloc[0]["shares"], 30)
        self.assertTrue(res.trades.iloc[0]["clipped"])

    def test_commission_bounds(self):
        self.assertAlmostEqual(ibkr_commission(10, 100.0), cfg.IBKR_MIN_PER_ORDER)
        self.assertAlmostEqual(ibkr_commission(1000, 100.0), 3.5)
        self.assertAlmostEqual(ibkr_commission(1000, 0.01), 0.1)       # 1 % notional cap


if __name__ == "__main__":
    unittest.main()
