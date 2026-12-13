"""Event-driven backtest on 1-minute top-of-book quotes.

Execution model
---------------
* A rule fires at availability time tau when |z| > ENTRY_Z; the side is
  sign(z) * direction (direction = sign of the train IC).
* The order is filled on the first quote stamped >= tau + LATENCY_MIN, if that
  quote arrives within MAX_FILL_WAIT_MIN (otherwise rejected: market closed).
* Buys fill at the best ask, sells/shorts at the best bid, never at the mid.
* Size: TRADE_NOTIONAL / price shares, clipped to the displayed top-of-book
  size (lots x 100); zero displayed size means no fill.
* Exit exactly h quote minutes after entry (same RTH horizon as the IC); long
  exits sell at the bid, shorts cover at the ask. Positions still open at the
  end of the period are closed on the last quote.
* IBKR commission on entry and on exit.
* Shared capital: a buy needs cash for notional + commission; a short needs
  100 % of its notional as collateral plus the commission.
* At most one open position per rule; if rules ask for opposite sides of the
  same ticker in the same minute, none of those orders is sent.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

from . import config as cfg
from .costs import ibkr_commission


@dataclass(frozen=True)
class Rule:
    tag: str
    signal: str
    ticker: str
    horizon: str
    direction: int          # +1: high signal -> buy ; -1: high signal -> short

    @property
    def rule_id(self) -> str:
        return f"{self.tag}|{self.signal}|{self.ticker}|{self.horizon}"


def rules_from_spec(spec: pd.DataFrame) -> List[Rule]:
    return [Rule(r.tag, r.signal, r.ticker, r.horizon, int(r.direction))
            for r in spec.itertuples()]


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series                       # end-of-day equity (USD)
    rejected: Dict[str, int] = field(default_factory=dict)
    n_signals: int = 0


def _candidates(rules: List[Rule], signals: Mapping[Tuple[str, str], pd.Series],
                start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    parts = []
    for i, r in enumerate(rules):
        z = signals.get((r.tag, r.signal))
        if z is None:
            continue
        z = z[(z.index >= start) & (z.index <= end)]
        z = z[z.abs() > cfg.ENTRY_Z]
        parts.append(pd.DataFrame({"t": z.index, "rule": i,
                                   "side": np.sign(z.to_numpy()).astype(int) * r.direction,
                                   "z": z.to_numpy()}))
    if not parts:
        return pd.DataFrame(columns=["t", "rule", "side", "z"])
    return pd.concat(parts, ignore_index=True).sort_values(["t", "rule"], ignore_index=True)


def run_backtest(rules: List[Rule], signals: Mapping[Tuple[str, str], pd.Series],
                 quotes: Mapping[str, pd.DataFrame], start: pd.Timestamp,
                 end: pd.Timestamp) -> BacktestResult:
    """Replay all rules together on [start, end] with shared capital."""
    cands = _candidates(rules, signals, start, end)
    latency = pd.Timedelta(minutes=cfg.LATENCY_MIN)
    max_wait = pd.Timedelta(minutes=cfg.MAX_FILL_WAIT_MIN)
    book = {}
    for tk, q in quotes.items():
        q = q[(q.index >= start) & (q.index <= end + pd.Timedelta(days=7))]
        book[tk] = dict(t=q.index.values, bid=q["bid"].to_numpy(float),
                        ask=q["ask"].to_numpy(float), bsz=q["bid_size"].to_numpy(),
                        asz=q["ask_size"].to_numpy())

    cash = cfg.INITIAL_CAPITAL
    busy = set()                       # rules with an open position
    heap: List[tuple] = []             # (exit_time, seq, position)
    trades, rejected = [], dict(market_closed=0, no_depth=0, capital=0, conflict=0, in_position=0)
    seq = 0

    def close(pos):
        nonlocal cash
        b = book[pos["ticker"]]
        j = pos["j_exit"]
        if pos["side"] > 0:
            px = b["bid"][j]
            cash += pos["shares"] * px
        else:
            px = b["ask"][j]
            cash += 2 * pos["shares"] * pos["entry_price"] - pos["shares"] * px
        c_out = ibkr_commission(pos["shares"], px)
        cash -= c_out
        mid_in, mid_out = pos["mid_entry"], 0.5 * (b["bid"][j] + b["ask"][j])
        gross = pos["side"] * pos["shares"] * (px - pos["entry_price"])
        trades.append(dict(
            rule_id=pos["rule_id"], tag=pos["tag"], signal=pos["signal"],
            ticker=pos["ticker"], side=pos["side"], t_signal=pos["t_signal"],
            entry_time=pos["entry_time"], exit_time=pd.Timestamp(b["t"][j], tz="UTC"),
            shares=pos["shares"], entry_price=pos["entry_price"], exit_price=px,
            notional=pos["shares"] * pos["entry_price"], clipped=pos["clipped"],
            gross_pnl=gross, commission_in=pos["c_in"], commission=pos["c_in"] + c_out,
            net_pnl=gross - pos["c_in"] - c_out,
            mid_pnl=pos["side"] * pos["shares"] * (mid_out - mid_in)))
        busy.discard(pos["rule_idx"])

    for t, grp in cands.groupby("t", sort=True):
        while heap and heap[0][0] <= t:
            close(heapq.heappop(heap)[2])
        # drop rules already in a position, then opposite-side conflicts per ticker
        live = []
        for row in grp.itertuples():
            if row.rule in busy:
                rejected["in_position"] += 1
            else:
                live.append(row)
        by_tk: Dict[str, list] = {}
        for row in live:
            by_tk.setdefault(rules[row.rule].ticker, []).append(row)
        t_exec = t + latency
        for tk, rows in by_tk.items():
            if len({r.side for r in rows}) > 1:
                rejected["conflict"] += len(rows)
                continue
            if tk not in book:
                rejected["market_closed"] += len(rows)
                continue
            b = book[tk]
            i = int(np.searchsorted(b["t"], t_exec.to_datetime64()))
            if i >= len(b["t"]) or b["t"][i] - t_exec.to_datetime64() > max_wait.to_timedelta64():
                rejected["market_closed"] += len(rows)
                continue
            for row in rows:
                rule, side = rules[row.rule], int(row.side)
                px = b["ask"][i] if side > 0 else b["bid"][i]
                depth = int(b["asz"][i] if side > 0 else b["bsz"][i])
                want = int(cfg.TRADE_NOTIONAL // px)
                shares = min(want, depth)
                if shares <= 0:
                    rejected["no_depth"] += 1
                    continue
                c_in = ibkr_commission(shares, px)
                need = shares * px * (1.0 if side > 0 else cfg.SHORT_COLLATERAL) + c_in
                if cash < need:
                    rejected["capital"] += 1
                    continue
                # long: pay notional; short: proceeds + collateral stay locked
                cash -= shares * px + c_in
                j = min(i + cfg.HORIZONS[rule.horizon], len(b["t"]) - 1)
                pos = dict(rule_idx=row.rule, rule_id=rule.rule_id, tag=rule.tag,
                           signal=rule.signal, ticker=tk, side=side, t_signal=t,
                           entry_time=pd.Timestamp(b["t"][i], tz="UTC"), entry_price=px,
                           shares=shares, c_in=c_in, clipped=shares < want, j_exit=j,
                           mid_entry=0.5 * (b["bid"][i] + b["ask"][i]))
                busy.add(row.rule)
                seq += 1
                heapq.heappush(heap, (pd.Timestamp(b["t"][j], tz="UTC"), seq, pos))
    while heap:
        close(heapq.heappop(heap)[2])

    tr = pd.DataFrame(trades)
    if len(tr):
        tr["holding_min"] = (tr["exit_time"] - tr["entry_time"]).dt.total_seconds() / 60
        tr = tr.sort_values("entry_time", ignore_index=True)
    eq = daily_equity(tr, quotes, start, end)
    return BacktestResult(trades=tr, equity=eq, rejected=rejected, n_signals=len(cands))


def daily_equity(trades: pd.DataFrame, quotes: Mapping[str, pd.DataFrame],
                 start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Mark-to-market equity at each session close.

    Open positions are valued at their liquidation price (bid for longs, ask
    for shorts) on the last quote of the day; entry commissions are already
    paid, exit commissions only when the trade is closed.
    """
    all_t = pd.DatetimeIndex(sorted(set().union(*[
        q.index[(q.index >= start) & (q.index <= end)] for q in quotes.values()])))
    if len(all_t) == 0:
        return pd.Series(dtype=float)
    eod = pd.Series(all_t, index=all_t.tz_convert("America/New_York").date).groupby(level=0).max()
    values = []
    for _, t_close in eod.items():
        v = cfg.INITIAL_CAPITAL
        if len(trades):
            done = trades["exit_time"] <= t_close
            v += trades.loc[done, "net_pnl"].sum()
            live = trades[(trades["entry_time"] <= t_close) & ~done]
            for r in live.itertuples():
                q = quotes[r.ticker]
                k = q.index.searchsorted(t_close, side="right") - 1
                if k < 0:
                    continue
                px = q["bid"].iat[k] if r.side > 0 else q["ask"].iat[k]
                v += r.side * r.shares * (px - r.entry_price) - r.commission_in
        values.append(v)
    return pd.Series(values, index=pd.DatetimeIndex(eod.values), name="equity")


# --------------------------------------------------------------------------- #
# Performance metrics
# --------------------------------------------------------------------------- #
def performance(res: BacktestResult) -> Dict[str, float]:
    """Headline metrics of a backtest (USD unless stated otherwise)."""
    tr, eq = res.trades, res.equity
    cap = cfg.INITIAL_CAPITAL
    if len(tr) == 0:
        return dict(n_trades=0, n_signals=res.n_signals, **{f"rejected_{k}": v for k, v in res.rejected.items()})
    daily = eq.diff().fillna(eq.iloc[0] - cap) / cap
    sd = daily.std(ddof=1)
    dd = eq - np.maximum.accumulate(np.r_[cap, eq.to_numpy()])[1:]
    return dict(
        n_signals=res.n_signals,
        n_trades=len(tr),
        n_clipped=int(tr["clipped"].sum()),
        **{f"rejected_{k}": v for k, v in res.rejected.items()},
        mid_pnl=tr["mid_pnl"].sum(),
        gross_pnl=tr["gross_pnl"].sum(),
        spread_cost=tr["mid_pnl"].sum() - tr["gross_pnl"].sum(),
        commissions=tr["commission"].sum(),
        net_pnl=tr["net_pnl"].sum(),
        net_return=tr["net_pnl"].sum() / cap,
        sharpe=daily.mean() / sd * np.sqrt(cfg.TRADING_DAYS_PER_YEAR) if sd > 0 else np.nan,
        t_stat_daily=daily.mean() / sd * np.sqrt(len(daily)) if sd > 0 else np.nan,
        max_drawdown=float(dd.min()),
        max_drawdown_pct=float(dd.min()) / cap,
        turnover=tr["notional"].sum() / cap,
        hit_rate=float((tr["net_pnl"] > 0).mean()),
        hit_rate_mid=float((tr["mid_pnl"] > 0).mean()),
        avg_net_per_trade=tr["net_pnl"].mean(),
        avg_holding_min=tr["holding_min"].mean(),
        n_days=len(eq),
    )


def attribution(trades: pd.DataFrame) -> pd.DataFrame:
    """P&L decomposition of the combined backtest by rule."""
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby("rule_id")
    out = pd.DataFrame({
        "n_trades": g.size(),
        "mid_pnl": g["mid_pnl"].sum(),
        "gross_pnl": g["gross_pnl"].sum(),
        "commissions": g["commission"].sum(),
        "net_pnl": g["net_pnl"].sum(),
        "hit_rate": g["net_pnl"].apply(lambda x: (x > 0).mean()),
        "avg_holding_min": g["holding_min"].mean(),
    })
    return out.sort_values("net_pnl", ascending=False)
