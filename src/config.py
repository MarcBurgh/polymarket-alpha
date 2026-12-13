"""Frozen research parameters.

Every number in this file was fixed before the test period was looked at.
Changing any of them after seeing test results invalidates the out-of-sample
claim, so treat this module as read-only once the pipeline has been run.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("POLYMARKET_ALPHA_DATA", ROOT / "data"))
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

DB = {
    "pm_2025": DATA_DIR / "polymarket_student_train_2025.sqlite3",
    "pm_2026": DATA_DIR / "polymarket_student_test_2026.sqlite3",
    "bars_2025": DATA_DIR / "sp100_2025_1min_bars.sqlite3",
    "bars_2026": DATA_DIR / "sp100_2026_to_2026_03_20_1min_bars.sqlite3",
    "quotes_2025q4": DATA_DIR / "sp100_2025_q4_1min_quotes.sqlite3",
    "quotes_2026": DATA_DIR / "sp100_2026_to_2026_03_20_1min_quotes.sqlite3",
}

# --------------------------------------------------------------------------- #
# Time conventions
# --------------------------------------------------------------------------- #
# A Polymarket row stamped t covers [t, t+1min) and is only known at t+1min.
# Every signal is therefore indexed by its *availability* time.
# An order decided at availability time tau is filled on the first quote
# stamped >= tau + LATENCY_MIN.
LATENCY_MIN = 1
MAX_FILL_WAIT_MIN = 5          # no quote within 5 min (e.g. market closed) -> order rejected

# Forward-return horizons, expressed in regular-trading-hours (RTH) bars.
# The bar files contain only RTH minutes (390 per session), so "1d" is one
# session (390 bars), not 1440 rows. The backtest holds positions for exactly
# the same number of RTH quote minutes, so IC and P&L measure the same horizon.
HORIZONS = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 390, "3d": 1170}

# --------------------------------------------------------------------------- #
# Train / validation / test split (fractions of the 2025 Polymarket span)
# --------------------------------------------------------------------------- #
TRAIN_FRAC = 0.6
VAL_END_FRAC = 0.8
PURGE_DAYS = 3                 # gap between consecutive splits
# Forward returns are also truncated at each split end, so no observation's
# return window can overlap the next split, whatever the horizon.

# --------------------------------------------------------------------------- #
# Polymarket universe
# --------------------------------------------------------------------------- #
# A market becomes eligible on day d only if, on the days *before* d, it was
# active on >= MIN_ACTIVE_DAYS days with enough trades and notional per day.
MIN_ACTIVE_DAYS = 2
MIN_TRADES_PER_DAY = 10
MIN_NOTIONAL_PER_DAY = 300.0   # USDC

# Economic hypotheses: Polymarket tag -> S&P 100 tickers it should move.
# Tickers absent from the bar files (e.g. NOC, COIN, SPY) are dropped at runtime.
HYPOTHESES = {
    "fed":         ["JPM", "BAC", "GS", "C", "WFC", "BLK"],
    "geopolitics": ["LMT", "RTX", "NOC", "XOM", "CVX"],
    "ai":          ["NVDA", "MSFT", "GOOGL", "META", "AMD"],
    "crypto":      ["COIN", "MSTR", "PYPL", "SQ"],
    "politics":    ["JPM", "XOM", "LMT", "UNH", "AMZN"],
    "health":      ["UNH", "JNJ", "PFE", "ABBV", "MRK"],
    "energy":      ["XOM", "CVX", "COP", "SLB", "OKE"],
    "economy":     ["SPY", "JPM", "WMT", "AMZN", "HD"],
}
TAGS = sorted(HYPOTHESES)

# --------------------------------------------------------------------------- #
# Signals
# --------------------------------------------------------------------------- #
VOL_SPIKE_THR = 2.0            # S2: volume / trailing mean volume
Z_WINDOW = "7D"                # causal z-score look-back (current point excluded)
Z_MIN_PERIODS = 200

# --------------------------------------------------------------------------- #
# Selection gates (train) and validation
# --------------------------------------------------------------------------- #
MIN_OBS = 30                   # minimum aligned observations to compute an IC
MIN_OBS_TOTAL = 200            # minimum observations at the selected horizon
MIN_ABS_IC = 0.005
MAX_SIGN_FLIPS = 1             # IC sign may change at most once across horizons
VAL_MIN_RATIO = 0.4            # |IC_val| / |IC_train| with the same sign

# --------------------------------------------------------------------------- #
# Trading rule and execution
# --------------------------------------------------------------------------- #
ENTRY_Z = 1.0                  # trade when |z-scored signal| > ENTRY_Z
TRADE_NOTIONAL = 10_000.0      # USD per trade
INITIAL_CAPITAL = 1_000_000.0  # USD, shared by all rules
SHARES_PER_LOT = 100           # quote sizes are displayed in round lots
SHORT_COLLATERAL = 1.0         # 100 % of short notional set aside in cash

# Interactive Brokers Pro, tiered (lowest tier)
IBKR_PER_SHARE = 0.0035
IBKR_MIN_PER_ORDER = 0.35
IBKR_MAX_PCT_NOTIONAL = 0.01

TRADING_DAYS_PER_YEAR = 252
