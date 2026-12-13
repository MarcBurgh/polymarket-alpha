"""Data access: read-only loaders for the Polymarket and S&P 100 SQLite dumps.

All databases are opened with ``immutable=1``: nothing is ever written to them.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from . import config as cfg


def connect(path: Path) -> sqlite3.Connection:
    """Open a SQLite file strictly read-only (no locks, no journal writes)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. See README, section 'Data', for the expected files.")
    return sqlite3.connect(f"file:{path.resolve()}?immutable=1", uri=True)


_ONE_MIN = pd.Timedelta(minutes=1)


def _iso(ts: pd.Timestamp) -> str:
    """UTC timestamp formatted like the stored strings (``YYYY-MM-DDTHH:MM:SS``)."""
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def compute_split(pm_db: Path = cfg.DB["pm_2025"]) -> Dict[str, pd.Timestamp]:
    """Chronological train / validation / test split of the 2025 data.

    Boundaries are fractions of the Polymarket time span, floored to the minute,
    separated by a purge gap of ``PURGE_DAYS``.
    """
    with connect(pm_db) as con:
        first, last = con.execute(
            "SELECT first_ts, last_ts FROM dump_time_ranges "
            "WHERE table_name = 'trade_price_1m'").fetchone()
    t_min = pd.Timestamp(first).tz_convert("UTC")
    t_max = pd.Timestamp(last).tz_convert("UTC")
    span = t_max - t_min
    purge = pd.Timedelta(days=cfg.PURGE_DAYS)
    train_end = (t_min + cfg.TRAIN_FRAC * span).floor("min")
    val_end = (t_min + cfg.VAL_END_FRAC * span).floor("min")
    return {
        "train_start": t_min,
        "train_end": train_end,
        "val_start": train_end + purge,
        "val_end": val_end,
        "test_start": val_end + purge,
        "test_end": t_max,
    }


# --------------------------------------------------------------------------- #
# Polymarket
# --------------------------------------------------------------------------- #
def load_market_tags(pm_db: Path, tags: Iterable[str] = cfg.TAGS) -> pd.DataFrame:
    """Long table (condition_id, tag) restricted to ``tags``.

    A market carrying several of these tags contributes to each of them.
    """
    tags = list(tags)
    q = ("SELECT DISTINCT condition_id, tag_slug AS tag FROM market_tag "
         f"WHERE tag_slug IN ({','.join('?' * len(tags))})")
    with connect(pm_db) as con:
        return pd.read_sql_query(q, con, params=tags)


def load_polymarket(pm_db: Path, start: pd.Timestamp, end: pd.Timestamp,
                    tags: Iterable[str] = cfg.TAGS) -> pd.DataFrame:
    """One row per (market, minute) for markets carrying one of ``tags``.

    Both outcome tokens of a binary market are mapped onto a single
    probability ``p`` of outcome 0 (the price of token 1 enters as ``1 - price``),
    so that switching between tokens never creates artificial price jumps.

    Returns columns: condition_id, minute_ts (UTC, start of the minute),
    p, volume (shares), trades, notional (USDC).
    """
    tags = list(tags)
    q = f"""
        SELECT t.condition_id, t.minute_ts,
               CAST(t.close_price      AS REAL) AS price,
               o.outcome_index                  AS outcome_index,
               CAST(t.volume_shares_1m AS REAL) AS volume,
               CAST(t.trades_count_1m  AS INTEGER) AS trades,
               CAST(t.notional_usdc_1m AS REAL) AS notional
        FROM trade_price_1m t
        JOIN token_outcome o ON o.token_id = t.token_id
        WHERE t.condition_id IN (SELECT condition_id FROM market_tag
                                 WHERE tag_slug IN ({','.join('?' * len(tags))}))
          AND t.minute_ts >= ? AND t.minute_ts < ?
          AND o.outcome_index IN (0, 1)
    """
    with connect(pm_db) as con:
        raw = pd.read_sql_query(q, con, params=[*tags, _iso(start), _iso(end + _ONE_MIN)])
    raw["p0"] = np.where(raw["outcome_index"] == 0, raw["price"], 1.0 - raw["price"])
    df = (raw.groupby(["condition_id", "minute_ts"], sort=False)
             .agg(p=("p0", "mean"), volume=("volume", "sum"),
                  trades=("trades", "sum"), notional=("notional", "sum"))
             .reset_index())
    df["minute_ts"] = pd.to_datetime(df["minute_ts"], utc=True, format="ISO8601")
    df["p"] = df["p"].clip(0.0, 1.0)
    return df.sort_values(["condition_id", "minute_ts"], ignore_index=True)


def causal_liquidity_filter(pm: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows of markets that were already liquid *before* that day.

    A market is eligible on day d when, over the days strictly before d, it was
    active on at least ``MIN_ACTIVE_DAYS`` days with at least
    ``MIN_TRADES_PER_DAY`` trades and ``MIN_NOTIONAL_PER_DAY`` USDC per active
    day. Only past information is used, so the universe never depends on the
    future life of a market.
    """
    day = pm["minute_ts"].dt.floor("D")
    daily = (pm.assign(day=day)
               .groupby(["condition_id", "day"], sort=True)
               .agg(trades=("trades", "sum"), notional=("notional", "sum"))
               .reset_index())
    g = daily.groupby("condition_id", sort=False)
    # cumulative statistics of the days strictly before the current one
    n_days = g.cumcount()
    cum_trades = g["trades"].cumsum() - daily["trades"]
    cum_notional = g["notional"].cumsum() - daily["notional"]
    per_day = n_days.clip(lower=1)
    daily["eligible"] = ((n_days >= cfg.MIN_ACTIVE_DAYS)
                         & (cum_trades / per_day >= cfg.MIN_TRADES_PER_DAY)
                         & (cum_notional / per_day >= cfg.MIN_NOTIONAL_PER_DAY))
    ok = daily.loc[daily["eligible"], ["condition_id", "day"]]
    out = pm.assign(day=day).merge(ok, on=["condition_id", "day"], how="inner")
    return out.drop(columns="day")


# --------------------------------------------------------------------------- #
# S&P 100
# --------------------------------------------------------------------------- #
def available_tickers(bars_db: Path) -> set:
    with connect(bars_db) as con:
        return {r[0] for r in con.execute("SELECT DISTINCT ticker FROM bars")}


def load_bars(bars_db: Path, tickers: Iterable[str], start: pd.Timestamp,
              end: pd.Timestamp) -> Dict[str, pd.Series]:
    """1-minute RTH close prices, ``{ticker: Series indexed by bar start (UTC)}``."""
    out = {}
    with connect(bars_db) as con:
        for tk in tickers:
            df = pd.read_sql_query(
                "SELECT time, close FROM bars WHERE ticker = ? AND time >= ? AND time < ? "
                "ORDER BY time", con, params=(tk, _iso(start), _iso(end + _ONE_MIN)))
            if df.empty:
                continue
            idx = pd.to_datetime(df["time"], utc=True, format="ISO8601")
            out[tk] = pd.Series(df["close"].to_numpy(float), index=idx, name=tk)
    return out


def load_quotes(quotes_db: Path, tickers: Iterable[str], start: pd.Timestamp,
                end: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    """Top-of-book quotes, ``{ticker: DataFrame[bid, ask, bid_size, ask_size]}``.

    Sizes are converted from round lots to shares. Crossed or non-positive
    quotes are dropped; zero sizes are kept (they simply cannot be filled).
    """
    out = {}
    with connect(quotes_db) as con:
        for tk in tickers:
            df = pd.read_sql_query(
                "SELECT time, bid_price AS bid, ask_price AS ask, "
                "bid_volume AS bid_size, ask_volume AS ask_size FROM quote_1m "
                "WHERE ticker = ? AND time >= ? AND time < ? ORDER BY time",
                con, params=(tk, _iso(start), _iso(end + _ONE_MIN)))
            if df.empty:
                continue
            df.index = pd.to_datetime(df.pop("time"), utc=True, format="ISO8601")
            df = df[(df["bid"] > 0) & (df["ask"] > df["bid"])]
            for c in ("bid_size", "ask_size"):
                df[c] = df[c].fillna(0).clip(lower=0).astype(np.int64) * cfg.SHARES_PER_LOT
            out[tk] = df[~df.index.duplicated(keep="last")]
    return out


def hypothesis_tickers(bars_db: Path) -> Dict[str, list]:
    """Hypotheses restricted to tickers present in the bar file."""
    have = available_tickers(bars_db)
    return {tag: [t for t in tks if t in have] for tag, tks in cfg.HYPOTHESES.items()}


def load_polymarket_all(start: pd.Timestamp, end: Optional[pd.Timestamp] = None,
                        include_2026: bool = True) -> pd.DataFrame:
    """Concatenate the 2025 and 2026 Polymarket dumps over the hypothesis tags."""
    end = end or pd.Timestamp("2026-12-31", tz="UTC")
    parts = [load_polymarket(cfg.DB["pm_2025"], start, end)]
    if include_2026:
        parts.append(load_polymarket(cfg.DB["pm_2026"], start, end))
    pm = pd.concat(parts, ignore_index=True)
    pm = pm.drop_duplicates(["condition_id", "minute_ts"], keep="last")
    return pm.sort_values(["condition_id", "minute_ts"], ignore_index=True)
