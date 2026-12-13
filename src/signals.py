"""Causal intraday signals built from Polymarket market-minute data.

Pipeline: market-level features -> tag-level aggregate (mean over the tag's
eligible markets) -> causal z-score. The same tag-level series is used both to
measure the IC and to trade, so selection and execution see the same signal.

Every output series is indexed by **availability time**: a value computed from
the Polymarket minute stamped t is only known at t + 1 min.

Signal families
---------------
S1  dH     change in the binary entropy H(p) of a market over k observations.
           Falling entropy means the market is converging, i.e. news arrives.
S2  spike  1 if the minute's volume exceeds VOL_SPIKE_THR times the mean of the
           previous w observations (current minute excluded); tag value is the
           fraction of the tag's markets spiking.
S3  tsi    tag "surprise index": mean |dp| across the tag's markets.
S4  trend  mean change of market probabilities between consecutive buckets
           (1h or 4h); available at the end of the bucket.
Each raw tag series is then standardised by ``causal_zscore``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from . import config as cfg

ONE_MIN = pd.Timedelta(minutes=1)


@dataclass(frozen=True)
class SignalSpec:
    """A signal definition: ``family`` in {dH, spike, tsi, trend} plus parameters."""
    name: str
    family: str
    params: Tuple[Tuple[str, object], ...] = field(default_factory=tuple)

    def get(self, key, default=None):
        return dict(self.params).get(key, default)


CORE_SIGNALS: List[SignalSpec] = [
    SignalSpec("S1_dH", "dH", (("k", 1),)),
    SignalSpec("S2_spike", "spike", (("w", 60),)),
    SignalSpec("S3_tsi", "tsi", ()),
    SignalSpec("S4_trend", "trend", (("bucket", "1h"),)),
]

# Extended search: window variants of the same four families (Day-4 style).
EXTENDED_SIGNALS: List[SignalSpec] = CORE_SIGNALS + [
    SignalSpec("S1_dH_k5", "dH", (("k", 5),)),
    SignalSpec("S1_dH_k30", "dH", (("k", 30),)),
    SignalSpec("S2_spike_w30", "spike", (("w", 30),)),
    SignalSpec("S2_spike_w240", "spike", (("w", 240),)),
    SignalSpec("S3_tsi_z1D", "tsi", (("z_window", "1D"),)),
    SignalSpec("S3_tsi_z3D", "tsi", (("z_window", "3D"),)),
    SignalSpec("S4_trend_4h", "trend", (("bucket", "4h"),)),
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def binary_entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of a Bernoulli(p) variable."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def causal_zscore(s: pd.Series, window: str = cfg.Z_WINDOW,
                  min_periods: int = cfg.Z_MIN_PERIODS) -> pd.Series:
    """(x_t - mean) / std over the trailing ``window``, current point excluded."""
    s = s.sort_index()
    roll = s.rolling(window, closed="left", min_periods=min_periods)
    mu, sd = roll.mean(), roll.std()
    z = (s - mu) / sd.where(sd > 0)
    return z.replace([np.inf, -np.inf], np.nan).dropna()


def _group_starts(keys: np.ndarray) -> np.ndarray:
    """Position of each row within its (contiguous) group."""
    new = np.r_[True, keys[1:] != keys[:-1]]
    start_idx = np.maximum.accumulate(np.where(new, np.arange(len(keys)), 0))
    return np.arange(len(keys)) - start_idx


def _lag_within(values: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """values shifted by k rows inside each group (NaN where unavailable)."""
    out = np.full(len(values), np.nan)
    if k < len(values):
        out[k:] = values[:-k]
    out[pos < k] = np.nan
    return out


def _trailing_mean_within(values: np.ndarray, pos: np.ndarray, w: int,
                          min_periods: int = 10) -> np.ndarray:
    """Mean of the previous w rows of the same group (current row excluded)."""
    cs = np.r_[0.0, np.cumsum(values)]
    i = np.arange(len(values))
    n = np.minimum(pos, w)
    total = cs[i] - cs[i - n]
    mean = np.where(n > 0, total / np.maximum(n, 1), np.nan)
    mean[n < min_periods] = np.nan
    return mean


# --------------------------------------------------------------------------- #
# Market-level features
# --------------------------------------------------------------------------- #
def market_features(pm: pd.DataFrame, specs: Iterable[SignalSpec]) -> pd.DataFrame:
    """Per (market, minute) features needed by ``specs``.

    ``pm`` must be sorted by (condition_id, minute_ts). All features use the
    current and past rows of the same market only.
    """
    keys = pm["condition_id"].to_numpy()
    pos = _group_starts(keys)
    p = pm["p"].to_numpy(float)
    out = pm[["condition_id", "minute_ts"]].copy()
    H = binary_entropy(p)
    for spec in specs:
        if spec.family == "dH":
            k = int(spec.get("k", 1))
            out[f"f_{spec.name}"] = H - _lag_within(H, pos, k)
        elif spec.family == "spike":
            w = int(spec.get("w", 60))
            vol = pm["volume"].to_numpy(float)
            base = _trailing_mean_within(vol, pos, w)
            out[f"f_{spec.name}"] = np.where(np.isnan(base), np.nan,
                                             (vol > cfg.VOL_SPIKE_THR * base).astype(float))
        elif spec.family == "tsi":
            out[f"f_{spec.name}"] = np.abs(p - _lag_within(p, pos, 1))
    return out


def _trend_by_tag(pm: pd.DataFrame, market_tags: pd.DataFrame, bucket: str) -> pd.DataFrame:
    """S4 raw values: per-tag mean of per-market bucket-to-bucket probability changes.

    The last price of bucket [b, b + bucket) is known at b + bucket, which is
    used as the availability time (no forward fill of an unfinished bucket).
    """
    b = pm["minute_ts"].dt.floor(bucket)
    last = (pm.assign(bucket=b)
              .groupby(["condition_id", "bucket"], sort=True)["p"].last()
              .reset_index())
    last["dp"] = last.groupby("condition_id")["p"].diff()
    last["avail"] = last["bucket"] + pd.Timedelta(bucket)
    last = last.dropna(subset=["dp"]).merge(market_tags, on="condition_id")
    return last.groupby(["tag", "avail"])["dp"].mean().rename("raw").reset_index()


# --------------------------------------------------------------------------- #
# Tag-level signals
# --------------------------------------------------------------------------- #
def tag_signals(pm: pd.DataFrame, market_tags: pd.DataFrame,
                specs: Iterable[SignalSpec] = CORE_SIGNALS,
                tags: Iterable[str] = cfg.TAGS) -> Dict[Tuple[str, str], pd.Series]:
    """Causal z-scored tag-level signals.

    Returns ``{(tag, signal_name): Series}`` indexed by availability time (UTC).
    """
    specs = list(specs)
    tags = set(tags)
    market_tags = market_tags[market_tags["tag"].isin(tags)]
    out: Dict[Tuple[str, str], pd.Series] = {}

    minute_specs = [s for s in specs if s.family != "trend"]
    if minute_specs:
        feats = market_features(pm, minute_specs).merge(market_tags, on="condition_id")
        cols = [f"f_{s.name}" for s in minute_specs]
        agg = feats.groupby(["tag", "minute_ts"])[cols].mean()
        for spec in minute_specs:
            col = f"f_{spec.name}"
            window = spec.get("z_window", cfg.Z_WINDOW)
            for tag, raw in agg[col].groupby(level="tag"):
                raw = raw.droplevel("tag").dropna()
                raw.index = raw.index + ONE_MIN          # availability time
                z = causal_zscore(raw, window=window)
                if len(z):
                    out[(tag, spec.name)] = z.rename(spec.name)

    for spec in (s for s in specs if s.family == "trend"):
        raw_all = _trend_by_tag(pm, market_tags, spec.get("bucket", "1h"))
        # hourly series: fewer points, so a proportionally smaller min_periods
        mp = max(20, cfg.Z_MIN_PERIODS // 10)
        for tag, g in raw_all.groupby("tag"):
            raw = g.set_index("avail")["raw"].sort_index()
            z = causal_zscore(raw, window=cfg.Z_WINDOW, min_periods=mp)
            if len(z):
                out[(tag, spec.name)] = z.rename(spec.name)
    return out
