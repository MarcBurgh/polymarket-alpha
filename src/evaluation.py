"""Predictive-power measurement: forward returns, information coefficients,
train gates, validation, and multiple-testing bookkeeping."""
from __future__ import annotations

from typing import Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from . import config as cfg


# --------------------------------------------------------------------------- #
# Forward returns
# --------------------------------------------------------------------------- #
def forward_returns(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp,
                    horizons: Mapping[str, int] = cfg.HORIZONS) -> pd.DataFrame:
    """Log returns from the close of bar t to the close of bar t + h (RTH bars).

    A signal available at tau is aligned with the bar stamped tau, whose close
    (tau + 1 min) is the earliest price an order sent at tau can reach, which
    matches ``LATENCY_MIN = 1``. Bars are restricted to [start, end] first, so a
    return whose exit bar falls after ``end`` is NaN: return windows never
    cross into the next split.
    """
    c = close[(close.index >= start) & (close.index <= end)]
    logc = np.log(c)
    return pd.DataFrame({h: logc.shift(-n) - logc for h, n in horizons.items()})


# --------------------------------------------------------------------------- #
# Information coefficient
# --------------------------------------------------------------------------- #
def ic_by_horizon(signal: pd.Series, fwd: pd.DataFrame) -> pd.DataFrame:
    """Pearson IC of ``signal`` against each forward-return column.

    Signal and returns are aligned on exact timestamps (inner join), i.e. only
    on RTH minutes where a fresh signal value exists. Besides the naive
    t-statistic, ``t_adj`` divides the sample by the overlap of the return
    windows: the effective sample size is at most (number of bars spanned) / h.
    """
    rows = []
    s = signal[signal.index.isin(fwd.index)]
    for h, n_bars in cfg.HORIZONS.items():
        if h not in fwd:
            continue
        y = fwd.loc[s.index, h]
        ok = y.notna().to_numpy() & s.notna().to_numpy()
        n = int(ok.sum())
        if n < cfg.MIN_OBS:
            continue
        x, y = s.to_numpy()[ok], y.to_numpy()[ok]
        if x.std() == 0 or y.std() == 0:
            continue
        rho = float(np.corrcoef(x, y)[0, 1])
        span = int(fwd.index.get_indexer(s.index[ok][[-1]])[0]
                   - fwd.index.get_indexer(s.index[ok][[0]])[0]) + 1
        n_eff = max(min(n, span / n_bars), 3.0)
        denom = np.sqrt(max(1 - rho ** 2, 1e-12))
        rows.append(dict(horizon=h, ic=rho, n_obs=n, n_eff=n_eff,
                         t_naive=rho * np.sqrt(n - 2) / denom,
                         t_adj=rho * np.sqrt(n_eff - 2) / denom))
    return pd.DataFrame(rows)


def ic_table(signals: Mapping[Tuple[str, str], pd.Series], closes: Mapping[str, pd.Series],
             hypotheses: Mapping[str, list], start: pd.Timestamp,
             end: pd.Timestamp) -> pd.DataFrame:
    """IC of every (tag, signal) against every hypothesised ticker of that tag,
    using only data in [start, end]."""
    fwd = {tk: forward_returns(c, start, end) for tk, c in closes.items()}
    rows = []
    for (tag, sig), s in signals.items():
        s = s[(s.index >= start) & (s.index <= end)]
        if len(s) < cfg.MIN_OBS:
            continue
        for tk in hypotheses.get(tag, []):
            if tk not in fwd:
                continue
            res = ic_by_horizon(s, fwd[tk])
            if res.empty:
                continue
            res.insert(0, "ticker", tk)
            res.insert(0, "signal", sig)
            res.insert(0, "tag", tag)
            rows.append(res)
    cols = ["tag", "signal", "ticker", "horizon", "ic", "n_obs", "n_eff", "t_naive", "t_adj"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


# --------------------------------------------------------------------------- #
# Selection: train gates, then validation
# --------------------------------------------------------------------------- #
def apply_train_gates(ic_train: pd.DataFrame) -> pd.DataFrame:
    """One row per (tag, signal, ticker) with its best horizon and gate outcome.

    Gates (train data only):
      * best horizon = argmax |IC| over horizons;
      * the IC sign changes at most ``MAX_SIGN_FLIPS`` times across horizons;
      * at least ``MIN_OBS_TOTAL`` observations at the best horizon;
      * |IC| > ``MIN_ABS_IC``.
    The trade direction is the sign of the train IC.
    """
    order = list(cfg.HORIZONS)
    rows = []
    for (tag, sig, tk), g in ic_train.groupby(["tag", "signal", "ticker"]):
        g = g.set_index("horizon").reindex([h for h in order if h in set(g["horizon"])])
        ics = g["ic"].to_numpy(float)
        best = g.index[int(np.nanargmax(np.abs(ics)))]
        signs = np.sign(ics[~np.isnan(ics)])
        flips = int(np.sum(signs[1:] != signs[:-1]))
        r = g.loc[best]
        keep = (flips <= cfg.MAX_SIGN_FLIPS and r["n_obs"] >= cfg.MIN_OBS_TOTAL
                and abs(r["ic"]) > cfg.MIN_ABS_IC)
        rows.append(dict(tag=tag, signal=sig, ticker=tk, horizon=best,
                         ic_train=r["ic"], t_adj_train=r["t_adj"], n_train=int(r["n_obs"]),
                         sign_flips=flips, direction=int(np.sign(r["ic"])),
                         pass_train=bool(keep)))
    out = pd.DataFrame(rows)
    return out.sort_values("ic_train", key=np.abs, ascending=False, ignore_index=True)


def apply_validation(gated: pd.DataFrame, ic_val: pd.DataFrame) -> pd.DataFrame:
    """Add validation IC at the *frozen* train horizon; keep relations whose
    validation IC has the same sign and at least ``VAL_MIN_RATIO`` of the train
    magnitude."""
    key = ["tag", "signal", "ticker", "horizon"]
    v = ic_val[key + ["ic", "n_obs", "t_adj"]].rename(
        columns={"ic": "ic_val", "n_obs": "n_val", "t_adj": "t_adj_val"})
    out = gated.merge(v, on=key, how="left")
    ratio = out["ic_val"] / out["ic_train"]
    out["ratio_val_train"] = ratio
    out["pass_val"] = out["pass_train"] & (ratio >= cfg.VAL_MIN_RATIO)
    return out


def frozen_spec(selection: pd.DataFrame) -> pd.DataFrame:
    """Relations that passed both train gates and validation."""
    cols = ["tag", "signal", "ticker", "horizon", "direction",
            "ic_train", "ic_val", "t_adj_train", "t_adj_val", "n_train", "n_val"]
    return selection.loc[selection["pass_val"], cols].reset_index(drop=True)


def selection_funnel(selection: pd.DataFrame) -> Dict[str, float]:
    """Counts at each selection step, with the coin-flip benchmark.

    Under the null of no predictability, a train survivor keeps its sign in
    validation with probability 1/2, so half the train survivors is an upper
    bound on the number expected to pass validation by chance.
    """
    n_train = int(selection["pass_train"].sum())
    return dict(relations_tested=int(len(selection)), pass_train=n_train,
                pass_validation=int(selection["pass_val"].sum()),
                chance_upper_bound=n_train / 2)


def out_of_sample_ic(spec: pd.DataFrame, ic_oos: pd.DataFrame) -> pd.DataFrame:
    """IC of the frozen relations on a later period, at their frozen horizon."""
    key = ["tag", "signal", "ticker", "horizon"]
    o = ic_oos[key + ["ic", "n_obs", "t_adj"]].rename(
        columns={"ic": "ic_oos", "n_obs": "n_oos", "t_adj": "t_adj_oos"})
    out = spec.merge(o, on=key, how="left")
    out["ic_oos_signed"] = out["ic_oos"] * out["direction"]
    return out
