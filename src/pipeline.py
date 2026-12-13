"""End-to-end research pipeline.

1. ``build_signals``  : load Polymarket (2025 + 2026), causal universe, signals.
2. ``select``         : IC on train -> gates -> validation -> frozen spec.
                        Only train and validation data are read here.
3. ``evaluate_period``: out-of-sample IC and backtest of a frozen spec on
                        Q4 2025 (test) or Q1 2026 (second hold-out).
"""
from __future__ import annotations

import json
import pickle
from typing import Dict, Tuple

import pandas as pd

from . import backtest as bt
from . import config as cfg
from . import data, evaluation as ev, plots
from .signals import CORE_SIGNALS, EXTENDED_SIGNALS, tag_signals

CORE_NAMES = {s.name for s in CORE_SIGNALS}

PERIODS = {
    "test_q4_2025": dict(bars="bars_2025", quotes="quotes_2025q4"),
    "holdout_2026": dict(bars="bars_2026", quotes="quotes_2026",
                         start=pd.Timestamp("2026-01-01", tz="UTC"),
                         end=pd.Timestamp("2026-03-20 23:59", tz="UTC")),
}


def period_bounds(name: str, split: Dict[str, pd.Timestamp]) -> Tuple[pd.Timestamp, pd.Timestamp]:
    if name == "test_q4_2025":
        return split["test_start"], split["test_end"]
    p = PERIODS[name]
    return p["start"], p["end"]


def build_signals(use_cache: bool = True, verbose: bool = True):
    """All causal tag-level signals (extended set, which contains the core set).

    Signals are computed once over 2025-01-01 -> 2026-03-20. Since every signal
    is causal, slicing them afterwards by split is equivalent to recomputing
    them on each split, and the late-2025 history serves as warm-up for 2026.
    Returns ``(signals, universe_stats)``.
    """
    cache = cfg.CACHE_DIR / "signals.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)
    start = pd.Timestamp("2025-01-01", tz="UTC")
    pm = data.load_polymarket_all(start)
    tags = pd.concat([data.load_market_tags(cfg.DB["pm_2025"]),
                      data.load_market_tags(cfg.DB["pm_2026"])]).drop_duplicates()
    n_raw = pm["condition_id"].nunique()
    pm = data.causal_liquidity_filter(pm)
    stats = dict(markets_with_hypothesis_tags=int(n_raw),
                 markets_after_causal_liquidity_filter=int(pm["condition_id"].nunique()),
                 market_minutes=int(len(pm)),
                 markets_per_tag=(tags[tags["condition_id"].isin(pm["condition_id"].unique())]
                                  .groupby("tag").size().to_dict()))
    if verbose:
        print(f"Polymarket: {n_raw:,} markets -> {stats['markets_after_causal_liquidity_filter']:,} "
              f"eligible, {len(pm):,} market-minutes")
    signals = tag_signals(pm, tags, EXTENDED_SIGNALS)
    cfg.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump((signals, stats), f)
    return signals, stats


def select(signals, split, verbose: bool = True) -> Dict[str, object]:
    """IC on train, gates, validation. Reads train and validation data only."""
    hyp = data.hypothesis_tickers(cfg.DB["bars_2025"])
    tickers = sorted({t for v in hyp.values() for t in v})
    closes = data.load_bars(cfg.DB["bars_2025"], tickers, split["train_start"], split["val_end"])
    ic_train = ev.ic_table(signals, closes, hyp, split["train_start"], split["train_end"])
    ic_val = ev.ic_table(signals, closes, hyp, split["val_start"], split["val_end"])
    out = dict(ic_train=ic_train, ic_val=ic_val)
    for name, keep in (("core", ic_train["signal"].isin(CORE_NAMES)),
                       ("extended", ic_train["signal"].notna())):
        sel = ev.apply_validation(ev.apply_train_gates(ic_train[keep]), ic_val)
        out[f"selection_{name}"] = sel
        out[f"spec_{name}"] = ev.frozen_spec(sel)
        out[f"funnel_{name}"] = ev.selection_funnel(sel)
        if verbose:
            print(f"[{name}] funnel: {out[f'funnel_{name}']}")
    return out


def evaluate_period(spec: pd.DataFrame, signals, period: str, split) -> Dict[str, object]:
    """Out-of-sample IC and combined backtest of a frozen spec on ``period``."""
    start, end = period_bounds(period, split)
    p = PERIODS[period]
    tickers = sorted(spec["ticker"].unique())
    closes = data.load_bars(cfg.DB[p["bars"]], tickers, start, end)
    hyp = {tag: sorted(g["ticker"].unique()) for tag, g in spec.groupby("tag")}
    sigs = {k: v for k, v in signals.items() if k[1] in set(spec["signal"])}
    ic_oos = ev.out_of_sample_ic(spec, ev.ic_table(sigs, closes, hyp, start, end))
    quotes = data.load_quotes(cfg.DB[p["quotes"]], tickers, start, end + pd.Timedelta(days=7))
    res = bt.run_backtest(bt.rules_from_spec(spec), signals, quotes, start, end)
    return dict(ic=ic_oos, result=res, metrics=bt.performance(res),
                attribution=bt.attribution(res.trades), start=start, end=end)


def save_outputs(split, universe, sel, evals) -> None:
    """Write the small, shareable result files to ``results/``."""
    out = cfg.RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "split.json", "w") as f:
        json.dump({k: str(v) for k, v in split.items()}, f, indent=2)
    for k in ("ic_train", "ic_val", "selection_core", "selection_extended",
              "spec_core", "spec_extended"):
        sel[k].to_csv(out / f"{k}.csv", index=False, float_format="%.6g")
    metrics = []
    for (spec_name, period), e in evals.items():
        tag = f"{spec_name}_{period}"
        e["ic"].to_csv(out / f"oos_ic_{tag}.csv", index=False, float_format="%.6g")
        e["attribution"].to_csv(out / f"attribution_{tag}.csv", float_format="%.6g")
        e["result"].trades.to_csv(out / f"trades_{tag}.csv", index=False, float_format="%.6g")
        e["result"].equity.to_csv(out / f"equity_{tag}.csv", float_format="%.2f")
        metrics.append(dict(spec=spec_name, period=period, start=str(e["start"]),
                            end=str(e["end"]), n_rules=len(e["ic"]), **e["metrics"]))
    pd.DataFrame(metrics).to_csv(out / "backtest_metrics.csv", index=False, float_format="%.6g")
    summary = dict(universe=universe,
                   funnel_core=sel["funnel_core"], funnel_extended=sel["funnel_extended"],
                   mean_abs_ic_core=dict(
                       train=float(sel["spec_core"]["ic_train"].abs().mean()),
                       validation=float(sel["spec_core"]["ic_val"].abs().mean())))
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)


def make_figures(sel, evals) -> None:
    """Write the README figures to ``figures/``."""
    import matplotlib.pyplot as plt
    plots.selection_funnel(sel["funnel_core"], sel["funnel_extended"])
    plots.ic_train_vs_val(sel["selection_core"])
    if ("core", "test_q4_2025") in evals:
        plots.ic_by_period(evals[("core", "test_q4_2025")]["ic"], evals[("core", "holdout_2026")]["ic"])
    plots.equity_curves({k: e["result"].equity for k, e in evals.items()})
    plots.cost_decomposition(pd.read_csv(cfg.RESULTS_DIR / "backtest_metrics.csv"))
    plt.close("all")


def run_all(use_cache: bool = True, verbose: bool = True):
    split = data.compute_split()
    signals, universe = build_signals(use_cache=use_cache, verbose=verbose)
    sel = select(signals, split, verbose=verbose)       # spec frozen here
    evals = {}
    for spec_name in ("core", "extended"):
        spec = sel[f"spec_{spec_name}"]
        if spec.empty:
            continue
        for period in PERIODS:
            evals[(spec_name, period)] = evaluate_period(spec, signals, period, split)
            if verbose:
                m = evals[(spec_name, period)]["metrics"]
                print(f"[{spec_name} | {period}] trades={m.get('n_trades')} "
                      f"net=${m.get('net_pnl', 0):,.0f} sharpe={m.get('sharpe', float('nan')):.2f}")
    save_outputs(split, universe, sel, evals)
    make_figures(sel, evals)
    return split, signals, universe, sel, evals
