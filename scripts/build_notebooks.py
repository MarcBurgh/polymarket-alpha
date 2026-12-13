"""Generate the two narrative notebooks (then execute them with nbconvert).

    python scripts/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SETUP = """import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import pandas as pd
from IPython.display import display
from src import config as cfg, data, pipeline, plots
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:.4f}".format)"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


research = [
    md("""
# 1 · Data, signals and selection

**Question.** Do Polymarket prediction markets carry information about the
*intraday* returns of S&P 100 stocks?

This notebook covers everything that happens **before** the test period is
touched: the chronological split, the causal Polymarket universe, the four
signal families, their information coefficients (IC) on train, the selection
gates and the validation step that freezes the trading specification.
All the logic lives in `src/`; the notebook only calls it.
"""),
    code(SETUP),
    md("""
## Chronological split

60 % / 20 % / 20 % of the 2025 Polymarket span, separated by 3-day purges.
Forward returns are also truncated at the end of each split, so no return
window crosses into the next one. Q1 2026 is a second, fully separate hold-out.
"""),
    code("""
split = data.compute_split()
pd.Series({k: str(v) for k, v in split.items()}).to_frame("UTC")
"""),
    md("""
## Polymarket universe and signals

* Both tokens of a binary market are mapped onto one probability `p`.
* A market enters the universe on day *d* only if it was already liquid on the
  days **before** *d* (no look-ahead on market selection).
* Four signal families, aggregated by tag (`fed`, `ai`, `politics`, ...) and
  standardised by a trailing 7-day z-score that excludes the current point:
  **S1** entropy change, **S2** volume spike, **S3** surprise index |Δp|,
  **S4** hourly probability trend (available only once the hour is complete).
* Each value is time-stamped when it becomes *available* (minute end).

The first run reads ~9 GB of SQLite and caches the signals in `data/cache/`.
"""),
    code("""
signals, universe = pipeline.build_signals()
print({k: v for k, v in universe.items() if k != "markets_per_tag"})
pd.Series(universe["markets_per_tag"], name="eligible markets")
"""),
    code("""
example = signals[("politics", "S3_tsi")]
ax = example["2025-03-01":"2025-03-08"].plot(figsize=(9, 2.6), lw=0.8, color=plots.BLUE,
                                              title="politics | S3 surprise index (causal z-score), one week")
ax.set_ylabel("z");
"""),
    md("""
## IC on train, gates, validation

For every hypothesised (tag → ticker) pair, the IC is the Pearson correlation
between the signal available at τ and the log return from the close of bar τ
to the close of bar τ + h, with h in RTH minutes (5m … 3 sessions).
`t_adj` corrects for overlapping return windows.

* **Train gates:** best horizon by |IC|, at most one sign flip across horizons,
  ≥ 200 observations, |IC| > 0.005. Direction = sign of the train IC.
* **Validation:** same sign and |IC_val| ≥ 0.4 |IC_train| at the frozen horizon.
"""),
    code("""
sel = pipeline.select(signals, split)
sel["selection_core"].head(10)
"""),
    code("""
plots.selection_funnel(sel["funnel_core"], sel["funnel_extended"], name=None);
"""),
    md("""
Fewer relations survive validation than a coin flip would let through
(half of the train survivors keep their sign by chance), for both the core set
and the extended search over 11 window variants. Train and validation ICs are
not positively related:
"""),
    code("""
plots.ic_train_vs_val(sel["selection_core"], name=None);
"""),
    md("""
## Frozen specification

These rules are frozen here, before any test data is read, and are passed
unchanged to the backtest (`02_backtest_and_results.ipynb`).
"""),
    code("""
spec = sel["spec_core"]
print(f"mean |IC| of the frozen rules: train {spec.ic_train.abs().mean():.3f}, "
      f"validation {spec.ic_val.abs().mean():.3f}")
spec
"""),
]

backtest = [
    md("""
# 2 · Backtest and results

The frozen rules from notebook 1 are replayed minute by minute on the
untouched test period (Q4 2025) and on a second hold-out (Q1 2026), with:

* 1-minute latency between signal availability and the order;
* fills at the best **ask** (buy) / best **bid** (sell, short), never at mid;
* size capped by the displayed top-of-book depth (lots × 100 shares);
* IBKR Pro tiered commissions on entry and exit;
* shared $1M capital, $10k per trade, 100 % cash collateral on shorts;
* exit after exactly the selected horizon in RTH minutes.
"""),
    code(SETUP),
    code("""
split = data.compute_split()
signals, _ = pipeline.build_signals()       # cached by notebook 1
sel = pipeline.select(signals, split, verbose=False)
evals = {(s, p): pipeline.evaluate_period(sel[f"spec_{s}"], signals, p, split)
         for s in ("core", "extended") for p in pipeline.PERIODS}
"""),
    md("## Headline metrics"),
    code("""
rows = ["n_trades", "mid_pnl", "gross_pnl", "spread_cost", "commissions", "net_pnl",
        "net_return", "sharpe", "t_stat_daily", "max_drawdown", "turnover",
        "hit_rate", "hit_rate_mid", "avg_holding_min"]
metrics = pd.DataFrame({f"{s} | {p}": e["metrics"] for (s, p), e in evals.items()}).loc[rows]
metrics.style.format("{:,.3f}")
"""),
    code("""
plots.equity_curves({k: e["result"].equity for k, e in evals.items()}, name=None);
"""),
    md("""
## Where the P&L goes

`mid_pnl` is the P&L at mid prices with no costs (the pure directional edge),
`gross_pnl` adds the bid/ask spread, `net_pnl` adds commissions.
"""),
    code("""
m = pd.DataFrame([dict(spec=s, period=p, **e["metrics"]) for (s, p), e in evals.items()])
plots.cost_decomposition(m, name=None);
"""),
    md("## Out-of-sample IC of the frozen rules"),
    code("""
plots.ic_by_period(evals[("core", "test_q4_2025")]["ic"], evals[("core", "holdout_2026")]["ic"], name=None);
"""),
    code("""
evals[("core", "test_q4_2025")]["attribution"]
"""),
    md("""
## Conclusion

* The frozen rules have |IC| ≈ 0.02 on train and validation, and their sign is
  not stable out of sample.
* Before costs the core portfolio is within noise of zero (mid P&L −$1.7k in
  Q4 2025, +$6.4k in Q1 2026); crossing the spread costs more than that on
  every portfolio, so there is **no exploitable edge after costs**.
* The wider search does worse, as expected from multiple testing: more rules,
  more turnover, more spread paid.
"""),
]


def build():
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in (("01_data_signals_selection.ipynb", research),
                        ("02_backtest_and_results.ipynb", backtest)):
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3",
                                        "language": "python"}
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name)


if __name__ == "__main__":
    build()
