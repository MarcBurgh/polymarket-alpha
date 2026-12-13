"""Static figures for the README and notebooks (matplotlib, light theme)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#a0a0a0", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 9.5, "legend.frameon": False,
})


def _usd(v: float) -> str:
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def _save(fig, name: Optional[str]):
    if name:
        cfg.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(cfg.FIGURES_DIR) / f"{name}.png")
    return fig


def selection_funnel(funnel_core: dict, funnel_ext: dict, name: Optional[str] = "selection_funnel"):
    """Relations surviving each selection step, against the chance upper bound."""
    steps = ["relations_tested", "pass_train", "pass_validation"]
    labels = ["Tested (train)", "Pass train gates", "Pass validation"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8), sharey=False)
    for ax, (title, f) in zip(axes, [("Core signals (4 families)", funnel_core),
                                     ("Extended search (11 variants)", funnel_ext)]):
        vals = [f[s] for s in steps]
        y = np.arange(len(steps))[::-1]
        ax.barh(y, vals, color=BLUE, height=0.55)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f"  {v}", va="center", color=TEXT)
        ax.axvline(f["chance_upper_bound"], color=GRAY, ls="--", lw=1.2)
        ax.text(f["chance_upper_bound"], -0.75, f"chance bound {f['chance_upper_bound']:.0f}",
                color=TEXT2, ha="center", fontsize=8.5)
        ax.set_yticks(y, labels)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.18)
        ax.set_ylim(-1.1, len(steps) - 0.5)
    fig.tight_layout()
    return _save(fig, name)


def ic_train_vs_val(selection: pd.DataFrame, name: Optional[str] = "ic_train_vs_val"):
    """Train IC against validation IC (same horizon) for relations passing train gates."""
    s = selection[selection["pass_train"]].dropna(subset=["ic_val"])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lim = max(s["ic_train"].abs().max(), s["ic_val"].abs().max()) * 1.1
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.plot([-lim, lim], [-lim, lim], color=GRAY, lw=0.8, ls=":")
    rej, kept = s[~s["pass_val"]], s[s["pass_val"]]
    ax.scatter(rej["ic_train"], rej["ic_val"], s=28, color=GRAY, alpha=0.7,
               edgecolor="white", linewidth=1, label=f"rejected in validation ({len(rej)})")
    ax.scatter(kept["ic_train"], kept["ic_val"], s=36, color=BLUE,
               edgecolor="white", linewidth=1, label=f"kept, frozen spec ({len(kept)})")
    r = np.corrcoef(s["ic_train"], s["ic_val"])[0, 1]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("IC on train")
    ax.set_ylabel("IC on validation (same horizon)")
    ax.set_title(f"IC stability, train vs validation (corr = {r:.2f})")
    ax.legend(loc="upper left", fontsize=8.5)
    return _save(fig, name)


def ic_by_period(oos_q4: pd.DataFrame, oos_26: pd.DataFrame, name: Optional[str] = "ic_by_period"):
    """Direction-signed IC of each frozen rule on train, validation, Q4 2025 and Q1 2026."""
    d = oos_q4.copy()
    d["ic_q4"] = oos_q4["ic_oos_signed"]
    d = d.merge(oos_26[["tag", "signal", "ticker", "horizon", "ic_oos_signed"]]
                .rename(columns={"ic_oos_signed": "ic_26"}), on=["tag", "signal", "ticker", "horizon"])
    d["label"] = d["tag"] + " | " + d["signal"] + " | " + d["ticker"] + " | " + d["horizon"]
    d = d.iloc[::-1].reset_index(drop=True)
    cols = [("ic_train", "Train", GRAY), ("ic_val", "Validation", AQUA),
            ("ic_q4", "Test Q4 2025", BLUE), ("ic_26", "Hold-out Q1 2026", ORANGE)]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.4))
    y = np.arange(len(d))
    for k, (c, lab, col) in enumerate(cols):
        vals = d[c] * (d["direction"] if c in ("ic_train", "ic_val") else 1)
        ax.scatter(vals, y + (k - 1.5) * 0.17, s=34, color=col, edgecolor="white",
                   linewidth=1, label=lab, zorder=3)
    ax.axvline(0, color=TEXT2, lw=0.9)
    ax.set_yticks(y, d["label"])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("IC in the traded direction (positive = rule would make money before costs)")
    ax.set_title("Frozen rules: IC decays to noise out of sample")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.12 - 0.3 / len(d)), fontsize=8.5)
    return _save(fig, name)


def equity_curves(equities: dict, name: Optional[str] = "equity_curves"):
    """Net P&L (mark-to-market, after spread and commissions), one panel per period."""
    periods = [("test_q4_2025", "Test: Q4 2025"), ("holdout_2026", "Hold-out: Q1 2026")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (p, title) in zip(axes, periods):
        for spec, col in (("core", BLUE), ("extended", ORANGE)):
            eq = equities.get((spec, p))
            if eq is None or eq.empty:
                continue
            pnl = eq - cfg.INITIAL_CAPITAL
            ax.plot(pnl.index, pnl.values, color=col, lw=2)
            ax.text(pnl.index[-1], pnl.values[-1], f"  {spec}\n  {_usd(pnl.values[-1])}",
                    color=TEXT, va="center", fontsize=8.5)
        ax.axhline(0, color=TEXT2, lw=0.9)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        ax.margins(x=0.02)
    axes[0].set_ylabel("Net P&L on $1M (USD)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout()
    return _save(fig, name)


def cost_decomposition(metrics: pd.DataFrame, name: Optional[str] = "cost_decomposition"):
    """P&L at mid (no friction), after the spread (bid/ask fills), after commissions."""
    m = metrics.copy()
    m["label"] = m["spec"] + "\n" + m["period"].map(
        {"test_q4_2025": "Q4 2025", "holdout_2026": "Q1 2026"})
    x = np.arange(len(m))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for k, (c, lab, col) in enumerate([("mid_pnl", "At mid, no costs", GRAY),
                                       ("gross_pnl", "After spread (bid/ask fills)", BLUE),
                                       ("net_pnl", "After spread + IBKR commissions", ORANGE)]):
        ax.bar(x + (k - 1) * (w + 0.02), m[c], width=w, color=col, label=lab)
    ax.axhline(0, color=TEXT2, lw=0.9)
    ax.set_xticks(x, m["label"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("P&L (USD)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("Where the P&L goes: the spread alone exceeds any edge")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
    return _save(fig, name)
