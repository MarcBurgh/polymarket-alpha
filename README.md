# Polymarket Alpha

**Do prediction markets know something the stock market hasn't priced yet?**
This project tests whether minute-level activity on [Polymarket](https://polymarket.com)
predicts the intraday returns of S&P 100 stocks, and whether that information
survives realistic execution.

**Short answer: no exploitable edge.** The best causal signals have an
information coefficient of about 0.02 in sample, their sign does not hold out
of sample, and the bid/ask spread alone costs more than any directional edge.
The value of the project is the protocol that reaches that conclusion without
fooling itself: causal signals, a frozen train / validation / test split, and a
backtest that fills at the bid and ask with broker commissions and top-of-book
depth limits.

*Research project, first-year Quantitative Finance course at École Centrale
(CentraleSupélec), supervised by Christian Bongiorno. June 2026.*

![Net P&L](figures/equity_curves.png)

---

## 1. Data

| Dataset | Content | Period |
|---|---|---|
| Polymarket dump (2025) | 1-minute trade bars per outcome token (price, shares, trades, USDC notional), market metadata and tags. 58,182 binary markets. | 2025-01-01 → 2025-12-31 |
| Polymarket dump (2026) | Same schema | 2026-01-01 → 2026-03-20 |
| S&P 100 bars | 1-minute RTH bars for 101 tickers (Alpaca, SIP feed, unadjusted) | 2025, Q1 2026 |
| S&P 100 quotes | 1-minute top of book: best bid/ask and displayed size (round lots) | Q4 2025, Q1 2026 |

The project uses the 115,343 markets carrying one of the hypothesis tags.
19,317 of them pass the causal liquidity filter (see §2).

## 2. Method

### Economic hypotheses
Each Polymarket tag is mapped beforehand to the stocks it should move, e.g.
`fed → JPM, BAC, GS, C, WFC, BLK`, `ai → NVDA, MSFT, GOOGL, META, AMD`,
`geopolitics → LMT, RTX, XOM, CVX`, `politics`, `economy`, `crypto`
(full table in [`src/config.py`](src/config.py)).

### Universe
* The two tokens of a binary market are mapped onto one probability *p*
  (token 1 enters as 1 − price). Switching tokens therefore never creates fake jumps.
* **Causal liquidity filter.** A market is eligible on day *d* only if, on the
  days *before* *d*, it had at least 2 active days, 10 trades per day and 300
  USDC per day.

### Signals ([`src/signals.py`](src/signals.py))
Each signal is built per market, averaged over the eligible markets of a tag,
and standardised by a trailing 7-day z-score that excludes the current point.

| | Signal | Raw market feature |
|---|---|---|
| S1 | Entropy change | H(p_t) − H(p_{t−1}), with H the binary entropy (falling entropy: the market converges) |
| S2 | Volume spike | 1 if volume > 2 × mean of the previous 60 observations |
| S3 | Surprise index | \|p_t − p_{t−1}\| |
| S4 | Probability trend | change of the market's last hourly price, available when the hour closes |

An extended search adds 7 window variants of the same families
(11 signals in total), to measure the cost of searching more.

### Measuring predictive power ([`src/evaluation.py`](src/evaluation.py))
The **IC** is the Pearson correlation between the signal available at τ and
the log return from the close of bar τ to the close of bar τ + h.
h ∈ {5m, 15m, 1h, 4h, 1 session, 3 sessions}, counted in regular-trading-hours
minutes. Because return windows overlap, a corrected t-statistic uses the
effective sample size *n*/h.

### Backtest ([`src/backtest.py`](src/backtest.py), [`src/costs.py`](src/costs.py))
* Trade when |z| > 1. The side is sign(z) × sign(train IC).
* **1-minute latency.** The order is filled on the first quote at least one
  minute after the signal is available, or rejected if the market is closed.
* **Fills at the best ask (buy) or the best bid (sell or short)**, never at mid.
* Size is $10k per trade, **clipped to the displayed top-of-book depth** (lots × 100).
* **IBKR Pro tiered commission** on entry and exit: $0.0035 per share, minimum
  $0.35, maximum 1 % of notional.
* $1M of capital is shared by all rules. Shorts need 100 % cash collateral.
  A rule holds at most one position. Opposite orders on the same ticker in
  the same minute are cancelled.
* Exit after exactly *h* RTH minutes, the same horizon as the IC that selected the rule.
* P&L is reported at mid with no costs, after the spread, and after commissions.

## 3. Validation protocol (anti look-ahead)

```
2025-01-01 ── train ── 08-07 │3d│ validation ── 10-19 │3d│ test (untouched) ── 12-31 ║ 2026-01-01 ── hold-out ── 03-20
```

1. **Train.** Compute the IC of every (tag, signal, ticker, horizon). Gates:
   best horizon by \|IC\|, at most one sign flip across horizons,
   ≥ 200 observations, \|IC\| > 0.005.
2. **Validation.** Same sign and \|IC_val\| ≥ 0.4 \|IC_train\| at the frozen
   horizon. The survivors form the **frozen spec**.
3. **Test (Q4 2025), then hold-out (Q1 2026).** The frozen spec is run once
   on each, with no parameter change in between.

Safeguards built into the code:
* Every signal is time-stamped at its **availability** time (end of the minute
  or end of the hour). Rolling statistics exclude the current point.
* Forward returns are truncated at each split end, so no return window
  crosses into the next split. A 3-day purge separates the splits.
* The universe filter only uses past days.
* [`tests/test_core.py`](tests/test_core.py) checks these properties on
  synthetic data (perturbing the future never changes past values), as well
  as the backtest accounting: bid/ask fills, latency, horizon, depth clip,
  commissions, and equity reconciliation.

## 4. Results

### Selection: fewer survivors than chance

![Selection funnel](figures/selection_funnel.png)

| | Core (4 signals) | Extended (11 signals) |
|---|---|---|
| Relations tested | 100 | 274 |
| Pass train gates | 47 | 128 |
| Pass validation | **8** | **38** |
| Expected by chance (upper bound) | 23.5 | 64 |

Under the null hypothesis, a train survivor keeps its sign in validation half
the time. Fewer relations pass validation than that. Train and validation ICs
are negatively correlated (−0.35, [figure](figures/ic_train_vs_val.png)).
The 8 frozen rules have a mean \|IC\| of **0.024 on train and 0.017 on validation**.
Out of sample, only 3 of 8 (Q4 2025) and 4 of 8 (Q1 2026) keep the expected sign:

![IC by period](figures/ic_by_period.png)

### Backtest: performance before and after costs

| | Core, Q4 2025 | Core, Q1 2026 | Extended, Q4 2025 | Extended, Q1 2026 |
|---|---:|---:|---:|---:|
| Rules / trades | 8 / 1,147 | 8 / 1,075 | 38 / 3,637 | 38 / 3,243 |
| P&L at mid, no costs | −$1,700 | +$6,420 | −$4,975 | −$1,294 |
| Spread paid | $5,630 | $5,394 | $15,907 | $16,293 |
| Commissions | $838 | $857 | $2,600 | $2,390 |
| **Net P&L** (on $1M) | **−$8,168** | **+$170** | **−$23,482** | **−$19,977** |
| Annualised Sharpe (net, daily) | −8.7 | 0.1 | −8.3 | −6.6 |
| t-stat of mean daily return | −3.8 | 0.05 | −3.6 | −3.0 |
| Hit rate (at mid / net) | 49 % / 42 % | 50 % / 44 % | 49 % / 44 % | 48 % / 43 % |
| Turnover (× capital) | 11.2 | 10.5 | 35.7 | 31.8 |

![Cost decomposition](figures/cost_decomposition.png)

**Reading.** Before costs, the hit rate is a coin flip and the mid P&L is
within noise of zero (positive in 2026, negative in Q4 2025). Paying the
spread on about 1,100 round trips costs around $5.5k per quarter, which is
more than any directional edge. Searching more signals (extended set)
multiplies turnover and losses. The large negative Sharpe ratios reflect a
steady bleed from costs, not risk.

## 5. Limitations

* **Coarse mapping from events to stocks.** Signals are tag averages that
  carry no direction (good or bad news for the stock). The sign comes only
  from the train IC.
* **Pearson IC on tag aggregates.** A few very active tags dominate the
  sample. IC is a linear measure, so a volatility (unsigned) effect would be
  missed.
* **One-minute data.** Information that is priced within a minute is
  invisible at this resolution. Quote snapshots are minute-level, not tick
  data, and queue position and market impact beyond top-of-book are not
  modelled.
* **Short samples.** About 50 trading days per out-of-sample period, so a
  small genuine edge could not be detected.
* Borrow fees for shorts and financing are ignored. Including them would
  only worsen the results.

## 6. Reproducing

```bash
conda create -n polymarket-alpha python=3.9 -y && conda activate polymarket-alpha
pip install -r requirements.txt
# put the six SQLite files in data/ (or export POLYMARKET_ALPHA_DATA=/path/to/them)
python -m unittest discover tests                # synthetic tests, no data needed
python scripts/run_pipeline.py --no-cache         # ~2 min, writes results/ and figures/
python scripts/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

**Data access.** The SQLite dumps were provided for the course and are **not
redistributable**, so they are not in this repository (`data/` is git-ignored).
The code expects:

```
data/polymarket_student_train_2025.sqlite3          tables trade_price_1m, token_outcome, market_tag, dump_time_ranges
data/polymarket_student_test_2026.sqlite3
data/sp100_2025_1min_bars.sqlite3                   table bars(time, ticker, close, ...)
data/sp100_2026_to_2026_03_20_1min_bars.sqlite3
data/sp100_2025_q4_1min_quotes.sqlite3              table quote_1m(time, ticker, bid_price, ask_price, bid_volume, ask_volume)
data/sp100_2026_to_2026_03_20_1min_quotes.sqlite3
```

Equivalent data can be rebuilt from public sources: Polymarket trades from its
public CLOB / data API, and S&P 100 1-minute bars and quotes from a market data
vendor (the bars here come from Alpaca's SIP feed). All databases are opened
read-only.

## Repository layout

```
src/
  config.py      frozen parameters (split, gates, costs, hypotheses)
  data.py        read-only SQLite loaders, split, causal liquidity filter
  signals.py     S1–S4 and the extended variants, causal z-scores
  evaluation.py  forward returns, IC, train gates, validation, funnel
  costs.py       IBKR commission model
  backtest.py    event-driven bid/ask backtest, equity, metrics, attribution
  plots.py       figures
  pipeline.py    end-to-end orchestration
scripts/         run_pipeline.py, build_notebooks.py
notebooks/       01_data_signals_selection.ipynb, 02_backtest_and_results.ipynb (executed)
results/         frozen specs, IC tables, trades, equity curves, metrics (CSV/JSON)
figures/         README figures
tests/           synthetic causality and accounting tests
```
