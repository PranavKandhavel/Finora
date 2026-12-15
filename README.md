# Finora: do stock-relationship graphs help a reinforcement-learning portfolio agent?

Finora tests whether giving a PPO portfolio agent graph-neural-network (GNN)
embeddings of how 20 US large-cap stocks co-move improves its risk-adjusted
returns. Every input is built without look-ahead bias, every choice is made on a
validation year, and every claim on the 2023–2024 test period comes with a
5-seed spread, a bootstrap confidence interval and a significance test. A React
dashboard presents the results.

**Live demo:** https://finora-omega-nine.vercel.app/

<!-- RESULTS:START -->
<!-- RESULTS:END -->

## Audit and corrections (v3)

An audit of the first version found problems that invalidated its headline
numbers. All are fixed, and tests now guard against each of them:

| Problem in v2 | Effect | Fix |
|---|---|---|
| Node features for day *t* included day *t*'s return, and the agent was paid that same return | Embeddings predicted the same-day return with 0.90 correlation out of sample: look-ahead leakage | All features dated *t* use data up to *t−1* only (`src/gnn/build_all_graphs.py`); leak test in `tests/test_no_lookahead.py` |
| GNN trained to predict *t+1* but used for the decision earning *t* | Signal misaligned by a day | Proxy target is the return earned on the decision day |
| PPO tested on 484 days, baselines on 504 | Most of PPO's apparent gap to the baselines was the skipped January 2023 (+7.7% for equal weight) | One backtest engine; RL and baselines trade the identical 504 days from the same starting state |
| Missing embeddings silently replaced by random noise | Possible silent corruption | Strict date-keyed loading that raises on any gap |
| "Mean-Variance" used a gradient step too small to move from 1/N | Baseline was effectively equal weight | Long-only SLSQP optimizer with Ledoit-Wolf covariance |
| Turnover two-way for RL, one-way for baselines; Sharpe with 0% risk-free rate | Inconsistent, flattering metrics | One-way turnover everywhere; Sharpe and Sortino in excess of the 3-month T-bill |
| Residual tilt fixed at α = 0.25 | Agent could barely deviate from equal weight | α tuned per variant on the 2022 validation year |
| Dashboard showed hand-typed metrics and a single-seed "proposed model"; simulator labelled heuristics as ML | Misleading presentation | Dashboard JSON generated from saved results only; simulator clearly rule-based |
| API accepted any input (500 errors) and served source files when unbuilt | Fragile, leaky | Pydantic-validated inputs (422), path-safe static serving, configurable CORS |
| Unpinned, incomplete requirements; 2 GB image with torch to serve JSON | Not reproducible; slow cold starts | Pinned `requirements*.txt`, slim API image, one-command reproduction, CI |

## Method

**Data.** Daily adjusted prices for 20 US large caps in five sectors
(Technology, Financials, Energy, Utilities, Real Estate), 2015–2024, from
Yahoo Finance (`src/analysis/get_OHLCVdata.py`, `src/analysis/clean_OHLCVdata.py`). The
risk-free rate is the 3-month T-bill (FRED `DTB3`).

**Timing convention.** A decision for day *t* is made at the close of *t−1*
with information up to *t−1*, and earns the close-to-close return of day *t*.
Every feature, graph, embedding and observation follows this rule
(`src/config.py`), and `tests/test_no_lookahead.py` checks it by shocking day
*t* and confirming nothing used for day *t* changes.

**Splits.** Train 2015-06-01 to 2021-12-31, validation 2022, test 2022-12-29
to 2024-12-31 (504 trading days). The test period is used once, for the final
evaluation.

**Graphs.** One graph per day: 20 nodes with 8 lagged features (1/5/20/60-day
returns, 20/60-day volatility, volume surprise, 60-day beta), standardised on
the training period; edges where the 60-day return correlation satisfies
|r| ≥ 0.6.

**GNN encoders.** Two-layer GCN and GAT (correlation as an edge attribute)
trained to predict each stock's cross-sectionally standardised return on the
decision day, with model selection on validation rank IC. Ablations: a frozen
random GAT and the raw node features with no graph, which isolates the value of
the graph structure itself.

**Agent.** PPO (Stable-Baselines3) on a Gymnasium environment
(`src/environment/portfolioenv.py`). Every variant observes the last 20 days of
returns and its current weights; graph variants also observe the day's
embeddings. The residual policy is `w = softmax(log(1/N) + α·tanh(a))`, so a
zero action is equal weight and α bounds the tilt. Reward is the daily log
return net of costs (10 bps per unit traded). Training uses random 252-day
episodes from the training period.

**Baselines.** Buy & Hold, Equal Weight (daily and monthly), 12-1 Momentum,
Minimum Variance and Mean-Variance (Ledoit-Wolf), all simulated with the same
engine (`src/backtest.py`) and costs as the agent, starting from cash.

**Statistics.** RL variants: 5 seeds each, reported as mean ± std. Strategy
comparisons use a paired circular block bootstrap (21-day blocks, 10,000
resamples) of the Sharpe difference on the same days.

**Positive control.** An agent shown each day's actual returns (an oracle,
impossible in practice) must, and does, learn to beat every baseline by a wide
margin. This shows the RL pipeline learns when signal exists, so a null result
for the graph variants is informative rather than a training failure.

## Reproduce

```bash
python -m venv venv && venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/reproduce.py                          # about 1.5 h on an 8-core CPU, no GPU
python -m pytest tests -q
```

`scripts/reproduce.py` rebuilds the graphs, trains the encoders, tunes and
evaluates every PPO variant, writes `results/REPORT.md` and
`results/rigorous_evaluation_summary.json` (with git commit and library
versions), and regenerates the dashboard data. No number in this README, the
report or the dashboard is typed by hand.

## Dashboard and API

```bash
docker compose up --build                            # http://localhost:8000
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for development and hosting. Tabs: Results,
Statistical Evidence, Correlation Graph, Allocations, Transaction Costs, and a
What-If Simulator.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Liveness check |
| GET | `/api/data` | All dashboard data (results, tests, trajectories, allocations, graph) |
| GET | `/api/summary` | Headline table, significance tests and asset universe |
| GET | `/api/graph` | Correlation graph and sector mapping |
| POST | `/api/simulate` | Rule-based what-if replay of the test period (not the trained models) |

## Project structure

```
src/
  config.py                 dates, universe, paths, timing convention
  backtest.py               shared backtest engine and weight rules
  riskfree.py               3-month T-bill daily rate
  analysis/get_OHLCVdata.py, clean_OHLCVdata.py  price download and cleaning
  gnn/build_all_graphs.py   leak-free daily graphs
  gnn/train_proxy_models.py GCN/GAT training and embedding export
  environment/portfolioenv.py  Gymnasium environment
  baselines/evaluate_all_baselines.py
  analysis/metrics.py       metrics and bootstrap tests
  analysis/run_rigorous_evaluation.py  tuning, 5-seed evaluation, report
scripts/reproduce.py        end-to-end pipeline
scripts/prepare_frontend_data.py  dashboard JSON from saved results
results/                    REPORT.md, summary JSON, daily returns, weights
frontend/                   React dashboard and FastAPI server
tests/                      leakage, accounting, metrics, policy and API tests
```

## Limitations

- **Universe chosen in hindsight.** The 20 stocks are today's well-known large
  caps, which flatters buy-and-hold (survivorship and selection bias).
- **One test period.** 2023–2024 was a strong, technology-led bull market. A
  walk-forward evaluation over several periods would be more convincing.
- **Execution model.** Trades fill at the close with linear costs; no slippage,
  market impact, borrow or taxes.
- **Small cross-section.** 20 stocks give the GNN little relational structure to
  exploit; daily cross-sectional prediction is close to impossible at this scale.

## Contribution and team

This was a three-person team project with **Rajeev Ganesan** and **Srinidhi**.
My (Pranav P K) contributions: the transaction-cost-aware reward model and its
validation (Phase 2); the Gymnasium portfolio environment and the PPO training,
checkpoint evaluation and comparison scripts (Phases 3–4); the multi-seed
evaluation and residual-policy tests; the first dashboard and the FastAPI
server; and the v3 audit and corrections described above.

## License

No license has been chosen yet, so all rights are reserved by default.
