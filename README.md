# Finora: Graph Neural Networks + Reinforcement Learning for Portfolio Allocation

A research project that tests whether stock-relationship graphs help a reinforcement-learning agent allocate a portfolio. Daily correlation graphs of 20 US stocks are encoded with GCN and GAT networks. A PPO agent uses the embeddings to set portfolio weights, and the results are compared against classical baselines and ablations over 5 random seeds. A FastAPI + React dashboard presents the results and includes an interactive what-if simulator.

**Live Demo:** https://finora-omega-nine.vercel.app/

---

## Research question

Stocks do not move independently: sectors, supply chains and macro factors link them. **Does giving an RL portfolio agent an explicit graph of these relationships improve risk-adjusted returns compared with simple baselines and with the same agent without graph information?**

## Key finding (honest summary)

On the held-out test period (2022-12-29 to 2024-12-31, 504 trading days, 10 bps transaction cost), **none of the PPO variants beat the simple baselines**, and **the graph embeddings did not improve over PPO without embeddings**. Buy & Hold had the highest Sharpe ratio. This is a negative result, reported as measured.

| Strategy | Sharpe ratio | Cumulative return | Max drawdown | Avg. turnover |
|---|---|---|---|---|
| Buy & Hold | **1.82** | **69.8%** | −10.8% | 0.000 |
| Mean-Variance | 1.56 | 46.4% | −10.6% | 0.004 |
| Equal Weight | 1.47 | 42.8% | −10.8% | 0.003 |
| Momentum | 1.12 | 39.8% | −15.7% | 0.010 |
| PPO + No Embeddings (residual) | 1.21 ± 0.01 | 34.1% ± 0.2 | −10.7% | 0.013 |
| PPO + GCN (residual) | 1.19 ± 0.02 | 33.2% ± 0.7 | −10.8% | 0.016 |
| PPO + GAT (residual) | 1.18 ± 0.04 | 33.0% ± 1.4 | −10.8% | 0.023 |
| PPO + Random GNN (residual) | 1.16 ± 0.05 | 32.3% ± 1.7 | −10.8% | 0.027 |
| PPO + GAT (free-form softmax) | 0.83 ± 0.49 | 21.7% ± 13.9 | −11.3% | 0.193 |

PPO rows show the mean ± standard deviation over seeds 42, 101, 202, 303 and 404. Source: `results/rigorous_evaluation_summary.json`. In the cost-robustness evaluation, which records a single value per cost level rather than a 5-seed mean, the PPO + GAT residual policy's Sharpe ratio fell from 1.19 at 5 bps to 1.11 at 20 bps transaction cost.

**Takeaways:**
- Anchoring the policy to equal weight (the "residual" design) was essential: the free-form policy was unstable across seeds and traded heavily.
- GAT and GCN embeddings were not meaningfully better than random embeddings or none at all on this universe and period.

## What is implemented

- **Data pipeline:** daily prices for 20 US large caps across technology, financials, energy, utilities and real estate, with features and train/validation/test splits stored as Parquet
- **Graph construction:** one correlation graph per trading day (NetworkX), converted into graph tensors
- **GNN encoders:** GCN and GAT (PyTorch Geometric) trained on a proxy task to produce node embeddings
- **Trading environment:** a Gymnasium portfolio environment with a transaction-cost-aware reward model
- **RL agent:** PPO (Stable-Baselines3) with residual (equal-weight-anchored) and free-form policies
- **Baselines:** Buy & Hold, Equal Weight, Momentum, Mean-Variance
- **Evaluation:** 5-seed comparison, ablations (no, random, GCN and GAT embeddings) and cost robustness
- **Dashboard:** a React + Vite frontend served by FastAPI, showing cached model trajectories, an interactive correlation network and a what-if simulator

> **Note on the simulator:** `/api/simulate` replays the test period using **lightweight heuristic approximations** of each strategy (momentum and softmax rules). It does **not** run the trained PPO or GNN models. Use it to explore parameters; the results table above comes from the actual model evaluation.

## Architecture

```mermaid
flowchart LR
    RAW[Daily prices<br/>20 tickers] --> CLEAN[Features + splits<br/>Parquet]
    CLEAN --> G[Daily correlation graphs<br/>NetworkX]
    G --> GNN[GCN / GAT encoders<br/>PyTorch Geometric]
    GNN --> EMB[Node embeddings]
    CLEAN --> ENV[Gymnasium portfolio env<br/>cost-aware reward]
    EMB --> ENV
    ENV <--> PPO[PPO agent<br/>Stable-Baselines3]
    PPO --> EVAL[5-seed evaluation<br/>baselines · ablations]
    EVAL --> JSON[model_outputs.json]
    JSON --> API[FastAPI]
    API --> UI[React dashboard]
```

## Tech stack

| Area | Technology |
|---|---|
| ML / RL | PyTorch, PyTorch Geometric, Stable-Baselines3 (PPO), Gymnasium, scikit-learn |
| Data | pandas, NumPy, PyArrow, NetworkX, yfinance, QuantStats |
| Backend | FastAPI, Uvicorn, Pydantic v2 |
| Frontend | React 19, Vite, Chart.js |
| Deployment | Docker (multi-stage), Docker Compose, Render (`render.yaml`) |
| Testing | pytest / unittest |

## Project structure

```
Finora/
├── data/              # raw CSVs and cleaned Parquet splits
├── graphs/            # graph datasets for the GNN
├── src/
│   ├── analysis/      # metrics, evaluation scripts
│   ├── baselines/     # Buy & Hold, Equal Weight, Momentum, Mean-Variance
│   ├── environment/   # Gymnasium portfolio environments and reward model
│   ├── gnn/           # graph building, GCN/GAT training, embeddings
│   ├── rl/            # PPO training, evaluation, comparison
│   └── visualization/
├── results/           # evaluation summaries, checkpoints
├── frontend/          # React app + FastAPI server (frontend/server.py)
├── scripts/           # data preparation and launch helpers
├── tests/             # unit tests
├── server.py          # unified entry point (API + built SPA)
└── Dockerfile, docker-compose.yml, render.yaml
```

## Getting started

### Dashboard: unified Docker deployment (recommended)

```bash
docker compose up --build      # http://localhost:8000
```

The Docker image builds the React app and serves it together with the API from one origin.

### Local development

```bash
python -m venv venv
venv\Scripts\activate                              # Windows; on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
pip install stable-baselines3                      # used by the RL scripts; not yet listed in requirements.txt

# Terminal 1: API
python -m uvicorn server:app --app-dir frontend --host 127.0.0.1 --port 8000 --reload

# Terminal 2: frontend with hot reload (proxies /api to :8000)
cd frontend && npm install && npm run dev           # http://localhost:5173
```

### Environment variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | Server port |
| `HOST` | `0.0.0.0` | Bind address |
| `VITE_API_URL` | empty (same origin) | Frontend build variable for decoupled hosting, e.g. `<your-api-base-url>` |

### Live deployment

The live demo is a decoupled deployment: the React frontend runs on Vercel and calls the FastAPI backend on Render through `VITE_API_URL`. The backend runs on Render's free plan, so the first request after a period of inactivity can take a while. If the API is unavailable, the dashboard falls back to bundled static data and in-browser simulation.

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/data` | All cached trajectories, metrics, graph data and ablations |
| GET | `/api/summary` | Headline metrics and asset universe |
| GET | `/api/graph` | Correlation graph and sector mapping |
| POST | `/api/simulate` | What-if replay with heuristic strategies (see note above) |

## Testing

```bash
python -m pytest tests -v
```

**Verified result (Python 3.9, Windows):** 9 passed. The tests cover metric calculations (annualised return, Sharpe ratio, maximum drawdown, turnover) and the residual policy.

## My contribution and team

This was a three-person team project; the Git history has 25 commits (Rajeev Ganesan 15, Pranav P K 6, Srinidhi 4). My commits covered:
- **Phase 2:** the transaction-cost-aware reward model and its validation
- **Phases 3–4:** the Gymnasium portfolio environment and the PPO training, checkpoint evaluation and comparison scripts
- **Evaluation:** the rigorous multi-seed evaluation script and residual-policy tests
- **Dashboard:** the first dashboard (vanilla JS) and the FastAPI server

Finora was built collaboratively with **Rajeev Ganesan** and **Srinidhi**, who contributed to the project throughout its development.

## Limitations and future work

- Small universe (20 stocks) and a single 2-year test period; the results may not generalise.
- The dashboard simulator uses heuristics rather than model inference.
- `requirements.txt` is unpinned and does not list `stable-baselines3`.
- Generated embeddings and graph files are committed to the repository and should move to releases or regenerated artefacts.
- Planned: walk-forward evaluation over several periods, a larger universe, serving real model inference in the simulator, and pinned dependencies.

## License

No license has been chosen yet, so all rights are reserved by default.
