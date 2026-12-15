"""
Finora API: serves the pre-computed evaluation results and a what-if
simulator, and (in production) the built React app.

The simulator replays the test period with transparent rule-based strategies
using the same accounting engine as the research code (``src/backtest.py``).
It does **not** run the trained PPO or GNN models; their results are served
from ``model_outputs.json``, produced by ``scripts/prepare_frontend_data.py``.

Environment variables
---------------------
FINORA_CORS_ORIGINS   comma-separated allowed origins (default "*", no credentials)
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402
from src.analysis.metrics import compute_metrics, drawdown_series  # noqa: E402
from src.backtest import (equal_weight, inverse_volatility, momentum_tilt,  # noqa: E402
                          momentum_top_k, run_backtest)

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
DIST_DIR = os.path.realpath(os.path.join(FRONTEND_DIR, "dist"))
DATA_FILE = os.path.join(FRONTEND_DIR, "public", "data", "model_outputs.json")

app = FastAPI(title="Finora API", version="3.0.0")

_origins = [o.strip() for o in os.environ.get("FINORA_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

with open(DATA_FILE, "r", encoding="utf-8") as f:
    CACHED_DATA = json.load(f)

_wide = (pd.read_parquet(config.DATA_PATH)[config.RETURN_COL]
         .unstack(level="Ticker").sort_index(axis=1).fillna(0.0))
RETURNS = _wide.values
DATES = [str(d)[:10] for d in _wide.index]
TICKERS = _wide.columns.tolist()
TEST_START_IDX = next(i for i, d in enumerate(DATES) if d >= config.TEST_START)
TEST_END_IDX = max(i for i, d in enumerate(DATES) if d <= config.TEST_END)

Strategy = Literal["equal_weight", "buy_and_hold", "momentum_top5", "inverse_volatility", "momentum_tilt"]
Sector = Literal["Technology", "Financials", "Energy", "Utilities", "Real Estate"]


class SimulationRequest(BaseModel):
    strategy: Strategy = "momentum_tilt"
    initial_capital: float = Field(100_000.0, gt=0, le=1e12)
    transaction_cost_bps: float = Field(10.0, ge=0, le=500)
    rebalance_interval: int = Field(5, ge=1, le=252)
    lookback: int = Field(60, ge=5, le=252)
    alpha: float = Field(0.5, ge=0, le=3, description="Tilt strength for momentum_tilt")
    sector_tilts: Optional[Dict[Sector, float]] = None

    @field_validator("sector_tilts")
    @classmethod
    def _check_tilts(cls, v):
        if v is None:
            return v
        if any(x < 0 or x > 5 for x in v.values()):
            raise ValueError("sector tilts must be between 0 and 5")
        if all(v.get(s, 1.0) == 0 for s in config.SECTORS):
            raise ValueError("at least one sector must keep a positive tilt")
        return v


def _rule(req: SimulationRequest):
    n = len(TICKERS)
    rules = {
        "equal_weight": lambda t: equal_weight(n),
        "buy_and_hold": lambda t: equal_weight(n),
        "momentum_top5": lambda t: momentum_top_k(RETURNS, t, lookback=req.lookback, skip=0, k=5),
        "inverse_volatility": lambda t: inverse_volatility(RETURNS, t, lookback=req.lookback),
        "momentum_tilt": lambda t: momentum_tilt(RETURNS, t, lookback=req.lookback, alpha=req.alpha),
    }
    base = rules[req.strategy]
    if not req.sector_tilts:
        return base
    tilt = np.array([req.sector_tilts.get(config.TICKER_TO_SECTOR[t], 1.0) for t in TICKERS])

    def tilted(t):
        w = base(t) * tilt
        s = w.sum()
        return w / s if s > 0 else equal_weight(n)
    return tilted


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/data")
def get_all_data():
    return JSONResponse(content=CACHED_DATA)


@app.get("/api/summary")
def get_summary():
    return {k: CACHED_DATA.get(k) for k in ("meta", "results_table", "significance", "asset_universe")}


@app.get("/api/graph")
def get_graph():
    return CACHED_DATA.get("graph_data", {})


@app.post("/api/simulate")
def run_simulation(req: SimulationRequest):
    """Replay the test period with a rule-based strategy (not the trained models)."""
    every = None if req.strategy == "buy_and_hold" else req.rebalance_interval
    out = run_backtest(RETURNS, TEST_START_IDX, TEST_END_IDX, _rule(req),
                       rebalance_every=every, tc_bps=req.transaction_cost_bps)
    m = compute_metrics(out["net_returns"], out["turnover"])
    return {
        "note": "Rule-based replay using the research backtest engine; not the trained PPO/GNN models.",
        "dates": DATES[TEST_START_IDX: TEST_END_IDX + 1],
        "portfolio_value": np.round(out["portfolio_value"] * req.initial_capital, 2).tolist(),
        "drawdown": np.round(drawdown_series(out["net_returns"]), 4).tolist(),
        "daily_return": np.round(out["net_returns"], 6).tolist(),
        "metrics": {
            "Initial Capital": req.initial_capital,
            "Final Portfolio Value": round(m["Final Portfolio Value"] * req.initial_capital, 2),
            "Cumulative Return": round(m["Cumulative Return"] * 100, 2),
            "Annualized Return": round(m["Annualized Return"] * 100, 2),
            "Sharpe Ratio": round(m["Sharpe Ratio"], 3),
            "Sortino Ratio": round(m["Sortino Ratio"], 3),
            "Volatility": round(m["Volatility"] * 100, 2),
            "Max Drawdown": round(m["Max Drawdown"] * 100, 2),
            "Average Turnover": round(m["Average Turnover"], 4),
        },
    }


if os.path.isdir(DIST_DIR):
    assets_dir = os.path.join(DIST_DIR, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = os.path.realpath(os.path.join(DIST_DIR, full_path))
        inside = os.path.commonpath([candidate, DIST_DIR]) == DIST_DIR
        if inside and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(DIST_DIR, "index.html"))
else:
    @app.get("/")
    def root():
        return {"message": "Finora API is running. Build the frontend (npm run build) to serve the dashboard here.",
                "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
