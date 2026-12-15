"""
Single source of truth for Finora's experiment settings.

Timing convention (used everywhere in the pipeline)
---------------------------------------------------
A portfolio decision for trading day ``t`` is made at the close of day ``t-1``.
It may only use information dated ``t-1`` or earlier. The decision earns the
close-to-close return of day ``t`` (``Close[t] / Close[t-1] - 1``).

Every feature, graph and embedding indexed by date ``t`` in this project is
therefore built from data up to and including ``t-1`` only.
"""

from __future__ import annotations

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- data paths
DATA_PATH = os.path.join(BASE_DIR, "data", "clean", "full_dataset.parquet")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Regenerable, large artefacts live here and are not committed to git.
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
GRAPH_DATASET_PATH = os.path.join(ARTIFACTS_DIR, "graphs", "graph_dataset.npz")
EMBEDDINGS_DIR = os.path.join(ARTIFACTS_DIR, "embeddings")
GNN_MODEL_DIR = os.path.join(ARTIFACTS_DIR, "models")

# Small, human-readable graph outputs that are committed.
GRAPH_FEATURES_CSV = os.path.join(BASE_DIR, "graphs", "graph_features.csv")
GRAPH_CONFIG_JSON = os.path.join(BASE_DIR, "graphs", "graph_construction_config.json")

RETURN_COL = "Returns Daily"

# ---------------------------------------------------------------- splits
# Decisions are evaluated on these trading days (inclusive).
TRAIN_START = "2015-06-01"   # first day with a full feature/graph history
TRAIN_END = "2021-12-31"
VAL_START = "2022-01-01"
VAL_END = "2022-12-28"
TEST_START = "2022-12-29"
TEST_END = "2024-12-31"

# ---------------------------------------------------------------- universe
TICKER_TO_SECTOR = {
    "AAPL": "Technology", "MSFT": "Technology", "NVDA": "Technology", "ADBE": "Technology",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials", "V": "Financials",
    "XOM": "Energy", "CVX": "Energy", "COP": "Energy", "SLB": "Energy",
    "NEE": "Utilities", "DUK": "Utilities", "SO": "Utilities", "AEP": "Utilities",
    "PLD": "Real Estate", "AMT": "Real Estate", "O": "Real Estate", "SPG": "Real Estate",
}
SECTORS = ["Technology", "Financials", "Energy", "Utilities", "Real Estate"]
SECTOR_TO_ID = {s: i for i, s in enumerate(SECTORS)}
SECTOR_COLORS = {
    "Technology": "#3b82f6",
    "Financials": "#10b981",
    "Energy": "#f59e0b",
    "Utilities": "#8b5cf6",
    "Real Estate": "#ec4899",
}

# ---------------------------------------------------------------- costs
TRANSACTION_COST_BPS = 10.0
TRADING_DAYS = 252
