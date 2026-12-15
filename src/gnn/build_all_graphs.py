"""
Build leak-free daily stock graphs for Finora.

For every trading day ``t`` this script produces one graph whose contents use
only information available at the close of day ``t-1`` (see ``src/config.py``):

* Node features: trailing returns (1/5/20/60 days), trailing volatility
  (20/60 days), a volume surprise and a 60-day market beta, all measured at
  ``t-1``.
* Edges: Pearson correlation of daily returns over the 60 trading days
  ``[t-60, t-1]``, kept where ``|corr| >= CORR_THRESHOLD``.
* Feature scaling: a StandardScaler fitted on training-period graphs only.

Outputs
-------
artifacts/graphs/graph_dataset.npz   all graphs as dense arrays (regenerable)
graphs/graph_features.csv            per-day graph statistics (committed)
graphs/graph_construction_config.json  the exact settings used (committed)

Run:  python -m src.gnn.build_all_graphs
"""

from __future__ import annotations

import json
import os
import sys

import networkx as nx
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402

WINDOW = 60
CORR_THRESHOLD = 0.6
FEATURE_NAMES = [
    "ret_1d", "ret_5d", "ret_20d", "ret_60d",
    "vol_20d", "vol_60d", "log_volume_ratio", "beta_60d",
]


def load_panels(data_path: str = config.DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return wide (date x ticker) daily returns and volumes, columns sorted."""
    df = pd.read_parquet(data_path).sort_index()
    returns = df[config.RETURN_COL].unstack(level="Ticker").sort_index(axis=1)
    volume = df["Volume"].unstack(level="Ticker").sort_index(axis=1)
    return returns, volume


def build_feature_panel(returns: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Node features for each decision day ``t``, using data up to ``t-1`` only.

    Each feature is first computed "as of" day d (using data <= d) and then
    shifted forward by one day, so the row labelled t holds values as of t-1.
    """
    r = returns.fillna(0.0)
    log1p = np.log1p(r)
    market = r.mean(axis=1)

    as_of = {
        "ret_1d": r,
        "ret_5d": np.expm1(log1p.rolling(5).sum()),
        "ret_20d": np.expm1(log1p.rolling(20).sum()),
        "ret_60d": np.expm1(log1p.rolling(60).sum()),
        "vol_20d": r.rolling(20).std(),
        "vol_60d": r.rolling(60).std(),
        "log_volume_ratio": np.log(volume / volume.rolling(20).mean()),
    }
    cov_m = r.rolling(60).cov(market)
    var_m = market.rolling(60).var()
    as_of["beta_60d"] = cov_m.div(var_m, axis=0)

    # Shift by one day: the value used for decision day t is the one as of t-1.
    return {name: panel.shift(1) for name, panel in as_of.items()}


def correlation_window(returns: pd.DataFrame, t: int, window: int = WINDOW) -> np.ndarray:
    """Correlation matrix of returns on rows [t-window, t-1] (excludes day t)."""
    win = returns.iloc[t - window: t].fillna(0.0)
    return win.corr().fillna(0.0).values


def sector_homophily(G: nx.Graph) -> float:
    if G.number_of_edges() == 0:
        return 0.0
    same = sum(1 for u, v in G.edges() if G.nodes[u]["sector"] == G.nodes[v]["sector"])
    return same / G.number_of_edges()


def build_graphs(data_path: str = config.DATA_PATH, out_path: str = config.GRAPH_DATASET_PATH,
                 csv_path: str = config.GRAPH_FEATURES_CSV, config_path: str = config.GRAPH_CONFIG_JSON):
    returns, volume = load_panels(data_path)
    tickers = returns.columns.tolist()
    n_assets = len(tickers)
    dates = returns.index
    features = build_feature_panel(returns, volume)

    # Day t needs: returns on [t-60, t-1] (and the first return row is NaN), and
    # 60-day rolling features as of t-1. Start at the first day where all exist.
    feat_stack = np.stack([features[f].values for f in FEATURE_NAMES], axis=-1)  # (T, N, F)
    valid = np.isfinite(feat_stack).all(axis=(1, 2))
    first = max(WINDOW + 1, int(np.argmax(valid)))
    idxs = [t for t in range(first, len(dates)) if valid[t]]

    raw = feat_stack[idxs].astype(np.float64)                      # (G, N, F)
    graph_dates = [str(dates[t])[:10] for t in idxs]

    # Scaler fitted on training-period graphs only (no information from val/test).
    train_mask = np.array([d <= config.TRAIN_END for d in graph_dates])
    flat_train = raw[train_mask].reshape(-1, raw.shape[-1])
    mu = flat_train.mean(axis=0)
    sd = flat_train.std(axis=0) + 1e-12
    scaled = ((raw - mu) / sd).astype(np.float32)

    corr = np.zeros((len(idxs), n_assets, n_assets), dtype=np.float32)
    adjacency = np.zeros_like(corr)
    records = []
    sector_ids = np.array([config.SECTOR_TO_ID[config.TICKER_TO_SECTOR[t]] for t in tickers], dtype=np.int64)

    for g, t in enumerate(idxs):
        c = correlation_window(returns, t)
        corr[g] = c
        a = np.where(np.abs(c) >= CORR_THRESHOLD, c, 0.0)
        np.fill_diagonal(a, 0.0)
        adjacency[g] = a

        G = nx.Graph()
        for i, tk in enumerate(tickers):
            G.add_node(tk, sector=config.TICKER_TO_SECTOR[tk])
        ii, jj = np.nonzero(np.triu(a, k=1))
        G.add_edges_from((tickers[i], tickers[j]) for i, j in zip(ii, jj))
        n_edges = G.number_of_edges()
        records.append({
            "date": graph_dates[g],
            "nodes": n_assets,
            "edges": n_edges,
            "average_degree": 2.0 * n_edges / n_assets,
            "density": nx.density(G),
            "connected_components": nx.number_connected_components(G),
            "largest_component": max(len(cc) for cc in nx.connected_components(G)),
            "clustering_coefficient": nx.average_clustering(G),
            "sector_homophily": sector_homophily(G),
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        dates=np.array(graph_dates),
        tickers=np.array(tickers),
        feature_names=np.array(FEATURE_NAMES),
        node_features=scaled,
        node_features_raw=raw.astype(np.float32),
        correlation=corr,
        adjacency=adjacency,
        sector_ids=sector_ids,
        scaler_mean=mu,
        scaler_std=sd,
    )
    pd.DataFrame(records).to_csv(csv_path, index=False)

    with open(config_path, "w") as f:
        json.dump({
            "timing": "graph for decision day t uses only data up to and including t-1",
            "returns_column": config.RETURN_COL,
            "node_features": FEATURE_NAMES,
            "feature_scaling": f"StandardScaler fitted on graphs dated <= {config.TRAIN_END}",
            "correlation_window_days": WINDOW,
            "correlation_method": "Pearson",
            "correlation_threshold_abs": CORR_THRESHOLD,
            "self_loops": False,
            "n_graphs": len(idxs),
            "first_date": graph_dates[0],
            "last_date": graph_dates[-1],
            "storage": os.path.relpath(out_path, config.BASE_DIR).replace("\\", "/"),
        }, f, indent=2)

    print(f"Built {len(idxs)} graphs ({graph_dates[0]} to {graph_dates[-1]}), "
          f"{n_assets} nodes, {len(FEATURE_NAMES)} features -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_graphs()
