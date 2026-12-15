"""
Train GNN encoders on a proxy task and export node embeddings for the RL agent.

Proxy task
----------
For the graph of decision day ``t`` (built from data up to ``t-1``), predict the
cross-sectionally standardised return of each stock on day ``t``. The graph's
inputs never contain day ``t`` information, so the embeddings are free of
look-ahead bias, and the target is aligned with the return the RL agent earns
when it acts on that embedding.

Encoders exported (one ``.npz`` per encoder in ``artifacts/embeddings``)
------------------------------------------------------------------------
* ``gcn``       2-layer GCN trained on the proxy task
* ``gat``       2-layer GAT (correlation as edge attribute) trained on the proxy task
* ``random``    the same GAT architecture, frozen at random initialisation
* ``features``  the scaled node features with no graph (isolates the graph's value)

Each embedding dimension is standardised with training-period statistics.
Model selection uses the validation-period rank IC; test-period IC is reported
for information only and never used for any choice.

Run:  python -m src.gnn.train_proxy_models
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, GCNConv

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402
from src.gnn.build_all_graphs import load_panels  # noqa: E402

HIDDEN = 64
EMB_DIM = 32
DROPOUT = 0.2
GAT_HEADS = 4
SEED = 42


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.conv1 = GCNConv(in_dim, HIDDEN)
        self.conv2 = GCNConv(HIDDEN, EMB_DIM)
        self.head = nn.Linear(EMB_DIM, 1)

    def embed(self, data):
        w = data.edge_attr.abs().view(-1) if data.edge_attr is not None else None
        x = F.relu(self.conv1(data.x, data.edge_index, w))
        x = F.dropout(x, DROPOUT, self.training)
        return self.conv2(x, data.edge_index, w)

    def forward(self, data):
        return self.head(self.embed(data)).squeeze(-1)


class GATEncoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.conv1 = GATConv(in_dim, HIDDEN // GAT_HEADS, heads=GAT_HEADS, dropout=DROPOUT, edge_dim=1)
        self.conv2 = GATConv(HIDDEN, EMB_DIM, heads=1, concat=False, dropout=DROPOUT, edge_dim=1)
        self.head = nn.Linear(EMB_DIM, 1)

    def embed(self, data):
        x = F.elu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.dropout(x, DROPOUT, self.training)
        return self.conv2(x, data.edge_index, data.edge_attr)

    def forward(self, data):
        return self.head(self.embed(data)).squeeze(-1)


def load_graph_items(graph_path: str = config.GRAPH_DATASET_PATH):
    g = np.load(graph_path, allow_pickle=False)
    dates = [str(d) for d in g["dates"]]
    tickers = [str(t) for t in g["tickers"]]
    x_all, adj_all = g["node_features"], g["adjacency"]

    returns, _ = load_panels()
    returns = returns[tickers].fillna(0.0)
    ret_by_date = {str(d)[:10]: returns.loc[d].values.astype(np.float32) for d in returns.index}

    items = []
    for k, d in enumerate(dates):
        r = ret_by_date[d]                       # return earned ON day d
        sd = r.std()
        y = (r - r.mean()) / sd if sd > 1e-8 else np.zeros_like(r)
        ii, jj = np.nonzero(adj_all[k])
        items.append(Data(
            x=torch.from_numpy(x_all[k]),
            edge_index=torch.from_numpy(np.vstack([ii, jj]).astype(np.int64)),
            edge_attr=torch.from_numpy(adj_all[k][ii, jj].astype(np.float32)).view(-1, 1),
            y=torch.from_numpy(y.astype(np.float32)),
            raw=torch.from_numpy(r),
            k=k,
        ))
    return dates, tickers, items, x_all


def rank_ic(model, items) -> dict:
    model.eval()
    ics = []
    with torch.no_grad():
        for batch in DataLoader(items, batch_size=64):
            n = batch.num_graphs
            p = model(batch).view(n, -1).numpy()
            r = batch.raw.view(n, -1).numpy()
            for i in range(n):
                if p[i].std() > 1e-9 and r[i].std() > 1e-9:
                    c = spearmanr(p[i], r[i]).correlation
                    if np.isfinite(c):
                        ics.append(c)
    ics = np.array(ics)
    return {
        "mean_ic": float(ics.mean()) if len(ics) else 0.0,
        "ic_ir": float(ics.mean() / ics.std(ddof=1)) if len(ics) > 1 else 0.0,
        "t_stat": float(ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics))) if len(ics) > 1 else 0.0,
        "pct_positive": float((ics > 0).mean() * 100) if len(ics) else 0.0,
        "n_days": int(len(ics)),
    }


def train(model, train_items, val_items, epochs=40, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(train_items, batch_size=32, shuffle=True)
    best_ic, best_state = -np.inf, None
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            opt.zero_grad()
            loss = F.mse_loss(model(batch), batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (epoch + 1) % 5 == 0:
            val = rank_ic(model, val_items)
            print(f"    epoch {epoch + 1:02d}  val rank IC {val['mean_ic']:+.4f}")
            if val["mean_ic"] > best_ic:
                best_ic = val["mean_ic"]
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def export_embeddings(model, items, train_mask) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for batch in DataLoader(items, batch_size=64):
            out.append(model.embed(batch).view(batch.num_graphs, -1, EMB_DIM).numpy())
    emb = np.concatenate(out)
    return standardise(emb, train_mask)


def standardise(emb: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    flat = emb[train_mask].reshape(-1, emb.shape[-1])
    return ((emb - flat.mean(0)) / (flat.std(0) + 1e-8)).astype(np.float32)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dates, tickers, items, x_all = load_graph_items()
    d = np.array(dates)
    train_mask = d <= config.TRAIN_END
    val_mask = (d >= config.VAL_START) & (d <= config.VAL_END)
    test_mask = d >= config.TEST_START
    tr = [it for it, m in zip(items, train_mask) if m]
    va = [it for it, m in zip(items, val_mask) if m]
    te = [it for it, m in zip(items, test_mask) if m]
    print(f"Graphs: train {len(tr)} | val {len(va)} | test {len(te)}")

    os.makedirs(config.EMBEDDINGS_DIR, exist_ok=True)
    os.makedirs(config.GNN_MODEL_DIR, exist_ok=True)
    in_dim = x_all.shape[-1]
    report = {}

    def save(name, emb):
        np.savez_compressed(os.path.join(config.EMBEDDINGS_DIR, f"{name}.npz"),
                            dates=np.array(dates), tickers=np.array(tickers), embeddings=emb)
        print(f"  saved {name} embeddings {emb.shape}")

    for name, cls, lr in [("gcn", GCNEncoder, 2e-3), ("gat", GATEncoder, 1e-3)]:
        print(f"\nTraining {name.upper()} encoder")
        torch.manual_seed(SEED)
        model = train(cls(in_dim), tr, va, lr=lr)
        torch.save(model.state_dict(), os.path.join(config.GNN_MODEL_DIR, f"{name}_proxy.pth"))
        report[name] = {"val": rank_ic(model, va), "test": rank_ic(model, te)}
        save(name, export_embeddings(model, items, train_mask))

    torch.manual_seed(SEED)
    rand = GATEncoder(in_dim)
    report["random"] = {"val": rank_ic(rand, va), "test": rank_ic(rand, te)}
    save("random", export_embeddings(rand, items, train_mask))
    save("features", standardise(x_all.astype(np.float32), train_mask))

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "proxy_task_ic.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nProxy-task rank IC (predicting same-day cross-sectional return from t-1 data):")
    for k, v in report.items():
        print(f"  {k:7s} val {v['val']['mean_ic']:+.4f} (t={v['val']['t_stat']:+.2f})   "
              f"test {v['test']['mean_ic']:+.4f} (t={v['test']['t_stat']:+.2f})")


if __name__ == "__main__":
    main()
