"""
Reproduce every Finora result from the cleaned price data.

Steps
-----
1. Build leak-free daily graphs          python -m src.gnn.build_all_graphs
2. Train GNN encoders, export embeddings python -m src.gnn.train_proxy_models
3. Tune, train and evaluate PPO + tests  python -m src.analysis.run_rigorous_evaluation
4. Assemble the dashboard data           python scripts/prepare_frontend_data.py

Usage:  python scripts/reproduce.py [--timesteps 300000] [--tune-timesteps 150000] [--workers 7]
Runtime: about 40 minutes on an 8-core CPU (no GPU needed).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(args: list[str]):
    print(f"\n$ {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=BASE_DIR, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=300_000)
    ap.add_argument("--tune-timesteps", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    run(["-m", "src.gnn.build_all_graphs"])
    run(["-m", "src.gnn.train_proxy_models"])
    run(["-W", "ignore", "-m", "src.analysis.run_rigorous_evaluation", "--timesteps", str(a.timesteps),
         "--tune-timesteps", str(a.tune_timesteps), "--workers", str(a.workers)])
    run(["scripts/prepare_frontend_data.py"])
    print("\nDone: see results/REPORT.md and frontend/public/data/model_outputs.json")


if __name__ == "__main__":
    main()
