"""
Finora rigorous evaluation: does a graph help an RL portfolio agent?

Protocol
--------
1. Every PPO agent trains on decision days 2015-06-01 .. 2021-12-31 using
   random 252-day episodes, so the test data is never seen in training.
2. The residual strength ``alpha`` is chosen per variant on the 2022
   validation year only (2 seeds per grid point, mean validation Sharpe).
3. Each variant is then trained with 5 fresh seeds and evaluated once,
   deterministically, on the test days 2022-12-29 .. 2024-12-31: exactly the
   same 504 days, cost model and starting state (cash) as the baselines.
4. Significance: paired block-bootstrap tests of Sharpe differences against
   equal weight (the residual anchor) and between information sets.
5. Positive control: an agent that is shown the day's actual returns (an
   oracle, impossible in practice) must learn to beat the baselines by a wide
   margin. This checks that the RL pipeline can learn when signal exists, so a
   null result for the real variants is informative.

Variants (all use the same 20-day return window; they differ only in extra inputs)
---------------------------------------------------------------------------------
* PPO (returns only)            no extra inputs
* PPO + Node features           the 8 lagged node features, no graph
* PPO + Random GNN              frozen untrained GAT embeddings
* PPO + GCN / PPO + GAT         trained graph encoders
* PPO + GAT (free-form)         GAT inputs with an unanchored softmax policy

Run:  python -m src.analysis.run_rigorous_evaluation [--timesteps 150000] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402
from src.analysis.metrics import (compute_metrics, sharpe_confidence_interval,  # noqa: E402
                                  sharpe_difference_test)
from src.baselines.evaluate_all_baselines import evaluate_baselines  # noqa: E402
from src.riskfree import daily_risk_free  # noqa: E402

EVAL_DIR = os.path.join(config.RESULTS_DIR, "eval")
PPO_DIR = os.path.join(config.ARTIFACTS_DIR, "ppo")

TEST_SEEDS = [42, 101, 202, 303, 404]
TUNE_SEEDS = [1, 2]
ALPHA_GRID = [0.25, 0.5, 1.0]
COST_LEVELS = [0.0, 5.0, 10.0, 20.0, 40.0]

VARIANTS = {
    "PPO (returns only)": {"embedding": None},
    "PPO + Node features": {"embedding": "features"},
    "PPO + Random GNN": {"embedding": "random"},
    "PPO + GCN": {"embedding": "gcn"},
    "PPO + GAT": {"embedding": "gat"},
    "PPO + GAT (free-form)": {"embedding": "gat", "alpha": 0.0},
}
ORACLE = "Positive control: PPO + oracle (diagnostic)"

PPO_KWARGS = dict(
    learning_rate=3e-4, n_steps=1024, batch_size=256, n_epochs=10, gamma=0.9,
    gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
    policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
)


def _embedding_path(name):
    return None if name is None else os.path.join(config.EMBEDDINGS_DIR, f"{name}.npz")


def _make_env(data, start, end, emb, alpha, oracle, tc=config.TRANSACTION_COST_BPS,
              episode_length=None, seed=None):
    from src.environment.portfolioenv import PortfolioEnv
    return PortfolioEnv(data, window=20, transaction_cost_bps=tc, trade_start=start, trade_end=end,
                        embedding_path=_embedding_path(emb), residual_alpha=alpha, oracle=oracle,
                        episode_length=episode_length, seed=seed)


def _rollout(model, env):
    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(action)
    return env.get_history_df(), env.get_weights_df()


def run_job(job: dict) -> dict:
    """Train one PPO agent and evaluate it. Runs in a worker process."""
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)

    data = pd.read_parquet(config.DATA_PATH)
    emb, alpha, oracle, seed = job["embedding"], job["alpha"], job["oracle"], job["seed"]
    train_env = _make_env(data, config.TRAIN_START, config.TRAIN_END, emb, alpha, oracle,
                          episode_length=252, seed=seed)
    model = PPO("MultiInputPolicy", train_env, seed=seed, verbose=0, device="cpu", **PPO_KWARGS)
    t0 = time.time()
    model.learn(total_timesteps=job["timesteps"])
    out = {"job": job, "train_seconds": time.time() - t0, "evals": {}}
    if job.get("save"):
        os.makedirs(PPO_DIR, exist_ok=True)
        model.save(os.path.join(PPO_DIR, f"{job['tag']}.zip"))

    for label, (start, end) in job["windows"].items():
        for tc in job["costs"] if label == "test" else [config.TRANSACTION_COST_BPS]:
            env = _make_env(data, start, end, emb, alpha, oracle, tc=tc)
            hist, weights = _rollout(model, env)
            key = label if tc == config.TRANSACTION_COST_BPS else f"{label}@{tc:g}bps"
            out["evals"][key] = {
                "dates": hist.index.tolist(),
                "net_return": hist["net_return"].values.tolist(),
                "turnover": hist["turnover"].values.tolist(),
            }
            if key == "test":
                out["weights"] = {"columns": weights.columns.tolist(), "values": weights.values.round(5).tolist()}
    return out


def run_parallel(jobs, workers):
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(run_job, j): j for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            r = f.result()
            j = r["job"]
            print(f"  [{i}/{len(jobs)}] {j['variant']} alpha={j['alpha']} seed={j['seed']} "
                  f"({r['train_seconds']:.0f}s)", flush=True)
            results.append(r)
    return results


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=BASE_DIR, text=True).strip()
    except Exception:
        return "unknown"


def _versions():
    import gymnasium
    import stable_baselines3
    import torch
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__, "stable_baselines3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=150_000)
    ap.add_argument("--tune-timesteps", type=int, default=100_000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--skip-tuning", action="store_true", help="use alpha=0.5 for all residual variants")
    args = ap.parse_args()
    os.makedirs(EVAL_DIR, exist_ok=True)
    started = time.time()

    val_win = {"val": (config.VAL_START, config.VAL_END)}
    test_win = {"test": (config.TEST_START, config.TEST_END)}

    # ---------------------------------------------------------------- 1. tuning
    chosen, tuning = {}, {}
    residual = {k: v for k, v in VARIANTS.items() if v.get("alpha", None) != 0.0}
    if args.skip_tuning:
        chosen = {k: 0.5 for k in residual}
    else:
        print(f"Stage 1: tuning alpha on validation {config.VAL_START}..{config.VAL_END}")
        jobs = [{"variant": name, "embedding": spec["embedding"], "alpha": a, "oracle": False,
                 "seed": s, "timesteps": args.tune_timesteps, "windows": val_win, "costs": [],
                 "tag": f"tune"} for name, spec in residual.items() for a in ALPHA_GRID for s in TUNE_SEEDS]
        for r in run_parallel(jobs, args.workers):
            j = r["job"]
            ev = r["evals"]["val"]
            sh = compute_metrics(ev["net_return"], rf=daily_risk_free(ev["dates"]))["Sharpe Ratio"]
            tuning.setdefault(j["variant"], {}).setdefault(str(j["alpha"]), []).append(sh)
        for name, grid in tuning.items():
            chosen[name] = float(max(grid, key=lambda a: np.mean(grid[a])))
            print(f"  {name}: " + ", ".join(f"alpha {a}: {np.mean(v):.2f}" for a, v in sorted(grid.items()))
                  + f"  -> {chosen[name]}")
    chosen["PPO + GAT (free-form)"] = 0.0

    # ---------------------------------------------------------------- 2. test runs
    print(f"\nStage 2: training {len(VARIANTS)} variants x {len(TEST_SEEDS)} seeds, "
          f"{args.timesteps:,} steps each, plus positive control")
    windows = {**val_win, **test_win}
    jobs = []
    for name, spec in VARIANTS.items():
        for s in TEST_SEEDS:
            slug = name.lower().replace(" ", "_").replace("+", "").replace("(", "").replace(")", "")
            jobs.append({"variant": name, "embedding": spec["embedding"], "alpha": chosen[name],
                         "oracle": False, "seed": s, "timesteps": args.timesteps, "windows": windows,
                         "costs": COST_LEVELS, "save": True, "tag": f"{slug}_seed{s}"})
    for s in TEST_SEEDS[:2]:
        jobs.append({"variant": ORACLE, "embedding": None, "alpha": 1.0, "oracle": True, "seed": s,
                     "timesteps": args.timesteps, "windows": windows, "costs": [config.TRANSACTION_COST_BPS],
                     "tag": f"oracle_seed{s}"})
    runs = run_parallel(jobs, args.workers)

    # ---------------------------------------------------------------- 3. collect
    base_metrics, base_hist = evaluate_baselines(config.TEST_START, config.TEST_END)
    val_base_metrics, _ = evaluate_baselines(config.VAL_START, config.VAL_END)
    test_dates = base_hist["Buy & Hold"].index.tolist()
    rf_test = daily_risk_free(test_dates)

    returns = pd.DataFrame(index=test_dates)
    turnover = pd.DataFrame(index=test_dates)
    for name, h in base_hist.items():
        returns[name] = h["net_return"].values
        turnover[name] = h["turnover"].values

    per_variant = {}
    cost_runs = {}
    for r in sorted(runs, key=lambda x: (x["job"]["variant"], x["job"]["seed"])):
        j, ev = r["job"], r["evals"]
        assert ev["test"]["dates"] == test_dates, "RL and baseline test days differ"
        col = f"{j['variant']} | seed {j['seed']}"
        returns[col] = ev["test"]["net_return"]
        turnover[col] = ev["test"]["turnover"]
        pv = per_variant.setdefault(j["variant"], {"alpha": j["alpha"], "seeds": [], "test": [], "val": []})
        pv["seeds"].append(j["seed"])
        pv["test"].append(compute_metrics(ev["test"]["net_return"], ev["test"]["turnover"], rf=rf_test))
        pv["val"].append(compute_metrics(ev["val"]["net_return"], ev["val"]["turnover"],
                                         rf=daily_risk_free(ev["val"]["dates"])))
        for k, v in ev.items():
            if k.startswith("test@"):
                cost_runs.setdefault(j["variant"], {}).setdefault(k.split("@")[1], []).append(
                    compute_metrics(v["net_return"], v["turnover"], rf=rf_test))
        if j["seed"] == TEST_SEEDS[0] and "weights" in r:
            pd.DataFrame(r["weights"]["values"], columns=r["weights"]["columns"], index=test_dates) \
                .to_csv(os.path.join(EVAL_DIR, f"weights_{j['tag'].rsplit('_seed', 1)[0]}.csv"))
    for name, h in base_hist.items():
        slug = name.lower().replace(" ", "_").replace("&", "and").replace("(", "").replace(")", "")
        h.attrs["weights"].round(5).to_csv(os.path.join(EVAL_DIR, f"weights_{slug}.csv"))

    # seed-ensemble: capital split equally across the 5 seed models, re-split daily
    for name in per_variant:
        cols = [c for c in returns.columns if c.startswith(f"{name} | seed")]
        returns[f"{name} | ensemble"] = returns[cols].mean(axis=1)
        turnover[f"{name} | ensemble"] = turnover[cols].mean(axis=1)

    returns.to_csv(os.path.join(EVAL_DIR, "test_daily_net_returns.csv"), index_label="date")
    turnover.to_csv(os.path.join(EVAL_DIR, "test_daily_turnover.csv"), index_label="date")

    # ---------------------------------------------------------------- 4. statistics
    anchor = "Equal Weight (Daily)"
    tests = {}

    def test(a, b):
        return sharpe_difference_test(returns[a].values, returns[b].values, rf=rf_test)

    for name in per_variant:
        ens = f"{name} | ensemble"
        tests[f"{name} vs {anchor}"] = test(ens, anchor)
        tests[f"{name} vs Buy & Hold"] = test(ens, "Buy & Hold")
    for graph in ["PPO + GCN", "PPO + GAT", "PPO + Random GNN", "PPO + Node features"]:
        tests[f"{graph} vs PPO (returns only)"] = test(f"{graph} | ensemble", "PPO (returns only) | ensemble")
    tests["PPO + GAT vs PPO + Node features"] = test("PPO + GAT | ensemble", "PPO + Node features | ensemble")
    tests["PPO + GAT vs PPO + Random GNN"] = test("PPO + GAT | ensemble", "PPO + Random GNN | ensemble")

    def agg(ms):
        keys = ms[0].keys()
        return {k: {"mean": float(np.mean([m[k] for m in ms])), "std": float(np.std([m[k] for m in ms], ddof=1))
                    if len(ms) > 1 else 0.0, "values": [m[k] for m in ms]} for k in keys}

    rl_summary = {}
    for name, pv in per_variant.items():
        ens = returns[f"{name} | ensemble"].values
        rl_summary[name] = {
            "alpha": pv["alpha"], "seeds": pv["seeds"],
            "test": agg(pv["test"]), "val": agg(pv["val"]),
            "ensemble_test": compute_metrics(ens, turnover[f"{name} | ensemble"].values, rf=rf_test),
            "ensemble_sharpe_ci95": sharpe_confidence_interval(ens, rf=rf_test),
            "cost_sensitivity": {k: agg(v) for k, v in sorted(cost_runs.get(name, {}).items(),
                                                               key=lambda kv: float(kv[0][:-3]))},
        }
    baselines = {name: {**m, "sharpe_ci95": sharpe_confidence_interval(returns[name].values, rf=rf_test)}
                 for name, m in base_metrics.items()}

    with open(os.path.join(config.RESULTS_DIR, "proxy_task_ic.json")) as f:
        proxy_ic = json.load(f)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "runtime_minutes": round((time.time() - started) / 60, 1),
        "protocol": {
            "train_window": [config.TRAIN_START, config.TRAIN_END],
            "val_window": [config.VAL_START, config.VAL_END],
            "test_window": [config.TEST_START, config.TEST_END],
            "test_days": len(test_dates),
            "transaction_cost_bps": config.TRANSACTION_COST_BPS,
            "risk_free_rate": "3-month T-bill (FRED DTB3), daily",
            "test_seeds": TEST_SEEDS, "tune_seeds": TUNE_SEEDS, "alpha_grid": ALPHA_GRID,
            "timesteps": args.timesteps, "tune_timesteps": args.tune_timesteps,
            "ppo": {k: v for k, v in PPO_KWARGS.items() if k != "policy_kwargs"} | {"net_arch": [128, 128]},
            "episode_length_train": 252, "window": 20,
            "bootstrap": "paired circular block bootstrap, block 21 days, 10,000 resamples",
            "ensemble": "daily average of the 5 seed models' net returns",
        },
        "alpha_selected": chosen,
        "alpha_tuning_val_sharpe": tuning,
        "baselines": baselines,
        "baselines_val": val_base_metrics,
        "rl_variants": rl_summary,
        "significance_tests": tests,
        "proxy_task_ic": proxy_ic,
    }
    with open(os.path.join(config.RESULTS_DIR, "rigorous_evaluation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_report(summary)
    print(f"\nDone in {summary['runtime_minutes']} min. See results/REPORT.md")


def write_report(s: dict):
    """Render results/REPORT.md from the summary (no numbers are typed by hand)."""
    L = []
    p = s["protocol"]
    L.append("# Finora evaluation report\n")
    L.append(f"Generated {s['generated_at']} from commit `{s['git_commit'][:10]}` by "
             "`python -m src.analysis.run_rigorous_evaluation`.\n")
    L.append(f"Test window {p['test_window'][0]} to {p['test_window'][1]} ({p['test_days']} trading days), "
             f"{p['transaction_cost_bps']:g} bps per unit traded. Sharpe and Sortino use excess returns over the {p['risk_free_rate']} rate. "
             f"RL rows: mean ± std over seeds {p['test_seeds']}.\n")
    L.append("## Test results\n")
    L.append("| Strategy | Sharpe | Sharpe 95% CI | Ann. return | Volatility | Max DD | Sortino | Avg. turnover |")
    L.append("|---|---|---|---|---|---|---|---|")
    for name, m in s["baselines"].items():
        lo, hi = m["sharpe_ci95"]
        L.append(f"| {name} | {m['Sharpe Ratio']:.2f} | [{lo:.2f}, {hi:.2f}] | {m['Annualized Return']:.1%} | "
                 f"{m['Volatility']:.1%} | {m['Max Drawdown']:.1%} | {m['Sortino Ratio']:.2f} | {m['Average Turnover']:.4f} |")
    for name, v in s["rl_variants"].items():
        t = v["test"]
        lo, hi = v["ensemble_sharpe_ci95"]

        def ms(k, pct=False):
            return (f"{t[k]['mean']:.1%} ± {t[k]['std']:.1%}" if pct
                    else f"{t[k]['mean']:.2f} ± {t[k]['std']:.2f}")
        L.append(f"| {name} (α={v['alpha']:g}) | {ms('Sharpe Ratio')} | [{lo:.2f}, {hi:.2f}]* | "
                 f"{ms('Annualized Return', True)} | {ms('Volatility', True)} | {ms('Max Drawdown', True)} | "
                 f"{ms('Sortino Ratio')} | {t['Average Turnover']['mean']:.4f} |")
    L.append("\n\\* CI of the 5-seed ensemble portfolio. Block-bootstrap CIs, 21-day blocks.\n")

    L.append("## Significance tests (Sharpe difference, paired block bootstrap)\n")
    L.append("PPO entries use the 5-seed ensemble. With this many comparisons, treat p-values near 0.05 with "
             "caution (no multiple-testing correction is applied).\n")
    L.append("| Comparison | ΔSharpe | 95% CI | p-value |")
    L.append("|---|---|---|---|")
    for k, v in s["significance_tests"].items():
        L.append(f"| {k} | {v['sharpe_diff']:+.2f} | [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] | {v['p_value']:.3f} |")

    L.append("\n## Validation-only alpha selection\n")
    L.append("| Variant | " + " | ".join(f"α={a:g}" for a in p["alpha_grid"]) + " | Selected |")
    L.append("|---|" + "---|" * (len(p["alpha_grid"]) + 1))
    for name, grid in s["alpha_tuning_val_sharpe"].items():
        L.append(f"| {name} | " + " | ".join(f"{np.mean(grid[str(a)]):.2f}" for a in p["alpha_grid"])
                 + f" | {s['alpha_selected'][name]:g} |")

    L.append("\n## Evaluation-time cost sensitivity (models trained at 10 bps)\n")
    base = f"{p['transaction_cost_bps']:g}bps"
    costs = sorted({c for v in s["rl_variants"].values() for c in v["cost_sensitivity"]} | {base},
                   key=lambda c: float(c[:-3]))
    L.append("| Variant | " + " | ".join(costs) + " |")
    L.append("|---|" + "---|" * len(costs))
    for name, v in s["rl_variants"].items():
        if v["cost_sensitivity"]:
            vals = [v["test"]["Sharpe Ratio"]["mean"] if c == base else v["cost_sensitivity"][c]["Sharpe Ratio"]["mean"]
                    for c in costs]
            L.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in vals) + " |")

    L.append("\n## GNN proxy task (rank IC of predicted vs. realised same-day returns, inputs dated t-1)\n")
    L.append("| Encoder | Val IC | Val t-stat | Test IC | Test t-stat |")
    L.append("|---|---|---|---|---|")
    for k, v in s["proxy_task_ic"].items():
        L.append(f"| {k} | {v['val']['mean_ic']:+.4f} | {v['val']['t_stat']:+.2f} | "
                 f"{v['test']['mean_ic']:+.4f} | {v['test']['t_stat']:+.2f} |")
    with open(os.path.join(config.RESULTS_DIR, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
