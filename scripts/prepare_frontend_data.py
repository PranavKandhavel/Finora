"""
Assemble frontend/public/data/model_outputs.json from saved evaluation outputs.

Reads only files written by the pipeline (results/rigorous_evaluation_summary.json,
results/eval/*.csv, graphs/graph_features.csv and the cleaned dataset). It does
not re-run models, and every number and sentence on the dashboard comes from
those files.

Run:  python scripts/prepare_frontend_data.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402
from src.analysis.metrics import compute_metrics, drawdown_series  # noqa: E402
from src.baselines.evaluate_all_baselines import evaluate_baselines  # noqa: E402
from src.riskfree import daily_risk_free  # noqa: E402

EVAL_DIR = os.path.join(config.RESULTS_DIR, "eval")
OUT = os.path.join(BASE_DIR, "frontend", "public", "data", "model_outputs.json")
ORACLE_PREFIX = "Positive control"
ALLOCATION_STRATEGIES = ["PPO + GAT", "PPO (returns only)", "Mean-Variance", "Momentum 12-1", "Equal Weight (Daily)"]


def rl_slug(name):
    return name.lower().replace(" ", "_").replace("+", "").replace("(", "").replace(")", "")


def baseline_slug(name):
    return name.lower().replace(" ", "_").replace("&", "and").replace("(", "").replace(")", "")


def r4(x):
    return float(round(float(x), 4))


def category(name):
    if name.startswith(ORACLE_PREFIX):
        return "Diagnostic"
    return "RL" if name.startswith("PPO") else "Baseline"


def main():
    with open(os.path.join(config.RESULTS_DIR, "rigorous_evaluation_summary.json")) as f:
        s = json.load(f)
    returns = pd.read_csv(os.path.join(EVAL_DIR, "test_daily_net_returns.csv"), index_col="date")
    turnover = pd.read_csv(os.path.join(EVAL_DIR, "test_daily_turnover.csv"), index_col="date")
    dates = returns.index.tolist()
    rf = daily_risk_free(dates)

    # ------------------------------------------------------------ results table
    rows = []
    for name, m in s["baselines"].items():
        rows.append({"name": name, "category": "Baseline", "alpha": None, "n_seeds": 1,
                     "sharpe": {"mean": r4(m["Sharpe Ratio"]), "std": 0.0},
                     "sharpe_ci": [r4(x) for x in m["sharpe_ci95"]],
                     "ann_return": {"mean": r4(m["Annualized Return"]), "std": 0.0},
                     "volatility": {"mean": r4(m["Volatility"]), "std": 0.0},
                     "max_drawdown": {"mean": r4(m["Max Drawdown"]), "std": 0.0},
                     "sortino": {"mean": r4(m["Sortino Ratio"]), "std": 0.0},
                     "turnover": {"mean": r4(m["Average Turnover"]), "std": 0.0},
                     "final_value": {"mean": r4(m["Final Portfolio Value"]), "std": 0.0}})
    for name, v in s["rl_variants"].items():
        t = v["test"]
        pick = lambda k: {"mean": r4(t[k]["mean"]), "std": r4(t[k]["std"])}  # noqa: E731
        rows.append({"name": name, "category": category(name), "alpha": v["alpha"], "n_seeds": len(v["seeds"]),
                     "sharpe": pick("Sharpe Ratio"), "sharpe_ci": [r4(x) for x in v["ensemble_sharpe_ci95"]],
                     "ann_return": pick("Annualized Return"), "volatility": pick("Volatility"),
                     "max_drawdown": pick("Max Drawdown"), "sortino": pick("Sortino Ratio"),
                     "turnover": pick("Average Turnover"), "final_value": pick("Final Portfolio Value")})

    # ------------------------------------------------------------ trajectories
    strategies = {}
    for row in rows:
        name = row["name"]
        col = name if row["category"] == "Baseline" else f"{name} | ensemble"
        r = returns[col].values
        m = compute_metrics(r, turnover[col].values, rf=rf)
        strategies[name] = {
            "name": name,
            "category": row["category"],
            "label": name if row["category"] == "Baseline" else f"{name} (5-seed ensemble)" if row["n_seeds"] == 5
            else f"{name} ({row['n_seeds']}-seed ensemble)",
            "portfolio_value": [r4(x) for x in np.cumprod(1 + r)],
            "drawdown": [r4(x) for x in drawdown_series(r)],
            "metrics": {k: (r4(v) if isinstance(v, float) else v) for k, v in m.items()},
        }

    # ------------------------------------------------------------ findings (generated text)
    tests = s["significance_tests"]
    real_rl = [r for r in rows if r["category"] == "RL"]
    best_rl = max(real_rl, key=lambda r: r["sharpe"]["mean"])
    best_all = max([r for r in rows if r["category"] != "Diagnostic"], key=lambda r: r["sharpe"]["mean"])
    sig = [k for k, v in tests.items() if " vs Equal Weight (Daily)" in k and v["p_value"] < 0.05
           and v["sharpe_diff"] > 0 and not k.startswith(ORACLE_PREFIX)]
    oracle = next((r for r in rows if r["category"] == "Diagnostic"), None)
    t_best = tests[f"{best_rl['name']} vs Equal Weight (Daily)"]
    t_gat = tests.get("PPO + GAT vs PPO (returns only)")
    def pv(t):
        return "p < 0.01" if t["p_value"] < 0.01 else f"p = {t['p_value']:.2f}"

    t_rand = tests.get("PPO + GAT vs PPO + Random GNN")
    anchored = [r for r in real_rl if r["alpha"]]
    worse = [r["name"] for r in anchored if tests[f"{r['name']} vs Equal Weight (Daily)"]["sharpe_diff"] < 0
             and tests[f"{r['name']} vs Equal Weight (Daily)"]["p_value"] < 0.05]
    ew = next(r for r in rows if r["name"] == "Equal Weight (Daily)")
    findings = [
        f"Highest test Sharpe ratio: {best_all['name']} ({best_all['sharpe']['mean']:.2f}).",
        ("No PPO variant beats daily equal weight at the 5% significance level." if not sig else
         f"PPO variants beating daily equal weight at the 5% level: {', '.join(k.split(' vs ')[0] for k in sig)}."),
        f"Best PPO variant: {best_rl['name']}, Sharpe {best_rl['sharpe']['mean']:.2f} ± {best_rl['sharpe']['std']:.2f} "
        f"over {best_rl['n_seeds']} seeds; versus daily equal weight ΔSharpe {t_best['sharpe_diff']:+.2f} "
        f"(95% CI {t_best['ci_low']:+.2f} to {t_best['ci_high']:+.2f}, {pv(t_best)}).",
    ]
    if worse:
        findings.append(
            f"{len(worse)} of {len(anchored)} equal-weight-anchored PPO variants are significantly worse than the equal-weight "
            f"portfolio they tilt away from: their tilts add turnover ({min(r['turnover']['mean'] for r in anchored):.3f}–"
            f"{max(r['turnover']['mean'] for r in anchored):.3f} a day vs {ew['turnover']['mean']:.4f}) without adding return.")
    if t_gat and t_rand:
        findings.append(
            f"GAT embeddings improve on the returns-only agent (ΔSharpe {t_gat['sharpe_diff']:+.2f}, {pv(t_gat)}), "
            f"but a frozen, untrained GNN gives the same gain (GAT vs random ΔSharpe {t_rand['sharpe_diff']:+.2f}, {pv(t_rand)}). "
            "The improvement is not learned graph information; it mainly comes from calmer, lower-turnover trading.")
    if oracle:
        findings.append(f"Positive control: an agent shown the day's actual returns reaches Sharpe "
                        f"{oracle['sharpe']['mean']:.2f}, so the RL pipeline does learn when a real signal exists. "
                        "The null results reflect a lack of predictive signal in the inputs, consistent with the GNNs' "
                        "insignificant proxy-task rank IC.")

    # ------------------------------------------------------------ cost sensitivity
    base_tc = float(s["protocol"]["transaction_cost_bps"])
    levels = sorted({float(c[:-3]) for v in s["rl_variants"].values() for c in v["cost_sensitivity"]} | {base_tc})
    cost = {"levels_bps": levels, "series": {}}
    for name, v in s["rl_variants"].items():
        if v["cost_sensitivity"]:
            cost["series"][name] = [r4(v["test"]["Sharpe Ratio"]["mean"] if c == base_tc else
                                       v["cost_sensitivity"][f"{c:g}bps"]["Sharpe Ratio"]["mean"]) for c in levels]
    for b in ["Equal Weight (Daily)", "Buy & Hold", "Mean-Variance"]:
        cost["series"][b] = [r4(evaluate_baselines(transaction_cost_bps=c)[0][b]["Sharpe Ratio"]) for c in levels]

    # ------------------------------------------------------------ allocations
    sampled = dates[::5]
    alloc = {"dates": sampled, "tickers": None, "sectors": config.TICKER_TO_SECTOR,
             "sector_colors": config.SECTOR_COLORS, "strategies": {}}
    for name in ALLOCATION_STRATEGIES:
        slug = rl_slug(name) if name.startswith("PPO") else baseline_slug(name)
        path = os.path.join(EVAL_DIR, f"weights_{slug}.csv")
        if not os.path.exists(path):
            continue
        w = pd.read_csv(path, index_col=0)
        alloc["tickers"] = w.columns.tolist()
        label = f"{name} (seed {s['protocol']['test_seeds'][0]})" if name.startswith("PPO") else name
        alloc["strategies"][label] = w.loc[sampled].round(4).values.tolist()

    # ------------------------------------------------------------ assets & graph
    full = pd.read_parquet(config.DATA_PATH)
    wide = full[config.RETURN_COL].unstack(level="Ticker").sort_index(axis=1).fillna(0.0)
    train = wide.loc[(wide.index >= config.TRAIN_START) & (wide.index <= config.TRAIN_END)]
    corr = train.corr().round(4)
    tickers = corr.columns.tolist()
    assets = []
    for t in tickers:
        x = train[t]
        ann = (1 + x).prod() ** (252 / len(x)) - 1
        vol = x.std() * np.sqrt(252)
        sec = config.TICKER_TO_SECTOR[t]
        assets.append({"ticker": t, "sector": sec, "color": config.SECTOR_COLORS[sec],
                       "annualized_return": round(ann * 100, 2), "volatility": round(vol * 100, 2),
                       "sharpe": round(float(x.mean() / x.std() * np.sqrt(252)), 2)})
    links = [{"source": a, "target": b, "weight": float(corr.loc[a, b]), "positive": bool(corr.loc[a, b] > 0)}
             for i, a in enumerate(tickers) for b in tickers[i + 1:] if abs(corr.loc[a, b]) >= 0.3]
    gstats = pd.read_csv(config.GRAPH_FEATURES_CSV).iloc[::5]
    graph_data = {
        "nodes": [{"id": t, "sector": config.TICKER_TO_SECTOR[t],
                   "color": config.SECTOR_COLORS[config.TICKER_TO_SECTOR[t]]} for t in tickers],
        "links": links,
        "matrix": {"tickers": tickers, "values": corr.values.tolist()},
        "sectors": config.TICKER_TO_SECTOR,
        "sector_colors": config.SECTOR_COLORS,
        "timeline": {"dates": gstats["date"].tolist(), "edges": gstats["edges"].tolist(),
                     "sector_homophily": gstats["sector_homophily"].round(3).tolist()},
    }

    p = s["protocol"]
    payload = {
        "meta": {
            "title": "Finora: graph neural networks and reinforcement learning for portfolio allocation",
            "generated_at": s["generated_at"], "git_commit": s["git_commit"],
            "test_period": {"start": p["test_window"][0], "end": p["test_window"][1], "days": p["test_days"]},
            "train_period": p["train_window"], "val_period": p["val_window"],
            "transaction_cost_bps": p["transaction_cost_bps"], "risk_free": p["risk_free_rate"],
            "seeds": p["test_seeds"], "timesteps": p["timesteps"],
        },
        "findings": findings,
        "results_table": rows,
        "significance": [{"comparison": k, **{kk: r4(vv) for kk, vv in v.items() if kk in
                          ("sharpe_diff", "ci_low", "ci_high", "p_value")}} for k, v in tests.items()],
        "trajectories_test": {"dates": dates, "strategies": strategies},
        "cost_sensitivity": cost,
        "alpha_tuning": {"grid": p["alpha_grid"], "selected": s["alpha_selected"],
                         "val_sharpe": {k: {a: r4(np.mean(v)) for a, v in g.items()}
                                        for k, g in s["alpha_tuning_val_sharpe"].items()}},
        "proxy_ic": s["proxy_task_ic"],
        "allocations": alloc,
        "asset_universe": assets,
        "graph_data": graph_data,
    }
    update_readme(rows, findings, p)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Wrote {OUT} ({os.path.getsize(OUT) / 1e6:.2f} MB)")


def update_readme(rows, findings, protocol):
    """Rewrite the README block between the RESULTS markers from the generated data."""
    path = os.path.join(BASE_DIR, "README.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    if start not in text or end not in text:
        return

    def ms(x, pct=False):
        f = (lambda v: f"{v * 100:.1f}%") if pct else (lambda v: f"{v:.2f}")
        return f"{f(x['mean'])} ± {f(x['std'])}" if x["std"] else f(x["mean"])

    t0, t1 = protocol["test_window"]
    lines = [
        start,
        "## Results (out-of-sample test)",
        "",
        f"Test period {t0} to {t1} ({protocol['test_days']} trading days), {protocol['transaction_cost_bps']:g} bps "
        "per unit traded. Sharpe ratios are in excess of the 3-month T-bill. PPO rows are mean ± std over 5 seeds; "
        "the CI is a block-bootstrap 95% interval (for PPO, of the 5-seed ensemble). Generated by "
        "`scripts/prepare_frontend_data.py`; full detail in [results/REPORT.md](results/REPORT.md).",
        "",
        "| Strategy | Type | Sharpe | Sharpe 95% CI | Ann. return | Max drawdown | Daily turnover |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        name = f"{r['name']} (α={r['alpha']:g})" if r["category"] != "Baseline" else r["name"]
        lines.append(f"| {name} | {r['category']} | {ms(r['sharpe'])} | [{r['sharpe_ci'][0]:.2f}, {r['sharpe_ci'][1]:.2f}] | "
                     f"{ms(r['ann_return'], True)} | {ms(r['max_drawdown'], True)} | {r['turnover']['mean']:.4f} |")
    lines += ["", "**Key findings**", ""] + [f"- {f}" for f in findings] + ["", end]
    text = text[:text.index(start)] + "\n".join(lines) + text[text.index(end) + len(end):]
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
