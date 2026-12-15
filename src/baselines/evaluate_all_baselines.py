"""
Classical baselines, all simulated with the shared engine in ``src/backtest.py``
on exactly the same decision days and cost model as the RL agents.

Strategies (long-only, fully invested, start in cash, 10 bps per unit traded)
-----------------------------------------------------------------------------
* Buy & Hold          equal weight on day one, never rebalanced
* Equal Weight (Daily)    rebalanced to 1/N every day (the residual PPO anchor)
* Equal Weight (Monthly)  rebalanced to 1/N every 21 trading days
* Momentum 12-1       top 5 by return over [t-252, t-21), monthly
* Minimum Variance    long-only min-variance, Ledoit-Wolf covariance on 252 days, monthly
* Mean-Variance       long-only max  mu'w - (gamma/2) w'Sw, gamma = 10 (annualised
                      inputs), Ledoit-Wolf covariance, 252-day window, monthly
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src import config  # noqa: E402
from src.analysis.metrics import compute_metrics  # noqa: E402
from src.backtest import (equal_weight, ledoit_wolf_cov, momentum_top_k,  # noqa: E402
                          run_backtest)
from src.riskfree import daily_risk_free  # noqa: E402

MONTH = 21
COV_LOOKBACK = 252
RISK_AVERSION = 10.0


def _long_only_opt(mu: np.ndarray, cov: np.ndarray, gamma: float | None) -> np.ndarray:
    n = len(cov)
    if gamma is None:
        obj = lambda w: w @ cov @ w  # noqa: E731
        jac = lambda w: 2 * cov @ w  # noqa: E731
    else:
        obj = lambda w: -(mu @ w) + 0.5 * gamma * (w @ cov @ w)  # noqa: E731
        jac = lambda w: -mu + gamma * cov @ w  # noqa: E731
    res = minimize(obj, np.full(n, 1.0 / n), jac=jac, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                   options={"maxiter": 200, "ftol": 1e-12})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def load_wide_returns(data_path: str = config.DATA_PATH) -> pd.DataFrame:
    df = pd.read_parquet(data_path).sort_index()
    return df[config.RETURN_COL].unstack(level="Ticker").sort_index(axis=1).fillna(0.0)


def strategy_rules(R: np.ndarray) -> dict:
    """name -> (target_fn, rebalance_every)."""
    n = R.shape[1]

    def min_var(t):
        hist = R[t - COV_LOOKBACK: t]
        return _long_only_opt(None, ledoit_wolf_cov(hist) * 252, None)

    def mean_var(t):
        hist = R[t - COV_LOOKBACK: t]
        return _long_only_opt(hist.mean(axis=0) * 252, ledoit_wolf_cov(hist) * 252, RISK_AVERSION)

    return {
        "Buy & Hold": (lambda t: equal_weight(n), None),
        "Equal Weight (Daily)": (lambda t: equal_weight(n), 1),
        "Equal Weight (Monthly)": (lambda t: equal_weight(n), MONTH),
        "Momentum 12-1": (lambda t: momentum_top_k(R, t), MONTH),
        "Minimum Variance": (min_var, MONTH),
        "Mean-Variance": (mean_var, MONTH),
    }


def evaluate_baselines(start: str = config.TEST_START, end: str = config.TEST_END,
                       transaction_cost_bps: float = config.TRANSACTION_COST_BPS,
                       data_path: str = config.DATA_PATH):
    """Return (metrics, histories) for every baseline on decision days [start, end]."""
    wide = load_wide_returns(data_path)
    dates = [str(d)[:10] for d in wide.index]
    R = wide.values
    s = next(i for i, d in enumerate(dates) if d >= start)
    e = max(i for i, d in enumerate(dates) if d <= end)
    if s < COV_LOOKBACK:
        raise ValueError("Not enough history before the evaluation window for the baselines.")

    rf = daily_risk_free(dates[s: e + 1])
    metrics, histories = {}, {}
    for name, (fn, every) in strategy_rules(R).items():
        out = run_backtest(R, s, e, fn, rebalance_every=every, tc_bps=transaction_cost_bps)
        histories[name] = pd.DataFrame({
            "portfolio_value": out["portfolio_value"],
            "net_return": out["net_returns"],
            "turnover": out["turnover"],
        }, index=dates[s: e + 1])
        histories[name].attrs["weights"] = pd.DataFrame(out["weights"], columns=wide.columns,
                                                         index=dates[s: e + 1])
        metrics[name] = compute_metrics(out["net_returns"], out["turnover"], rf=rf)
    return metrics, histories


def print_baseline_table(metrics: dict):
    print(f"{'Strategy':<24}{'Sharpe':>8}{'Ann.Ret':>9}{'Vol':>8}{'MaxDD':>9}{'Turnover':>10}")
    for name, m in metrics.items():
        print(f"{name:<24}{m['Sharpe Ratio']:>8.2f}{m['Annualized Return']:>9.1%}"
              f"{m['Volatility']:>8.1%}{m['Max Drawdown']:>9.1%}{m['Average Turnover']:>10.4f}")


if __name__ == "__main__":
    print_baseline_table(evaluate_baselines()[0])
