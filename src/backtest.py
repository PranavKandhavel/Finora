"""
A small, dependency-light backtest engine shared by the baselines, the
evaluation and the dashboard API, so every strategy is simulated with the
same accounting as ``PortfolioEnv``.

Accounting (identical to ``PortfolioEnv.step``)
-----------------------------------------------
For each decision day t (weights chosen with data up to t-1):
    traded   = sum_i |w_target_i - w_drifted_i|        (two-way notional)
    cost     = tc * traded
    net_t    = w_target . r_t - cost
    turnover = traded / 2                               (one-way, reported)
then weights drift with day t's returns. The portfolio starts in cash, so the
first day pays the entry cost for every strategy.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

WeightFn = Callable[[int], np.ndarray]


def run_backtest(
    returns: np.ndarray,
    start_idx: int,
    end_idx: int,
    target_fn: WeightFn,
    rebalance_every: int | None = 1,
    tc_bps: float = 10.0,
) -> dict:
    """
    Simulate a long-only, fully invested strategy on rows [start_idx, end_idx].

    ``target_fn(t)`` must return target weights for day t using only
    ``returns[:t]``. ``rebalance_every=None`` trades only on the first day
    (buy and hold).
    """
    returns = np.asarray(returns, dtype=np.float64)
    n = returns.shape[1]
    tc = tc_bps / 10_000.0
    w = np.zeros(n)
    pv = 1.0
    net_out, pv_out, to_out, w_out = [], [], [], []
    for k, t in enumerate(range(start_idx, end_idx + 1)):
        trade_today = k == 0 if rebalance_every is None else k % rebalance_every == 0
        target = np.asarray(target_fn(t), dtype=np.float64) if trade_today else w
        traded = float(np.abs(target - w).sum())
        r = returns[t]
        gross = float(target @ r)
        net = gross - tc * traded
        pv *= 1.0 + net
        net_out.append(net)
        pv_out.append(pv)
        to_out.append(0.5 * traded)
        w_out.append(target)
        growth = 1.0 + gross
        w = target * (1.0 + r) / growth if growth > 0 else target
    return {
        "net_returns": np.array(net_out),
        "portfolio_value": np.array(pv_out),
        "turnover": np.array(to_out),
        "weights": np.array(w_out),
    }


# ---------------------------------------------------------------- weight rules
def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def momentum_top_k(returns: np.ndarray, t: int, lookback: int = 252, skip: int = 21, k: int = 5) -> np.ndarray:
    """Classic 12-1 momentum: equal weight the k best performers over [t-lookback, t-skip)."""
    n = returns.shape[1]
    hist = returns[max(0, t - lookback): max(1, t - skip)]
    cum = np.prod(1.0 + hist, axis=0) - 1.0
    w = np.zeros(n)
    w[np.argsort(cum)[-k:]] = 1.0 / k
    return w


def inverse_volatility(returns: np.ndarray, t: int, lookback: int = 60) -> np.ndarray:
    vol = returns[max(0, t - lookback): t].std(axis=0) + 1e-8
    w = 1.0 / vol
    return w / w.sum()


def momentum_tilt(returns: np.ndarray, t: int, lookback: int = 60, alpha: float = 0.5,
                  temperature: float = 1.0) -> np.ndarray:
    """
    Equal weight tilted toward risk-adjusted momentum, using the same residual
    form as the RL policy: w = softmax(log(1/N) + alpha * tanh(z / temperature)),
    where z is the cross-sectional z-score of return/volatility over the lookback.
    """
    hist = returns[max(0, t - lookback): t]
    score = (np.prod(1.0 + hist, axis=0) - 1.0) / (hist.std(axis=0) + 1e-8)
    z = (score - score.mean()) / (score.std() + 1e-12)
    logits = alpha * np.tanh(z / temperature)
    e = np.exp(logits - logits.max())
    return e / e.sum()


def ledoit_wolf_cov(x: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf (2004) shrinkage of the sample covariance toward a scaled identity."""
    x = x - x.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t
    mu = np.trace(s) / n
    target = mu * np.eye(n)
    d2 = np.sum((s - target) ** 2)
    b2 = sum(np.sum((np.outer(row, row) - s) ** 2) for row in x) / t ** 2
    shrink = min(1.0, b2 / d2) if d2 > 0 else 1.0
    return shrink * target + (1.0 - shrink) * s
