"""
Performance metrics and significance tests shared by every strategy.

Definitions (daily net returns r_1..r_T, annualisation A = 252)
---------------------------------------------------------------
* Cumulative return   prod(1 + r_t) - 1
* Annualised return   (1 + cumulative) ** (A / T) - 1                (CAGR)
* Volatility          std(r, ddof=1) * sqrt(A)
* Sharpe ratio        mean(r - rf) / std(r, ddof=1) * sqrt(A)
* Sortino ratio       mean(r - rf) / sqrt(mean(min(r - rf, 0)^2)) * sqrt(A)
* Max drawdown        min_t (V_t / max_{s<=t} V_s - 1), with V_0 = 1 included
* Calmar ratio        annualised return / |max drawdown|
* Average turnover    mean one-way turnover, 0.5 * sum_i |w_target - w_drifted|

``rf`` is a daily risk-free rate (scalar or array aligned with r).

Significance: ``sharpe_difference_test`` uses a paired circular block
bootstrap (Politis & Romano style, fixed block length) so that serial
dependence and the cross-correlation between the two strategies are kept.
"""

from __future__ import annotations

import numpy as np

A = 252


def _as_array(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).reshape(-1)


def sharpe(r, rf=0.0) -> float:
    r = _as_array(r)
    ex = r - rf
    sd = r.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(A)) if sd > 1e-12 else 0.0


def compute_metrics(net_returns, turnover=None, rf=0.0) -> dict:
    r = _as_array(net_returns)
    if len(r) < 2:
        raise ValueError("At least two daily returns are needed.")
    pv = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    cum = pv[-1] - 1.0
    ann = (1.0 + cum) ** (A / len(r)) - 1.0 if cum > -1 else -1.0
    vol = r.std(ddof=1) * np.sqrt(A)
    ex = r - rf
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    dd = pv / np.maximum.accumulate(pv) - 1.0
    mdd = float(dd.min())
    return {
        "Final Portfolio Value": float(pv[-1]),
        "Cumulative Return": float(cum),
        "Annualized Return": float(ann),
        "Volatility": float(vol),
        "Sharpe Ratio": sharpe(r, rf),
        "Sortino Ratio": float(ex.mean() / downside * np.sqrt(A)) if downside > 1e-12 else 0.0,
        "Max Drawdown": mdd,
        "Calmar Ratio": float(ann / abs(mdd)) if mdd < -1e-12 else 0.0,
        "Average Turnover": float(np.mean(_as_array(turnover))) if turnover is not None else 0.0,
        "Days": int(len(r)),
    }


def drawdown_series(net_returns) -> np.ndarray:
    pv = np.cumprod(1.0 + _as_array(net_returns))
    return pv / np.maximum.accumulate(np.concatenate([[1.0], pv]))[1:] - 1.0


def _block_indices(n: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def sharpe_difference_test(r_a, r_b, rf=0.0, n_boot: int = 10_000, block: int = 21, seed: int = 0) -> dict:
    """
    Paired block-bootstrap test of H0: Sharpe(a) == Sharpe(b).

    Returns the observed difference, a 95% percentile confidence interval and a
    two-sided p-value from the bootstrap distribution centred on the observed
    difference.
    """
    a = _as_array(r_a) - rf
    b = _as_array(r_b) - rf
    if len(a) != len(b):
        raise ValueError("Return series must be aligned and of equal length.")
    rng = np.random.default_rng(seed)
    idx = _block_indices(len(a), block, n_boot, rng)
    sa, sb = a[idx], b[idx]
    boot = (sa.mean(1) / sa.std(1, ddof=1) - sb.mean(1) / sb.std(1, ddof=1)) * np.sqrt(A)
    obs = sharpe(a) - sharpe(b)
    p = float(np.mean(np.abs(boot - obs) >= abs(obs)))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"sharpe_diff": float(obs), "ci_low": float(lo), "ci_high": float(hi), "p_value": p,
            "n_boot": n_boot, "block": block}


def sharpe_confidence_interval(r, rf=0.0, n_boot: int = 10_000, block: int = 21, seed: int = 0) -> tuple[float, float]:
    x = _as_array(r) - rf
    idx = _block_indices(len(x), block, n_boot, np.random.default_rng(seed))
    s = x[idx]
    boot = s.mean(1) / s.std(1, ddof=1) * np.sqrt(A)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)
