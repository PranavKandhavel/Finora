import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analysis.metrics import (compute_metrics, drawdown_series, sharpe,  # noqa: E402
                                  sharpe_difference_test)


def test_cumulative_and_annualised_return():
    r = np.full(252, 0.001)
    m = compute_metrics(r)
    assert m["Cumulative Return"] == pytest.approx(1.001 ** 252 - 1)
    assert m["Annualized Return"] == pytest.approx(1.001 ** 252 - 1)
    assert m["Days"] == 252


def test_sharpe_matches_definition():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.01, 1000)
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert compute_metrics(r)["Sharpe Ratio"] == pytest.approx(sharpe(r))


def test_max_drawdown_includes_initial_value():
    r = np.array([-0.10, 0.05, -0.20, 0.30])
    pv = np.concatenate([[1.0], np.cumprod(1 + r)])
    expected = (pv / np.maximum.accumulate(pv) - 1).min()
    assert compute_metrics(r)["Max Drawdown"] == pytest.approx(expected)
    assert drawdown_series(r)[0] == pytest.approx(-0.10)


def test_turnover_is_averaged():
    assert compute_metrics(np.zeros(5) + 0.001, turnover=[0.0, 0.2, 0.0, 0.2, 0.1])["Average Turnover"] == pytest.approx(0.1)


def test_sharpe_difference_test_detects_identical_and_different_series():
    rng = np.random.default_rng(1)
    a = rng.normal(0.0005, 0.01, 500)
    same = sharpe_difference_test(a, a, n_boot=2000)
    assert same["sharpe_diff"] == pytest.approx(0.0)
    assert same["p_value"] == pytest.approx(1.0)
    better = sharpe_difference_test(a + 0.003, a, n_boot=2000)
    assert better["sharpe_diff"] > 0 and better["p_value"] < 0.01
    assert better["ci_low"] > 0
