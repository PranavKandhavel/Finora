import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.environment.portfolioenv import PortfolioEnv  # noqa: E402


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-01", periods=80)
    idx = pd.MultiIndex.from_product([dates, [f"T{i}" for i in range(5)]], names=["Date", "Ticker"])
    return pd.DataFrame({"Returns Daily": rng.normal(0, 0.01, len(idx))}, index=idx)


def test_zero_action_is_equal_weight(data):
    env = PortfolioEnv(data, window=10, residual_alpha=0.5)
    np.testing.assert_allclose(env.action_to_weights(np.zeros(5)), np.full(5, 0.2))


@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.0, 2.0])
def test_residual_tilt_is_bounded_by_alpha(data, alpha):
    env = PortfolioEnv(data, window=10, residual_alpha=alpha)
    rng = np.random.default_rng(1)
    for _ in range(200):
        w = env.action_to_weights(rng.uniform(-5, 5, 5))
        assert np.all(w >= 0) and w.sum() == pytest.approx(1.0)
        assert w.max() / w.min() <= np.exp(2 * alpha) + 1e-9


def test_free_form_policy_can_concentrate(data):
    env = PortfolioEnv(data, window=10, residual_alpha=0.0)
    w = env.action_to_weights(np.array([5, -5, -5, -5, -5]))
    assert w[0] > 0.99


def test_rebalance_interval_holds_weights_between_trades(data):
    env = PortfolioEnv(data, window=10, residual_alpha=1.0, rebalance_interval=5)
    env.reset()
    a = np.array([3, -3, 0, 0, 0], dtype=np.float32)
    turnovers = []
    for _ in range(10):
        _, _, _, _, info = env.step(a)
        turnovers.append(info["turnover"])
    assert all(t == 0 for i, t in enumerate(turnovers) if i % 5 != 0)
    assert turnovers[0] > 0


def test_invalid_arguments_are_rejected(data):
    with pytest.raises(ValueError):
        PortfolioEnv(data, window=0)
    with pytest.raises(ValueError):
        PortfolioEnv(data, rebalance_interval=0)
    with pytest.raises(ValueError):
        PortfolioEnv(data, residual_alpha=-1)
