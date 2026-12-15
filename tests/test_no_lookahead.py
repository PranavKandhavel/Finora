"""
Guards against look-ahead bias and evaluation-window mismatches.

These tests encode the timing convention in src/config.py: anything used for
decision day t must be unchanged if day t's (or any later) data changes.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config  # noqa: E402
from src.backtest import equal_weight, run_backtest  # noqa: E402
from src.environment.portfolioenv import PortfolioEnv  # noqa: E402
from src.gnn.build_all_graphs import build_feature_panel, correlation_window  # noqa: E402


def _synthetic_panel(n_days=150, n_assets=4, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    tickers = [f"T{i}" for i in range(n_assets)]
    returns = pd.DataFrame(rng.normal(0, 0.01, (n_days, n_assets)), index=dates, columns=tickers)
    volume = pd.DataFrame(rng.uniform(1e6, 2e6, (n_days, n_assets)), index=dates, columns=tickers)
    return returns, volume


def _long_frame(returns: pd.DataFrame) -> pd.DataFrame:
    s = returns.stack()
    s.index.names = ["Date", "Ticker"]
    return s.to_frame("Returns Daily")


def test_node_features_ignore_same_day_and_future_data():
    returns, volume = _synthetic_panel()
    t = 100
    before = build_feature_panel(returns, volume)
    shocked_r, shocked_v = returns.copy(), volume.copy()
    shocked_r.iloc[t:] += 0.5        # change day t and everything after it
    shocked_v.iloc[t:] *= 10
    after = build_feature_panel(shocked_r, shocked_v)
    for name in before:
        np.testing.assert_allclose(before[name].iloc[: t + 1].values, after[name].iloc[: t + 1].values,
                                   err_msg=f"feature {name} at day t uses day-t data")


def test_correlation_window_excludes_decision_day():
    returns, _ = _synthetic_panel()
    t = 100
    shocked = returns.copy()
    shocked.iloc[t:] = np.random.default_rng(1).normal(0, 0.05, shocked.iloc[t:].shape)
    np.testing.assert_allclose(correlation_window(returns, t), correlation_window(shocked, t))


def test_observation_contains_only_past_returns():
    returns, _ = _synthetic_panel()
    env = PortfolioEnv(_long_frame(returns), window=10, residual_alpha=0.5)
    obs, _ = env.reset()
    for _ in range(5):
        t = env.t
        expected = returns.values[t - 10: t].T * 50.0
        np.testing.assert_allclose(obs["returns_window"], np.clip(expected, -10, 10), rtol=1e-5)
        obs, *_ = env.step(np.zeros(env.n_assets))


def test_missing_embeddings_raise_instead_of_placeholder(tmp_path):
    returns, _ = _synthetic_panel()
    dates = [str(d)[:10] for d in returns.index][:50]       # deliberately incomplete
    path = tmp_path / "emb.npz"
    np.savez(path, dates=np.array(dates), tickers=np.array(returns.columns.tolist(), dtype=str),
             embeddings=np.zeros((len(dates), 4, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="no embedding"):
        PortfolioEnv(_long_frame(returns), window=10, embedding_path=str(path))


def test_env_zero_action_matches_daily_equal_weight_backtest():
    returns, _ = _synthetic_panel()
    env = PortfolioEnv(_long_frame(returns), window=10, residual_alpha=1.0, transaction_cost_bps=10)
    env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(np.zeros(env.n_assets))
    hist = env.get_history_df()
    ref = run_backtest(returns.values, 10, len(returns) - 1, lambda t: equal_weight(4), 1, 10.0)
    np.testing.assert_allclose(hist["net_return"].values, ref["net_returns"], atol=1e-6)
    np.testing.assert_allclose(hist["turnover"].values, ref["turnover"], atol=1e-6)


@pytest.mark.skipif(not os.path.exists(config.DATA_PATH), reason="dataset not available")
def test_rl_test_episode_covers_exactly_the_baseline_test_days():
    data = pd.read_parquet(config.DATA_PATH)
    env = PortfolioEnv(data, window=20, trade_start=config.TEST_START, trade_end=config.TEST_END)
    env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(np.zeros(env.n_assets))
    dates = env.get_history_df().index.tolist()
    assert dates[0] == config.TEST_START
    assert dates[-1] == config.TEST_END
    assert len(dates) == 504
