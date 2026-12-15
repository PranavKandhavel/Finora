"""
PortfolioEnv: a leak-free, cost-aware Gymnasium environment for daily
long-only portfolio allocation.

Timing (see ``src/config.py``)
------------------------------
At step ``t`` the agent observes information up to the close of ``t-1`` and
chooses target weights. The portfolio then earns day ``t``'s close-to-close
returns net of transaction costs. The observation for step ``t`` contains:

* ``returns_window``  returns of days ``[t-window, t-1]`` (scaled), shape (N, window)
* ``weights``         current drifted weights before trading, shape (N,)
* ``embeddings``      optional GNN/feature embeddings dated ``t``; those are
                      built from data up to ``t-1`` by ``src/gnn``
* ``oracle``          optional, **diagnostic only**: day ``t``'s actual returns.
                      Used solely as a positive control that the RL pipeline
                      can learn when a real signal exists. Never used in results.

Action -> weights
-----------------
* Residual policy (``residual_alpha > 0``):
  ``w = softmax(log(1/N) + alpha * tanh(a))``. Zero action is exactly equal
  weight, and ``alpha`` bounds how far the agent can tilt (weight ratio up to
  ``exp(2 * alpha)`` between the most and least favoured stock).
* Free-form policy (``residual_alpha == 0``): ``w = softmax(a)``.

The portfolio is fully invested and long-only. Costs are linear:
``cost = tc * sum_i |w_target_i - w_drifted_i|`` (two-way traded notional),
and reported turnover is one-way (half of that), matching the baselines.

Evaluation windows
------------------
``trade_start`` / ``trade_end`` select the decision days. Rows before
``trade_start`` in ``data`` are used only as look-back history, so a test
episode can trade exactly the same days as the baselines.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

RET_SCALE = 50.0  # daily returns are ~1-2%; scale to roughly unit magnitude


class EmbeddingStore:
    """Date-indexed node embeddings loaded from an ``.npz`` written by ``src/gnn``."""

    def __init__(self, path: str, tickers: list[str]):
        z = np.load(path, allow_pickle=False)
        file_tickers = [str(t) for t in z["tickers"]]
        if file_tickers != list(tickers):
            raise ValueError(f"Embedding tickers {file_tickers} do not match data tickers {list(tickers)}")
        self.path = path
        self.embeddings = z["embeddings"].astype(np.float32)
        self.index = {str(d): i for i, d in enumerate(z["dates"])}
        self.dim = int(self.embeddings.shape[-1])

    def aligned(self, dates: list[str]) -> np.ndarray:
        missing = [d for d in dates if d not in self.index]
        if missing:
            raise ValueError(
                f"{len(missing)} trading dates have no embedding in {self.path} "
                f"(first: {missing[:3]}). Regenerate embeddings; no placeholder is used."
            )
        return self.embeddings[[self.index[d] for d in dates]]


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame,
        window: int = 20,
        transaction_cost_bps: float = 10.0,
        trade_start: str | None = None,
        trade_end: str | None = None,
        embedding_path: str | None = None,
        residual_alpha: float = 1.0,
        rebalance_interval: int = 1,
        lambda_vol: float = 0.0,
        reward_scale: float = 100.0,
        episode_length: int | None = None,
        initial_weights: str = "cash",
        oracle: bool = False,
        return_col: str = "Returns Daily",
        seed: int | None = None,
    ):
        super().__init__()
        if window < 1:
            raise ValueError("window must be >= 1")
        if rebalance_interval < 1:
            raise ValueError("rebalance_interval must be >= 1")
        if residual_alpha < 0:
            raise ValueError("residual_alpha must be >= 0")
        if initial_weights not in ("cash", "equal"):
            raise ValueError("initial_weights must be 'cash' or 'equal'")

        wide = data[return_col].unstack(level=-1).sort_index().sort_index(axis=1)
        self.tickers = wide.columns.tolist()
        self.n_assets = len(self.tickers)
        self.returns = wide.fillna(0.0).values.astype(np.float32)
        self.dates = [str(d)[:10] for d in wide.index]

        self.window = window
        self.tc_rate = transaction_cost_bps / 10_000.0
        self.residual_alpha = float(residual_alpha)
        self.rebalance_interval = rebalance_interval
        self.lambda_vol = lambda_vol
        self.reward_scale = reward_scale
        self.episode_length = episode_length
        self.initial_weights = initial_weights
        self.oracle = oracle

        # Decision days: need `window` rows of history before each one.
        first = window
        if trade_start is not None:
            first = max(first, next(i for i, d in enumerate(self.dates) if d >= trade_start))
        last = len(self.dates) - 1
        if trade_end is not None:
            last = max(i for i, d in enumerate(self.dates) if d <= trade_end)
        if last < first:
            raise ValueError("Empty trading window: check trade_start/trade_end against the data.")
        self.first_idx, self.last_idx = first, last
        if episode_length is not None and episode_length > last - first + 1:
            raise ValueError("episode_length is longer than the trading window")

        self.embeddings = None
        self.embedding_dim = 0
        if embedding_path is not None:
            store = EmbeddingStore(embedding_path, self.tickers)
            self.embedding_dim = store.dim
            aligned = np.zeros((len(self.dates), self.n_assets, store.dim), dtype=np.float32)
            trade_dates = self.dates[first: last + 1]
            aligned[first: last + 1] = store.aligned(trade_dates)
            self.embeddings = aligned

        n = self.n_assets
        self.action_space = spaces.Box(low=-5.0, high=5.0, shape=(n,), dtype=np.float32)
        obs = {
            "returns_window": spaces.Box(-10.0, 10.0, shape=(n, window), dtype=np.float32),
            "weights": spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32),
        }
        if self.embeddings is not None:
            obs["embeddings"] = spaces.Box(-np.inf, np.inf, shape=(n, self.embedding_dim), dtype=np.float32)
        if oracle:
            obs["oracle"] = spaces.Box(-10.0, 10.0, shape=(n,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs)

        self._rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    # ------------------------------------------------------------------ core
    def _start_weights(self) -> np.ndarray:
        if self.initial_weights == "equal":
            return np.full(self.n_assets, 1.0 / self.n_assets, dtype=np.float64)
        return np.zeros(self.n_assets, dtype=np.float64)  # all cash: entry cost is paid

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.episode_length is not None:
            hi = self.last_idx - self.episode_length + 1
            self.t = int(self._rng.integers(self.first_idx, hi + 1))
            self.end_idx = self.t + self.episode_length - 1
        else:
            self.t = self.first_idx
            self.end_idx = self.last_idx
        self.steps_taken = 0
        self.portfolio_value = 1.0
        self.w = self._start_weights()
        self.history: list[dict] = []
        return self._observation(), {"date": self.dates[self.t]}

    def _observation(self) -> dict:
        t = min(self.t, len(self.dates) - 1)
        win = self.returns[t - self.window: t].T * RET_SCALE
        obs = {
            "returns_window": np.clip(win, -10.0, 10.0).astype(np.float32),
            "weights": self.w.astype(np.float32),
        }
        if self.embeddings is not None:
            obs["embeddings"] = self.embeddings[t]
        if self.oracle:
            obs["oracle"] = np.clip(self.returns[t] * RET_SCALE, -10.0, 10.0).astype(np.float32)
        return obs

    def action_to_weights(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape[0] != self.n_assets:
            raise ValueError(f"Expected action of length {self.n_assets}, got {a.shape[0]}")
        logits = self.residual_alpha * np.tanh(a) if self.residual_alpha > 0 else a
        z = np.exp(logits - logits.max())
        return z / z.sum()

    def step(self, action):
        t = self.t
        rebalance = self.steps_taken % self.rebalance_interval == 0
        target = self.action_to_weights(action) if rebalance else self.w.copy()
        traded = float(np.abs(target - self.w).sum())
        cost = self.tc_rate * traded

        r = self.returns[t].astype(np.float64)
        gross = float(target @ r)
        net = gross - cost
        self.portfolio_value *= 1.0 + net

        reward = float(np.log1p(max(net, -0.99)))
        if self.lambda_vol > 0:
            past = self.returns[t - self.window: t] @ target
            reward -= self.lambda_vol * float(np.sqrt(np.mean(np.minimum(past, 0.0) ** 2)))
        reward *= self.reward_scale

        self.history.append({
            "date": self.dates[t],
            "portfolio_value": self.portfolio_value,
            "net_return": net,
            "raw_return": gross,
            "transaction_cost": cost,
            "turnover": 0.5 * traded,
            "weights": target.astype(np.float32),
        })

        growth = 1.0 + gross
        self.w = target * (1.0 + r) / growth if growth > 0 else target
        self.t += 1
        self.steps_taken += 1
        terminated = self.t > self.end_idx
        return self._observation(), reward, terminated, False, {
            "date": self.dates[t], "portfolio_value": self.portfolio_value,
            "turnover": 0.5 * traded, "net_return": net,
        }

    # ------------------------------------------------------------------ logs
    def get_history_df(self) -> pd.DataFrame:
        if not self.history:
            return pd.DataFrame()
        df = pd.DataFrame([{k: v for k, v in h.items() if k != "weights"} for h in self.history])
        return df.set_index("date")

    def get_weights_df(self) -> pd.DataFrame:
        if not self.history:
            return pd.DataFrame(columns=self.tickers)
        return pd.DataFrame([h["weights"] for h in self.history], columns=self.tickers,
                            index=[h["date"] for h in self.history])
