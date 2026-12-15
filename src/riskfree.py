"""
Daily risk-free rate from the 3-month US Treasury bill (FRED series DTB3).

DTB3 is quoted in annualised percent. It is forward-filled onto trading days
(holidays and missing quotes) and converted to a daily compounding rate:
``rf_daily = (1 + y / 100) ** (1 / 252) - 1``.

Source file: data/raw/DTB3.csv
(https://fred.stlouisfed.org/series/DTB3, downloaded for 2014-12 .. 2025-01).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from src import config

DTB3_PATH = os.path.join(config.BASE_DIR, "data", "raw", "DTB3.csv")


def daily_risk_free(dates: list[str]) -> np.ndarray:
    """Daily risk-free returns aligned to ``dates`` (YYYY-MM-DD strings)."""
    raw = pd.read_csv(DTB3_PATH, na_values=["."])
    s = pd.Series(pd.to_numeric(raw["DTB3"], errors="coerce").values,
                  index=pd.to_datetime(raw["observation_date"])).sort_index().ffill()
    idx = pd.to_datetime(pd.Index(dates))
    aligned = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    if aligned.isna().any():
        raise ValueError("Risk-free series does not cover all requested dates.")
    return ((1.0 + aligned.values / 100.0) ** (1.0 / config.TRADING_DAYS) - 1.0).astype(np.float64)
