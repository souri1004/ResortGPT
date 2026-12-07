"""Forecast models: a global LightGBM quantile model and three baselines.

* ``seasonal_naive`` - same weekday last year.
* ``pickup``         - classic hotel revenue-management pace model: on-the-books today plus the
                       pickup observed at the same lead time last year.
* ``prophet``        - per-resort Prophet on daily occupancy with regional holidays
                       (statsmodels Holt-Winters if Prophet is unavailable).
* ``lightgbm``       - one model across all resorts, one booster per quantile (P10/P50/P90).
"""

from __future__ import annotations

import logging
import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from resortgpt.common.logging import get_logger

log = get_logger(__name__)


def qname(q: float) -> str:
    return f"p{round(q * 100):02d}"


class QuantileGBM:
    """One LightGBM booster per quantile; predictions are sorted so P10 <= P50 <= P90."""

    def __init__(self, quantiles: list[float], params: dict[str, Any], seed: int = 42,
                 clip: tuple[float, float] | None = None):
        self.quantiles = quantiles
        self.params = params
        self.seed = seed
        self.clip = clip
        self.models: dict[float, lgb.LGBMRegressor] = {}
        self.features: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> QuantileGBM:
        self.features = list(X.columns)
        for q in self.quantiles:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=self.seed,
                                  **self.params)
            m.fit(X, y)
            self.models[q] = m
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        pred = np.column_stack([self.models[q].predict(X[self.features]) for q in self.quantiles])
        pred = np.sort(pred, axis=1)  # fix rare quantile crossing
        if self.clip is not None:
            pred = np.clip(pred, *self.clip)
        return pd.DataFrame(pred, columns=[qname(q) for q in self.quantiles], index=X.index)

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """TreeSHAP values of the median model (LightGBM's exact built-in implementation)."""
        contrib = self.models[0.5].booster_.predict(X[self.features], pred_contrib=True)
        return pd.DataFrame(contrib, columns=[*self.features, "bias"], index=X.index)

    def save(self, directory) -> list:
        paths = []
        for q, m in self.models.items():
            p = directory / f"lgbm_{qname(q)}.txt"
            m.booster_.save_model(str(p))
            paths.append(p)
        return paths


# ------------------------------------------------------------------------------------ baselines
def seasonal_naive(df: pd.DataFrame, target: str = "occ") -> np.ndarray:
    """Same weekday last year; falls back to the trailing 28-day level."""
    if target == "occ":
        return df["ly_occ"].fillna(df["recent_occ"]).clip(0, 1).to_numpy()
    fallback = df["recent_occ"] * df["recent_adr"]
    return df["ly_revpar"].fillna(fallback).clip(lower=0).to_numpy()


def pickup(df: pd.DataFrame, target: str = "occ") -> np.ndarray:
    """On the books now + last year's pickup at the same lead time."""
    if target == "occ":
        est = df["otb_occ"] + df["ly_pickup_occ"]
        return est.fillna(df["otb_occ"]).clip(0, 1).to_numpy()
    est = df["otb_revpar"] + df["ly_pickup_revpar"]
    return est.fillna(df["otb_revpar"]).clip(lower=0).to_numpy()


def _quiet_prophet() -> None:
    for name in ("cmdstanpy", "prophet", "prophet.plot"):
        logging.getLogger(name).setLevel(logging.ERROR)
        logging.getLogger(name).propagate = False


def prophet_forecast(history: pd.DataFrame, holidays: pd.DataFrame, future: pd.DatetimeIndex,
                     ) -> tuple[np.ndarray, str]:
    """Fit one series (columns ds, y) and predict ``future``. Returns (yhat, engine)."""
    try:
        from prophet import Prophet

        _quiet_prophet()
        m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                    holidays=holidays if len(holidays) else None, uncertainty_samples=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(history)
        return m.predict(pd.DataFrame({"ds": future}))["yhat"].to_numpy(), "prophet"
    except ImportError:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        s = history.set_index("ds")["y"].asfreq("D").interpolate().bfill()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(s, trend="add", seasonal="add", seasonal_periods=7).fit()
        return fit.forecast(len(future)).to_numpy(), "holt_winters"


def prophet_holidays(calendar: pd.DataFrame, region: str) -> pd.DataFrame:
    c = calendar[(calendar["region"] == region) & calendar["holiday_name"].notna()]
    return pd.DataFrame({"holiday": c["holiday_name"], "ds": pd.to_datetime(c["date"]),
                         "lower_window": 0, "upper_window": 0})
