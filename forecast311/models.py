"""Forecasting models. Each takes the history up to and including the origin and returns forecasts for h=1..H."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import build_rows


# ----------------------------------------------------------------------------- baselines
def seasonal_naive(y_hist: np.ndarray, H: int, weeks: int = 1) -> np.ndarray:
    """weeks=1: repeat the last observed week. weeks=4: average of the last 4 observed same weekdays."""
    h = np.arange(1, H + 1)
    k0 = 7 * np.ceil(h / 7).astype(int)
    n = len(y_hist) - 1
    return np.mean([y_hist[n + h - k0 - 7 * m] for m in range(weeks)], axis=0)


def same_day_last_year(y_hist: np.ndarray, H: int) -> np.ndarray:
    """Same weekday 52 weeks earlier, rescaled by the change in the last 28 days' level vs a year before."""
    n = len(y_hist) - 1
    h = np.arange(1, H + 1)
    growth = y_hist[n - 27: n + 1].mean() / max(y_hist[n - 364 - 27: n - 364 + 1].mean(), 1e-9)
    return y_hist[n + h - 364] * growth


# ----------------------------------------------------------------------------- exponential smoothing
def ets(y_hist: np.ndarray, H: int, fit_days: int = 730) -> np.ndarray:
    """Holt-Winters on log1p(y): additive damped trend + additive weekly seasonality, fit on the last two years."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    z = np.log1p(y_hist[-fit_days:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ExponentialSmoothing(z, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                                 initialization_method="estimated").fit(optimized=True)
    return np.expm1(m.forecast(H)).clip(min=0)


# ----------------------------------------------------------------------------- global gradient boosting
GBM_PARAMS = dict(max_depth=6, learning_rate=0.05, max_iter=400, min_samples_leaf=100, l2_regularization=1.0,
                  categorical_features=None, random_state=0)
FEATURE_EXCLUDE = ["log_level"]


class GlobalGBM:
    """One gradient-boosted model across all series and horizons (direct strategy).

    Trained on every past origin whose 28-day target window is fully observed by the training cut-off,
    so it never sees anything after the forecast origin.
    """

    def __init__(self, H=28, use_weather=False, params=None):
        self.H, self.use_weather = H, use_weather
        self.params = {**GBM_PARAMS, **(params or {})}
        self.model = None
        self.cols = None

    def _X(self, X):
        return X.drop(columns=[c for c in FEATURE_EXCLUDE if c in X.columns])

    def fit(self, Y: pd.DataFrame, cutoff_idx: int, cal, weather=None, first_origin_idx=391, stride=1):
        origins = np.arange(first_origin_idx, cutoff_idx - self.H + 1, stride)
        X, y, _ = build_rows(Y, origins, np.arange(1, self.H + 1), cal, weather if self.use_weather else None)
        X = self._X(X)
        keep = np.isfinite(y)
        cat_mask = [c in ("series", "dow", "month") for c in X.columns]
        params = {**self.params, "categorical_features": cat_mask}
        self.model = HistGradientBoostingRegressor(**params).fit(X[keep], y[keep])
        self.cols = list(X.columns)
        return self

    def predict(self, Y: pd.DataFrame, origin_idx: int, cal, weather=None) -> pd.DataFrame:
        """Forecast h=1..H from `origin_idx`; pass Y truncated at the origin (Y.iloc[:origin_idx+1])."""
        X, _, meta = build_rows(Y, [origin_idx], np.arange(1, self.H + 1), cal, weather if self.use_weather else None)
        pred = self.model.predict(self._X(X)[self.cols])
        meta["forecast"] = np.expm1(meta["base"].to_numpy() + pred).clip(min=0)
        return meta.drop(columns=["actual"])
