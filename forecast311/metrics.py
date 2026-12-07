"""Forecast accuracy metrics and a Diebold-Mariano test."""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def mae(y, f):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def wape(y, f):
    """Weighted absolute percentage error = sum|error| / sum(actual). Robust to small days, easy to explain."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / y.sum())


def bias(y, f):
    """Signed: + means the forecast is too high on average (share of actual volume)."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float((f - y).sum() / y.sum())


def mase(y, f, scale):
    """MAE scaled by the in-sample MAE of a one-week seasonal-naive forecast; < 1 beats that benchmark."""
    return mae(y, f) / scale


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def diebold_mariano(loss_a, loss_b, lag=None):
    """Test of equal predictive accuracy for two loss series aligned in time (e.g. per-origin mean |error|).

    d_t = loss_a - loss_b; the variance of mean(d) uses a Newey-West (HAC) estimator because forecast
    errors from overlapping horizons are autocorrelated. Negative statistic = model a is more accurate.
    """
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = len(d)
    lag = lag if lag is not None else int(np.floor(n ** (1 / 3)))
    dc = d - d.mean()
    gamma0 = np.dot(dc, dc) / n
    v = gamma0 + 2 * sum((1 - k / (lag + 1)) * np.dot(dc[k:], dc[:-k]) / n for k in range(1, lag + 1))
    stat = d.mean() / np.sqrt(v / n)
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(2 * st.t.sf(abs(stat), n - 1))}
