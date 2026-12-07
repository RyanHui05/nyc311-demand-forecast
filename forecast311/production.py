"""Production side of the forecast: make the next 28-day forecast, keep a forecast log, and monitor it.

The forecast log (forecasts/forecast_log.csv.gz) holds one row per (origin, series, h) with the point
forecast, the 90% interval and where the row came from. Monitoring joins it with the actual counts as
they arrive and raises alerts on three things: error above its usual range, intervals that stopped
covering, and a persistent bias. Thresholds come from the 2024-2025 backtest only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import models as M
from . import evaluate

LOG_COLS = ["model", "series", "origin", "h", "target_date", "forecast", "lo", "hi", "source", "made_at"]
SUPPORTED = ("snaive_1w", "snaive_4w", "last_year", "ets", "gbm", "ensemble_ets_gbm")

# Fixed rules, written down before any monitoring output was looked at.
COVERAGE_FLOOR = 0.80        # nominal 0.90: alert when the last 8 origins' coverage falls below 0.80
BIAS_LIMIT = 0.10            # alert when the last 8 origins' forecasts are off by more than 10% in one direction
ERROR_PCTL = 0.95            # alert when an origin's MASE is above the backtest's 95th percentile for that series
ROLL = 8                     # origins in the rolling window (8 weekly origins = about 2 months)


# ----------------------------------------------------------------------------- forecasting
def forecast(Y: pd.DataFrame, cal: pd.DataFrame, model: str, H: int = 28) -> pd.DataFrame:
    """Point forecasts for h=1..H from the last day of Y, using only Y. Columns as a backtest frame, no actual."""
    if model not in SUPPORTED:
        raise ValueError(f"model {model!r} not supported in production; choose from {SUPPORTED}")
    i = len(Y) - 1
    origin = Y.index[i]
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=H, freq="D")
    hs = np.arange(1, H + 1)
    need_ets = model in ("ets", "ensemble_ets_gbm")
    need_gbm = model in ("gbm", "ensemble_ets_gbm")
    gbm_fc = None
    if need_gbm:
        g = M.GlobalGBM(H).fit(Y, i, cal)
        gbm_fc = g.predict(Y, i, cal).set_index(["series", "h"])["forecast"]
    rows = []
    for s in Y.columns:
        y = Y[s].to_numpy(float)
        if model == "snaive_1w":
            f = M.seasonal_naive(y, H, 1)
        elif model == "snaive_4w":
            f = M.seasonal_naive(y, H, 4)
        elif model == "last_year":
            f = M.same_day_last_year(y, H)
        else:
            e = M.ets(y, H) if need_ets else None
            gf = gbm_fc.loc[s].reindex(hs).to_numpy() if need_gbm else None
            f = e if model == "ets" else gf if model == "gbm" else (e + gf) / 2
        rows.append(pd.DataFrame({"model": model, "series": s, "origin": origin, "h": hs,
                                  "target_date": dates, "forecast": f}))
    return pd.concat(rows, ignore_index=True)


def add_intervals(fc: pd.DataFrame, history: pd.DataFrame, model: str, level=0.90) -> pd.DataFrame:
    """90% intervals from the last 364 days of past log residuals whose target date is already observed."""
    t = fc.assign(actual=np.nan)
    out = evaluate.rolling_intervals(history, t, model, level=level)
    return out.drop(columns=["actual", "bucket", "q_lo", "q_hi"], errors="ignore")


# ----------------------------------------------------------------------------- monitoring
def attach_actuals(log: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    """Add the actual count for every log row whose target date is already in Y (others stay NaN)."""
    long = Y.stack().rename("actual").rename_axis(["target_date", "series"]).reset_index()
    d = log.drop(columns=["actual"], errors="ignore").merge(long, on=["target_date", "series"], how="left")
    return d


def origin_stats(d: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """Per (origin, series), over the forecasts that have matured: MASE, coverage, signed error and actual sum."""
    m = d[d.actual.notna()].copy()
    m["sae"] = (m.actual - m.forecast).abs() / m.series.map(scales)
    m["inside"] = ((m.actual >= m.lo) & (m.actual <= m.hi)).astype(float)
    m["err"] = m.forecast - m.actual
    g = m.groupby(["origin", "series"])
    out = pd.DataFrame({"n_matured": g.size(), "mase": g.sae.mean(), "coverage": g.inside.mean(),
                        "err_sum": g.err.sum(), "actual_sum": g.actual.sum()}).reset_index()
    return out


def error_thresholds(backtest: pd.DataFrame, model: str, scales: pd.Series) -> pd.Series:
    """Per series: the ERROR_PCTL quantile of per-origin MASE in the backtest (all 28 horizons)."""
    b = backtest[backtest.model == model].copy()
    b["sae"] = (b.actual - b.forecast).abs() / b.series.map(scales)
    per = b.groupby(["series", "origin"]).sae.mean()
    return per.groupby(level=0).quantile(ERROR_PCTL).rename("mase_limit")


def alerts(stats: pd.DataFrame, limits: pd.Series) -> pd.DataFrame:
    """One row per (origin, series) with rolling statistics and the three alert flags.

    Only fully matured origins (28 of 28 horizons observed) are judged, so a half-observed forecast
    window never triggers an alert on its own."""
    s = stats[stats.n_matured == stats.n_matured.max()].sort_values(["series", "origin"]).copy()
    s["mase_limit"] = s.series.map(limits)
    roll = s.groupby("series", group_keys=False)
    s["coverage_roll"] = roll.coverage.transform(lambda x: x.rolling(ROLL, min_periods=ROLL).mean())
    s["bias_roll"] = (roll.err_sum.transform(lambda x: x.rolling(ROLL, min_periods=ROLL).sum())
                      / roll.actual_sum.transform(lambda x: x.rolling(ROLL, min_periods=ROLL).sum()))
    s["alert_error"] = s.mase > s.mase_limit
    s["alert_coverage"] = s.coverage_roll < COVERAGE_FLOOR
    s["alert_bias"] = s.bias_roll.abs() > BIAS_LIMIT
    return s.reset_index(drop=True)


def input_checks(Y: pd.DataFrame, other_share: pd.Series) -> pd.DataFrame:
    """Checks on the incoming data before a forecast is made.

    - completeness: the last day's total vs the median of the same weekday over the previous 8 weeks
    - gaps: calendar days with no requests at all
    - mapping drift: share of requests in the catch-all 'Other' category, last 28 days vs the year before
      (a jump means new agencies or complaint types the category rules don't know)
    """
    tot = Y["All requests"]
    last = tot.index[-1]
    same_wd = tot[(tot.index < last) & (tot.index.day_of_week == last.day_of_week)].iloc[-8:]
    ratio = tot.iloc[-1] / same_wd.median()
    zero_days = int((tot == 0).sum())
    recent = other_share.iloc[-28:].mean()
    before = other_share.iloc[-28 - 364:-28].mean()
    rows = [
        ("last day complete", f"{tot.iloc[-1]:,.0f} requests on {last.date()} = {ratio:.0%} of the usual "
                              f"{last.day_name()}", ratio >= 0.70),
        ("no missing days", f"{zero_days} days with zero requests", zero_days == 0),
        ("category mapping stable", f"catch-all 'Other' share {recent:.1%} in the last 28 days vs {before:.1%} "
                                    f"in the year before", abs(recent - before) <= 0.02),
    ]
    return pd.DataFrame(rows, columns=["check", "detail", "passed"])
