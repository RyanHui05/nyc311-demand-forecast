"""Scoring, model selection and prediction intervals for backtest results.

A results frame has one row per (model, series, origin, h) with columns forecast and actual
(see backtest.run).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics

ORACLE = ("gbm_oracle_weather",)          # uses the target day's actual weather: a ceiling, never selectable
BUCKETS = [(1, 7, "days 1-7"), (8, 14, "days 8-14"), (15, 28, "days 15-28")]


def mase_scales(Y: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Per series: in-sample mean |y_t - y_{t-7}| over [start, end] (the one-week seasonal-naive error)."""
    d = (Y - Y.shift(7)).abs().loc[start:end]
    return d.mean()


def score(df: pd.DataFrame, scales: pd.Series, by=("model", "series")) -> pd.DataFrame:
    """MAE, MASE, WAPE and bias for every group in `by`."""
    by = list(by)
    d = df.assign(abs_err=(df.actual - df.forecast).abs(), err=df.forecast - df.actual,
                  scaled=(df.actual - df.forecast).abs() / df.series.map(scales))
    g = d.groupby(by)
    out = pd.DataFrame({"n": g.size(), "mae": g.abs_err.mean(),
                        "wape": g.abs_err.sum() / g.actual.sum(), "bias": g.err.sum() / g.actual.sum()})
    # MASE is defined per series; for a group mixing series it is the mean of the per-row scaled errors
    out["mase"] = g.scaled.mean()
    return out.reset_index()[by + ["n", "mae", "mase", "wape", "bias"]]


def model_ranking(df: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """Mean MASE across series (every series counts equally), plus mean WAPE. Lower is better."""
    s = score(df, scales)
    out = s.groupby("model").agg(mean_mase=("mase", "mean"), mean_wape=("wape", "mean"),
                                 worst_series_mase=("mase", "max")).sort_values("mean_mase")
    return out


def select_model(df: pd.DataFrame, scales: pd.Series) -> str:
    """The pre-registered rule: lowest mean MASE over all series and horizons, oracle models excluded."""
    r = model_ranking(df[~df.model.isin(ORACLE)], scales)
    return str(r.index[0])


def per_origin_loss(df: pd.DataFrame, model: str, scales: pd.Series) -> pd.Series:
    """Mean scaled absolute error per origin (averaged over series and horizons): the series for a DM test."""
    d = df[df.model == model].copy()
    d["sae"] = (d.actual - d.forecast).abs() / d.series.map(scales)
    return d.groupby("origin").sae.mean()


def bucket_of(h):
    h = np.asarray(h)
    out = np.empty(len(h), dtype=object)
    for lo, hi, name in BUCKETS:
        out[(h >= lo) & (h <= hi)] = name
    return out


def log_residuals(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["bucket"] = bucket_of(d.h)
    d["lres"] = np.log1p(d.actual) - np.log1p(d.forecast)
    return d


def interval_table(df: pd.DataFrame, model: str, level=0.90) -> pd.DataFrame:
    """Empirical quantiles of log residuals per (series, horizon bucket), from a past results frame."""
    a = (1 - level) / 2
    d = log_residuals(df[df.model == model])
    q = d.groupby(["series", "bucket"]).lres.quantile([a, 1 - a]).unstack()
    q.columns = ["q_lo", "q_hi"]
    return q.reset_index()


def apply_intervals(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["bucket"] = bucket_of(d.h)
    d = d.merge(table, on=["series", "bucket"], how="left")
    d["lo"] = (np.expm1(np.log1p(d.forecast) + d.q_lo)).clip(lower=0)
    d["hi"] = np.expm1(np.log1p(d.forecast) + d.q_hi)
    return d


def rolling_intervals(history: pd.DataFrame, target: pd.DataFrame, model: str, level=0.90, window_days=364):
    """Recalibrated intervals: for each origin in `target`, use residuals of `model` from `history` (and from
    earlier rows of `target`) whose TARGET DATE was already observed at that origin and falls within the last
    `window_days`. Nothing from after the origin is used."""
    a = (1 - level) / 2
    pool = log_residuals(pd.concat([history[history.model == model], target[target.model == model]]))
    out = []
    t = target[target.model == model]
    for o, g in t.groupby("origin"):
        past = pool[(pool.target_date <= o) & (pool.target_date > o - pd.Timedelta(days=window_days))]
        q = past.groupby(["series", "bucket"]).lres.quantile([a, 1 - a]).unstack()
        q.columns = ["q_lo", "q_hi"]
        out.append(apply_intervals(g, q.reset_index()))
    return pd.concat(out, ignore_index=True)


def weekly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Sum the daily forecasts into forecast weeks (h 1-7 = week 1, ..., 22-28 = week 4) per model/series/origin."""
    d = df.copy()
    d["week_ahead"] = (d.h - 1) // 7 + 1
    return d.groupby(["model", "series", "origin", "week_ahead"], as_index=False)[["forecast", "actual"]].sum()
