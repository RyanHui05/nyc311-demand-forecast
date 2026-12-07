"""Tests for the production add-on: forecasting from the last day, intervals, monitoring rules."""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast311 import production as P, features, data  # noqa: E402


def panel(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    wk = 1 + 0.3 * (idx.day_of_week < 5)
    return pd.DataFrame({s: rng.poisson(200 * wk * (1 + k / 10)) for k, s in enumerate(["All requests", "Noise"])},
                        index=idx).astype(float)


def cal_for(Y):
    return features.calendar_frame(pd.date_range(Y.index[0], Y.index[-1] + pd.Timedelta(days=60)), data.holidays())


@pytest.mark.parametrize("model", ["snaive_1w", "last_year", "ets"])
def test_forecast_shape_and_dates(model):
    Y = panel()
    fc = P.forecast(Y, cal_for(Y), model)
    assert len(fc) == 28 * Y.shape[1]
    assert fc.target_date.min() == Y.index[-1] + pd.Timedelta(days=1)
    assert fc.target_date.max() == Y.index[-1] + pd.Timedelta(days=28)
    assert (fc.forecast >= 0).all() and fc.forecast.notna().all()


def test_forecast_ignores_nothing_but_history():
    """Changing data after the origin cannot change the forecast: we forecast from a truncated panel."""
    Y = panel()
    cut = Y.iloc[:800]
    a = P.forecast(cut, cal_for(Y), "snaive_1w")
    Y2 = Y.copy()
    Y2.iloc[800:] = 0
    b = P.forecast(Y2.iloc[:800], cal_for(Y), "snaive_1w")
    pd.testing.assert_frame_equal(a, b)


def test_unsupported_model():
    Y = panel()
    with pytest.raises(ValueError):
        P.forecast(Y, cal_for(Y), "gbm_oracle_weather")


def test_intervals_use_only_observed_residuals():
    Y = panel()
    origin = Y.index[-1]
    hist = []
    for k, o in enumerate(pd.date_range(origin - pd.Timedelta(days=300), periods=40, freq="7D")):
        t = pd.date_range(o + pd.Timedelta(days=1), periods=28)
        hist.append(pd.DataFrame({"model": "m", "series": "Noise", "origin": o, "h": np.arange(1, 29),
                                  "target_date": t, "forecast": 100.0, "actual": 110.0}))
    hist = pd.concat(hist)
    # rows whose target date is after the forecast origin carry a wild residual: it must not be used
    hist.loc[hist.target_date > origin, "actual"] = 10000.0
    fc = pd.DataFrame({"model": "m", "series": "Noise", "origin": origin, "h": np.arange(1, 29),
                       "target_date": pd.date_range(origin + pd.Timedelta(days=1), periods=28), "forecast": 100.0})
    out = P.add_intervals(fc, hist, "m")
    assert np.allclose(out.lo, 110.0, rtol=1e-6) and np.allclose(out.hi, 110.0, rtol=1e-6)


def stats_frame(mase, cov, err, act=1000.0, series="Noise"):
    o = pd.date_range("2026-01-04", periods=len(mase), freq="7D")
    return pd.DataFrame({"origin": o, "series": series, "n_matured": 28, "mase": mase, "coverage": cov,
                         "err_sum": err, "actual_sum": act})


def test_alert_rules():
    n = 12
    s = stats_frame(mase=[0.5] * 10 + [2.0, 0.5], cov=[0.9] * 4 + [0.7] * 8, err=[0.0] * 4 + [150.0] * 8)
    a = P.alerts(s, pd.Series({"Noise": 1.0}))
    assert a.alert_error.tolist() == [False] * 10 + [True, False]
    # rolling coverage over 8: origins 0-7 -> (4*0.9+4*0.7)/8 = 0.80, not below the floor; origin 8 -> 0.775
    assert not a.alert_coverage.iloc[7] and a.alert_coverage.iloc[8]
    # rolling bias over 8: origin 7 -> 4*150/8000 = 7.5%; origin 9 -> 6*150/8000 = 11.25%
    assert not a.alert_bias.iloc[7] and a.alert_bias.iloc[9]
    assert a.coverage_roll.iloc[:7].isna().all()
    assert len(a) == n


def test_alerts_skip_partly_observed_origins():
    s = stats_frame(mase=[0.5, 5.0], cov=[0.9, 0.9], err=[0.0, 0.0])
    s.loc[1, "n_matured"] = 10
    a = P.alerts(s, pd.Series({"Noise": 1.0}))
    assert len(a) == 1 and not a.alert_error.any()


def test_origin_stats_and_actuals():
    Y = panel()
    o = Y.index[-10]
    log = pd.DataFrame({"model": "m", "series": "Noise", "origin": o, "h": np.arange(1, 29),
                        "target_date": pd.date_range(o + pd.Timedelta(days=1), periods=28),
                        "forecast": 1.0, "lo": 0.0, "hi": 1e9})
    d = P.attach_actuals(log, Y)
    assert d.actual.notna().sum() == 9            # only 9 target days are in the data so far
    st = P.origin_stats(d, pd.Series({"Noise": 1.0}))
    assert st.n_matured.iloc[0] == 9 and st.coverage.iloc[0] == 1.0


def test_input_checks_flag_partial_day():
    Y = panel()
    Y.iloc[-1] = Y.iloc[-1] * 0.3
    share = pd.Series(0.05, index=Y.index)
    c = P.input_checks(Y, share).set_index("check").passed
    assert not c["last day complete"] and c["no missing days"] and c["category mapping stable"]
    share.iloc[-28:] = 0.10
    assert not P.input_checks(Y, share).set_index("check").passed["category mapping stable"]
