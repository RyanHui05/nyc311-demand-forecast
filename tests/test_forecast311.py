"""Tests for the forecasting package. Run from the project folder: python -m pytest -q tests"""
import os, sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forecast311 import data, features, metrics, models  # noqa: E402


def synthetic(T=900, n_series=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-01", periods=T, freq="D")
    week = np.array([1.0, 1.1, 1.05, 1.0, 0.95, 0.7, 0.6])
    cols = {}
    for s in range(n_series):
        level = 100 * (s + 1) * (1 + 0.0003 * np.arange(T)) * (1 + 0.2 * np.sin(2 * np.pi * np.arange(T) / 365.25))
        cols[f"s{s}"] = rng.poisson(level * week[idx.day_of_week]).astype(float)
    Y = pd.DataFrame(cols, index=idx)
    cal = features.calendar_frame(pd.date_range(idx[0], periods=T + 60, freq="D"), data.holidays())
    return Y, cal


# ------------------------------------------------------------------------------ look-ahead
def test_features_do_not_use_data_after_the_origin():
    Y, cal = synthetic()
    origin = 700
    X1, _, _ = features.build_rows(Y, [origin], np.arange(1, 29), cal)
    Y2 = Y.copy()
    Y2.iloc[origin + 1:] = 1e6                               # wreck everything after the origin
    X2, _, _ = features.build_rows(Y2, [origin], np.arange(1, 29), cal)
    pd.testing.assert_frame_equal(X1, X2)


def test_features_do_change_when_the_past_changes():
    """Guards the test above against passing trivially."""
    Y, cal = synthetic()
    origin = 700
    X1, _, _ = features.build_rows(Y, [origin], np.arange(1, 29), cal)
    Y2 = Y.copy()
    Y2.iloc[origin - 3] *= 2
    X2, _, _ = features.build_rows(Y2, [origin], np.arange(1, 29), cal)
    assert not X1.equals(X2)


def test_gbm_training_ignores_data_after_cutoff():
    Y, cal = synthetic()
    cutoff = 760
    small = {"max_iter": 30}
    m1 = models.GlobalGBM(28, params=small).fit(Y, cutoff, cal)
    Y2 = Y.copy()
    Y2.iloc[cutoff + 1:] = 1e6
    m2 = models.GlobalGBM(28, params=small).fit(Y2, cutoff, cal)
    p1 = m1.predict(Y.iloc[:cutoff + 1], cutoff, cal)
    p2 = m2.predict(Y2.iloc[:cutoff + 1], cutoff, cal)
    np.testing.assert_allclose(p1.forecast, p2.forecast)


def test_target_is_the_day_h_after_the_origin():
    Y, cal = synthetic()
    _, yv, meta = features.build_rows(Y, [500], np.arange(1, 29), cal)
    assert (meta.target_date - meta.origin == pd.to_timedelta(meta.h, unit="D")).all()
    s0 = meta.series == "s0"
    np.testing.assert_allclose(meta.loc[s0, "actual"], Y["s0"].iloc[501:529].to_numpy())
    np.testing.assert_allclose(yv[s0.to_numpy()], np.log1p(meta.loc[s0, "actual"]) - meta.loc[s0, "base"])


# ------------------------------------------------------------------------------ baselines
def test_seasonal_naive_is_exact_on_a_pure_weekly_pattern():
    week = np.array([5.0, 7, 9, 11, 13, 3, 1])
    y = np.tile(week, 20)
    for H in (1, 7, 28):
        f = models.seasonal_naive(y, H, weeks=1)
        np.testing.assert_allclose(f, np.tile(week, 10)[len(y) % 7: len(y) % 7 + H])
        np.testing.assert_allclose(models.seasonal_naive(y, H, weeks=4), f)


def test_same_day_last_year_uses_the_weekday_364_days_back():
    y = np.arange(800, dtype=float)
    f = models.same_day_last_year(y, 3)
    n = 799
    growth = y[n - 27:n + 1].mean() / y[n - 364 - 27:n - 364 + 1].mean()
    np.testing.assert_allclose(f, y[n + np.arange(1, 4) - 364] * growth)


# ------------------------------------------------------------------------------ metrics
def test_metrics_on_known_values():
    y, f = np.array([10.0, 20, 30]), np.array([12.0, 18, 33])
    assert metrics.mae(y, f) == pytest.approx(7 / 3)
    assert metrics.wape(y, f) == pytest.approx(7 / 60)
    assert metrics.bias(y, f) == pytest.approx(3 / 60)
    assert metrics.mase(y, f, scale=7 / 3) == pytest.approx(1.0)
    assert metrics.coverage(y, y - 1, y + 1) == 1.0
    assert metrics.coverage(y, y + 1, y + 2) == 0.0


def test_diebold_mariano_sign_and_power():
    rng = np.random.default_rng(1)
    a = rng.gamma(2, 1, 200)
    b = a + 0.5 + rng.normal(0, 0.2, 200)                  # b is clearly worse
    r = metrics.diebold_mariano(a, b)
    assert r["dm_stat"] < 0 and r["p_value"] < 1e-6
    r2 = metrics.diebold_mariano(b, a)
    assert r2["dm_stat"] == pytest.approx(-r["dm_stat"])


def test_diebold_mariano_holds_size_under_the_null():
    rng = np.random.default_rng(2)
    rejections = 0
    for _ in range(400):
        e = rng.normal(size=(120, 2))
        rejections += metrics.diebold_mariano(np.abs(e[:, 0]), np.abs(e[:, 1]))["p_value"] < 0.05
    assert 0.02 < rejections / 400 < 0.09


# ------------------------------------------------------------------------------ intervals
def _fake_results(origins, err):
    rows = []
    for o in origins:
        for h in range(1, 29):
            rows.append({"model": "m", "series": "s0", "origin": o, "h": h, "target_date": o + pd.Timedelta(days=h),
                         "forecast": 100.0, "actual": 100.0 * err})
    return pd.DataFrame(rows)


def test_rolling_intervals_only_use_residuals_observed_by_the_origin():
    from forecast311 import evaluate
    hist = _fake_results(pd.date_range("2024-01-07", periods=52, freq="W-SUN"), 1.0)     # perfect past forecasts
    future = _fake_results(pd.date_range("2025-01-05", periods=10, freq="W-SUN"), 3.0)   # large future errors
    out = evaluate.rolling_intervals(hist, future, "m")
    first = out[out.origin == out.origin.min()]
    # at the first future origin only the (perfect) history is observable, so the interval has zero width
    assert (first.hi - first.lo).abs().max() < 1e-9


def test_interval_table_quantiles():
    from forecast311 import evaluate
    df = _fake_results(pd.date_range("2024-01-07", periods=20, freq="W-SUN"), 1.0)
    z = np.random.default_rng(3).normal(0, 0.2, len(df))
    df["actual"] = np.expm1(np.log1p(df["forecast"]) + z)            # log residuals are exactly z
    t = evaluate.interval_table(df, "m", level=0.8)
    assert set(t.bucket) == {"days 1-7", "days 8-14", "days 15-28"}
    assert (t.q_lo < 0).all() and (t.q_hi > 0).all()
    one = t[t.bucket == "days 15-28"].iloc[0]
    zb = z[df.h.between(15, 28).to_numpy()]
    assert one.q_lo == pytest.approx(np.quantile(zb, 0.1)) and one.q_hi == pytest.approx(np.quantile(zb, 0.9))


# ------------------------------------------------------------------------------ calendar
def test_calendar_marks_federal_holidays():
    cal = features.calendar_frame(pd.date_range("2024-06-25", "2024-12-31"), data.holidays())
    assert cal.loc["2024-07-04", "is_holiday"] == 1
    assert cal.loc["2024-11-28", "is_holiday"] == 1          # Thanksgiving
    assert cal.loc["2024-07-05", "holiday_dist"] == 1
    assert cal.loc["2024-07-02", "holiday_dist"] == -2
    assert cal.loc["2024-12-26", "year_end"] == 1 and cal.loc["2024-12-20", "year_end"] == 0


# ------------------------------------------------------------------------------ category mapping
CASES = [("NYPD", "Noise - Residential", "Noise"), ("DEP", "Noise", "Noise"),
         ("HPD", "HEAT/HOT WATER", "Heat & hot water"), ("HPD", "PLUMBING", "Housing conditions"),
         ("NYPD", "Illegal Parking", "Vehicles & parking"), ("TLC", "For Hire Vehicle Complaint", "Vehicles & parking"),
         ("DOT", "Street Condition", "Streets & infrastructure"), ("DEP", "Water System", "Streets & infrastructure"),
         ("DEP", "Sewer", "Streets & infrastructure"), ("DEP", "Air Quality", "Sanitation & environment"),
         ("DSNY", "Dirty Condition", "Sanitation & environment"), ("DOB", "Elevator", "Buildings & construction"),
         ("DOHMH", "Rodent", "Health & food safety"), ("DPR", "New Tree Request", "Parks & trees"),
         ("NYPD", "Encampment", "Public safety & homelessness"), ("DCWP", "Consumer Complaint", "Other")]


@pytest.mark.parametrize("agency,ctype,expected", CASES)
def test_category_rules(agency, ctype, expected):
    assert data.category(agency, ctype) == expected


def test_category_mapping_matches_the_sql_project():
    """If the SQL project's PostgreSQL database is running, every (agency, type) pair it knows must map the same way."""
    psycopg = pytest.importorskip("psycopg")
    try:
        con = psycopg.connect(os.environ.get("NYC311_DSN", "host=localhost port=5433 user=analyst dbname=nyc311"), connect_timeout=3)
    except Exception:
        pytest.skip("SQL project database not running")
    rows = con.execute("SELECT agency, complaint_type, category FROM dim_complaint_type").fetchall()
    bad = [(a, c, cat, data.category(a, c)) for a, c, cat in rows if data.category(a, c) != cat]
    assert not bad, bad[:10]
