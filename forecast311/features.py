"""Direct multi-horizon features for a forecast issued at an origin date.

Convention: the origin index i is the LAST OBSERVED day; the forecast for horizon h targets day j = i + h.
Every feature is a function of y[0..i] and of the calendar only (known in advance). Only the
'oracle weather' columns use information from the target day, and they are kept separate and named
as such. tests/test_forecast311.py checks the no-look-ahead property by changing future values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOLIDAY_WINDOW = 3


def _rolling_mean(y, w):
    c = np.concatenate([[0.0], np.cumsum(y)])
    out = np.full(len(y), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out                                          # out[i] = mean(y[i-w+1 .. i])


def calendar_frame(dates: pd.DatetimeIndex, holidays: pd.DatetimeIndex) -> pd.DataFrame:
    hol = pd.DatetimeIndex(holidays)
    doy = np.asarray(dates.day_of_year)
    cal = pd.DataFrame(index=dates)
    cal["dow"] = dates.day_of_week
    cal["month"] = dates.month
    cal["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    cal["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    # signed distance (days) to the nearest federal holiday, clipped to +/- HOLIDAY_WINDOW
    hv = hol.values.astype("datetime64[D]").astype(np.int64)
    dv = dates.values.astype("datetime64[D]").astype(np.int64)
    k = np.searchsorted(hv, dv)
    prev = hv[np.clip(k - 1, 0, len(hv) - 1)]
    nxt = hv[np.clip(k, 0, len(hv) - 1)]
    d_prev, d_next = dv - prev, dv - nxt                 # >= 0 and <= 0
    dist = np.where(np.abs(d_prev) <= np.abs(d_next), d_prev, d_next)
    cal["holiday_dist"] = np.clip(dist, -HOLIDAY_WINDOW - 1, HOLIDAY_WINDOW + 1)
    cal["is_holiday"] = (dist == 0).astype(int)
    # Christmas Eve to New Year's Eve behaves differently from ordinary weeks
    cal["year_end"] = ((dates.month == 12) & (dates.day >= 24)).astype(int)
    return cal


def build_rows(Y: pd.DataFrame, origins_idx, horizons, cal: pd.DataFrame, weather: pd.DataFrame | None = None):
    """Feature rows for every (series, origin, horizon). Returns (X DataFrame, y_log_ratio array, meta DataFrame).

    The target is log1p(y[j]) - log1p(level28[i]): demand relative to the last four weeks' level,
    which puts every series on the same scale so one global model can learn from all of them.
    """
    origins_idx = np.asarray(origins_idx)
    H = np.asarray(horizons)
    T = len(Y)
    # `cal` must start on Y's first day and extend past the end of Y (calendar is known in advance)
    assert cal.index[0] == Y.index[0] and len(cal) >= T + H.max(), "calendar must cover the forecast window"
    all_dates = cal.index
    out_X, out_y, out_meta = [], [], []
    for s_code, s in enumerate(Y.columns):
        y = Y[s].to_numpy(float)
        lvl7, lvl28 = _rolling_mean(y, 7), _rolling_mean(y, 28)
        oi, hh = np.repeat(origins_idx, len(H)), np.tile(H, len(origins_idx))
        j = oi + hh
        ok = (oi - 364 - 27 >= 0) & (j - 367 >= 0)
        oi, hh, j = oi[ok], hh[ok], j[ok]
        base = np.log1p(lvl28[oi])
        k0 = 7 * np.ceil(hh / 7).astype(int)              # lag to the most recent observed same weekday
        sw = np.stack([y[j - k0 - 7 * m] for m in range(4)])  # last 4 observed same weekdays
        feats = {
            "series": np.full(len(oi), s_code),
            "h": hh,
            "lvl7_rel": np.log1p(lvl7[oi]) - base,
            "sw1_rel": np.log1p(sw[0]) - base,
            "sw4_rel": np.log1p(sw.mean(0)) - base,
            "sw_dev_rel": np.log1p(sw[0]) - np.log1p(sw.mean(0)),
            "yoy_target_rel": np.log1p(y[j - 364]) - base,
            "yoy_target7_rel": np.log1p(lvl7[j - 361]) - base,      # mean of y[j-367 .. j-361], centred a year before the target
            "yoy_growth": base - np.log1p(lvl28[oi - 364]),
            "log_level": base,
        }
        X = pd.DataFrame(feats)
        c = cal.iloc[j].reset_index(drop=True)
        X = pd.concat([X, c], axis=1)
        if weather is not None:
            w = weather.reindex(all_dates[j]).reset_index(drop=True)
            X = pd.concat([X, w.add_prefix("oracle_")], axis=1)
        yv = np.where(j < T, np.log1p(np.take(y, np.minimum(j, T - 1))) - base, np.nan)
        out_X.append(X)
        out_y.append(yv)
        out_meta.append(pd.DataFrame({"series": s, "origin": Y.index[oi], "h": hh, "target_date": all_dates[j],
                                      "actual": np.where(j < T, np.take(y, np.minimum(j, T - 1)), np.nan), "base": base}))
    return pd.concat(out_X, ignore_index=True), np.concatenate(out_y), pd.concat(out_meta, ignore_index=True)
