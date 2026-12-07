"""Rolling-origin evaluation: at each origin, every model sees only data up to that day."""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from . import models as M


def run(Y: pd.DataFrame, cal: pd.DataFrame, origin_dates, H=28, weather=None, retrain_every=28,
        include=("snaive_1w", "snaive_4w", "last_year", "ets", "gbm", "gbm_oracle_weather"), verbose=True):
    """Return a long DataFrame: one row per (model, series, origin, h) with forecast and actual."""
    idx = {d: i for i, d in enumerate(Y.index)}
    origins = [idx[pd.Timestamp(d)] for d in origin_dates]
    rows, gbm, gbmw, last_fit = [], None, None, None
    t0 = time.time()
    for n_o, i in enumerate(origins):
        assert i + H < len(Y), "every backtest target must be observed"
        dates = Y.index[i + 1: i + H + 1]
        hs = np.arange(1, H + 1)
        for s in Y.columns:
            y_hist = Y[s].to_numpy(float)[: i + 1]            # data up to and including the origin only
            actual = Y[s].to_numpy(float)[i + 1: i + H + 1]
            fc = {}
            if "snaive_1w" in include:
                fc["snaive_1w"] = M.seasonal_naive(y_hist, H, 1)
            if "snaive_4w" in include:
                fc["snaive_4w"] = M.seasonal_naive(y_hist, H, 4)
            if "last_year" in include:
                fc["last_year"] = M.same_day_last_year(y_hist, H)
            if "ets" in include:
                fc["ets"] = M.ets(y_hist, H)
            for m, f in fc.items():
                rows.append(pd.DataFrame({"model": m, "series": s, "origin": Y.index[i], "h": hs, "target_date": dates,
                                          "forecast": f, "actual": actual}))
        if "gbm" in include or "gbm_oracle_weather" in include:
            if last_fit is None or i - last_fit >= retrain_every:
                if "gbm" in include:
                    gbm = M.GlobalGBM(H).fit(Y, i, cal)
                if "gbm_oracle_weather" in include:
                    gbmw = M.GlobalGBM(H, use_weather=True).fit(Y, i, cal, weather)
                last_fit = i
            for m, mdl, w in [("gbm", gbm, None), ("gbm_oracle_weather", gbmw, weather)]:
                if m in include:
                    p = mdl.predict(Y.iloc[: i + 1], i, cal, w)
                    p["actual"] = [Y.at[d, s] for d, s in zip(p.target_date, p.series)]
                    rows.append(p.assign(model=m)[["model", "series", "origin", "h", "target_date", "forecast", "actual"]])
        if verbose and (n_o % 10 == 0 or n_o == len(origins) - 1):
            print(f"origin {n_o + 1}/{len(origins)} {Y.index[i].date()}  {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(rows, ignore_index=True)
    if "ets" in include and "gbm" in include:
        e = out[out.model == "ets"].set_index(["series", "origin", "h"])
        g = out[out.model == "gbm"].set_index(["series", "origin", "h"])
        ens = g.copy()
        ens["forecast"] = (e["forecast"] + g["forecast"]) / 2
        out = pd.concat([out, ens.reset_index().assign(model="ensemble_ets_gbm")], ignore_index=True)
    return out
