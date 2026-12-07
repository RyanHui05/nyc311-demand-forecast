"""Load and shape the data."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

SERIES = ["All requests", "Noise", "Heat & hot water", "Housing conditions", "Vehicles & parking",
          "Streets & infrastructure", "Sanitation & environment", "Public safety & homelessness", "Parks & trees"]

_VEHICLE_TYPES = {"Illegal Parking", "Blocked Driveway", "Abandoned Vehicle", "Derelict Vehicles", "Abandoned Bike",
                  "Broken Parking Meter", "Municipal Parking Facility", "Bike/Roller/Skate Chronic", "E-Scooter", "Traffic"}


def category(agency: str, complaint_type: str) -> str:
    """Same rules as the SQL project (sql-dashboard/sql/01_models.sql, dim_complaint_type)."""
    # mirrors initcap(lower(trim(complaint_type))) in Postgres: capitalise after any non-letter
    ct = str(complaint_type).strip().lower().title() if complaint_type else ""
    if ct.lower().startswith("noise"):
        return "Noise"
    if ct == "Heat/Hot Water":
        return "Heat & hot water"
    if agency == "HPD":
        return "Housing conditions"
    if agency == "TLC" or ct in _VEHICLE_TYPES:
        return "Vehicles & parking"
    if agency == "DOT" or (agency == "DEP" and ("water" in ct.lower() or "sewer" in ct.lower() or ct in ("Green Infrastructure", "Plant"))):
        return "Streets & infrastructure"
    if agency in ("DSNY", "DEP"):
        return "Sanitation & environment"
    if agency == "DOB":
        return "Buildings & construction"
    if agency == "DOHMH":
        return "Health & food safety"
    if agency == "DPR":
        return "Parks & trees"
    if agency in ("NYPD", "DHS"):
        return "Public safety & homelessness"
    return "Other"


def load_panel(path=None, start="2020-01-01") -> pd.DataFrame:
    """Daily counts: index = date, one column per series in SERIES (missing days filled with 0)."""
    path = path or os.path.join(DATA, "311_daily_by_type.csv")
    raw = pd.read_csv(path, parse_dates=["day"], keep_default_na=False)
    pairs = raw[["agency", "complaint_type"]].drop_duplicates()
    pairs["category"] = [category(a, c) for a, c in zip(pairs.agency, pairs.complaint_type)]
    raw = raw.merge(pairs, on=["agency", "complaint_type"])
    wide = raw.pivot_table(index="day", columns="category", values="n", aggfunc="sum").fillna(0)
    wide["All requests"] = raw.groupby("day")["n"].sum()
    idx = pd.date_range(max(pd.Timestamp(start), wide.index.min()), wide.index.max(), freq="D")
    return wide.reindex(idx).fillna(0)[SERIES].astype(float)


def other_share(path=None, start="2020-01-01") -> pd.Series:
    """Daily share of requests that fall in the catch-all 'Other' category (a check on the category rules)."""
    path = path or os.path.join(DATA, "311_daily_by_type.csv")
    raw = pd.read_csv(path, parse_dates=["day"], keep_default_na=False)
    pairs = raw[["agency", "complaint_type"]].drop_duplicates()
    pairs["is_other"] = [category(a, c) == "Other" for a, c in zip(pairs.agency, pairs.complaint_type)]
    raw = raw.merge(pairs, on=["agency", "complaint_type"])
    tot = raw.groupby("day")["n"].sum()
    oth = raw[raw.is_other].groupby("day")["n"].sum().reindex(tot.index, fill_value=0)
    s = (oth / tot).loc[start:]
    return s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"))


def holidays(start="2019-01-01", end="2027-12-31") -> pd.DatetimeIndex:
    """US federal holidays (observed dates)."""
    return USFederalHolidayCalendar().holidays(start=start, end=end)


def load_weather(path=None) -> pd.DataFrame:
    """Central Park daily weather from GHCN-Daily: tmax/tmin in deg C, prcp/snow in mm."""
    path = path or os.path.join(DATA, "central_park_weather.csv")
    w = pd.read_csv(path, parse_dates=["DATE"], usecols=lambda c: c in ("DATE", "TMAX", "TMIN", "PRCP", "SNOW"), low_memory=False)
    w = w.set_index("DATE").sort_index()
    out = pd.DataFrame(index=w.index)
    out["tmax"] = w["TMAX"] / 10.0
    out["tmin"] = w["TMIN"] / 10.0
    out["prcp"] = w["PRCP"] / 10.0
    out["snow"] = w["SNOW"]
    return out
