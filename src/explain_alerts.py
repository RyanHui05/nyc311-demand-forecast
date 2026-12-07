"""What drove the early-2026 alerts? Complaint types behind the jump, and the weather at the time.

    python src/explain_alerts.py      -> monitoring/alert_drivers.md
"""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from forecast311 import data  # noqa: E402

raw = pd.read_csv(os.path.join(ROOT, "data", "311_daily_by_type.csv"), parse_dates=["day"], keep_default_na=False)
pairs = raw[["agency", "complaint_type"]].drop_duplicates()
pairs["category"] = [data.category(a, c) for a, c in zip(pairs.agency, pairs.complaint_type)]
raw = raw.merge(pairs, on=["agency", "complaint_type"])

wx = data.load_weather()
L = ["# What drove the alert episodes", ""]


def window(cat, start, end):
    """Types in `cat` with the largest increase over the same calendar window a year earlier."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    ps, pe = s - pd.DateOffset(years=1), e - pd.DateOffset(years=1)
    r = raw[raw.category == cat]
    now = r[(r.day >= s) & (r.day <= e)].groupby("complaint_type").n.sum()
    before = r[(r.day >= ps) & (r.day <= pe)].groupby("complaint_type").n.sum()
    t = pd.DataFrame({"this_year": now, "year_before": before}).fillna(0)
    t["change"] = t.this_year - t.year_before
    return t.sort_values("change", ascending=False).head(5).astype(int)


for cat, s, e in [("Sanitation & environment", "2026-01-15", "2026-03-15"),
                  ("Streets & infrastructure", "2026-01-15", "2026-04-15"),
                  ("Heat & hot water", "2026-01-01", "2026-02-28"),
                  ("Streets & infrastructure", "2026-06-01", "2026-07-31"),
                  ("Public safety & homelessness", "2026-06-01", "2026-07-31"),
                  ("Parks & trees", "2026-05-01", "2026-07-15")]:
    L += [f"## {cat}, {s} to {e} (vs the same dates a year earlier)", "", window(cat, s, e).to_markdown(), ""]

for s, e, label in [("2026-01-01", "2026-03-15", "Jan-mid Mar 2026"), ("2025-01-01", "2025-03-15", "Jan-mid Mar 2025")]:
    w = wx.loc[s:e]
    L.append(f"- Central Park, {label}: snowfall {w.snow.sum() / 10:.0f} cm, days with tmin below -10 C: "
             f"{int((w.tmin < -10).sum())}, coldest tmin {w.tmin.min():.1f} C; days with data {w.tmax.notna().sum()}")
w = wx.loc["2026-01-01":"2026-03-15"]
big = w[w.snow >= 50].snow
L.append("- Days with 5+ cm of snow in 2026: " + (", ".join(f"{d.date()} ({v / 10:.0f} cm)" for d, v in big.items()) or "none"))
for s, e, label in [("2026-06-01", "2026-07-31", "Jun-Jul 2026"), ("2025-06-01", "2025-07-31", "Jun-Jul 2025")]:
    w = wx.loc[s:e]
    L.append(f"- Central Park, {label}: days with tmax 32 C or more: {int((w.tmax >= 32).sum())}, "
             f"rain {w.prcp.sum():.0f} mm, wettest day {w.prcp.max():.0f} mm on {w.prcp.idxmax().date()}")

os.makedirs(os.path.join(ROOT, "monitoring"), exist_ok=True)
open(os.path.join(ROOT, "monitoring", "alert_drivers.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
