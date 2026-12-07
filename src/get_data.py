"""Download the inputs for the 311 demand forecast.

1. NYC 311 daily request counts by agency and complaint type, 2020-01-01 to the end of the last complete month,
   aggregated on the server with SoQL: one small query per calendar month, cached in
   data/monthly/<yyyy-mm>.csv, each checked against the API's own count(*) for that month.
   Source: NYC Open Data, '311 Service Requests from 2020 to Present' (erm2-nwe9).
   (The dataset id erm2-nwe9 now starts on 2020-01-01; 2010-2019 sit in a separate dataset.)
2. Daily weather at Central Park (station USW00094728) from NOAA GHCN-Daily (public, no key).

Outputs: data/311_daily_by_type.csv, data/central_park_weather.csv
Re-running skips months already saved. Months in data/monthly that are not complete months are not combined.
"""
import os, sys, csv, json, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
M = os.path.join(D, "monthly")
os.makedirs(M, exist_ok=True)
UA = {"User-Agent": "resume-project-data-download"}
API = "https://data.cityofnewyork.us/resource/erm2-nwe9.json?"


def get(url, timeout=300, tries=10):
    for t in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        except Exception as e:
            print("retry", t, repr(e)[:90], flush=True)
            time.sleep(min(15 * (t + 1), 120))
    raise RuntimeError("failed: " + url)


def month_starts(first=date(2020, 1, 1)):
    """Complete calendar months only, up to the month before the current one. The current month is
    left out: its counts are still changing (late-loaded requests), so its two checks can disagree."""
    this_month = date.today().replace(day=1)
    d = first
    while d < this_month:
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        yield d, nxt
        d = nxt


def fetch_month(start, end):
    path = os.path.join(M, start.strftime("%Y-%m") + ".csv")
    if os.path.exists(path):
        return start, "cached"
    where = f"created_date >= '{start}T00:00:00' AND created_date < '{end}T00:00:00'"
    q = {"$select": "date_trunc_ymd(created_date) AS day, agency, complaint_type, count(*) AS n",
         "$where": where, "$group": "day, agency, complaint_type", "$limit": "50000"}
    data = json.loads(get(API + urllib.parse.urlencode(q)))
    total = int(json.loads(get(API + urllib.parse.urlencode({"$select": "count(*)", "$where": where})))[0]["count"])
    got = sum(int(r["n"]) for r in data)
    assert len(data) < 50000, ("row limit", start)
    if got != total:
        raise RuntimeError(f"{start}: grouped sum {got} != API count {total}")
    tmp = path + ".part"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["day", "agency", "complaint_type", "n"])
        for r in data:
            w.writerow([r["day"][:10], r.get("agency", ""), r.get("complaint_type", ""), int(r["n"])])
    os.replace(tmp, path)
    return start, f"groups={len(data)} requests={got} (matches API count)"


# ---- weather first (small, independent) -----------------------------------------------------
wx = get("https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/USW00094728.csv")
open(os.path.join(D, "central_park_weather.csv"), "wb").write(wx)
print("weather bytes", len(wx), flush=True)

# ---- 311 monthly aggregates -----------------------------------------------------------------
failed = []
with ThreadPoolExecutor(1) as ex:      # one at a time: the row-level download shares the API
    months = list(month_starts())
    if "--reverse" in sys.argv:          # a second copy can work from the newest month back; files are written atomically
        months.reverse()
    futs = {ex.submit(fetch_month, s, e): s for s, e in months}
    for f in futs:
        try:
            s, msg = f.result()
            print(s.strftime("%Y-%m"), msg, flush=True)
        except Exception as e:
            failed.append(futs[f])
            print(futs[f].strftime("%Y-%m"), "FAILED", repr(e)[:120], flush=True)

if failed:
    raise SystemExit(f"{len(failed)} months failed; re-run to fill them in.")

out = os.path.join(D, "311_daily_by_type.csv")
n = 0
with open(out, "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo)
    w.writerow(["day", "agency", "complaint_type", "n"])
    wanted = {s.strftime("%Y-%m") + ".csv" for s, _ in months}
    for name in sorted(os.listdir(M)):
        if name in wanted:
            with open(os.path.join(M, name), encoding="utf-8") as fi:
                r = csv.reader(fi)
                next(r)
                for row in r:
                    w.writerow(row)
                    n += 1
print("wrote", out, "rows", n)
