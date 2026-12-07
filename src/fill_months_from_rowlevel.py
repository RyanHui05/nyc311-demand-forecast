"""Speed-up only: build data/monthly/<yyyy-mm>.csv for whole years from the SQL project's row-level download.

The SQL project (../sql-dashboard) downloads every 2023 and 2024 request from the same NYC Open Data
dataset in weekly windows, each checked against the API's count(*). Counting those rows per day, agency
and complaint type gives exactly what get_data.py would ask the API for, without loading the API again.
get_data.py skips months that already exist, and can rebuild these months from the API if they are deleted.

    python src/fill_months_from_rowlevel.py ../sql-dashboard/data/raw 2024 2023
"""
import os, sys, glob, csv
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "data", "monthly")
os.makedirs(M, exist_ok=True)
raw_dir = os.path.abspath(sys.argv[1])

for year in sys.argv[2:]:
    ydir = os.path.join(raw_dir, year)
    counts = pd.read_csv(os.path.join(ydir, "_counts.tsv"), sep="\t", header=None, names=["week", "api_count", "lines"])
    counts = counts.drop_duplicates("week", keep="last")
    files = sorted(glob.glob(os.path.join(ydir, "week_*.csv")))
    weeks = {os.path.basename(f)[5:15] for f in files}
    assert len(files) == len(counts) and weeks == set(counts.week), f"{year}: weekly download incomplete"
    parts, total = [], 0
    for f in files:
        d = pd.read_csv(f, usecols=["created_date", "agency", "complaint_type"], dtype=str, keep_default_na=False)
        api = int(counts.loc[counts.week == os.path.basename(f)[5:15], "api_count"].iloc[0])
        assert len(d) == api, (f, len(d), api)
        total += len(d)
        d["day"] = d.created_date.str[:10]
        parts.append(d.groupby(["day", "agency", "complaint_type"]).size().rename("n").reset_index())
    agg = pd.concat(parts).groupby(["day", "agency", "complaint_type"], as_index=False).n.sum()
    assert agg.day.str[:4].eq(year).all(), "rows outside the year"
    assert agg.n.sum() == total
    for mon, g in agg.groupby(agg.day.str[:7]):
        g.sort_values(["day", "agency", "complaint_type"]).to_csv(os.path.join(M, mon + ".csv"), index=False,
                                                                 quoting=csv.QUOTE_MINIMAL)
    print(year, f"{total:,} requests from {len(files)} validated weekly files -> {agg.day.str[:7].nunique()} monthly files")
