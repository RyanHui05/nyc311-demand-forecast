"""Make the next 28-day forecast with the selected model and add it to the forecast log.

    python src/get_data.py            # refresh the data (complete months)
    python src/forecast_next.py       # forecast from the last day in the data
    python src/monitor.py             # score past forecasts as actuals arrive, raise alerts

Steps:
1. Input checks (production.input_checks). If one fails, nothing is forecast unless --force.
2. Fit the model chosen on the 2024-2025 backtest (outputs/selected_model.json) on all data up to the origin.
3. 90% intervals from the last 364 days of observed log residuals (backtest, test year and live forecasts).
4. Append to forecasts/forecast_log.csv.gz and write forecasts/forecast_<origin>.csv plus weekly totals.

On the first run the log is seeded with the 2026 test-year forecasts of the selected model, labelled
source = 'replay': those were made at each Sunday origin with only the data available that day, so they
are what this job would have logged had it run every week of 2026.
"""
import os, sys, json
from datetime import datetime
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from forecast311 import data, features, evaluate, production as P  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
FC = os.path.join(ROOT, "forecasts")
LOG = os.path.join(FC, "forecast_log.csv.gz")
os.makedirs(FC, exist_ok=True)


def read(path):
    return pd.read_csv(path, parse_dates=["origin", "target_date"])


def main(force=False):
    Y = data.load_panel(start="2020-01-01")
    cal = features.calendar_frame(pd.date_range(Y.index[0], Y.index[-1] + pd.Timedelta(days=60)), data.holidays())
    model = json.load(open(os.path.join(OUT, "selected_model.json")))["selected_model"]
    origin = Y.index[-1]
    print(f"data {Y.index[0].date()} .. {origin.date()}; model {model}")

    checks = P.input_checks(Y, data.other_share())
    checks.to_csv(os.path.join(FC, f"input_checks_{origin.date()}.csv"), index=False)
    for r in checks.itertuples():
        print(f"  [{'pass' if r.passed else 'FAIL'}] {r.check}: {r.detail}")
    if not checks.passed.all() and not force:
        raise SystemExit("input checks failed: no forecast made (use --force to override)")

    bt, te = read(os.path.join(OUT, "backtest.csv.gz")), read(os.path.join(OUT, "test_2026.csv.gz"))
    now = datetime.now().isoformat(timespec="seconds")
    if os.path.exists(LOG):
        log = read(LOG)
    else:
        rep = evaluate.rolling_intervals(bt, te, model)
        log = rep.assign(source="replay", made_at=now)[P.LOG_COLS]
        print(f"seeded the log with {rep.origin.nunique()} replayed 2026 origins")

    if (log.origin == origin).any():
        print(f"a forecast from {origin.date()} is already in the log; nothing to do")
        return
    live = P.attach_actuals(log[log.source == "live"], Y)
    history = pd.concat([bt[bt.model == model], te[te.model == model], live], ignore_index=True)
    fc = P.add_intervals(P.forecast(Y, cal, model), history, model)
    fc = fc.assign(source="live", made_at=now)[P.LOG_COLS]
    log = pd.concat([log, fc], ignore_index=True)
    log.to_csv(LOG, index=False)

    path = os.path.join(FC, f"forecast_{origin.date()}.csv")
    fc[["series", "target_date", "h", "forecast", "lo", "hi"]].round(1).to_csv(path, index=False)
    wk = fc.assign(week_ahead=(fc.h - 1) // 7 + 1).groupby(["series", "week_ahead"]).agg(
        first_day=("target_date", "min"), last_day=("target_date", "max"), forecast=("forecast", "sum"))
    wk["forecast"] = wk["forecast"].round(0)
    wk.to_csv(os.path.join(FC, f"forecast_{origin.date()}_weekly.csv"))
    print(f"wrote {path}")
    print(wk.loc["All requests"].to_string())


if __name__ == "__main__":
    main(force="--force" in sys.argv)
