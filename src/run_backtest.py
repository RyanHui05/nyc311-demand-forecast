"""Run the rolling-origin backtest (2024-2025) and the final out-of-sample test (2026).

    python src/run_backtest.py backtest     # origins: Sundays 2024-01-07 .. 2025-11-30 (targets <= 2025-12-28)
    python src/run_backtest.py test         # origins: Sundays from 2025-12-28 while all 28 targets are observed

The test stage first applies the selection rule fixed in forecast311/evaluate.select_model to the
BACKTEST results only and writes outputs/selected_model.json, then runs every model on 2026 so the
selected one can be compared with the rest. The 2026 period is not used for any choice.
Outputs: outputs/backtest.csv.gz, outputs/test_2026.csv.gz, outputs/run_info.json
"""
import os, sys, json, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from forecast311 import data, features, backtest, evaluate  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)
H = 28


def setup():
    Y = data.load_panel(start="2020-01-01")
    cal = features.calendar_frame(pd.date_range(Y.index[0], Y.index[-1] + pd.Timedelta(days=60)), data.holidays())
    wx = data.load_weather()
    return Y, cal, wx


def sundays(start, last_target):
    d = pd.date_range(start, pd.Timestamp(last_target) - pd.Timedelta(days=H), freq="W-SUN")
    return list(d)


def info_update(**kw):
    p = os.path.join(OUT, "run_info.json")
    info = json.load(open(p)) if os.path.exists(p) else {}
    info.update(kw)
    json.dump(info, open(p, "w"), indent=2, default=str)


def main(stage):
    Y, cal, wx = setup()
    print(f"panel {Y.index[0].date()} .. {Y.index[-1].date()}, {len(Y.columns)} series", flush=True)
    t0 = time.time()
    if stage == "backtest":
        origins = sundays("2024-01-07", "2025-12-28")
        res = backtest.run(Y, cal, origins, H=H, weather=wx)
        res.to_csv(os.path.join(OUT, "backtest.csv.gz"), index=False)
        info_update(backtest={"origins": len(origins), "first_origin": origins[0], "last_origin": origins[-1],
                              "data_end": Y.index[-1], "minutes": round((time.time() - t0) / 60, 1)})
    elif stage == "test":
        bt = pd.read_csv(os.path.join(OUT, "backtest.csv.gz"), parse_dates=["origin", "target_date"])
        scales = evaluate.mase_scales(Y, "2021-01-01", "2023-12-31")
        chosen = evaluate.select_model(bt, scales)
        json.dump({"selected_model": chosen, "rule": "lowest mean MASE across series, 2024-2025 backtest, oracle excluded",
                   "ranking": evaluate.model_ranking(bt[~bt.model.isin(evaluate.ORACLE)], scales).round(4).reset_index().to_dict("records")},
                  open(os.path.join(OUT, "selected_model.json"), "w"), indent=2)
        print("selected on the backtest:", chosen, flush=True)
        origins = sundays("2025-12-28", Y.index[-1])
        res = backtest.run(Y, cal, origins, H=H, weather=wx)
        res.to_csv(os.path.join(OUT, "test_2026.csv.gz"), index=False)
        info_update(test={"origins": len(origins), "first_origin": origins[0], "last_origin": origins[-1],
                          "data_end": Y.index[-1], "minutes": round((time.time() - t0) / 60, 1)})
    else:
        raise SystemExit("stage must be backtest or test")
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
