"""Monitor the forecast log: score past forecasts against the actuals that have arrived, and raise alerts.

    python src/monitor.py

Alert rules (forecast311/production.py, fixed before any monitoring output was looked at):
- error:    an origin's MASE (28 days) above the 95th percentile of that series' backtest MASE (2024-2025)
- coverage: the last 8 origins' 90% intervals covered fewer than 80% of actual days
- bias:     the last 8 origins' forecasts summed more than 10% above or below the actuals
Input checks run on the latest data as well (complete last day, no missing days, category rules stable).

Writes monitoring/alerts.csv, monitoring/report.md, monitoring/fig_monitor.png
"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from forecast311 import data, evaluate, production as P, plotstyle as PS  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
MON = os.path.join(ROOT, "monitoring")
os.makedirs(MON, exist_ok=True)
PS.apply()


def episodes(a: pd.DataFrame, flag: str):
    """Runs of consecutive flagged origins per series: (series, first origin, last origin, n origins)."""
    out = []
    for s, g in a.groupby("series", sort=False):
        g = g.sort_values("origin")
        run = (g[flag] != g[flag].shift()).cumsum()
        for _, r in g[g[flag]].groupby(run[g[flag]]):
            out.append((s, r.origin.min().date(), r.origin.max().date(), len(r)))
    return pd.DataFrame(out, columns=["series", "from_origin", "to_origin", "origins"])


def main():
    Y = data.load_panel(start="2020-01-01")
    model = json.load(open(os.path.join(OUT, "selected_model.json")))["selected_model"]
    log = pd.read_csv(os.path.join(ROOT, "forecasts", "forecast_log.csv.gz"), parse_dates=["origin", "target_date"])
    bt = pd.read_csv(os.path.join(OUT, "backtest.csv.gz"), parse_dates=["origin", "target_date"])
    scales = evaluate.mase_scales(Y, "2021-01-01", "2023-12-31")

    d = P.attach_actuals(log[log.model == model], Y)
    stats = P.origin_stats(d, scales)
    limits = P.error_thresholds(bt, model, scales)
    a = P.alerts(stats, limits)
    a.to_csv(os.path.join(MON, "alerts.csv"), index=False)
    checks = P.input_checks(Y, data.other_share())

    pending = d[d.actual.isna()]
    n_full = a.origin.nunique()
    order = [s for s in data.SERIES if s in a.series.unique()]

    # ---- figure: per-origin MASE against the alert line, one panel per series
    fig, axes = plt.subplots(3, 3, figsize=(13, 8.5), sharex=True)
    for ax, s in zip(axes.flat, order):
        g = a[a.series == s]
        ax.plot(g.origin, g.mase, color=PS.BLUE, lw=1.6)
        ax.axhline(limits[s], color=PS.REF, lw=1, ls="--")
        hit = g[g.alert_error]
        ax.scatter(hit.origin, hit.mase, s=36, color=PS.ORANGE, zorder=3, edgecolor="white", linewidth=1.5)
        ax.set_title(s)
        ax.set_ylim(bottom=0)
        for lab in ax.get_xticklabels():
            lab.set_rotation(0)
    axes[0, 0].set_ylabel("MASE, 28 days")
    fig.suptitle(f"Forecast error per weekly origin ({model}); dashed = alert line (backtest 95th percentile); "
                 f"orange = alert", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(os.path.join(MON, "fig_monitor.png"))

    # ---- report
    latest = a[a.origin == a.origin.max()].set_index("series").loc[order]
    L = [f"# Forecast monitoring report", "",
         f"Model: `{model}`. Data through **{Y.index[-1].date()}**. Forecast log: {log.origin.nunique()} origins "
         f"({(log.source == 'replay').groupby(log.origin).first().sum()} replayed 2026 test origins, "
         f"{(log.source == 'live').groupby(log.origin).first().sum()} live). {n_full} origins are fully observed "
         f"and judged; {pending.origin.nunique()} still have days to come.", "",
         "## Input checks on the latest data", "", "| Check | Result | Detail |", "|---|---|---|"]
    L += [f"| {r.check} | {'pass' if r.passed else '**FAIL**'} | {r.detail} |" for r in checks.itertuples()]
    L += ["", f"## Latest fully observed origin: {a.origin.max().date()}", "",
          "| Series | MASE | Alert line | Coverage, last 8 | Bias, last 8 | Alerts |", "|---|---:|---:|---:|---:|---|"]
    for s, r in latest.iterrows():
        flags = [n for n, f in [("error", r.alert_error), ("coverage", r.alert_coverage), ("bias", r.alert_bias)] if f]
        cov = "" if np.isnan(r.coverage_roll) else f"{r.coverage_roll:.0%}"
        bias = "" if np.isnan(r.bias_roll) else f"{r.bias_roll:+.1%}"
        L.append(f"| {s} | {r.mase:.2f} | {r.mase_limit:.2f} | {cov} | {bias} | {', '.join(flags) or 'none'} |")
    L += ["", "## Alert episodes (consecutive weekly origins)", ""]
    for flag, name in [("alert_error", "Error above the backtest's 95th percentile"),
                       ("alert_coverage", "Interval coverage below 80% over 8 origins"),
                       ("alert_bias", "Bias beyond ±10% over 8 origins")]:
        e = episodes(a, flag)
        L += [f"**{name}:** {len(e)} episode(s), {int(a[flag].sum())} flagged origin-series out of {len(a)}.", ""]
        if len(e):
            L += ["| Series | From origin | To origin | Origins |", "|---|---|---|---:|"]
            L += [f"| {r.series} | {r.from_origin} | {r.to_origin} | {r.origins} |" for r in e.itertuples()]
            L.append("")
    L += ["![monitor](fig_monitor.png)", "",
          "Rules: `forecast311/production.py` (COVERAGE_FLOOR, BIAS_LIMIT, ERROR_PCTL, ROLL). "
          "An alert asks for a look, not an automatic retrain: check the input data first, then whether a known "
          "event (storm, heat wave, policy change) explains it."]
    open(os.path.join(MON, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()
