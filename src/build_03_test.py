"""Build + execute notebooks/03_test_2026_and_intervals.ipynb (reads outputs/test_2026.csv.gz and backtest.csv.gz)"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 3. Final test on 2026, prediction intervals, and what it means for staffing

The model was **chosen on the 2024-2025 backtest only** (`outputs/selected_model.json`, written before the 2026
forecasts were run). This notebook checks that choice on forecasts issued every Sunday from 28 Dec 2025,
whose targets start on 29 Dec 2025: days no model or decision had seen.

It then adds **prediction intervals** (a point forecast alone cannot tell a planner how much slack to keep) and
checks whether they cover as often as they claim, and translates daily errors into **weekly totals**, the
unit a staffing plan uses.
""")
nb.code("""
import sys, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from forecast311 import data, evaluate as E, metrics as MT, plotstyle as PS
from IPython.display import display
PS.apply()
pd.options.display.float_format = '{:,.3f}'.format
Y = data.load_panel(start='2020-01-01')
sel = json.load(open('../outputs/selected_model.json'))
chosen = sel['selected_model']
bt = pd.read_csv('../outputs/backtest.csv.gz', parse_dates=['origin', 'target_date'])
te = pd.read_csv('../outputs/test_2026.csv.gz', parse_dates=['origin', 'target_date'])
scales = E.mase_scales(Y, '2021-01-01', '2023-12-31')
assert te.target_date.min() > bt.target_date.max(), 'test targets must come after every backtest target'
print(f'selected on the backtest: {chosen}  (rule: {sel["rule"]})')
print(f'2026 test: {te.origin.nunique()} origins, {te.origin.min().date()} to {te.origin.max().date()}; targets to {te.target_date.max().date()}')
""")

nb.md("## 3.1 Did the choice hold up on 2026?")
nb.code("""
r26 = E.model_ranking(te, scales)
r_bt = pd.DataFrame(sel['ranking']).set_index('model')
both = r26[['mean_mase', 'mean_wape']].join(r_bt[['mean_mase']].rename(columns={'mean_mase': 'backtest mean_mase'}))
display(both)
la = E.per_origin_loss(te, chosen, scales)
dm = []
for m in [m for m in r26.index if m != chosen]:
    r = MT.diebold_mariano(la, E.per_origin_loss(te, m, scales).loc[la.index], lag=4)
    dm.append({'vs': m, 'DM statistic': r['dm_stat'], 'p-value': r['p_value']})
dm = pd.DataFrame(dm); display(dm)
sc26 = E.score(te, scales)
display(sc26.pivot(index='series', columns='model', values='mase').loc[data.SERIES][list(r26.index)].round(3))
""")

nb.md("""
## 3.2 Prediction intervals

**Method.** For the selected model, take the log errors, log(1 + actual) − log(1 + forecast). Group them by
series and horizon bucket (days 1-7, 8-14, 15-28), and use their 5th and 95th percentiles to make a 90%
interval around each new forecast.

* **Fixed:** percentiles from the 2024-2025 backtest, frozen.
* **Rolling:** percentiles re-estimated at every origin from the last 364 days of errors that were already
  observable at that origin. This lets the intervals widen or narrow as conditions change.

An interval that claims 90% should contain the actual value about 90% of the time.
""")
nb.code("""
fixed = E.apply_intervals(te[te.model == chosen], E.interval_table(bt, chosen, 0.90))
rolling = E.rolling_intervals(bt, te, chosen, 0.90)
def cov(df):
    return pd.Series({'coverage': MT.coverage(df.actual, df.lo, df.hi),
                      'median width (% of forecast)': 100 * ((df.hi - df.lo) / df.forecast.clip(lower=1)).median()})
ci = pd.DataFrame({'fixed (backtest)': cov(fixed), 'rolling 364 days': cov(rolling)}).T
display(ci)
cs = pd.DataFrame({'fixed': fixed.groupby('series').apply(lambda g: MT.coverage(g.actual, g.lo, g.hi), include_groups=False),
                   'rolling': rolling.groupby('series').apply(lambda g: MT.coverage(g.actual, g.lo, g.hi), include_groups=False)}).loc[data.SERIES]
cb = pd.DataFrame({'fixed': fixed.groupby('bucket').apply(lambda g: MT.coverage(g.actual, g.lo, g.hi), include_groups=False),
                   'rolling': rolling.groupby('bucket').apply(lambda g: MT.coverage(g.actual, g.lo, g.hi), include_groups=False)})
display((100 * cs).round(1).rename(columns=lambda c: c + ' coverage %'))
display((100 * cb).round(1).rename(columns=lambda c: c + ' coverage %'))
""")
nb.code("""
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(cs))
ax.scatter(100 * cs['fixed'], x, color=PS.ORANGE, s=40, label='fixed (backtest errors)', zorder=3)
ax.scatter(100 * cs['rolling'], x, color=PS.BLUE, s=40, label='rolling (last 364 days)', zorder=3)
for i in x:
    ax.plot([100 * cs['fixed'].iloc[i], 100 * cs['rolling'].iloc[i]], [i, i], color=PS.AXIS, lw=1.5, zorder=2)
ax.axvline(90, color=PS.REF, lw=0.8)
ax.annotate('target 90%', (90, -0.9), xytext=(4, 0), textcoords='offset points', fontsize=8.5, color=PS.INK2)
ax.set_yticks(x); ax.set_yticklabels(cs.index); ax.invert_yaxis()
ax.set_xlabel('share of 2026 actuals inside the 90% interval (%)')
ax.set_title('Do the intervals cover as often as they claim?'); ax.legend(loc='lower left')
plt.tight_layout(); plt.savefig('../outputs/fig_coverage.png'); plt.show()
""")

nb.md("## 3.3 A forecast with its interval")
nb.code("""
o = rolling.origin.sort_values().unique()[min(8, rolling.origin.nunique() - 1)]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, s in zip(axes, ['All requests', 'Noise']):
    f = rolling[(rolling.series == s) & (rolling.origin == o)].sort_values('h')
    hist = Y[s].loc[o - pd.Timedelta(days=41):o]
    ax.fill_between(f.target_date, f.lo, f.hi, color=PS.BLUE, alpha=0.15, lw=0, label='90% interval')
    ax.plot(f.target_date, f.forecast, color=PS.BLUE, lw=2, label='forecast')
    ax.plot(hist.index, hist, color=PS.INK2, lw=1.4, label='observed')
    ax.plot(f.target_date, f.actual, color=PS.INK2, lw=1.4, alpha=0.45)
    ax.axvline(o, color=PS.REF, lw=0.8)
    ax.set_title(f'{s}: forecast from {pd.Timestamp(o).date()}'); ax.set_ylim(0, None)
axes[0].legend(loc='upper left')
plt.tight_layout(); plt.savefig('../outputs/fig_fan.png'); plt.show()
""")

nb.md("""
## 3.4 Weekly totals: the planning view

Staffing is usually set per week. Summing daily forecasts into weeks (week 1 = days 1-7 after the Sunday
origin, ... week 4 = days 22-28) cancels some daily noise. Absolute percentage error of the weekly total,
2026 test, selected model vs last-week baseline.
""")
nb.code("""
wk = E.weekly_totals(te[te.model.isin([chosen, 'snaive_1w'])])
wk['ape'] = 100 * (wk.forecast - wk.actual).abs() / wk.actual
tbl = wk.pivot_table(index='series', columns=['model', 'week_ahead'], values='ape', aggfunc='median').loc[data.SERIES]
display(tbl.round(1))
w1 = wk[wk.week_ahead == 1].pivot_table(index='series', columns='model', values='ape', aggfunc='median').loc[data.SERIES]
w4 = wk[wk.week_ahead == 4].pivot_table(index='series', columns='model', values='ape', aggfunc='median').loc[data.SERIES]
""")

nb.md("## 3.5 Summary (numbers computed above)")
nb.code("""
pooled = te.groupby('model').apply(lambda g: MT.wape(g.actual, g.forecast), include_groups=False)
summary = {
    'selected': chosen,
    'rank_in_2026_by_mean_mase': int(list(r26.index).index(chosen) + 1),
    'mean_mase_2026': {m: round(v, 4) for m, v in r26.mean_mase.items()},
    'pooled_wape_2026': pooled.round(4).to_dict(),
    'dm_2026': dm.round(4).to_dict('records'),
    'coverage_90': {'fixed': round(ci.loc['fixed (backtest)', 'coverage'], 4), 'rolling': round(ci.loc['rolling 364 days', 'coverage'], 4)},
    'coverage_by_series': (100 * cs).round(1).to_dict(),
    'weekly_ape_median_week1': w1.round(1).to_dict(), 'weekly_ape_median_week4': w4.round(1).to_dict(),
    'test_origins': int(te.origin.nunique()), 'test_first_origin': str(te.origin.min().date()), 'test_last_target': str(te.target_date.max().date()),
}
json.dump(summary, open('../outputs/test_summary.json', 'w'), indent=2)
print(f"{chosen}: rank {summary['rank_in_2026_by_mean_mase']} of {len(r26)} in 2026 by mean MASE ({r26.loc[chosen, 'mean_mase']:.3f}); "
      f"pooled WAPE {100 * pooled[chosen]:.1f}% vs snaive_1w {100 * pooled['snaive_1w']:.1f}%")
print(f"90% intervals: fixed covered {100 * summary['coverage_90']['fixed']:.1f}%, rolling covered {100 * summary['coverage_90']['rolling']:.1f}%")
print(f"Weekly total, 1 week ahead, median abs % error (all requests): {w1.loc['All requests', chosen]:.1f}% vs {w1.loc['All requests', 'snaive_1w']:.1f}% for last week's value")
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "03_test_2026_and_intervals.ipynb"), timeout=1800)
