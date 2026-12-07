"""Build + execute notebooks/02_backtest.ipynb (reads outputs/backtest.csv.gz from src/run_backtest.py backtest)"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 2. Rolling-origin backtest, 2024-2025

**Set-up.** Every Sunday from 7 Jan 2024 to 30 Nov 2025, each model forecasts the next 28 days for all nine
series using only data up to that Sunday (`src/run_backtest.py`; the no-look-ahead property is unit-tested in
`tests/`). That is 100 forecast origins × 9 series × 28 horizons per model.

| Model | What it does |
|---|---|
| `snaive_1w` | same weekday last week |
| `snaive_4w` | mean of the last four same weekdays |
| `last_year` | same weekday 52 weeks earlier, scaled by the change in the last 28 days vs a year before |
| `ets` | Holt-Winters exponential smoothing on log counts: damped trend + weekly seasonality, refit at every origin |
| `gbm` | one gradient-boosted model for all series and horizons (direct strategy), retrained every 4 weeks |
| `ensemble_ets_gbm` | average of `ets` and `gbm` |
| `gbm_oracle_weather` | `gbm` plus the target day's *actual* weather: not usable in practice; it sets a ceiling on what weather data could add |

**Metrics.** MASE = mean absolute error divided by the in-sample error of the one-week seasonal-naive forecast
over 2021-2023 (below 1 beats that benchmark). WAPE = total absolute error / total requests. Every series counts
equally in the mean MASE, which is the pre-registered rule used to pick the model for the 2026 test.
""")
nb.code("""
import sys, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from forecast311 import data, evaluate as E, metrics as MT, plotstyle as PS
from IPython.display import display
PS.apply()
pd.options.display.float_format = '{:,.3f}'.format
Y = data.load_panel(start='2020-01-01')
bt = pd.read_csv('../outputs/backtest.csv.gz', parse_dates=['origin', 'target_date'])
scales = E.mase_scales(Y, '2021-01-01', '2023-12-31')
print(f"{bt.origin.nunique()} origins, {bt.origin.min().date()} to {bt.origin.max().date()}; "
      f"targets {bt.target_date.min().date()} to {bt.target_date.max().date()}; {bt.model.nunique()} models; {len(bt):,} forecasts")
""")

nb.md("## 2.1 Which model is most accurate?")
nb.code("""
rank = E.model_ranking(bt, scales)
display(rank)
chosen = E.select_model(bt, scales)
print('Selected for the 2026 test by the pre-registered rule (oracle excluded):', chosen)
""")
nb.code("""
sc = E.score(bt, scales)
mase_tbl = sc.pivot(index='series', columns='model', values='mase').loc[data.SERIES]
order = list(rank.index)
display(mase_tbl[order].style.format('{:.3f}').highlight_min(axis=1, subset=[m for m in order if m not in E.ORACLE], props='font-weight: bold'))
wape_tbl = sc.pivot(index='series', columns='model', values='wape').loc[data.SERIES]
display((100 * wape_tbl[order]).round(1).rename(columns=lambda c: c + ' WAPE %'))
""")

nb.md("""
## 2.2 Is the difference real? (Diebold-Mariano tests)

Per-origin mean scaled absolute error of the selected model vs each alternative. Forecasts from consecutive
Sundays overlap (28-day windows), so the test uses a Newey-West variance with 4 lags. A negative statistic
means the selected model is more accurate.
""")
nb.code("""
la = E.per_origin_loss(bt, chosen, scales)
dm = []
for m in [m for m in order if m != chosen]:
    r = MT.diebold_mariano(la, E.per_origin_loss(bt, m, scales).loc[la.index], lag=4)
    dm.append({'selected': chosen, 'vs': m, 'mean loss difference': r['mean_diff'], 'DM statistic': r['dm_stat'], 'p-value': r['p_value']})
dm = pd.DataFrame(dm)
display(dm)
""")

nb.md("## 2.3 Accuracy by horizon")
nb.code("""
hz = bt.groupby(['model', 'h']).apply(lambda g: MT.wape(g.actual, g.forecast), include_groups=False).unstack(0)
show = [m for m in ['snaive_1w', 'snaive_4w', 'ets', chosen] if m in hz.columns]
show = list(dict.fromkeys(show))
cols = [PS.GREY, PS.ORANGE, PS.AQUA, PS.BLUE]
fig, ax = plt.subplots(figsize=(8, 3.6))
ends = sorted(((100 * hz[m].iloc[-1], m) for m in show))
label_y, last = {}, -1e9
for y, m in ends:                      # spread end labels so they never overlap (at least 1.1 points apart)
    label_y[m] = max(y, last + 1.1)
    last = label_y[m]
for m, c in zip(show, cols):
    ax.plot(hz.index, 100 * hz[m], color=c, lw=2.5 if m == chosen else 1.6, label=m)
    ax.annotate(m, (hz.index[-1], label_y[m]), xytext=(4, 0), textcoords='offset points', va='center', fontsize=8.5, color=PS.INK2)
ax.set_xlabel('days ahead'); ax.set_ylabel('WAPE (%), all series pooled'); ax.set_ylim(0, None)
ax.set_title('Error grows with the horizon; the gap between models is largest in weeks 2-4')
ax.legend(loc='upper left'); ax.set_xlim(1, 31)
plt.tight_layout(); plt.savefig('../outputs/fig_horizon.png'); plt.show()
display((100 * hz.loc[[1, 7, 14, 21, 28], order]).round(1))
""")

nb.md("""
## 2.4 How much would weather help?

`gbm_oracle_weather` is given the actual temperature, rain and snow on each target day. Real weather forecasts
are worse than this, especially beyond a week, so the gain below is an upper bound.
""")
nb.code("""
if 'gbm_oracle_weather' in sc.model.values:
    g = sc[sc.model.isin(['gbm', 'gbm_oracle_weather'])].pivot(index='series', columns='model', values='mase').loc[data.SERIES]
    g['change in MASE (%)'] = 100 * (g['gbm_oracle_weather'] / g['gbm'] - 1)
    display(g)
    lw = E.per_origin_loss(bt, 'gbm_oracle_weather', scales); lg = E.per_origin_loss(bt, 'gbm', scales)
    print('DM test, oracle weather vs gbm:', {k: round(v, 4) for k, v in MT.diebold_mariano(lw, lg.loc[lw.index], lag=4).items()})
""")

nb.md("""
## 2.5 Where does the selected model go wrong?

Error analysis on the selected model: bias by series, error by weekday and around holidays, and the
largest misses.
""")
nb.code("""
d = bt[bt.model == chosen].copy()
d['err'] = d.forecast - d.actual
d['abs_scaled'] = d.err.abs() / d.series.map(scales)
hol = data.holidays()
from forecast311.features import calendar_frame
cal = calendar_frame(pd.DatetimeIndex(sorted(d.target_date.unique())), hol)
d = d.join(cal[['holiday_dist', 'is_holiday', 'year_end']], on='target_date')
print('Bias by series (+ = forecast too high, share of actual volume):')
display(sc[sc.model == chosen].set_index('series').loc[data.SERIES, ['bias', 'wape']].mul(100).round(1).rename(columns=lambda c: c + ' %'))
by = pd.DataFrame({
    'holiday': d[d.is_holiday == 1].abs_scaled.mean(),
    'day before/after a holiday': d[d.holiday_dist.abs() == 1].abs_scaled.mean(),
    '24-31 December': d[d.year_end == 1].abs_scaled.mean(),
    'all other days': d[(d.holiday_dist.abs() > 1) & (d.year_end == 0)].abs_scaled.mean()}, index=['mean scaled abs error']).T
display(by)
""")
nb.code("""
worst = (d.assign(pct_err=100 * d.err / d.actual.clip(lower=1))
          .sort_values('abs_scaled', ascending=False)
          .drop_duplicates(['series', 'target_date'])
          .head(12)[['series', 'target_date', 'origin', 'h', 'actual', 'forecast', 'pct_err']])
display(worst)
""")

nb.md("""
## 2.6 One forecast, drawn

The selected model's forecast from a single origin, against what happened, for the two series with the
strongest seasonality.
""")
nb.code("""
o = pd.Timestamp('2025-01-05') if pd.Timestamp('2025-01-05') in set(bt.origin) else bt.origin.sort_values().unique()[52]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for ax, s in zip(axes, ['Heat & hot water', 'All requests']):
    hist = Y[s].loc[o - pd.Timedelta(days=41):o]
    f = bt[(bt.model == chosen) & (bt.series == s) & (bt.origin == o)]
    sn = bt[(bt.model == 'snaive_1w') & (bt.series == s) & (bt.origin == o)]
    ax.plot(hist.index, hist, color=PS.INK2, lw=1.4, label='observed')
    ax.plot(f.target_date, f.actual, color=PS.INK2, lw=1.4, alpha=0.45)
    ax.plot(f.target_date, f.forecast, color=PS.BLUE, lw=2, label=chosen)
    ax.plot(sn.target_date, sn.forecast, color=PS.ORANGE, lw=1.4, label='snaive_1w')
    ax.axvline(o, color=PS.REF, lw=0.8)
    ax.set_title(f'{s}: forecast from {o.date()}'); ax.set_ylim(0, None)
axes[0].legend(loc='upper left')
plt.tight_layout(); plt.savefig('../outputs/fig_example_forecast.png'); plt.show()
""")

nb.md("""
## 2.7 Summary (numbers computed above)
""")
nb.code("""
best_base = rank.loc[['snaive_1w', 'snaive_4w', 'last_year']].mean_mase.idxmin()
print(f"Selected model: {chosen}, mean MASE {rank.loc[chosen, 'mean_mase']:.3f}; best simple baseline: {best_base}, {rank.loc[best_base, 'mean_mase']:.3f} "
      f"({100 * (1 - rank.loc[chosen, 'mean_mase'] / rank.loc[best_base, 'mean_mase']):.0f}% lower error)")
pooled = bt.groupby('model').apply(lambda g: MT.wape(g.actual, g.forecast), include_groups=False)
print(f"Pooled WAPE: {chosen} {100 * pooled[chosen]:.1f}% vs snaive_1w {100 * pooled['snaive_1w']:.1f}%")
r = dm.set_index('vs')
for m in r.index:
    print(f"  vs {m}: DM {r.loc[m, 'DM statistic']:.2f}, p = {r.loc[m, 'p-value']:.4f}")
json.dump({'selected': chosen, 'ranking': rank.round(4).reset_index().to_dict('records'),
           'pooled_wape': pooled.round(4).to_dict(), 'dm': dm.round(4).to_dict('records')},
          open('../outputs/backtest_summary.json', 'w'), indent=2)
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "02_backtest.ipynb"), timeout=1800)
