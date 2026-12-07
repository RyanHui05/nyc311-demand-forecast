"""Build + execute notebooks/01_explore.ipynb"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nbbuild import NB

nb = NB()
nb.md("""
# 1. NYC 311 demand: what the series look like

**Goal of the project:** forecast daily 311 service requests, in total and for eight complaint categories,
1 to 28 days ahead, so an agency can plan staff a week to a month out.

This notebook looks at the data before any model: level and trend, weekly and yearly patterns, holidays,
and weather. Each pattern found here becomes a feature or a baseline in notebook 2.

Data: NYC Open Data, *311 Service Requests from 2020 to Present* (dataset `erm2-nwe9`), counted per day,
agency and complaint type on the city's own server; each month's total was checked against the API's
`count(*)`. Weather: NOAA GHCN-Daily, Central Park station USW00094728.
""")
nb.code("""
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt
sys.path.insert(0, '..')
from forecast311 import data, plotstyle as PS
from IPython.display import display
PS.apply()
pd.options.display.float_format = '{:,.2f}'.format
Y = data.load_panel(start='2020-01-01')
wx = data.load_weather()
print(f'{Y.index[0].date()} to {Y.index[-1].date()}: {len(Y):,} days, {int(Y["All requests"].sum()):,} requests')
""")

nb.md("## 1.1 The series and their size")
nb.code("""
yr = Y.groupby(Y.index.year).sum()
share = (yr.div(yr['All requests'], axis=0) * 100).drop(columns='All requests')
tbl = pd.DataFrame({'requests per day, 2025': Y.loc['2025'].mean().round(0),
                    'share of all requests 2025 (%)': share.loc[2025].round(1),
                    'change 2023 to 2025 (%)': (100 * (yr.loc[2025] / yr.loc[2023] - 1)).round(1),
                    'days with zero requests': (Y == 0).sum()})
display(tbl)
other = 100 - share.loc[2025].sum()
print(f'categories not forecast separately (buildings, health, other) = {other:.1f}% of 2025 requests; they are inside "All requests"')
""")

nb.md("""
## 1.2 Level over time

COVID-19 shows clearly in 2020. The models use 2020 only as lagged history and are trained on forecasts
issued from 2021 onward.
""")
nb.code("""
fig, ax = plt.subplots(figsize=(10, 3.4))
s = Y['All requests']
ax.plot(s.index, s, color=PS.GRID, lw=0.8, label='daily')
ax.plot(s.index, s.rolling(28).mean(), color=PS.BLUE, lw=2, label='28-day average')
ax.set_title('All 311 requests per day'); ax.set_ylim(0, None); ax.legend(loc='upper left')
plt.tight_layout(); plt.savefig('../outputs/fig_level.png'); plt.show()
""")
nb.code("""
cats = [c for c in Y.columns if c != 'All requests']
fig, axes = plt.subplots(2, 4, figsize=(12, 5), sharex=True)
for ax, c in zip(axes.flat, cats):
    w = Y[c].resample('W').mean()
    ax.plot(w.index, w, color=PS.BLUE, lw=1.5)
    ax.set_title(c, fontsize=10); ax.set_ylim(0, None)
    ax.tick_params(axis='x', labelrotation=0)
for ax in axes[1]:
    ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2)); ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter('%Y'))
fig.suptitle('Average requests per day, by week and category (each panel has its own scale)', x=0.01, ha='left', fontsize=11, fontweight='semibold')
plt.tight_layout(); plt.savefig('../outputs/fig_categories.png'); plt.show()
""")

nb.md("""
## 1.3 Weekly pattern

Each series' requests by weekday, as an index (100 = that series' average day), over 2023-2025.
A strong weekly cycle is why the main baseline is *seasonal naive*: the same weekday last week.
""")
nb.code("""
r = Y.loc['2023':'2025']
dow = r.groupby(r.index.day_of_week).mean()
idx = (100 * dow / dow.mean()).round(0)
idx.index = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
display(idx.T)
""")

nb.md("""
## 1.4 Yearly pattern

Heat complaints are almost entirely a winter series; noise peaks in summer. Each category's average day
per month (2023-2025), as an index (100 = that series' average day).
""")
nb.code("""
mon = r.groupby(r.index.month).mean()
midx = (100 * mon / mon.mean()).round(0)
midx.index = pd.to_datetime(midx.index.astype(str), format='%m').strftime('%b')
display(midx.T)
fig, ax = plt.subplots(figsize=(7, 3.3))
for c, col in [('Heat & hot water', PS.BLUE), ('Noise', PS.ORANGE), ('All requests', PS.AQUA)]:
    ax.plot(range(12), midx[c], marker='o', color=col, label=c)
ax.set_xticks(range(12)); ax.set_xticklabels(midx.index)
ax.axhline(100, color=PS.REF, lw=0.8)
ax.set_title('Average day by month (index, 100 = average)'); ax.legend()
plt.tight_layout(); plt.savefig('../outputs/fig_yearly.png'); plt.show()
""")

nb.md("""
## 1.5 Holidays

Requests on a federal holiday compared with the same weekday one week before and one week after
(average of the two). Values below 1 mean fewer requests than an ordinary day.
""")
nb.code("""
hol = data.holidays(start='2021-01-01', end=str(Y.index[-1].date()))
rows = []
for d in hol:
    a, b = d - pd.Timedelta(days=7), d + pd.Timedelta(days=7)
    if a in Y.index and b in Y.index:
        for c in ['All requests', 'Noise', 'Heat & hot water', 'Vehicles & parking', 'Sanitation & environment']:
            rows.append({'holiday': d.date(), 'series': c, 'ratio': Y.at[d, c] / ((Y.at[a, c] + Y.at[b, c]) / 2)})
h = pd.DataFrame(rows)
display(h.pivot_table(index='series', values='ratio', aggfunc=['median', 'min', 'max']).round(2))
""")

nb.md("""
## 1.6 Weather

Heat complaints against the day's minimum temperature in Central Park (October to May), and noise
against the maximum temperature. Weather is known only a few days ahead, so notebook 2 measures how much a
model would gain from *perfect* weather information (an upper bound), rather than assuming forecasts.
""")
nb.code("""
j = Y.join(wx, how='inner')
heat = j[j.index.month.isin([10, 11, 12, 1, 2, 3, 4, 5]) & (j.index >= '2021-01-01')]
noise = j[j.index >= '2021-01-01']
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].scatter(heat.tmin, heat['Heat & hot water'], s=6, alpha=0.35, color=PS.BLUE, edgecolors='none')
axes[0].set_xlabel('minimum temperature (°C)'); axes[0].set_ylabel('heat & hot water requests'); axes[0].set_title('Colder nights, more heat complaints')
axes[1].scatter(noise.tmax, noise['Noise'], s=6, alpha=0.35, color=PS.ORANGE, edgecolors='none')
axes[1].set_xlabel('maximum temperature (°C)'); axes[1].set_ylabel('noise requests'); axes[1].set_title('Warmer days, more noise complaints')
plt.tight_layout(); plt.savefig('../outputs/fig_weather.png'); plt.show()
print('Spearman correlation, heat vs tmin (Oct-May):', round(heat['Heat & hot water'].corr(heat.tmin, method='spearman'), 3))
print('Spearman correlation, noise vs tmax:', round(noise['Noise'].corr(noise.tmax, method='spearman'), 3))
print('weather days missing in the modelling period:', int(wx.reindex(Y.loc['2021':].index).isna().any(axis=1).sum()))
""")

nb.md("""
## 1.7 What this means for the models

* A **weekly cycle** in every series → seasonal-naive baselines (last week's same weekday; mean of the last four).
* A **yearly cycle**, very strong for heat and noise → features from the same weeks a year earlier, scaled by the
  recent level, and day-of-year terms.
* **Holidays** move volume a lot → signed distance to the nearest federal holiday as a feature.
* **Weather** matters for heat and noise → tested as an "oracle" feature to put a ceiling on its value.
* Series differ in size by more than 10x → targets are modelled on a log scale relative to each series' recent
  level, so one model can learn from all of them, and accuracy is compared with scale-free metrics (MASE, WAPE).
""")
nb.run_and_save(os.path.join(ROOT, "notebooks", "01_explore.ipynb"), timeout=900)
