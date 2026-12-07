# Forecasting NYC 311 demand 1-28 days ahead, with honest intervals and a monitoring loop

**Python · scikit-learn (gradient boosting) · statsmodels · time-series backtesting · prediction intervals · model monitoring**

![Forecast with 90% interval](outputs/fig_fan.png)

## The question

NYC's 311 line receives about 10,000 requests a day, and the mix swings with the seasons: heat complaints in
winter, noise in summer, snow and potholes after storms. Agencies plan staff a few weeks ahead. This project asks:

1. How well can daily requests be forecast **1 to 28 days ahead**, in total and for 8 complaint categories?
2. Does a machine-learning model beat the simple rules a planner would use anyway ("same as last week")?
3. How far off can the forecast be, and do the stated ranges hold?
4. Once it is running, how would anyone know it has stopped working?

## Answer

- **Yes, and it holds on a year it never saw.** A gradient-boosted model trained across all 9 series was chosen on
  a 2024-2025 backtest (100 weekly forecasts). On **2026** (45 weekly forecasts, used for nothing but the final
  check), its error was **25% lower** than repeating last week (MASE 1.11 vs 1.49; Diebold-Mariano test
  p < 0.001) and lower than every other candidate.
- **For weekly staffing totals, the error is small.** The median error of next week's total requests was
  **3.9%** in 2026 (vs 5.1% for "same as last week"). For heat complaints four weeks out, the model's median
  error was 20.4% against 50.3% for last week's number, because it knows the heating season is starting or ending.
- **The 90% ranges were a little too narrow.** They covered 87.6% of actual days in 2026, not 90%. They were
  worst for streets and infrastructure (81.0%), where storms create bursts no model saw coming.
- **Knowing the weather would help, but less than you'd think.** A version given each day's *actual* weather
  (impossible in practice, so it serves only as an upper bound) cut error by a further 10% in the backtest
  (MASE 0.87 to 0.78). Real weather forecasts would get only part of that.
- **The monitoring would have raised the alarm when it mattered.** Replaying 2026 week by week, error alerts fired
  on 15% of series-weeks, against about 5% expected from the backtest. Most fell in January to March. That winter
  brought 92 cm of snow to Central Park (26 cm the winter before), "Snow or Ice" complaints rose from 7,313 to
  55,108, and street-condition complaints rose from 18,812 to 46,550 over the same dates.

## How it works

| Step | What | Where |
|---|---|---|
| Data | Daily request counts 2020-01-01 to 2026-11-30 (23,341,537 requests) by agency and complaint type, aggregated on the NYC Open Data server one month at a time, each month checked against the API's own count | `src/get_data.py` |
| Series | Total requests + 8 categories (the same category rules as the SQL project, checked by a test) | `forecast311/data.py` |
| Models | Seasonal naive (last week; average of last 4 weeks), same day last year scaled by recent growth, Holt-Winters exponential smoothing, one **global gradient-boosting model** across all series and horizons, and an ETS + GBM average | `forecast311/models.py` |
| Features | Recent level (7 and 28 days), the last 4 same weekdays, the same day last year, year-over-year growth, day of week, season, distance to federal holidays, Christmas week. All relative to the last 28 days' level, so one model can learn from every series | `forecast311/features.py` |
| Backtest | 100 weekly origins (Sundays, 2024-01-07 to 2025-11-30), 28 days ahead each; models see only data up to the origin; GBM retrained every 4 weeks | `forecast311/backtest.py`, `src/run_backtest.py` |
| Selection | Rule fixed in code before the test run: lowest mean MASE across series on the backtest, weather "oracle" excluded | `forecast311/evaluate.py` (`select_model`) |
| Test | The chosen model and all others on 45 origins in 2026 (2025-12-28 to 2026-11-01) | `src/run_backtest.py test` |
| Intervals | 90% ranges from the empirical spread of past log errors, per series and horizon band (1-7, 8-14, 15-28 days), recalibrated each week on the last 364 days | `forecast311/evaluate.py` |
| Production | Next-forecast job, forecast log, monitoring with alerts | `src/forecast_next.py`, `src/monitor.py`, `forecast311/production.py` |

**Why these choices:**

- **MASE** (error relative to a one-week naive forecast's typical error in 2021-2023) puts busy and quiet series on
  one scale, so a model can't win by doing well only on the biggest series. MASE below 1 means better than that
  in-sample naive error. 2026 was more volatile than 2021-2023, so every model's MASE rose.
- **The test year is touched once.** The model choice is written to `outputs/selected_model.json` from the backtest
  before 2026 is scored.
- **Diebold-Mariano tests** compare models on the same origins, using a long-run variance that allows for
  overlapping 28-day windows (HAC, lag 4).
- **No look-ahead.** Tests change every value after a cut-off date and check that the features and the trained model
  don't change (`tests/test_forecast311.py`).

## Results

### Backtest, 2024-2025 (100 origins; chooses the model)

| Model | Mean MASE | Pooled WAPE |
|---|---:|---:|
| GBM with actual weather (upper bound, not selectable) | 0.781 | 11.4% |
| **Global gradient boosting (selected)** | **0.868** | **12.9%** |
| ETS + GBM average | 0.897 | 13.2% |
| Holt-Winters (ETS) | 1.054 | 15.3% |
| Average of the last 4 same weekdays | 1.071 | 15.2% |
| Same as last week | 1.167 | 16.8% |
| Same day last year × recent growth | 1.187 | 17.5% |

![Error by horizon](outputs/fig_horizon.png)

### Test, 2026 (45 origins; never used for a choice)

| Model | Mean MASE | Pooled WAPE | DM test vs selected |
|---|---:|---:|---|
| GBM with actual weather (upper bound) | 1.003 | 10.8% | better, p = 0.001 |
| **Global gradient boosting (selected)** | **1.113** | **12.8%** | |
| ETS + GBM average | 1.221 | 13.9% | p = 0.056 (not significant) |
| Average of the last 4 same weekdays | 1.404 | 15.7% | worse, p < 0.001 |
| Same as last week | 1.492 | 17.0% | worse, p < 0.001 |
| Same day last year × recent growth | 1.519 | 18.2% | worse, p < 0.001 |
| Holt-Winters (ETS) | 1.544 | 17.8% | worse, p < 0.001 |

**Intervals:** nominal 90%; actual coverage in 2026 87.6% with weekly recalibration (86.5% with ranges fixed at
the end of 2025). By series, coverage ran from 81.0% (streets & infrastructure) to 96.5% (noise).

![Interval coverage](outputs/fig_coverage.png)

## Production: forecast, log, monitor

```powershell
python src/get_data.py        # adds any newly completed month
python src/forecast_next.py   # input checks, then the next 28 days with 90% ranges
python src/monitor.py         # scores past forecasts as actuals arrive, raises alerts
```

- **Input checks** run before every forecast: is the last day complete (vs the usual count for that weekday), are any
  days missing, and has the share of requests falling outside the category rules jumped (a sign of new
  complaint types). If one fails, no forecast is made unless `--force` is given.
- **Forecast log** (`forecasts/forecast_log.csv.gz`): every forecast with its interval, origin and source. It was
  seeded with the 45 weekly 2026 test forecasts (`source = replay`). Each was made with only the data available on
  its day, so the log matches what the job would have recorded had it run weekly. The first live forecast, from
  30 Nov 2026, covers 1-28 Dec 2026 (`forecasts/forecast_2026-11-30.csv`; weekly totals in `..._weekly.csv`).
- **Alerts** (`forecast311/production.py`). The rules were fixed before any monitoring output was looked at:
  - **error:** a forecast's MASE above that series' 95th percentile in the backtest;
  - **coverage:** the last 8 weeks' ranges covered under 80% of days;
  - **bias:** the last 8 weeks' forecasts summed more than 10% above or below the actuals.
- **Report:** `monitoring/report.md`. `monitoring/alert_drivers.md` lists the complaint types and weather behind
  the alert episodes.

![Monitoring](monitoring/fig_monitor.png)

What the replay showed:

- **Error alerts:** 61 of 405 series-weeks (15%).
- **Winter 2026 (January to March):** the snowiest winter since the data starts in 2020 (110 cm in Central Park
  from November to April, against 98 cm in 2021, the next snowiest). Error alerts on sanitation (snow and ice
  complaints), streets (potholes), heat and the total.
- **May to July:** parks & trees alerts, as "Damaged Tree" reports doubled (17,497 vs 8,466 a year earlier).
- **Late June:** a public-safety error spike that no single complaint type explains.
- **Coverage and bias alerts:** both followed the snow winter. The ranges, learned from milder winters, were too
  narrow for it. Heat & hot water was still under its coverage floor (70% over the last 8 weeks) at the end of the
  replay.

An alert is a prompt to look, not an automatic retrain: check the input data first, then whether a known event
explains the jump.

## Limits

- **Request counts measure reporting, not need.** A campaign or an app change can move volume without any change on
  the street.
- **The forecasts don't know about storms in advance.** The weather bound above shows how much a weather feed might
  add.
- **One city and one held-out year:** the 2026 result is one year's evidence. 2026 had an unusual winter, which is
  why its MASE is higher than the backtest's.
- **Category rules are hand-written** (`forecast311/data.py`). A new complaint type falls into "Other" until a rule
  is added; the input checks watch that share.

## Reproduce

```powershell
pip install numpy pandas scipy statsmodels scikit-learn matplotlib nbformat nbclient ipykernel pytest
python src/get_data.py                  # about 1-2 hours the first time (84 monthly queries)
python src/build_01_explore.py          # notebooks/01_explore.ipynb
python src/run_backtest.py backtest     # about 8 minutes
python src/build_02_backtest.py         # notebooks/02_backtest.ipynb
python src/run_backtest.py test         # about 5 minutes
python src/build_03_test.py             # notebooks/03_test_2026_and_intervals.ipynb
python src/forecast_next.py
python src/monitor.py
python src/explain_alerts.py
python -m pytest tests                  # 39 tests
```

Notebooks are saved with their outputs, and as HTML in `notebooks/`.

## Data and licences

| Data | Source | Licence / terms |
|---|---|---|
| 311 Service Requests from 2020 to Present (`erm2-nwe9`), daily counts by agency and complaint type, 2020-01-01 to 2026-11-30 | [NYC Open Data](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9) | [NYC Open Data Terms of Use](https://www.nyc.gov/home/terms-of-use.page) |
| Daily weather, Central Park (station USW00094728) | [NOAA GHCN-Daily](https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily) | U.S. government work, no restrictions on use |
| U.S. federal holidays | `pandas` `USFederalHolidayCalendar` | — |

Downloaded 6 Dec 2026. The current month is left out because its counts are still changing as late requests load.
