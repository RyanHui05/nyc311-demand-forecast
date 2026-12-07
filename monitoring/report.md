# Forecast monitoring report

Model: `gbm`. Data through **2026-11-30**. Forecast log: 46 origins (45 replayed 2026 test origins, 1 live). 45 origins are fully observed and judged; 1 still have days to come.

## Input checks on the latest data

| Check | Result | Detail |
|---|---|---|
| last day complete | pass | 12,329 requests on 2026-11-30 = 101% of the usual Monday |
| no missing days | pass | 0 days with zero requests |
| category mapping stable | pass | catch-all 'Other' share 0.7% in the last 28 days vs 0.7% in the year before |

## Latest fully observed origin: 2026-11-01

| Series | MASE | Alert line | Coverage, last 8 | Bias, last 8 | Alerts |
|---|---:|---:|---:|---:|---|
| All requests | 0.86 | 1.86 | 97% | -2.4% | none |
| Noise | 0.55 | 2.22 | 96% | +3.1% | none |
| Heat & hot water | 1.99 | 2.46 | 70% | +13.3% | coverage, bias |
| Housing conditions | 1.12 | 1.78 | 95% | -4.1% | none |
| Vehicles & parking | 1.19 | 1.65 | 87% | -3.9% | none |
| Streets & infrastructure | 0.74 | 1.36 | 100% | -9.4% | none |
| Sanitation & environment | 0.52 | 1.76 | 98% | +4.5% | none |
| Public safety & homelessness | 0.92 | 2.66 | 88% | -4.8% | none |
| Parks & trees | 0.86 | 2.08 | 88% | +3.4% | none |

## Alert episodes (consecutive weekly origins)

**Error above the backtest's 95th percentile:** 14 episode(s), 61 flagged origin-series out of 405.

| Series | From origin | To origin | Origins |
|---|---|---|---:|
| All requests | 2026-01-04 | 2026-01-25 | 4 |
| Heat & hot water | 2025-12-28 | 2026-01-25 | 5 |
| Housing conditions | 2026-01-11 | 2026-01-25 | 3 |
| Parks & trees | 2026-02-15 | 2026-02-22 | 2 |
| Parks & trees | 2026-05-03 | 2026-06-28 | 9 |
| Parks & trees | 2026-09-06 | 2026-09-06 | 1 |
| Public safety & homelessness | 2026-06-07 | 2026-06-28 | 4 |
| Sanitation & environment | 2026-01-04 | 2026-03-01 | 9 |
| Sanitation & environment | 2026-03-22 | 2026-03-22 | 1 |
| Streets & infrastructure | 2026-01-18 | 2026-03-29 | 11 |
| Streets & infrastructure | 2026-05-17 | 2026-05-17 | 1 |
| Streets & infrastructure | 2026-06-07 | 2026-06-28 | 4 |
| Streets & infrastructure | 2026-07-12 | 2026-07-26 | 3 |
| Vehicles & parking | 2026-01-04 | 2026-01-25 | 4 |

**Interval coverage below 80% over 8 origins:** 10 episode(s), 61 flagged origin-series out of 405.

| Series | From origin | To origin | Origins |
|---|---|---|---:|
| All requests | 2026-02-15 | 2026-03-15 | 5 |
| Heat & hot water | 2026-04-19 | 2026-04-26 | 2 |
| Heat & hot water | 2026-10-18 | 2026-11-01 | 3 |
| Housing conditions | 2026-02-15 | 2026-03-01 | 3 |
| Parks & trees | 2026-02-15 | 2026-04-05 | 8 |
| Public safety & homelessness | 2026-02-15 | 2026-03-22 | 6 |
| Sanitation & environment | 2026-02-15 | 2026-04-19 | 10 |
| Streets & infrastructure | 2026-02-15 | 2026-05-10 | 13 |
| Streets & infrastructure | 2026-06-21 | 2026-08-02 | 7 |
| Vehicles & parking | 2026-02-15 | 2026-03-08 | 4 |

**Bias beyond ±10% over 8 origins:** 17 episode(s), 75 flagged origin-series out of 405.

| Series | From origin | To origin | Origins |
|---|---|---|---:|
| All requests | 2026-02-22 | 2026-02-22 | 1 |
| Heat & hot water | 2026-02-15 | 2026-03-08 | 4 |
| Heat & hot water | 2026-03-22 | 2026-03-29 | 2 |
| Heat & hot water | 2026-04-19 | 2026-06-14 | 9 |
| Heat & hot water | 2026-07-26 | 2026-08-02 | 2 |
| Heat & hot water | 2026-09-13 | 2026-09-20 | 2 |
| Heat & hot water | 2026-10-25 | 2026-11-01 | 2 |
| Housing conditions | 2026-02-15 | 2026-02-22 | 2 |
| Noise | 2026-02-15 | 2026-02-15 | 1 |
| Parks & trees | 2026-02-15 | 2026-03-29 | 7 |
| Parks & trees | 2026-05-10 | 2026-07-05 | 9 |
| Parks & trees | 2026-09-06 | 2026-10-04 | 5 |
| Public safety & homelessness | 2026-06-28 | 2026-08-23 | 9 |
| Sanitation & environment | 2026-02-15 | 2026-03-15 | 5 |
| Sanitation & environment | 2026-04-12 | 2026-05-03 | 4 |
| Streets & infrastructure | 2026-02-15 | 2026-04-12 | 9 |
| Streets & infrastructure | 2026-06-21 | 2026-06-28 | 2 |

![monitor](fig_monitor.png)

Rules: `forecast311/production.py` (COVERAGE_FLOOR, BIAS_LIMIT, ERROR_PCTL, ROLL). An alert asks for a look, not an automatic retrain: check the input data first, then whether a known event (storm, heat wave, policy change) explains it.
