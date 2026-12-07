"""forecast311: daily NYC 311 demand forecasting with an honest, leakage-proof backtest.

    data      load counts, map complaint types to categories, build the daily panel, holidays, weather
    features  features for a forecast made at an origin date (uses only data up to the origin)
    models    seasonal-naive baselines, Holt-Winters (ETS), global gradient boosting, ensemble
    backtest  rolling-origin evaluation
    metrics   MAE, RMSE, WAPE, MASE, bias, interval coverage, Diebold-Mariano test
"""
