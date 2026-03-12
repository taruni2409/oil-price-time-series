import pandas as pd
from config import DATA_PATH, FIGURES_DIR, TABLES_DIR, FORECASTS_DIR, TEST_SIZE, FORECAST_HORIZON_DAYS
from utils import ensure_dirs
from eda import load_data, adf_test, make_eda_plots, make_acf_pacf_plots
from arima_model import (
    train_test_split_series, grid_search_arima, fit_arima, evaluate_arima,
    residual_diagnostics, plot_test_forecast, final_future_forecast, plot_future_forecast
)
from prophet_model import (
    prepare_prophet_data, prophet_train_test_split, fit_prophet, evaluate_prophet,
    plot_prophet_test, final_prophet_forecast, plot_prophet_future
)

def main():
    ensure_dirs(FIGURES_DIR, TABLES_DIR, FORECASTS_DIR)

    df = load_data(DATA_PATH)
    series = df["price"]

    # ----------------------------
    # EDA
    # ----------------------------
    make_eda_plots(df, FIGURES_DIR)
    make_acf_pacf_plots(series, FIGURES_DIR, suffix="raw")

    adf_raw = adf_test(series, "raw_series")
    pd.DataFrame([adf_raw]).to_csv(f"{TABLES_DIR}/adf_raw.csv", index=False)

    diff1 = series.diff().dropna()
    adf_diff1 = adf_test(diff1, "first_difference")
    make_acf_pacf_plots(diff1, FIGURES_DIR, suffix="diff1")
    pd.DataFrame([adf_diff1]).to_csv(f"{TABLES_DIR}/adf_diff1.csv", index=False)

    # ----------------------------
    # ARIMA
    # ----------------------------
    train, test = train_test_split_series(series, TEST_SIZE)

    search_results = grid_search_arima(train)
    search_results.to_csv(f"{TABLES_DIR}/arima_grid_search_results.csv", index=False)

    best_order = tuple(search_results.iloc[0]["order"])
    print("Best ARIMA order:", best_order)

    arima_fit = fit_arima(train, best_order)
    arima_pred, arima_ci, arima_metrics = evaluate_arima(arima_fit, train, test)

    pd.DataFrame([arima_metrics]).to_csv(f"{TABLES_DIR}/arima_test_metrics.csv", index=False)
    plot_test_forecast(train, test, arima_pred, arima_ci, FIGURES_DIR)

    ljung_box, jb = residual_diagnostics(arima_fit, FIGURES_DIR)
    ljung_box.to_csv(f"{TABLES_DIR}/arima_ljung_box.csv")
    pd.DataFrame([jb]).to_csv(f"{TABLES_DIR}/arima_jarque_bera.csv", index=False)

    final_arima_fit, arima_future_mean, arima_future_ci = final_future_forecast(
        series, best_order, FORECAST_HORIZON_DAYS
    )
    pd.DataFrame({
        "date": arima_future_mean.index,
        "forecast": arima_future_mean.values,
        "lower_95": arima_future_ci.iloc[:, 0].values,
        "upper_95": arima_future_ci.iloc[:, 1].values
    }).to_csv(f"{FORECASTS_DIR}/arima_24_month_forecast.csv", index=False)

    plot_future_forecast(series, arima_future_mean, arima_future_ci, FIGURES_DIR)

    # ----------------------------
    # Prophet
    # ----------------------------
    prophet_df = prepare_prophet_data(series)
    train_p, test_p = prophet_train_test_split(prophet_df, TEST_SIZE)

    prophet_model = fit_prophet(train_p, cps=0.05, seasonality_mode="additive")
    prophet_pred, prophet_metrics = evaluate_prophet(prophet_model, train_p, test_p)
    pd.DataFrame([prophet_metrics]).to_csv(f"{TABLES_DIR}/prophet_test_metrics.csv", index=False)
    plot_prophet_test(train_p, test_p, prophet_pred, FIGURES_DIR)

    full_prophet_df = prepare_prophet_data(series)
    final_prophet_model, prophet_forecast = final_prophet_forecast(full_prophet_df, FORECAST_HORIZON_DAYS)
    prophet_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].to_csv(
        f"{FORECASTS_DIR}/prophet_24_month_forecast.csv", index=False
    )
    plot_prophet_future(full_prophet_df, prophet_forecast, FIGURES_DIR)

    print("Project run completed.")

if __name__ == "__main__":
    main()