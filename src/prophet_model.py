import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from utils import summarize_metrics

def prepare_prophet_data(series):
    df = series.reset_index()
    df.columns = ["ds", "y"]
    return df

def prophet_train_test_split(df, test_size):
    train = df.iloc[:-test_size].copy()
    test = df.iloc[-test_size:].copy()
    return train, test

def fit_prophet(train_df, cps=0.05, seasonality_mode="additive"):
    model = Prophet(
        changepoint_prior_scale=cps,
        seasonality_mode=seasonality_mode,
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        interval_width=0.95
    )
    model.fit(train_df)
    return model

def evaluate_prophet(model, train_df, test_df):
    future = model.make_future_dataframe(periods=len(test_df), freq="D")
    forecast = model.predict(future)

    pred = forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(len(test_df)).reset_index(drop=True)
    actual = test_df.reset_index(drop=True)

    metrics = summarize_metrics(actual["y"], pred["yhat"])
    return pred, metrics

def plot_prophet_test(train_df, test_df, pred_df, figures_dir):
    plt.figure(figsize=(12, 5))
    plt.plot(train_df["ds"], train_df["y"], label="Train")
    plt.plot(test_df["ds"], test_df["y"], label="Test")
    plt.plot(pred_df["ds"], pred_df["yhat"], label="Prophet Forecast")
    plt.fill_between(pred_df["ds"], pred_df["yhat_lower"], pred_df["yhat_upper"], alpha=0.3)
    plt.title("Prophet Test Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/prophet_test_forecast.png", dpi=300)
    plt.close()

def final_prophet_forecast(full_df, horizon_days):
    model = fit_prophet(full_df)
    future = model.make_future_dataframe(periods=horizon_days, freq="D")
    forecast = model.predict(future)
    return model, forecast

def plot_prophet_future(full_df, forecast, figures_dir):
    plt.figure(figsize=(12, 5))
    plt.plot(full_df["ds"], full_df["y"], label="Observed")
    plt.plot(forecast["ds"], forecast["yhat"], label="24-month Forecast")
    plt.fill_between(forecast["ds"], forecast["yhat_lower"], forecast["yhat_upper"], alpha=0.3)
    plt.title("Prophet 24-Month Oil Price Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/prophet_24_month_forecast.png", dpi=300)
    plt.close()