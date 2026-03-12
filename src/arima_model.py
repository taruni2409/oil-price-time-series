import warnings
import itertools
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import jarque_bera
from utils import summarize_metrics

warnings.filterwarnings("ignore")

def train_test_split_series(series, test_size):
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]
    return train, test

def grid_search_arima(train, p_range=range(0, 9), d_range=range(0, 3), q_range=range(0, 9)):
    results = []

    for p, d, q in itertools.product(p_range, d_range, q_range):
        try:
            model = ARIMA(train, order=(p, d, q))
            fitted = model.fit()
            results.append({
                "order": (p, d, q),
                "aic": fitted.aic
            })
        except Exception:
            continue

    results_df = pd.DataFrame(results).sort_values("aic").reset_index(drop=True)
    return results_df

def fit_arima(train, order):
    model = ARIMA(train, order=order)
    fitted = model.fit()
    return fitted

def evaluate_arima(fitted_model, train, test):
    forecast_res = fitted_model.get_forecast(steps=len(test))
    pred_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int()

    metrics = summarize_metrics(test, pred_mean)
    return pred_mean, conf_int, metrics

def residual_diagnostics(fitted_model, figures_dir):
    residuals = fitted_model.resid

    plt.figure(figsize=(10, 4))
    plt.plot(residuals, color="navy", linewidth=1.5)
    plt.title("ARIMA Residuals", fontsize=13)
    plt.xlabel("Time")
    plt.ylabel("Residual")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/arima_residuals_line.png", dpi=300)
    plt.close() 

    plt.figure(figsize=(8, 4))
    plt.hist(residuals, bins=30, color="darkgreen", edgecolor="black")
    plt.title("ARIMA Residual Distribution", fontsize=13)
    plt.xlabel("Residual Value")
    plt.ylabel("Frequency")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/arima_residual_hist.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 4))
    plot_acf(
    residuals.dropna(),
    lags=40,
    color="purple",
    vlines_kwargs={"color": "purple"}
)
    plt.title("ACF of ARIMA Residuals", fontsize=13)
    plt.xlabel("Lag")
    plt.ylabel("Correlation")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/arima_residual_acf.png", dpi=300)
    plt.close()

    ljung_box = acorr_ljungbox(residuals.dropna(), lags=[10, 20], return_df=True)
    jb_stat, jb_p = jarque_bera(residuals.dropna())

    return ljung_box, {"jarque_bera_stat": jb_stat, "jarque_bera_p": jb_p}

def plot_test_forecast(train, test, pred_mean, conf_int, figures_dir):
    plt.figure(figsize=(12, 5))

# Training data
    plt.plot(train.index, train, label="Train", color="navy", linewidth=2)

# Test data
    plt.plot(test.index, test, label="Test", color="black", linewidth=2)

# Forecast
    plt.plot(test.index, pred_mean, label="ARIMA Forecast", color="crimson", linewidth=2)

# Confidence interval
    plt.fill_between(
    test.index,
    conf_int.iloc[:, 0],
    conf_int.iloc[:, 1],
    color="lightcoral",
    alpha=0.3
)

    plt.title("ARIMA Test Forecast", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{figures_dir}/arima_test_forecast.png", dpi=300)
    plt.close()

def final_future_forecast(series, order, horizon_days):
    model = ARIMA(series, order=order)
    fitted = model.fit()
    forecast_res = fitted.get_forecast(steps=horizon_days)
    pred_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int()
    return fitted, pred_mean, conf_int

def plot_future_forecast(series, forecast_mean, conf_int, figures_dir):

    plt.figure(figsize=(12, 5))

    # Observed historical data
    plt.plot(series.index, series, label="Observed", color="navy", linewidth=2)

    # Forecast line
    plt.plot(forecast_mean.index, forecast_mean, label="24-month Forecast", color="crimson", linewidth=2)

    # Confidence interval
    plt.fill_between(
        forecast_mean.index,
        conf_int.iloc[:, 0],
        conf_int.iloc[:, 1],
        color="lightcoral",
        alpha=0.3
    )

    plt.title("ARIMA 24-Month Oil Price Forecast", fontsize=14)
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{figures_dir}/arima_24_month_forecast.png", dpi=300)
    plt.close()
    