import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def load_data(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    df = df.rename(columns={"price (dollars)": "price"})
    df = df.sort_values("date")
    df = df.set_index("date")
    return df

def adf_test(series, name="series"):
    result = adfuller(series.dropna())
    output = {
        "series": name,
        "adf_statistic": result[0],
        "p_value": result[1],
        "used_lags": result[2],
        "n_obs": result[3],
        "critical_values": result[4]
    }
    return output

def make_eda_plots(df, figures_dir):
    series = df["price"]

    plt.figure(figsize=(12, 5))
    plt.plot(series, color ='magenta')
    plt.title("Daily Oil Price")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/01_oil_price_series.png", dpi=300)
    plt.close()

    rolling_mean = series.rolling(window=30).mean()
    rolling_std = series.rolling(window=30).std()

    plt.figure(figsize=(12, 5))
    plt.plot(series, label="Original")
    plt.plot(rolling_mean, label="30-day Rolling Mean")
    plt.plot(rolling_std, label="30-day Rolling Std")
    plt.title("Rolling Mean and Standard Deviation")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/02_rolling_stats.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=30,color='purple', edgecolor='black')
    plt.title("Distribution of Oil Prices")
    plt.xlabel("Price ($)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(f"{figures_dir}/03_histogram.png", dpi=300)
    plt.close()

def make_acf_pacf_plots(series, figures_dir, suffix="raw"):

    fig, ax = plt.subplots(2, 1, figsize=(10, 8))

    # ACF plot
    plot_acf(series.dropna(), ax=ax[0], lags=40, color ='navy', vlines_kwargs={"color": "navy"})
    ax[0].set_title(f"Autocorrelation Function (ACF) - {suffix}", fontsize=13)
    ax[0].set_xlabel("Lag", fontsize=11)
    ax[0].set_ylabel("Correlation", fontsize=11)
    ax[0].grid(alpha=0.3)

    # PACF plot
    plot_pacf(series.dropna(), ax=ax[1], lags=40, method="ywm",color='darkgreen', vlines_kwargs={"color": "darkgreen"})
    ax[1].set_title(f"Partial Autocorrelation Function (PACF) - {suffix}", fontsize=13)
    ax[1].set_xlabel("Lag", fontsize=11)
    ax[1].set_ylabel("Correlation", fontsize=11)
    ax[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(f"{figures_dir}/acf_pacf_{suffix}.png", dpi=300)

    plt.close()