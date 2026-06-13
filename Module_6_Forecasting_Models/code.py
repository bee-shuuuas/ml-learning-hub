"""
Forecasting Models — Full Implementation (ARIMA, SARIMA, Holt-Winters)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── 1. Generate Time Series Data ──────────────────────────────────────────────
print("=== GENERATING TIME SERIES DATA ===")
dates = pd.date_range(start='2018-01-01', periods=120, freq='ME')
trend = np.linspace(100, 200, 120)
seasonal = 20 * np.sin(2 * np.pi * np.arange(120) / 12)
noise = np.random.normal(0, 5, 120)
ts = pd.Series(trend + seasonal + noise, index=dates, name='Sales')

print(f"Time series: {len(ts)} monthly observations (2018-2027)")
print(f"  Mean:  {ts.mean():.2f}")
print(f"  Std:   {ts.std():.2f}")
print(f"  Min:   {ts.min():.2f}")
print(f"  Max:   {ts.max():.2f}")

# Train-test split (chronological)
train = ts[:96]  # 8 years
test  = ts[96:]  # last year
print(f"\nTrain: {len(train)} obs, Test: {len(test)} obs")

# ── 2. Stationarity Test ──────────────────────────────────────────────────────
print("\n=== STATIONARITY TEST (ADF) ===")
try:
    from statsmodels.tsa.stattools import adfuller
    result = adfuller(train)
    print(f"  ADF Statistic:  {result[0]:.4f}")
    print(f"  p-value:        {result[1]:.4f}")
    print(f"  {'STATIONARY' if result[1] < 0.05 else 'NOT STATIONARY'} (α=0.05)")

    # Differenced series
    train_diff = train.diff().dropna()
    result_diff = adfuller(train_diff)
    print(f"\n  After 1st differencing:")
    print(f"  ADF Statistic:  {result_diff[0]:.4f}")
    print(f"  p-value:        {result_diff[1]:.4f}")
    print(f"  {'STATIONARY' if result_diff[1] < 0.05 else 'NOT STATIONARY'} (α=0.05)")
except ImportError:
    print("  statsmodels not installed. Run: pip install statsmodels")

# ── 3. ARIMA ──────────────────────────────────────────────────────────────────
print("\n=== ARIMA ===")
try:
    from statsmodels.tsa.arima.model import ARIMA
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    results_arima = {}
    print("  Trying different ARIMA orders:")
    for order in [(1,1,0), (0,1,1), (1,1,1), (2,1,2), (1,1,2)]:
        try:
            model = ARIMA(train, order=order)
            fitted = model.fit()
            forecast = fitted.forecast(steps=len(test))
            rmse = np.sqrt(mean_squared_error(test, forecast))
            mae  = mean_absolute_error(test, forecast)
            aic  = fitted.aic
            print(f"  ARIMA{order}: AIC={aic:.2f}, RMSE={rmse:.2f}, MAE={mae:.2f}")
            results_arima[order] = {'rmse': rmse, 'mae': mae, 'aic': aic, 'forecast': forecast}
        except Exception as e:
            print(f"  ARIMA{order}: Failed ({str(e)[:50]})")

    best_order = min(results_arima, key=lambda k: results_arima[k]['aic'])
    print(f"\n  Best ARIMA order by AIC: {best_order}")

except ImportError:
    print("  statsmodels not installed.")
    results_arima = {}
    best_order = (1,1,1)

# ── 4. SARIMA ─────────────────────────────────────────────────────────────────
print("\n=== SARIMA ===")
try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    print("  Trying SARIMA models:")
    results_sarima = {}
    for order, seasonal_order in [
        ((1,1,1), (1,1,1,12)),
        ((0,1,1), (0,1,1,12)),
        ((1,1,1), (0,1,1,12)),
        ((2,1,1), (1,1,0,12)),
    ]:
        try:
            model = SARIMAX(train, order=order, seasonal_order=seasonal_order,
                            enforce_stationarity=False, enforce_invertibility=False)
            fitted = model.fit(disp=False)
            forecast = fitted.forecast(steps=len(test))
            rmse = np.sqrt(mean_squared_error(test, forecast))
            mae  = mean_absolute_error(test, forecast)
            aic  = fitted.aic
            key = f"SARIMA{order}×{seasonal_order}"
            print(f"  {key}: AIC={aic:.2f}, RMSE={rmse:.2f}, MAE={mae:.2f}")
            results_sarima[key] = {'rmse': rmse, 'mae': mae, 'aic': aic, 'forecast': forecast}
        except Exception as e:
            print(f"  SARIMA{order}×{seasonal_order}: Failed")

    if results_sarima:
        best_sarima = min(results_sarima, key=lambda k: results_sarima[k]['aic'])
        print(f"\n  Best SARIMA by AIC: {best_sarima}")

except ImportError:
    print("  statsmodels not installed.")
    results_sarima = {}

# ── 5. Holt-Winters (Exponential Smoothing) ───────────────────────────────────
print("\n=== HOLT-WINTERS EXPONENTIAL SMOOTHING ===")
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    configs = [
        ('Simple ES',  dict(trend=None, seasonal=None)),
        ('Holt (trend)', dict(trend='add', seasonal=None)),
        ('Holt-Winters Add', dict(trend='add', seasonal='add', seasonal_periods=12)),
        ('Holt-Winters Mul', dict(trend='add', seasonal='mul', seasonal_periods=12)),
    ]
    results_hw = {}
    for name, kwargs in configs:
        try:
            model = ExponentialSmoothing(train, **kwargs)
            fitted = model.fit(optimized=True)
            forecast = fitted.forecast(len(test))
            rmse = np.sqrt(mean_squared_error(test, forecast))
            mae  = mean_absolute_error(test, forecast)
            print(f"  {name:<25}: RMSE={rmse:.2f}, MAE={mae:.2f}")
            results_hw[name] = {'rmse': rmse, 'mae': mae, 'forecast': forecast, 'fitted': fitted}
        except Exception as e:
            print(f"  {name}: Failed")

except ImportError:
    print("  statsmodels not installed.")
    results_hw = {}

# ── 6. Baseline: Naïve and Seasonal Naïve ────────────────────────────────────
print("\n=== BASELINE FORECASTS ===")
# Naïve: repeat last observation
naive_pred = np.full(len(test), train.iloc[-1])
naive_rmse = np.sqrt(mean_squared_error(test, naive_pred))

# Seasonal naïve: repeat same season from last year
snaive_pred = train.values[-12:]  # last 12 months
snaive_rmse = np.sqrt(mean_squared_error(test, snaive_pred))

print(f"  Naïve forecast:          RMSE={naive_rmse:.2f}")
print(f"  Seasonal Naïve forecast: RMSE={snaive_rmse:.2f}")

# ── 7. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Full time series
axes[0,0].plot(ts, 'b-', lw=1.5, label='Actual')
axes[0,0].axvline(ts.index[96], color='red', linestyle='--', label='Train/Test split')
axes[0,0].set_title('Full Time Series')
axes[0,0].legend()

# ACF-style plot (manual)
lags = range(1, 25)
autocorrs = [ts.autocorr(lag=l) for l in lags]
axes[0,1].bar(lags, autocorrs, color='steelblue')
axes[0,1].axhline(0, color='black', linewidth=0.5)
axes[0,1].axhline(1.96/np.sqrt(len(ts)), color='red', linestyle='--')
axes[0,1].axhline(-1.96/np.sqrt(len(ts)), color='red', linestyle='--')
axes[0,1].set_xlabel('Lag')
axes[0,1].set_ylabel('Autocorrelation')
axes[0,1].set_title('Autocorrelation (ACF)')

# Decomposition (manual)
trend_comp = ts.rolling(window=12, center=True).mean()
seasonal_comp = ts - trend_comp
axes[1,0].plot(ts, label='Original', alpha=0.5)
axes[1,0].plot(trend_comp, 'r-', lw=2, label='Trend (12-MA)')
axes[1,0].set_title('Trend Decomposition')
axes[1,0].legend()

# Forecast comparison
axes[1,1].plot(test.index, test.values, 'k-', lw=2, label='Actual')
if results_arima:
    best_fc = results_arima[best_order]['forecast']
    axes[1,1].plot(test.index, best_fc, 'b--', label=f'ARIMA{best_order}')
if results_hw and 'Holt-Winters Add' in results_hw:
    axes[1,1].plot(test.index, results_hw['Holt-Winters Add']['forecast'], 'r--', label='Holt-Winters')
axes[1,1].plot(test.index, naive_pred, 'g:', label='Naïve')
axes[1,1].set_title('Forecast Comparison')
axes[1,1].legend()

plt.tight_layout()
plt.savefig('forecasting.png', dpi=100)
plt.show()
print("\nPlot saved.")
