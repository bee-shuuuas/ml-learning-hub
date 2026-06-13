# Module 6: Forecasting Models

Forecasting models predict **future values** based on historical time-series data. Unlike regular ML, the order of data matters — each observation depends on past values.

---

## What is a Time Series?

A time series is a sequence of data points indexed in time order:
```
Date:  Jan  Feb  Mar  Apr  May  Jun  Jul ...
Sales: 100  120  110  140  130  160  150 ...
```

**Components of a time series:**
- **Trend**: Long-term upward or downward movement
- **Seasonality**: Repeating pattern at fixed intervals (weekly, monthly)
- **Cyclicality**: Irregular long-term oscillations
- **Noise**: Random fluctuation

---

## Topics to Study

### ARIMA (AutoRegressive Integrated Moving Average)
The classic statistical model for time series forecasting.

**Three components:**
- **AR(p)**: AutoRegressive — uses past p values to predict future
- **I(d)**: Integrated — differencing to make series stationary (d times)
- **MA(q)**: Moving Average — uses past q forecast errors

```
ARIMA(p, d, q)
```

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

# Check stationarity (required for ARIMA)
def check_stationarity(series):
    result = adfuller(series.dropna())
    print(f'ADF Statistic: {result[0]:.4f}')
    print(f'p-value: {result[1]:.4f}')
    if result[1] <= 0.05:
        print("Series is STATIONARY")
    else:
        print("Series is NOT stationary — apply differencing")

# Example: load time series
df = pd.read_csv('sales.csv', parse_dates=['date'], index_col='date')
series = df['sales']

check_stationarity(series)

# Fit ARIMA
model = ARIMA(series, order=(2, 1, 2))  # (p=2, d=1, q=2)
result = model.fit()

print(result.summary())

# Forecast next 12 periods
forecast = result.forecast(steps=12)
print(forecast)

# Plot
plt.figure(figsize=(12, 5))
plt.plot(series, label='Actual')
plt.plot(forecast, label='Forecast', color='red')
plt.legend()
plt.title('ARIMA Forecast')
plt.show()
```

**Choosing p and q:** Use ACF and PACF plots:

```python
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(series.diff().dropna(), ax=axes[0], lags=30)   # → q value
plot_pacf(series.diff().dropna(), ax=axes[1], lags=30)  # → p value
plt.show()
```

---

### SARIMA (Seasonal ARIMA)
Extends ARIMA with seasonal components for data with recurring patterns (e.g., monthly sales with yearly seasonality).

```
SARIMA(p, d, q)(P, D, Q, m)

Where:
  (p, d, q) = non-seasonal ARIMA orders
  (P, D, Q) = seasonal AR, differencing, MA orders
  m = seasonal period (12 for monthly data with yearly seasonality)
```

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

model = SARIMAX(series,
                order=(1, 1, 1),             # non-seasonal
                seasonal_order=(1, 1, 1, 12)) # seasonal (monthly)
result = model.fit(disp=False)

forecast = result.forecast(steps=24)  # 2 years ahead

plt.figure(figsize=(12, 5))
plt.plot(series, label='Actual')
plt.plot(forecast, label='SARIMA Forecast', color='red')
plt.legend()
plt.title('SARIMA Forecast')
plt.show()
```

---

### Exponential Smoothing (Holt-Winters)
Weighted averages where recent observations get exponentially more weight than older ones.

**Three variants:**
| Model | Handles | Use When |
|-------|---------|---------|
| Simple Exponential Smoothing | Level only | No trend, no seasonality |
| Holt's Method | Level + Trend | Trend but no seasonality |
| Holt-Winters | Level + Trend + Seasonality | Trend AND seasonality |

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Holt-Winters (Triple Exponential Smoothing)
model = ExponentialSmoothing(
    series,
    trend='add',            # 'add' or 'mul'
    seasonal='add',         # 'add' or 'mul'
    seasonal_periods=12     # monthly data
)
result = model.fit()

forecast = result.forecast(steps=12)

plt.figure(figsize=(12, 5))
plt.plot(series, label='Actual')
plt.plot(forecast, label='Holt-Winters', color='red')
plt.legend()
plt.title('Holt-Winters Exponential Smoothing')
plt.show()

# Smoothing parameters
print(f'Alpha (level): {result.params["smoothing_level"]:.4f}')
print(f'Beta (trend): {result.params["smoothing_trend"]:.4f}')
print(f'Gamma (seasonal): {result.params["smoothing_seasonal"]:.4f}')
```

---

## Evaluation Metrics for Forecasting

| Metric | Formula | Meaning |
|--------|---------|---------|
| MAE | Mean(\|actual - forecast\|) | Average absolute error |
| RMSE | √Mean((actual - forecast)²) | Penalizes large errors |
| MAPE | Mean(\|actual-forecast\|/actual) × 100 | % error (scale-independent) |
| MASE | MAE / MAE_naive | Relative to naive forecast |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f'MAE: {mae:.2f}')
print(f'RMSE: {rmse:.2f}')
print(f'MAPE: {mape:.2f}%')
```

---

## Train-Test Split for Time Series

**Never use random splitting for time series!** Always split chronologically:

```python
# Correct: chronological split
split_point = int(len(series) * 0.8)
train = series[:split_point]
test = series[split_point:]

# WRONG for time series:
# from sklearn.model_selection import train_test_split
# train, test = train_test_split(series, test_size=0.2)  # ← DON'T DO THIS
```

---

## Key Terms

| Term | Definition |
|------|-----------|
| Stationarity | Statistical properties (mean, variance) don't change over time |
| Differencing | Subtracting consecutive values to remove trends |
| ACF | Autocorrelation Function — correlation between a series and its past values |
| PACF | Partial ACF — correlation controlling for intermediate lags |
| Seasonality | Regular periodic patterns (e.g., every 12 months) |
| Smoothing | Reducing noise by averaging nearby values |

---

## Practice Checklist

- [ ] Load a time series dataset (AirPassengers, stock data)
- [ ] Plot and visually identify trend and seasonality
- [ ] Check stationarity with the ADF test
- [ ] Apply differencing and re-check stationarity
- [ ] Plot ACF and PACF to choose p and q
- [ ] Fit ARIMA and evaluate on a hold-out test period
- [ ] Fit SARIMA for seasonal data
- [ ] Compare ARIMA vs. Holt-Winters on the same dataset
- [ ] Evaluate with MAE, RMSE, and MAPE

---

## Notes

> Add your own notes here as you study this topic.
