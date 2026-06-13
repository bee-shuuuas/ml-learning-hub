"""
Forecasting Models — Complete Step-by-Step Mathematical Walkthrough
ARIMA, SARIMA, Holt-Winters: every formula, every parameter, every iteration.
"""
import numpy as np

print("=" * 70)
print("FORECASTING MODELS — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: STATIONARITY & DIFFERENCING
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: STATIONARITY & DIFFERENCING")
print("-" * 50)
print("""
A time series yₜ is STATIONARY if:
  1. Constant mean:     E[yₜ] = μ  (for all t)
  2. Constant variance: Var[yₜ] = σ²  (for all t)
  3. Constant autocov:  Cov(yₜ, yₜ₋ₖ) depends only on lag k, not on t

NON-STATIONARY series have trend or seasonality → must be transformed.

DIFFERENCING removes trend:
  1st difference:   Δyₜ = yₜ - yₜ₋₁
  2nd difference:   Δ²yₜ = Δyₜ - Δyₜ₋₁ = yₜ - 2yₜ₋₁ + yₜ₋₂
  Seasonal diff:    Δₛyₜ = yₜ - yₜ₋ₛ  (e.g., s=12 for monthly data)
""")

y = np.array([100, 105, 112, 119, 128, 130, 137, 143, 152, 160])
print(f"Original series y: {list(y)}")

# 1st differencing
dy = np.diff(y, n=1)
print(f"\n1st differences Δyₜ = yₜ - yₜ₋₁:")
for i, d in enumerate(dy):
    print(f"  Δy{i+2} = y{i+2} - y{i+1} = {y[i+1]} - {y[i]} = {d}")

# 2nd differencing
d2y = np.diff(y, n=2)
print(f"\n2nd differences Δ²yₜ = Δyₜ - Δyₜ₋₁:")
for i, d in enumerate(d2y):
    print(f"  Δ²y{i+3} = Δy{i+3} - Δy{i+2} = {dy[i+1]} - {dy[i]} = {d}")

# ACF (autocorrelation)
print(f"\n>>> AUTOCORRELATION FUNCTION (ACF)")
print(f"\nACF formula: ρ(k) = Cov(yₜ, yₜ₋ₖ) / Var(yₜ)")
print(f"           = Σ(yₜ - ȳ)(yₜ₋ₖ - ȳ) / Σ(yₜ - ȳ)²")

y_series = y.astype(float)
y_bar = np.mean(y_series)
dev = y_series - y_bar
var_y = np.sum(dev**2)

print(f"\nȳ = {y_bar:.4f}")
print(f"Σ(yₜ - ȳ)² = {var_y:.4f}")

for lag in [1, 2, 3]:
    cov_k = sum((y_series[t] - y_bar) * (y_series[t - lag] - y_bar)
                for t in range(lag, len(y_series)))
    rho_k = cov_k / var_y
    print(f"\nρ({lag}) = Σ(yₜ-ȳ)(yₜ₋{lag}-ȳ) / Σ(yₜ-ȳ)²")
    print(f"  Numerator terms:")
    for t in range(lag, len(y_series)):
        a, b = y_series[t] - y_bar, y_series[t - lag] - y_bar
        print(f"    t={t+1}: (y{t+1}-ȳ)×(y{t+1-lag}-ȳ) = ({y_series[t]:.1f}-{y_bar:.2f})×({y_series[t-lag]:.1f}-{y_bar:.2f}) = {a:.2f}×{b:.2f} = {a*b:.4f}")
    print(f"  Σ = {cov_k:.4f}")
    print(f"  ρ({lag}) = {cov_k:.4f} / {var_y:.4f} = {rho_k:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: AR(p) — AUTOREGRESSIVE MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: AUTOREGRESSIVE MODEL AR(p)")
print("-" * 50)
print("""
AR(p) Model:
  yₜ = c + φ₁yₜ₋₁ + φ₂yₜ₋₂ + ... + φₚyₜ₋ₚ + εₜ

  where:
    c  = constant (intercept)
    φ₁,...,φₚ = AR coefficients
    εₜ ~ N(0, σ²) = white noise

  Stationarity condition: roots of 1 - φ₁z - φ₂z² - ... - φₚzᵖ = 0
  must lie OUTSIDE the unit circle (|z| > 1).
""")

# AR(1) example
c, phi1 = 2.0, 0.8
sigma = 1.5
np.random.seed(42)
errors = np.random.normal(0, sigma, 8)

print(f"AR(1): yₜ = c + φ₁ × yₜ₋₁ + εₜ")
print(f"c = {c}, φ₁ = {phi1}, σ = {sigma}")
print(f"\nCheck stationarity: |φ₁| = {abs(phi1)} < 1 → {'STATIONARY' if abs(phi1) < 1 else 'NON-STATIONARY'}")

y_ar = [10.0]  # initial value
print(f"\nGenerating AR(1) series:")
print(f"  t=1: y₁ = {y_ar[0]} (initial)")
for t in range(1, 8):
    eps = errors[t]
    y_new = c + phi1 * y_ar[-1] + eps
    print(f"  t={t+1}: y{t+1} = {c} + {phi1} × {y_ar[-1]:.4f} + {eps:.4f}")
    print(f"       = {c} + {phi1 * y_ar[-1]:.4f} + {eps:.4f}")
    print(f"       = {y_new:.4f}")
    y_ar.append(y_new)

print(f"\nGenerated series: {[round(v, 4) for v in y_ar]}")

# Yule-Walker for AR(1) coefficient estimation
print(f"\nYule-Walker Equations for AR(1):")
print(f"  ρ(1) = φ₁  →  φ̂₁ = ρ(1)")
y_arr = np.array(y_ar)
y_mean = np.mean(y_arr)
num = sum((y_arr[t] - y_mean) * (y_arr[t-1] - y_mean) for t in range(1, len(y_arr)))
den = sum((y_arr[t] - y_mean)**2 for t in range(len(y_arr)))
phi1_hat = num / den
print(f"  φ̂₁ = Σ(yₜ-ȳ)(yₜ₋₁-ȳ) / Σ(yₜ-ȳ)² = {num:.4f} / {den:.4f} = {phi1_hat:.4f}")
print(f"  True φ₁ = {phi1}, Estimated φ̂₁ = {phi1_hat:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: MA(q) — MOVING AVERAGE MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: MOVING AVERAGE MODEL MA(q)")
print("-" * 50)
print("""
MA(q) Model:
  yₜ = μ + εₜ + θ₁εₜ₋₁ + θ₂εₜ₋₂ + ... + θ_qεₜ₋q

  where:
    μ     = series mean
    θ₁,...,θ_q = MA coefficients
    εₜ ~ N(0, σ²) = white noise (i.i.d.)

  MA(q) is ALWAYS stationary (it's a finite sum of stationary white noise).
  Invertibility condition: roots of 1 + θ₁z + ... + θ_qzᵍ = 0 lie outside unit circle.
""")

mu_ma, theta1 = 50.0, 0.7
np.random.seed(0)
eps_list = np.random.normal(0, 1, 7)

print(f"MA(1): yₜ = μ + εₜ + θ₁ × εₜ₋₁")
print(f"μ = {mu_ma}, θ₁ = {theta1}")
print(f"\nCheck invertibility: |θ₁| = {abs(theta1)} < 1 → {'INVERTIBLE' if abs(theta1) < 1 else 'NOT INVERTIBLE'}")
print(f"\nGenerating MA(1) series:")
print(f"  ε values: {eps_list.round(4)}")

for t in range(1, 7):
    y_t = mu_ma + eps_list[t] + theta1 * eps_list[t-1]
    print(f"  t={t}: y{t} = {mu_ma} + {eps_list[t]:.4f} + {theta1} × {eps_list[t-1]:.4f}")
    print(f"      = {mu_ma} + {eps_list[t]:.4f} + {theta1*eps_list[t-1]:.4f}")
    print(f"      = {y_t:.4f}")

# Theoretical ACF of MA(1)
print(f"\nTheoretical ACF of MA(1):")
print(f"  ρ(0) = 1")
print(f"  ρ(1) = θ₁ / (1 + θ₁²)")
rho1 = theta1 / (1 + theta1**2)
print(f"       = {theta1} / (1 + {theta1}²)")
print(f"       = {theta1} / (1 + {theta1**2})")
print(f"       = {theta1} / {1 + theta1**2}")
print(f"       = {rho1:.4f}")
print(f"  ρ(k) = 0  for all k > 1  (MA(1) cuts off at lag 1)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: ARIMA(p,d,q) FULL WALKTHROUGH
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: ARIMA(p,d,q) — FULL WALKTHROUGH")
print("-" * 50)
print("""
ARIMA = AutoRegressive Integrated Moving Average

  p = order of AR part (how many lagged y values)
  d = order of differencing (how many times to difference)
  q = order of MA part (how many lagged error terms)

Full ARIMA(p,d,q) model on differenced series wₜ = Δᵈyₜ:

  wₜ = c + φ₁wₜ₋₁ + ... + φₚwₜ₋ₚ + εₜ + θ₁εₜ₋₁ + ... + θ_qεₜ₋q

  Where wₜ = yₜ - yₜ₋₁  if d=1  (1st difference)

  AIC = -2 × log(L) + 2k     (k = number of params)
  BIC = -2 × log(L) + k×ln(n)
  Lower AIC/BIC = better model fit (penalizes complexity)
""")

# Manual ARIMA(1,1,1) simulation
print("ARIMA(1,1,1) Manual Simulation:")
print("  Model: Δyₜ = c + φ₁Δyₜ₋₁ + εₜ + θ₁εₜ₋₁")
print("  With: c=1, φ₁=0.6, θ₁=0.3")

c_arima, phi_arima, theta_arima = 1.0, 0.6, 0.3
np.random.seed(7)
eps_arima = np.random.normal(0, 1, 8)

y_arima = [100.0, 103.0]  # initial values
diffs = [y_arima[1] - y_arima[0]]  # Δy₂

print(f"\n  Initial values: y₁={y_arima[0]}, y₂={y_arima[1]}")
print(f"  Δy₂ = y₂ - y₁ = {diffs[0]}")

for t in range(2, 8):
    eps_t   = eps_arima[t]
    eps_t1  = eps_arima[t-1]
    dw_prev = diffs[-1]
    dw_t = c_arima + phi_arima * dw_prev + eps_t + theta_arima * eps_t1
    y_new = y_arima[-1] + dw_t
    diffs.append(dw_t)
    y_arima.append(y_new)
    print(f"\n  t={t+1}:")
    print(f"    εₜ = {eps_t:.4f},  εₜ₋₁ = {eps_t1:.4f}")
    print(f"    Δyₜ = c + φ₁×Δyₜ₋₁ + εₜ + θ₁×εₜ₋₁")
    print(f"        = {c_arima} + {phi_arima}×{dw_prev:.4f} + {eps_t:.4f} + {theta_arima}×{eps_t1:.4f}")
    print(f"        = {c_arima} + {phi_arima*dw_prev:.4f} + {eps_t:.4f} + {theta_arima*eps_t1:.4f}")
    print(f"        = {dw_t:.4f}")
    print(f"    yₜ = yₜ₋₁ + Δyₜ = {y_arima[-2]:.4f} + {dw_t:.4f} = {y_new:.4f}")

print(f"\nARIMA(1,1,1) simulated series: {[round(v,4) for v in y_arima]}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: SARIMA(P,D,Q)(P,D,Q)s
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: SARIMA — SEASONAL ARIMA")
print("-" * 50)
print("""
SARIMA(p,d,q)(P,D,Q)s

  Non-seasonal part: ARIMA(p,d,q) applied to the series
  Seasonal part:     ARIMA(P,D,Q) at lags s, 2s, 3s, ...
  s = seasonal period (e.g., 12 for monthly, 4 for quarterly)

Full model uses BACKSHIFT operator B:
  Bʲyₜ = yₜ₋ⱼ  (shifts series back j steps)

  Seasonal differencing: Δₛyₜ = (1 - Bˢ)yₜ = yₜ - yₜ₋ₛ

  SARIMA(1,1,1)(1,1,1)₁₂:
    Φ(Bˢ) × φ(B) × (1-B) × (1-Bˢ) × yₜ = θ(B) × Θ(Bˢ) × εₜ

  where:
    φ(B)  = 1 - φ₁B              (non-seasonal AR)
    θ(B)  = 1 + θ₁B              (non-seasonal MA)
    Φ(Bˢ) = 1 - Φ₁Bˢ             (seasonal AR)
    Θ(Bˢ) = 1 + Θ₁Bˢ             (seasonal MA)
""")

# Seasonal differencing example
print("Seasonal Differencing (s=12):")
monthly = np.array([115, 120, 130, 125, 135, 140, 145, 150, 160, 155, 165, 170,
                    120, 128, 138, 133, 143, 149, 153, 159, 168, 163, 172, 178])

print(f"  Monthly series (24 months): {list(monthly)}")
print(f"\n  Seasonal differences Δ₁₂yₜ = yₜ - yₜ₋₁₂:")
for t in range(12, 24):
    sd = monthly[t] - monthly[t - 12]
    print(f"  Δ₁₂y{t+1} = y{t+1} - y{t-11} = {monthly[t]} - {monthly[t-12]} = {sd}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: EXPONENTIAL SMOOTHING (Holt-Winters)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: HOLT-WINTERS EXPONENTIAL SMOOTHING")
print("-" * 50)
print("""
Three components:
  Lₜ = level      (estimate of the series mean at time t)
  Tₜ = trend      (estimate of the slope at time t)
  Sₜ = seasonal   (estimate of seasonal pattern at time t)

Holt-Winters Additive Update Equations:
  Level:    Lₜ = α × (yₜ - Sₜ₋ₘ) + (1-α) × (Lₜ₋₁ + Tₜ₋₁)
  Trend:    Tₜ = β × (Lₜ - Lₜ₋₁)  + (1-β) × Tₜ₋₁
  Seasonal: Sₜ = γ × (yₜ - Lₜ)    + (1-γ) × Sₜ₋ₘ

  Forecast h steps ahead:
  ŷₜ₊h = Lₜ + h × Tₜ + Sₜ₊h₋ₘ

  Parameters: α ∈ [0,1], β ∈ [0,1], γ ∈ [0,1]
  Large α → more weight on recent observations (fast adaptation)
  Small α → smoother level (slow adaptation)
""")

# Step-by-step Holt-Winters with m=4 (quarterly)
alpha, beta, gamma_hw = 0.3, 0.2, 0.4
m = 4  # seasonal period

# 12 quarterly observations
y_hw = np.array([62.0, 65.0, 71.0, 60.0,
                  67.0, 70.0, 76.0, 64.0,
                  73.0, 76.0, 82.0, 69.0])

print(f"Quarterly data (m=4): {list(y_hw)}")
print(f"α={alpha}, β={beta}, γ={gamma_hw}")

# Initialize
L = np.mean(y_hw[:m])
T0 = (np.mean(y_hw[m:2*m]) - np.mean(y_hw[:m])) / m
S = [y_hw[i] - L for i in range(m)]

print(f"\n--- INITIALIZATION ---")
print(f"  L₀ = mean(y₁..y₄) = ({'+'.join(str(v) for v in y_hw[:m])}) / {m}")
print(f"     = {sum(y_hw[:m])} / {m} = {L:.4f}")
print(f"  T₀ = (mean(y₅..y₈) - mean(y₁..y₄)) / m")
print(f"     = ({np.mean(y_hw[m:2*m]):.4f} - {np.mean(y_hw[:m]):.4f}) / {m}")
print(f"     = {T0:.4f}")
print(f"  Initial seasonal factors S₁..S₄:")
for i in range(m):
    print(f"    S{i+1} = y{i+1} - L₀ = {y_hw[i]} - {L:.4f} = {S[i]:.4f}")

print(f"\n--- ITERATING HOLT-WINTERS ---")
L_curr = L
T_curr = T0
S_all = list(S) + [None] * (len(y_hw) - m)

for t in range(m, len(y_hw)):
    y_t = y_hw[t]
    s_prev = S_all[t - m]
    L_prev = L_curr
    T_prev = T_curr

    L_new = alpha * (y_t - s_prev) + (1 - alpha) * (L_prev + T_prev)
    T_new = beta * (L_new - L_prev) + (1 - beta) * T_prev
    S_new = gamma_hw * (y_t - L_new) + (1 - gamma_hw) * s_prev
    forecast_1 = L_new + T_new + S_all[t - m + 1 if t - m + 1 < m else t - m + 1 - m]

    S_all[t] = S_new

    print(f"\n  t={t+1}  y={y_t}")
    print(f"  Level:    L{t+1} = α(y{t+1} - S{t+1-m}) + (1-α)(L{t} + T{t})")
    print(f"           = {alpha}×({y_t} - {s_prev:.4f}) + {1-alpha}×({L_prev:.4f} + {T_prev:.4f})")
    print(f"           = {alpha}×{y_t - s_prev:.4f} + {1-alpha}×{L_prev + T_prev:.4f}")
    print(f"           = {alpha*(y_t - s_prev):.4f} + {(1-alpha)*(L_prev + T_prev):.4f}")
    print(f"           = {L_new:.4f}")
    print(f"  Trend:    T{t+1} = β(L{t+1} - L{t}) + (1-β)T{t}")
    print(f"           = {beta}×({L_new:.4f} - {L_prev:.4f}) + {1-beta}×{T_prev:.4f}")
    print(f"           = {beta*(L_new - L_prev):.4f} + {(1-beta)*T_prev:.4f}")
    print(f"           = {T_new:.4f}")
    print(f"  Seasonal: S{t+1} = γ(y{t+1} - L{t+1}) + (1-γ)S{t+1-m}")
    print(f"           = {gamma_hw}×({y_t} - {L_new:.4f}) + {1-gamma_hw}×{s_prev:.4f}")
    print(f"           = {gamma_hw*(y_t - L_new):.4f} + {(1-gamma_hw)*s_prev:.4f}")
    print(f"           = {S_new:.4f}")

    L_curr = L_new
    T_curr = T_new

print(f"\nFinal L={L_curr:.4f}, T={T_curr:.4f}")
print(f"\n--- FORECASTING (h-steps ahead) ---")
print(f"  ŷₙ₊ₕ = Lₙ + h×Tₙ + Sₙ₊ₕ₋ₘ")
for h in [1, 2, 3, 4]:
    s_idx = (len(y_hw) + h - 1 - m) % m
    s_val = S_all[s_idx] if S_all[s_idx] is not None else S[s_idx % m]
    fc = L_curr + h * T_curr + s_val
    print(f"  ŷ(n+{h}) = {L_curr:.4f} + {h}×{T_curr:.4f} + S[{s_idx+1}]({s_val:.4f}) = {fc:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: MODEL EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 7: FORECAST EVALUATION METRICS")
print("-" * 50)
print("""
Given actual values yₜ and forecasts ŷₜ:

  MAE  = (1/n) × Σ|yₜ - ŷₜ|            (Mean Absolute Error)
  MSE  = (1/n) × Σ(yₜ - ŷₜ)²           (Mean Squared Error)
  RMSE = √MSE                            (Root Mean Squared Error)
  MAPE = (100/n) × Σ|yₜ - ŷₜ|/|yₜ|    (Mean Absolute Pct Error)
""")

y_actual = np.array([120.0, 135.0, 128.0, 142.0, 155.0, 148.0])
y_forecast = np.array([118.0, 133.5, 130.0, 140.5, 152.0, 150.0])
n = len(y_actual)

print(f"Actual:   {list(y_actual)}")
print(f"Forecast: {list(y_forecast)}")
print(f"\nPer-observation errors:")
print(f"  {'t':<5} {'yₜ':<8} {'ŷₜ':<8} {'eₜ':<8} {'|eₜ|':<8} {'eₜ²':<12} {'|eₜ|/|yₜ|':<12}")
print(f"  {'-'*60}")

abs_errors, sq_errors, pct_errors = [], [], []
for t in range(n):
    e = y_actual[t] - y_forecast[t]
    abs_e = abs(e)
    sq_e = e**2
    pct_e = abs_e / abs(y_actual[t])
    abs_errors.append(abs_e)
    sq_errors.append(sq_e)
    pct_errors.append(pct_e)
    print(f"  {t+1:<5} {y_actual[t]:<8.1f} {y_forecast[t]:<8.1f} {e:<8.1f} {abs_e:<8.1f} {sq_e:<12.2f} {pct_e:<12.4f}")

mae  = np.mean(abs_errors)
mse  = np.mean(sq_errors)
rmse = np.sqrt(mse)
mape = np.mean(pct_errors) * 100

print(f"\nSums:  Σ|eₜ|={sum(abs_errors):.2f}, Σeₜ²={sum(sq_errors):.2f}, Σ|eₜ|/|yₜ|={sum(pct_errors):.4f}")
print(f"\nMAE  = {sum(abs_errors):.2f} / {n} = {mae:.4f}")
print(f"MSE  = {sum(sq_errors):.2f} / {n} = {mse:.4f}")
print(f"RMSE = √{mse:.4f} = {rmse:.4f}")
print(f"MAPE = ({sum(pct_errors)*100:.4f}% / {n}) × 100 = {mape:.4f}%")

print("\n" + "=" * 70)
print("ALL FORECASTING MODEL MATH COMPLETE")
print("=" * 70)
