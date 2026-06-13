"""
Linear Regression — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

np.random.seed(42)

# ── 1. Simple Linear Regression ───────────────────────────────────────────────
print("=== 1. SIMPLE LINEAR REGRESSION ===")
X_simple = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
y_simple  = 2.5 * X_simple.flatten() + 3 + np.random.normal(0, 1, 10)

model_simple = LinearRegression()
model_simple.fit(X_simple, y_simple)

print(f"  Coefficient (slope) w = {model_simple.coef_[0]:.4f}")
print(f"  Intercept           b = {model_simple.intercept_:.4f}")
print(f"  True values: w=2.5, b=3")

y_pred_simple = model_simple.predict(X_simple)
r2 = r2_score(y_simple, y_pred_simple)
print(f"  R² score = {r2:.4f}")

# ── 2. Gradient Descent from Scratch ─────────────────────────────────────────
print("\n=== 2. GRADIENT DESCENT FROM SCRATCH ===")

def gradient_descent(X, y, lr=0.01, epochs=1000):
    n = len(y)
    w, b = 0.0, 0.0
    history = {'loss': [], 'w': [], 'b': []}
    for epoch in range(epochs):
        y_hat = w * X + b
        loss = np.mean((y_hat - y) ** 2)
        dw = (2/n) * np.dot(X, (y_hat - y))
        db = (2/n) * np.sum(y_hat - y)
        w -= lr * dw
        b -= lr * db
        history['loss'].append(loss)
        history['w'].append(w)
        history['b'].append(b)
    return w, b, history

X_gd = X_simple.flatten()
w_gd, b_gd, hist = gradient_descent(X_gd, y_simple, lr=0.01, epochs=500)
print(f"  After 500 epochs: w={w_gd:.4f}, b={b_gd:.4f}")
print(f"  Final MSE = {hist['loss'][-1]:.4f}")

# ── 3. Multiple Linear Regression ────────────────────────────────────────────
print("\n=== 3. MULTIPLE LINEAR REGRESSION ===")
n_samples = 200
X_multi = np.column_stack([
    np.random.uniform(20, 80, n_samples),   # age
    np.random.uniform(1000, 5000, n_samples), # sq_ft
    np.random.randint(1, 6, n_samples),       # bedrooms
])
y_multi = 50000 + 500*X_multi[:,0] + 100*X_multi[:,1] + 10000*X_multi[:,2] + np.random.normal(0, 5000, n_samples)

X_tr, X_te, y_tr, y_te = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

model_multi = LinearRegression()
model_multi.fit(X_tr, y_tr)
y_pred_multi = model_multi.predict(X_te)

print(f"  Coefficients: {model_multi.coef_.round(2)}")
print(f"  Intercept:    {model_multi.intercept_:.2f}")
print(f"  MAE  = {mean_absolute_error(y_te, y_pred_multi):.2f}")
print(f"  RMSE = {np.sqrt(mean_squared_error(y_te, y_pred_multi)):.2f}")
print(f"  R²   = {r2_score(y_te, y_pred_multi):.4f}")

# ── 4. Polynomial Regression ──────────────────────────────────────────────────
print("\n=== 4. POLYNOMIAL REGRESSION ===")
X_poly_raw = np.linspace(-3, 3, 100).reshape(-1, 1)
y_poly = 2*X_poly_raw.flatten()**2 - 3*X_poly_raw.flatten() + 1 + np.random.normal(0, 1, 100)

X_tr_p, X_te_p, y_tr_p, y_te_p = train_test_split(X_poly_raw, y_poly, test_size=0.2, random_state=42)

for degree in [1, 2, 3, 5]:
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('scaler', StandardScaler()),
        ('lr', LinearRegression())
    ])
    pipe.fit(X_tr_p, y_tr_p)
    y_p = pipe.predict(X_te_p)
    r2_p = r2_score(y_te_p, y_p)
    rmse_p = np.sqrt(mean_squared_error(y_te_p, y_p))
    print(f"  Degree {degree}: RMSE={rmse_p:.4f}, R²={r2_p:.4f}")

# ── 5. Ridge and Lasso Regularization ────────────────────────────────────────
print("\n=== 5. RIDGE vs LASSO ===")
X_reg = np.random.randn(100, 20)
y_reg = 3*X_reg[:,0] - 2*X_reg[:,1] + np.random.randn(100)

X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

for name, mdl in [('OLS', LinearRegression()),
                   ('Ridge α=1', Ridge(alpha=1.0)),
                   ('Ridge α=10', Ridge(alpha=10.0)),
                   ('Lasso α=0.1', Lasso(alpha=0.1)),
                   ('Lasso α=1', Lasso(alpha=1.0))]:
    mdl.fit(X_tr_r, y_tr_r)
    y_p = mdl.predict(X_te_r)
    r2_v = r2_score(y_te_r, y_p)
    if hasattr(mdl, 'coef_'):
        n_zero = sum(abs(c) < 1e-4 for c in mdl.coef_)
        print(f"  {name:<14}: R²={r2_v:.4f}, zero_weights={n_zero}")

# ── 6. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

axes[0, 0].scatter(X_simple, y_simple, label='Data', alpha=0.7)
axes[0, 0].plot(X_simple, y_pred_simple, 'r-', lw=2, label=f'y={model_simple.coef_[0]:.2f}x+{model_simple.intercept_:.2f}')
axes[0, 0].set_title('Simple Linear Regression')
axes[0, 0].legend()

axes[0, 1].plot(hist['loss'], 'b-')
axes[0, 1].set_title('Gradient Descent — Loss over Epochs')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('MSE Loss')

axes[1, 0].scatter(y_te, y_pred_multi, alpha=0.5)
axes[1, 0].plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], 'r--')
axes[1, 0].set_title('Multiple Regression: Actual vs Predicted')

residuals = y_te - y_pred_multi
axes[1, 1].hist(residuals, bins=20, color='purple', alpha=0.7, edgecolor='black')
axes[1, 1].axvline(0, color='red', linestyle='--')
axes[1, 1].set_title('Residual Distribution')

plt.tight_layout()
plt.savefig('linear_regression.png', dpi=100)
plt.show()
print("\nPlot saved.")
