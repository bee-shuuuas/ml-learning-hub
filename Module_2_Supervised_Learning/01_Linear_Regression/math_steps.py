"""
Linear Regression — Complete Step-by-Step Mathematical Walkthrough
Full symbolic derivation, every gradient descent iteration shown explicitly.
"""
import numpy as np

print("=" * 70)
print("LINEAR REGRESSION — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: THE MODEL
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: MODEL DEFINITION")
print("-" * 50)
print("\nSimple Linear Regression:")
print("  ŷ = w × x + b")
print("  where:")
print("    x  = input feature")
print("    w  = weight (slope)")
print("    b  = bias (intercept)")
print("    ŷ  = predicted value")

print("\nMultiple Linear Regression:")
print("  ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b")
print("  OR in vector form: ŷ = Xw + b")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: COST FUNCTION (MSE)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: COST FUNCTION — MEAN SQUARED ERROR")
print("-" * 50)
print("\nSymbolic Formula:")
print("  J(w,b) = (1/2m) × Σᵢ (ŷᵢ - yᵢ)²")
print("         = (1/2m) × Σᵢ (wxᵢ + b - yᵢ)²")
print("  where m = number of training samples")

# Example dataset
X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y = np.array([2.0, 3.5, 5.0, 6.5, 8.0])
m = len(X)
w_init, b_init = 1.2, 0.5  # initial guess

print(f"\nDataset:")
print(f"  X = {list(X)}")
print(f"  y = {list(y)}")
print(f"  m = {m}")
print(f"\nInitial parameters: w={w_init}, b={b_init}")

print(f"\nStep 1 — Compute predictions ŷᵢ = w×xᵢ + b:")
y_hat = w_init * X + b_init
print(f"  {'i':<4} {'xᵢ':<6} {'yᵢ':<6} {'ŷᵢ = {w}×xᵢ + {b}':<22} {'ŷᵢ':<8} {'(ŷᵢ-yᵢ)':<12} {'(ŷᵢ-yᵢ)²':<12}".format(w=w_init, b=b_init))
print(f"  {'-'*68}")
errors = []
sq_errors = []
for i in range(m):
    yh = w_init * X[i] + b_init
    err = yh - y[i]
    sq = err ** 2
    errors.append(err)
    sq_errors.append(sq)
    print(f"  {i+1:<4} {X[i]:<6} {y[i]:<6} {w_init}×{X[i]}+{b_init} = {w_init*X[i]+b_init:<8} {err:<12.4f} {sq:<12.4f}")

sum_sq = sum(sq_errors)
J = sum_sq / (2 * m)
print(f"\nStep 2 — Sum of squared errors:")
print(f"  Σ(ŷᵢ-yᵢ)² = {' + '.join([f'{s:.4f}' for s in sq_errors])}")
print(f"             = {sum_sq:.4f}")
print(f"\nStep 3 — Divide by 2m:")
print(f"  J(w,b) = {sum_sq:.4f} / (2×{m})")
print(f"  J(w,b) = {sum_sq:.4f} / {2*m}")
print(f"  J(w,b) = {J:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: GRADIENT DERIVATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: GRADIENT DERIVATION")
print("-" * 50)
print("\nWe minimize J(w,b) by computing partial derivatives:")
print("\nPartial derivative with respect to w:")
print("  ∂J/∂w = (1/m) × Σᵢ (ŷᵢ - yᵢ) × xᵢ")
print("\nPartial derivative with respect to b:")
print("  ∂J/∂b = (1/m) × Σᵢ (ŷᵢ - yᵢ)")

print(f"\nSubstitution (using w={w_init}, b={b_init}):")
print(f"\n∂J/∂w:")
terms_dw = [errors[i] * X[i] for i in range(m)]
for i in range(m):
    print(f"  i={i+1}: (ŷ{i+1}-y{i+1})×x{i+1} = {errors[i]:.4f} × {X[i]} = {terms_dw[i]:.4f}")
sum_dw = sum(terms_dw)
dw = sum_dw / m
print(f"  Σ = {' + '.join([f'{t:.4f}' for t in terms_dw])}")
print(f"  Σ = {sum_dw:.4f}")
print(f"  ∂J/∂w = {sum_dw:.4f} / {m} = {dw:.4f}")

print(f"\n∂J/∂b:")
for i in range(m):
    print(f"  i={i+1}: (ŷ{i+1}-y{i+1}) = {errors[i]:.4f}")
sum_db = sum(errors)
db = sum_db / m
print(f"  Σ = {' + '.join([f'{e:.4f}' for e in errors])}")
print(f"  Σ = {sum_db:.4f}")
print(f"  ∂J/∂b = {sum_db:.4f} / {m} = {db:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: GRADIENT DESCENT — ITERATION BY ITERATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: GRADIENT DESCENT ITERATIONS")
print("-" * 50)
print("\nUpdate Rules:")
print("  w_new = w - α × ∂J/∂w")
print("  b_new = b - α × ∂J/∂b")
print("  where α = learning rate")

alpha = 0.05
w, b = 0.0, 0.0
n_epochs_show = 10

print(f"\nStarting values: w={w}, b={b}")
print(f"Learning rate α = {alpha}")
print(f"\nShowing first {n_epochs_show} epochs:")
print(f"  {'Epoch':<8} {'w':<10} {'b':<10} {'dw':<10} {'db':<10} {'J(w,b)':<12}")
print(f"  {'-'*60}")

for epoch in range(n_epochs_show):
    y_hat_curr = w * X + b
    errors_curr = y_hat_curr - y
    J_curr = np.mean(errors_curr ** 2) / 2
    dw_curr = np.mean(errors_curr * X)
    db_curr = np.mean(errors_curr)

    print(f"  {epoch:<8} {w:<10.4f} {b:<10.4f} {dw_curr:<10.4f} {db_curr:<10.4f} {J_curr:<12.6f}")
    print(f"            w_new = {w:.4f} - {alpha}×{dw_curr:.4f} = {w - alpha*dw_curr:.4f}")
    print(f"            b_new = {b:.4f} - {alpha}×{db_curr:.4f} = {b - alpha*db_curr:.4f}")

    w = w - alpha * dw_curr
    b = b - alpha * db_curr

print(f"\n... (training continues until convergence)")

# Train fully
w, b = 0.0, 0.0
for _ in range(10000):
    y_hat_curr = w * X + b
    errors_curr = y_hat_curr - y
    dw_curr = np.mean(errors_curr * X)
    db_curr = np.mean(errors_curr)
    w -= alpha * dw_curr
    b -= alpha * db_curr

print(f"\nAfter 10000 epochs:")
print(f"  w = {w:.6f}")
print(f"  b = {b:.6f}")
print(f"  True values: w=1.5, b=0.5 (approximately)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: NORMAL EQUATION (CLOSED-FORM SOLUTION)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: NORMAL EQUATION (ANALYTICAL SOLUTION)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  θ = (XᵀX)⁻¹ Xᵀy")
print("  where θ = [b, w₁, w₂, ...] (all parameters)")
print("  X includes a column of 1s for the bias term")

X_mat = np.column_stack([np.ones(m), X])
print(f"\nDesign matrix X (with bias column of 1s):")
print(f"  {X_mat}")

XtX = X_mat.T @ X_mat
Xty = X_mat.T @ y

print(f"\nStep 1 — Compute XᵀX:")
print(f"  XᵀX = \n{XtX}")

print(f"\nStep 2 — Compute Xᵀy:")
print(f"  Xᵀy = {Xty}")

print(f"\nStep 3 — Compute (XᵀX)⁻¹:")
XtX_inv = np.linalg.inv(XtX)
print(f"  (XᵀX)⁻¹ = \n{XtX_inv.round(6)}")

theta = XtX_inv @ Xty
print(f"\nStep 4 — θ = (XᵀX)⁻¹ Xᵀy:")
print(f"  θ = {theta}")
print(f"  θ[0] = b = {theta[0]:.6f}  (intercept)")
print(f"  θ[1] = w = {theta[1]:.6f}  (slope)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: R² SCORE CALCULATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: R² SCORE — STEP BY STEP")
print("-" * 50)
print("\nSymbolic Formula:")
print("  R² = 1 - SS_residual / SS_total")
print("  SS_residual = Σ(yᵢ - ŷᵢ)²   (errors from our model)")
print("  SS_total    = Σ(yᵢ - ȳ)²    (errors from just using the mean)")

w_final, b_final = theta[1], theta[0]
y_pred_final = w_final * X + b_final
y_mean = np.mean(y)

print(f"\nw = {w_final:.6f}, b = {b_final:.6f}")
print(f"ȳ = {y_mean:.4f}")
print(f"\n{'i':<4} {'yᵢ':<8} {'ŷᵢ':<8} {'(yᵢ-ŷᵢ)²':<14} {'(yᵢ-ȳ)²':<14}")
print(f"{'-'*50}")
SS_res = 0
SS_tot = 0
for i in range(m):
    res = (y[i] - y_pred_final[i]) ** 2
    tot = (y[i] - y_mean) ** 2
    SS_res += res
    SS_tot += tot
    print(f"{i+1:<4} {y[i]:<8.2f} {y_pred_final[i]:<8.4f} {res:<14.6f} {tot:<14.6f}")

print(f"\nSS_residual = {SS_res:.6f}")
print(f"SS_total    = {SS_tot:.6f}")
R2 = 1 - SS_res / SS_tot
print(f"\nR² = 1 - {SS_res:.6f} / {SS_tot:.6f}")
print(f"R² = 1 - {SS_res/SS_tot:.6f}")
print(f"R² = {R2:.6f}")
print("\nInterpretation: R² measures the proportion of variance explained by the model.")
print(f"  R²=1.0 → perfect fit, R²=0.0 → model predicts the mean, R²<0 → worse than mean")

print("\n" + "=" * 70)
print("ALL LINEAR REGRESSION MATH COMPLETE")
print("=" * 70)
