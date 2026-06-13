"""
Logistic Regression — Complete Step-by-Step Mathematical Walkthrough
Full sigmoid computation, loss, and gradient descent shown numerically.
"""
import numpy as np

print("=" * 70)
print("LOGISTIC REGRESSION — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: SIGMOID FUNCTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: SIGMOID FUNCTION")
print("-" * 50)
print("\nSymbolic Formula:")
print("  σ(z) = 1 / (1 + e^(-z))")
print("  where z = w₁x₁ + w₂x₂ + ... + b")
print("\nProperties:")
print("  σ(z) → 0  as z → -∞")
print("  σ(0) = 0.5  exactly")
print("  σ(z) → 1  as z → +∞")

print("\nStep-by-step computation for selected z values:")
for z in [-5, -2, -0.5, 0, 0.5, 2, 5]:
    e_neg_z = np.exp(-z)
    denom = 1 + e_neg_z
    sigma = 1 / denom
    print(f"\n  z = {z}:")
    print(f"    e^(-{z}) = e^({-z}) = {e_neg_z:.6f}")
    print(f"    1 + e^(-z) = 1 + {e_neg_z:.6f} = {denom:.6f}")
    print(f"    σ({z}) = 1 / {denom:.6f} = {sigma:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: FORWARD PASS — COMPUTING PREDICTIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: FORWARD PASS")
print("-" * 50)

# Small dataset: 2 features (study_hours, sleep_hours), target = pass(1)/fail(0)
X = np.array([[2, 8], [5, 6], [1, 9], [7, 5], [3, 7], [6, 4]])
y = np.array([0,    1,    0,    1,    0,    1])
m, n_feat = X.shape

# Initial weights
w = np.array([0.3, -0.2])
b = 0.1

print(f"\nDataset:")
print(f"  Features X (study_hours, sleep_hours):\n{X}")
print(f"  Labels y: {list(y)}")
print(f"\nInitial parameters:")
print(f"  w = {w}")
print(f"  b = {b}")

print(f"\nStep 1 — Compute linear combination z = Xw + b:")
print(f"  Formula: zᵢ = w₁×x₁ᵢ + w₂×x₂ᵢ + b")
print(f"  {'i':<4} {'x₁':<6} {'x₂':<6} {'z = w₁x₁+w₂x₂+b':<30} {'z value':<10} {'σ(z)':<10} {'actual y':<10}")
print(f"  {'-'*74}")
z_vals = X @ w + b
sigma_vals = 1 / (1 + np.exp(-z_vals))
for i in range(m):
    z = w[0]*X[i,0] + w[1]*X[i,1] + b
    s = 1 / (1 + np.exp(-z))
    print(f"  {i+1:<4} {X[i,0]:<6} {X[i,1]:<6} "
          f"{w[0]}×{X[i,0]}+({w[1]})×{X[i,1]}+{b} = {z:<10.4f} {s:<10.4f} {y[i]:<10}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: BINARY CROSS-ENTROPY LOSS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: BINARY CROSS-ENTROPY LOSS (LOG LOSS)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  J(w,b) = -(1/m) × Σᵢ [ yᵢ×log(ŷᵢ) + (1-yᵢ)×log(1-ŷᵢ) ]")
print("\nIntuition:")
print("  When yᵢ=1: loss = -log(ŷᵢ) → pushes ŷᵢ toward 1")
print("  When yᵢ=0: loss = -log(1-ŷᵢ) → pushes ŷᵢ toward 0")

print(f"\nStep-by-step loss computation:")
print(f"  {'i':<4} {'yᵢ':<6} {'ŷᵢ=σ(zᵢ)':<12} {'loss term':<30}")
print(f"  {'-'*52}")
losses = []
for i in range(m):
    yi = y[i]
    yhat = sigma_vals[i]
    if yi == 1:
        loss_term = -np.log(yhat + 1e-10)
        formula = f"-log({yhat:.4f})"
    else:
        loss_term = -np.log(1 - yhat + 1e-10)
        formula = f"-log(1-{yhat:.4f})=-log({1-yhat:.4f})"
    losses.append(loss_term)
    print(f"  {i+1:<4} {yi:<6} {yhat:<12.4f} {formula:<30} = {loss_term:.6f}")

total_loss = sum(losses)
J = total_loss / m
print(f"\nTotal loss = {' + '.join([f'{l:.6f}' for l in losses])}")
print(f"           = {total_loss:.6f}")
print(f"\nJ(w,b) = {total_loss:.6f} / {m} = {J:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: GRADIENTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: GRADIENT COMPUTATION")
print("-" * 50)
print("\nSymbolic Formulas:")
print("  ∂J/∂w = (1/m) × Xᵀ × (σ(z) - y)")
print("  ∂J/∂b = (1/m) × Σᵢ (σ(zᵢ) - yᵢ)")
print("\nNote: The gradient for logistic regression is the same form as")
print("      linear regression, but uses σ(z) instead of z directly.")

errors = sigma_vals - y
print(f"\nErrors (ŷᵢ - yᵢ):")
for i in range(m):
    print(f"  i={i+1}: {sigma_vals[i]:.4f} - {y[i]} = {errors[i]:.4f}")

print(f"\nGradient ∂J/∂w (vector, one per feature):")
for j in range(n_feat):
    terms = [X[i, j] * errors[i] for i in range(m)]
    grad_wj = sum(terms) / m
    print(f"  ∂J/∂w{j+1}:")
    for i in range(m):
        print(f"    i={i+1}: x_{j+1},{i+1} × err{i+1} = {X[i,j]} × {errors[i]:.4f} = {X[i,j]*errors[i]:.4f}")
    print(f"  Σ = {sum(terms):.4f}")
    print(f"  ∂J/∂w{j+1} = {sum(terms):.4f} / {m} = {grad_wj:.4f}")

grad_b_terms = list(errors)
grad_b = sum(grad_b_terms) / m
print(f"\nGradient ∂J/∂b:")
print(f"  Σ errors = {' + '.join([f'{e:.4f}' for e in grad_b_terms])} = {sum(grad_b_terms):.4f}")
print(f"  ∂J/∂b = {sum(grad_b_terms):.4f} / {m} = {grad_b:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: GRADIENT DESCENT ITERATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: GRADIENT DESCENT — ITERATION BY ITERATION")
print("-" * 50)

alpha = 0.1
w = np.array([0.0, 0.0])
b = 0.0
n_show = 8

print(f"Initial: w={w}, b={b}, α={alpha}")
print(f"\nShowing {n_show} iterations:")

for epoch in range(n_show):
    z = X @ w + b
    y_hat = 1 / (1 + np.exp(-z))
    errors = y_hat - y
    J_curr = -np.mean(y * np.log(y_hat + 1e-10) + (1-y) * np.log(1 - y_hat + 1e-10))
    grad_w = X.T @ errors / m
    grad_b = np.mean(errors)

    print(f"\n--- Epoch {epoch+1} ---")
    print(f"  Current: w={w.round(4)}, b={b:.4f}")
    print(f"  z = Xw + b = {z.round(4)}")
    print(f"  ŷ = σ(z) = {y_hat.round(4)}")
    print(f"  errors = ŷ - y = {errors.round(4)}")
    print(f"  J(w,b) = {J_curr:.6f}")
    print(f"  ∂J/∂w = {grad_w.round(4)}")
    print(f"  ∂J/∂b = {grad_b:.4f}")
    print(f"  w_new = {w.round(4)} - {alpha}×{grad_w.round(4)} = {(w - alpha*grad_w).round(4)}")
    print(f"  b_new = {b:.4f} - {alpha}×{grad_b:.4f} = {b - alpha*grad_b:.4f}")

    w = w - alpha * grad_w
    b = b - alpha * grad_b

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: DECISION BOUNDARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: DECISION BOUNDARY")
print("-" * 50)
print("\nThe decision boundary is where σ(z) = 0.5")
print("This occurs when z = 0:")
print("  w₁x₁ + w₂x₂ + b = 0")
print("  Solving for x₂: x₂ = -(w₁x₁ + b) / w₂")

print(f"\nWith final weights w={w.round(4)}, b={b:.4f}:")
if abs(w[1]) > 1e-8:
    for x1_val in [1, 2, 3, 4, 5, 6, 7]:
        x2_boundary = -(w[0]*x1_val + b) / w[1]
        print(f"  x₁={x1_val}: x₂ = -({w[0]:.4f}×{x1_val}+{b:.4f}) / {w[1]:.4f} = {x2_boundary:.4f}")
    print(f"\nPoints ABOVE the line (x₂ > boundary) → predicted Class 0 or 1 depending on w₂ sign")

print("\n" + "=" * 70)
print("ALL LOGISTIC REGRESSION MATH COMPLETE")
print("=" * 70)
