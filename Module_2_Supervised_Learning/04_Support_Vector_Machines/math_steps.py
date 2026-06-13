"""
SVM — Complete Step-by-Step Mathematical Walkthrough
Margin, hyperplane, kernel trick, all computed symbolically and numerically.
"""
import numpy as np

print("=" * 70)
print("SVM — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: THE HYPERPLANE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: HYPERPLANE DEFINITION")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Hyperplane: wᵀx + b = 0")
print("  where:")
print("    w = weight vector (normal to hyperplane)")
print("    x = input feature vector")
print("    b = bias")
print("\n  Decision rule:")
print("    Classify as +1 if wᵀx + b ≥ 0")
print("    Classify as -1 if wᵀx + b < 0")

# 2D example: w=[1,1], b=-3 → line: x₁ + x₂ - 3 = 0 → x₂ = 3 - x₁
w = np.array([1.0, 1.0])
b = -3.0

test_points = np.array([[1, 1], [2, 2], [0, 3], [3, 1], [2, 3]])
labels = np.array([-1, 1, 1, 1, -1])

print(f"\nExample: w={w}, b={b}")
print(f"Hyperplane equation: {w[0]}×x₁ + {w[1]}×x₂ + ({b}) = 0")
print(f"                   → x₁ + x₂ = 3")

print(f"\nClassifying test points:")
print(f"  {'point':<12} {'wᵀx+b':<12} {'predicted':<12} {'actual':<10}")
print(f"  {'-'*46}")
for pt, lbl in zip(test_points, labels):
    z = np.dot(w, pt) + b
    pred = 1 if z >= 0 else -1
    print(f"  {str(list(pt)):<12} {w[0]}×{pt[0]}+{w[1]}×{pt[1]}+{b}={z:<6} {pred:<12} {lbl:<10}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: MARGIN CALCULATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: MARGIN CALCULATION")
print("-" * 50)
print("\nSymbolic Formulas:")
print("  Distance from point x to hyperplane = |wᵀx + b| / ||w||")
print("  ||w|| = √(w₁² + w₂² + ... + wₙ²)  (L2 norm of w)")
print("  Margin = 2 / ||w||")
print("  (margin is the distance between the two support hyperplanes)")

norm_w = np.linalg.norm(w)
margin = 2 / norm_w

print(f"\nw = {w}")
print(f"\nStep 1 — Compute ||w||:")
print(f"  ||w|| = √(w₁² + w₂²)")
print(f"        = √({w[0]}² + {w[1]}²)")
print(f"        = √({w[0]**2} + {w[1]**2})")
print(f"        = √{w[0]**2 + w[1]**2}")
print(f"        = {norm_w:.6f}")

print(f"\nStep 2 — Compute Margin:")
print(f"  Margin = 2 / ||w|| = 2 / {norm_w:.6f} = {margin:.6f}")

print(f"\nStep 3 — Distance from each support vector to the hyperplane:")
# Support vectors are the closest points: wᵀx + b = ±1
sv_pos = np.array([1, 2])  # on positive hyperplane: wᵀsv + b = +1
sv_neg = np.array([0, 2])  # on negative hyperplane

for sv, label in [(sv_pos, '+1'), (sv_neg, '-1')]:
    z = np.dot(w, sv) + b
    dist = abs(z) / norm_w
    print(f"  Support Vector {sv} (class {label}):")
    print(f"    wᵀsv + b = {w[0]}×{sv[0]} + {w[1]}×{sv[1]} + {b} = {z}")
    print(f"    distance = |{z}| / {norm_w:.4f} = {abs(z)}/{norm_w:.4f} = {dist:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: SVM OPTIMIZATION PROBLEM
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: SVM OPTIMIZATION PROBLEM")
print("-" * 50)
print("\nHard-Margin SVM (perfectly separable data):")
print("  Minimize:   (1/2) × ||w||²")
print("  Subject to: yᵢ(wᵀxᵢ + b) ≥ 1  for all i")
print("\n  Interpretation:")
print("    Maximize margin (= 2/||w||) = minimize ||w||²")
print("    Subject to: all points correctly classified with margin ≥ 1")

print("\nSoft-Margin SVM (with slack variables ξᵢ):")
print("  Minimize:   (1/2)||w||² + C × Σᵢ ξᵢ")
print("  Subject to: yᵢ(wᵀxᵢ + b) ≥ 1 - ξᵢ")
print("              ξᵢ ≥ 0  for all i")
print("\n  where:")
print("    ξᵢ = slack variable (how much point i violates the margin)")
print("    C  = trade-off parameter:")
print("         Large C → small margin, few misclassifications")
print("         Small C → large margin, more misclassifications allowed")

print("\nNumerical check of constraints:")
w_svm = np.array([0.5, 0.5])
b_svm = -1.5
X_data = np.array([[1, 2], [3, 3], [2, 4], [0, 1], [1, 0], [2, 1]])
y_data = np.array([1,    1,    1,   -1,   -1,   -1])

print(f"\nw={w_svm}, b={b_svm}")
print(f"  {'i':<4} {'x':<10} {'y':<6} {'yᵢ(wᵀxᵢ+b)':<20} {'≥1?':<8} {'ξᵢ':<8}")
print(f"  {'-'*56}")
for i, (x, lbl) in enumerate(zip(X_data, y_data)):
    z = np.dot(w_svm, x) + b_svm
    functional_margin = lbl * z
    xi = max(0, 1 - functional_margin)
    satisfied = "YES" if functional_margin >= 1 else "NO"
    print(f"  {i+1:<4} {str(list(x)):<10} {lbl:<6} {lbl}×({w_svm[0]}×{x[0]}+{w_svm[1]}×{x[1]}+{b_svm}) = {functional_margin:<10.4f} {satisfied:<8} {xi:<8.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: KERNEL TRICK
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: THE KERNEL TRICK")
print("-" * 50)
print("\nProblem: Data may not be linearly separable in original space.")
print("Solution: Map data to a higher-dimensional space φ(x) where it IS separable.")
print("Trick: We never compute φ(x) directly — we use the KERNEL FUNCTION:")
print("  K(xᵢ, xⱼ) = φ(xᵢ)ᵀ φ(xⱼ)")
print("  This computes the inner product in the high-dim space WITHOUT mapping!")

print("\n--- LINEAR KERNEL ---")
print("  K(xᵢ, xⱼ) = xᵢᵀ xⱼ")
x1 = np.array([2.0, 3.0])
x2 = np.array([1.0, 4.0])
linear_k = np.dot(x1, x2)
print(f"\n  x₁={x1}, x₂={x2}")
print(f"  K(x₁,x₂) = x₁ᵀx₂ = {x1[0]}×{x2[0]} + {x1[1]}×{x2[1]} = {x1[0]*x2[0]} + {x1[1]*x2[1]} = {linear_k}")

print("\n--- POLYNOMIAL KERNEL ---")
print("  K(xᵢ, xⱼ) = (xᵢᵀxⱼ + r)^d")
r, d = 1, 2
poly_k = (np.dot(x1, x2) + r) ** d
print(f"\n  r={r}, d={d}")
print(f"  K(x₁,x₂) = ({x1[0]}×{x2[0]} + {x1[1]}×{x2[1]} + {r})^{d}")
print(f"            = ({linear_k} + {r})^{d}")
print(f"            = ({linear_k + r})^{d}")
print(f"            = {poly_k}")

print("\n--- RBF (GAUSSIAN) KERNEL ---")
print("  K(xᵢ, xⱼ) = exp(-γ × ||xᵢ - xⱼ||²)")
gamma = 0.5
diff = x1 - x2
sq_dist = np.sum(diff ** 2)
rbf_k = np.exp(-gamma * sq_dist)
print(f"\n  γ={gamma}")
print(f"  x₁ - x₂ = {x1} - {x2} = {diff}")
print(f"  ||x₁ - x₂||² = {diff[0]}² + {diff[1]}² = {diff[0]**2} + {diff[1]**2} = {sq_dist}")
print(f"  K(x₁,x₂) = exp(-{gamma} × {sq_dist})")
print(f"            = exp(-{gamma * sq_dist})")
print(f"            = {rbf_k:.6f}")
print(f"\nNote: RBF kernel gives similarity between 0 and 1:")
print(f"  Same point: K(x,x) = exp(0) = 1.0 (maximum similarity)")
print(f"  Very different: K → exp(-∞) → 0 (minimum similarity)")

# RBF for various distances
print(f"\nRBF kernel value vs. distance (γ={gamma}):")
for dist in [0, 0.5, 1, 2, 5, 10]:
    k_val = np.exp(-gamma * dist**2)
    print(f"  ||x₁-x₂|| = {dist}: K = exp(-{gamma}×{dist}²) = exp(-{gamma*dist**2}) = {k_val:.6f}")

print("\n" + "=" * 70)
print("ALL SVM MATH COMPLETE")
print("=" * 70)
