"""
EDA — Complete Step-by-Step Mathematical Walkthrough
Every statistic computed symbolically then numerically with full substitution.
"""
import numpy as np

print("=" * 70)
print("EDA — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

data = np.array([23, 45, 31, 67, 29, 52, 41, 38, 55, 44])
n = len(data)
print(f"\nDataset: {list(data)}")
print(f"n = {n}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: MEAN
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: ARITHMETIC MEAN")
print("-" * 50)
print("\nSymbolic Formula:")
print("  μ = (1/n) × Σᵢ xᵢ   for i = 1 to n")

print(f"\nSubstitution:")
print(f"  μ = (1/{n}) × ({' + '.join(map(str, data))})")
total = sum(data)
print(f"  μ = (1/{n}) × {total}")
mean = total / n
print(f"  μ = {total}/{n}")
print(f"  μ = {mean:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: MEDIAN
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: MEDIAN")
print("-" * 50)
print("\nSymbolic Formula:")
print("  If n is odd:  median = x[(n+1)/2]  (middle value)")
print("  If n is even: median = (x[n/2] + x[n/2+1]) / 2")

sorted_data = sorted(data)
print(f"\nStep 1 — Sort data:")
print(f"  {sorted_data}")
print(f"\nStep 2 — n = {n} → {'even' if n%2==0 else 'odd'}")
if n % 2 == 0:
    idx1, idx2 = n // 2 - 1, n // 2
    m1, m2 = sorted_data[idx1], sorted_data[idx2]
    median = (m1 + m2) / 2
    print(f"  median = (x[{idx1+1}] + x[{idx2+1}]) / 2")
    print(f"  median = ({m1} + {m2}) / 2")
    print(f"  median = {m1 + m2} / 2")
    print(f"  median = {median}")
else:
    idx = n // 2
    median = sorted_data[idx]
    print(f"  median = x[{idx+1}] = {median}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: VARIANCE AND STANDARD DEVIATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: VARIANCE AND STANDARD DEVIATION")
print("-" * 50)
print("\nSymbolic Formulas:")
print("  Population Variance: σ² = (1/n)   × Σ(xᵢ - μ)²")
print("  Sample Variance:     s² = (1/n-1) × Σ(xᵢ - μ)²")
print("  Standard Deviation:  σ  = √(σ²)")

print(f"\nμ = {mean:.4f}")
print(f"\nStep 1 — Compute (xᵢ - μ) and (xᵢ - μ)² for each value:")
print(f"  {'i':<4} {'xᵢ':<6} {'(xᵢ - μ)':<12} {'(xᵢ - μ)²':<14}")
print(f"  {'-'*40}")
deviations = []
sq_devs = []
for i, x in enumerate(data):
    d = x - mean
    sd = d ** 2
    deviations.append(d)
    sq_devs.append(sd)
    print(f"  {i+1:<4} {x:<6} {d:<12.4f} {sd:<14.4f}")

sum_sq = sum(sq_devs)
print(f"\n  Σ(xᵢ - μ)² = {' + '.join([f'{s:.4f}' for s in sq_devs])}")
print(f"             = {sum_sq:.4f}")

pop_var = sum_sq / n
sam_var = sum_sq / (n - 1)
pop_std = np.sqrt(pop_var)
sam_std = np.sqrt(sam_var)

print(f"\nStep 2 — Population variance:")
print(f"  σ² = {sum_sq:.4f} / {n} = {pop_var:.4f}")
print(f"\nStep 3 — Sample variance:")
print(f"  s² = {sum_sq:.4f} / {n-1} = {sam_var:.4f}")
print(f"\nStep 4 — Standard deviation:")
print(f"  σ  = √({pop_var:.4f}) = {pop_std:.4f}")
print(f"  s  = √({sam_var:.4f}) = {sam_std:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: SKEWNESS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: SKEWNESS")
print("-" * 50)
print("\nSymbolic Formula (Fisher's moment coefficient):")
print("  Skew = [n / ((n-1)(n-2))] × Σ((xᵢ - μ) / s)³")

print(f"\nStep 1 — Compute standardized values (xᵢ - μ)/s and their cubes:")
print(f"  s = {sam_std:.4f}")
print(f"  {'i':<4} {'xᵢ':<6} {'(xᵢ-μ)/s':<14} {'((xᵢ-μ)/s)³':<16}")
print(f"  {'-'*42}")
z_cubes = []
for i, x in enumerate(data):
    z = (x - mean) / sam_std
    z3 = z ** 3
    z_cubes.append(z3)
    print(f"  {i+1:<4} {x:<6} {z:<14.6f} {z3:<16.6f}")

sum_z3 = sum(z_cubes)
coeff = n / ((n - 1) * (n - 2))
skew = coeff * sum_z3

print(f"\nStep 2 — Sum of cubed z-scores:")
print(f"  Σz³ = {sum_z3:.6f}")
print(f"\nStep 3 — Correction coefficient:")
print(f"  n / ((n-1)(n-2)) = {n} / ({n-1}×{n-2}) = {n} / {(n-1)*(n-2)} = {coeff:.6f}")
print(f"\nStep 4 — Skewness:")
print(f"  Skew = {coeff:.6f} × {sum_z3:.6f} = {skew:.6f}")
print(f"\nInterpretation:")
if skew > 0.5:
    print(f"  Positive skew ({skew:.4f}) → long right tail (more low values)")
elif skew < -0.5:
    print(f"  Negative skew ({skew:.4f}) → long left tail (more high values)")
else:
    print(f"  Approximately symmetric ({skew:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: PEARSON CORRELATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: PEARSON CORRELATION COEFFICIENT")
print("-" * 50)

x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
n_corr = len(x)

print("\nSymbolic Formula:")
print("  r = Σ((xᵢ - μ_x)(yᵢ - μ_y)) / (n × σ_x × σ_y)")
print("  OR equivalently:")
print("  r = [nΣxᵢyᵢ - ΣxᵢΣyᵢ] / √([nΣxᵢ² - (Σxᵢ)²][nΣyᵢ² - (Σyᵢ)²])")

print(f"\nx = {list(x)}")
print(f"y = {list(y)}")
print(f"n = {n_corr}")

mu_x = np.mean(x)
mu_y = np.mean(y)
print(f"\nμ_x = {mu_x:.4f}")
print(f"μ_y = {mu_y:.4f}")

print(f"\nStep 1 — Compute (xᵢ - μ_x), (yᵢ - μ_y), and their product:")
print(f"  {'i':<4} {'xᵢ':<6} {'yᵢ':<6} {'(xᵢ-μ_x)':<12} {'(yᵢ-μ_y)':<12} {'product':<12}")
print(f"  {'-'*52}")
products = []
dx_list = []
dy_list = []
for i in range(n_corr):
    dx = x[i] - mu_x
    dy = y[i] - mu_y
    prod = dx * dy
    products.append(prod)
    dx_list.append(dx)
    dy_list.append(dy)
    print(f"  {i+1:<4} {x[i]:<6} {y[i]:<6} {dx:<12.4f} {dy:<12.4f} {prod:<12.4f}")

sum_prod = sum(products)
sum_dx2 = sum(d**2 for d in dx_list)
sum_dy2 = sum(d**2 for d in dy_list)

print(f"\nStep 2 — Sum of products: Σ(xᵢ-μ_x)(yᵢ-μ_y) = {sum_prod:.4f}")
print(f"Step 3 — Sum of squared deviations:")
print(f"  Σ(xᵢ-μ_x)² = {sum_dx2:.4f}")
print(f"  Σ(yᵢ-μ_y)² = {sum_dy2:.4f}")

denominator = np.sqrt(sum_dx2 * sum_dy2)
r = sum_prod / denominator

print(f"\nStep 4 — Compute r:")
print(f"  r = {sum_prod:.4f} / √({sum_dx2:.4f} × {sum_dy2:.4f})")
print(f"  r = {sum_prod:.4f} / √({sum_dx2 * sum_dy2:.4f})")
print(f"  r = {sum_prod:.4f} / {denominator:.4f}")
print(f"  r = {r:.6f}")
print(f"\nInterpretation:")
if abs(r) >= 0.7:
    print(f"  Strong {'positive' if r > 0 else 'negative'} correlation")
elif abs(r) >= 0.4:
    print(f"  Moderate {'positive' if r > 0 else 'negative'} correlation")
else:
    print(f"  Weak correlation")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: IQR OUTLIER DETECTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: IQR OUTLIER DETECTION")
print("-" * 50)
print("\nSymbolic Formulas:")
print("  Q1 = 25th percentile of data")
print("  Q3 = 75th percentile of data")
print("  IQR = Q3 - Q1")
print("  Lower fence = Q1 - 1.5 × IQR")
print("  Upper fence = Q3 + 1.5 × IQR")
print("  Outlier: any xᵢ < Lower fence OR xᵢ > Upper fence")

sample = np.array([10, 12, 11, 13, 10, 12, 11, 200, 9, 14])
sorted_sample = np.sort(sample)
print(f"\nData: {list(sample)}")
print(f"Sorted: {list(sorted_sample)}")

Q1 = np.percentile(sample, 25)
Q3 = np.percentile(sample, 75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

print(f"\nStep 1 — Q1 (25th percentile) = {Q1}")
print(f"Step 2 — Q3 (75th percentile) = {Q3}")
print(f"Step 3 — IQR = Q3 - Q1 = {Q3} - {Q1} = {IQR}")
print(f"Step 4 — Lower fence = {Q1} - 1.5 × {IQR} = {Q1} - {1.5*IQR} = {lower}")
print(f"Step 5 — Upper fence = {Q3} + 1.5 × {IQR} = {Q3} + {1.5*IQR} = {upper}")
print(f"\nStep 6 — Check each value:")
for v in sample:
    status = "OUTLIER" if v < lower or v > upper else "normal"
    print(f"  {v}: {lower:.1f} < {v} < {upper:.1f} → {status}")

print("\n" + "=" * 70)
print("ALL EDA MATH COMPLETE")
print("=" * 70)
