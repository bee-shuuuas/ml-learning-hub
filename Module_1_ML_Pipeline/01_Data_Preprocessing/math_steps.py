"""
Data Preprocessing — Complete Step-by-Step Mathematical Walkthrough
Every formula shown symbolically, then substituted with real numbers, then calculated.
"""
import numpy as np

print("=" * 70)
print("DATA PREPROCESSING — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 1: MEAN IMPUTATION
# ──────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: MEAN IMPUTATION")
print("-" * 50)

# Raw age column with missing values
age_raw = [25, None, 35, 28, None, 45, 22, 38, None, 50]
age_values = [x for x in age_raw if x is not None]

print("\nSymbolic Formula:")
print("  μ = (Σ xᵢ) / n    where xᵢ are the non-missing values, n = count")

print("\nKnown age values (excluding None):", age_values)
n = len(age_values)
total = sum(age_values)
mean_age = total / n

print(f"\nStep 1 — Sum all known values:")
print(f"  Σ xᵢ = {' + '.join(map(str, age_values))}")
print(f"  Σ xᵢ = {total}")

print(f"\nStep 2 — Count of known values:")
print(f"  n = {n}")

print(f"\nStep 3 — Compute mean:")
print(f"  μ = {total} / {n}")
print(f"  μ = {mean_age:.4f}")

# Fill in missing
age_filled = [mean_age if x is None else x for x in age_raw]
print(f"\nStep 4 — Replace None with μ = {mean_age:.4f}:")
print(f"  Original: {age_raw}")
print(f"  Filled:   {[round(x, 2) for x in age_filled]}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 2: STANDARDIZATION (Z-SCORE NORMALIZATION)
# ──────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 2: STANDARDIZATION (Z-SCORE)")
print("-" * 50)

age = np.array(age_filled)

print("\nSymbolic Formula:")
print("  z = (x - μ) / σ")
print("  where:")
print("    x  = original value")
print("    μ  = mean of the feature")
print("    σ  = standard deviation of the feature")
print("    z  = standardized value (zero mean, unit variance)")

n_age = len(age)
mu = np.mean(age)
sigma = np.std(age)

print(f"\nStep 1 — Compute mean (μ):")
print(f"  μ = ({' + '.join([str(round(a,2)) for a in age])}) / {n_age}")
print(f"  μ = {sum(age):.4f} / {n_age}")
print(f"  μ = {mu:.4f}")

print(f"\nStep 2 — Compute variance (σ²):")
print(f"  σ² = (1/n) × Σ(xᵢ - μ)²")
deviations = age - mu
squared_devs = deviations ** 2
for i, (a, d, sd) in enumerate(zip(age, deviations, squared_devs)):
    print(f"    i={i+1}: ({round(a,2)} - {mu:.4f})² = ({d:.4f})² = {sd:.4f}")
var = np.mean(squared_devs)
print(f"  Sum of squared deviations = {sum(squared_devs):.4f}")
print(f"  σ² = {sum(squared_devs):.4f} / {n_age} = {var:.4f}")

print(f"\nStep 3 — Compute standard deviation (σ):")
print(f"  σ = √(σ²) = √({var:.4f}) = {sigma:.4f}")

print(f"\nStep 4 — Apply z-score formula to each value:")
z_scores = (age - mu) / sigma
for i, (a, z) in enumerate(zip(age, z_scores)):
    print(f"  i={i+1}: z = ({round(a,2)} - {mu:.4f}) / {sigma:.4f} = {(a-mu):.4f} / {sigma:.4f} = {z:.4f}")

print(f"\nFinal z-scores: {z_scores.round(4)}")
print(f"Verification — Mean of z-scores: {np.mean(z_scores):.10f} (should be ~0)")
print(f"Verification — Std of z-scores:  {np.std(z_scores):.10f} (should be ~1)")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 3: MIN-MAX NORMALIZATION
# ──────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 3: MIN-MAX NORMALIZATION")
print("-" * 50)

income = np.array([50000, 60000, 72000, 55000, 72000, 80000, 45000, 62000, 62000, 90000])

print("\nSymbolic Formula:")
print("  x_norm = (x - x_min) / (x_max - x_min)")
print("  Result range: [0, 1]")

x_min = np.min(income)
x_max = np.max(income)

print(f"\nStep 1 — Find minimum:")
print(f"  x_min = min({list(income)}) = {x_min}")

print(f"\nStep 2 — Find maximum:")
print(f"  x_max = max({list(income)}) = {x_max}")

print(f"\nStep 3 — Compute range:")
print(f"  range = x_max - x_min = {x_max} - {x_min} = {x_max - x_min}")

print(f"\nStep 4 — Apply formula to each value:")
income_norm = (income - x_min) / (x_max - x_min)
for i, (val, norm) in enumerate(zip(income, income_norm)):
    print(f"  i={i+1}: ({val} - {x_min}) / ({x_max} - {x_min})")
    print(f"        = {val - x_min} / {x_max - x_min}")
    print(f"        = {norm:.6f}")

print(f"\nNormalized income: {income_norm.round(4)}")
print(f"Min after normalization: {income_norm.min()} (should be 0)")
print(f"Max after normalization: {income_norm.max()} (should be 1)")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 4: ROBUST SCALING
# ──────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 4: ROBUST SCALING (IQR-BASED)")
print("-" * 50)

data_with_outlier = np.array([10, 12, 11, 13, 10, 12, 11, 200])

print("\nSymbolic Formula:")
print("  x_robust = (x - Q2) / (Q3 - Q1)")
print("  where:")
print("    Q1 = 25th percentile")
print("    Q2 = 50th percentile (median)")
print("    Q3 = 75th percentile")
print("    IQR = Q3 - Q1 (Interquartile Range)")

print(f"\nData (with outlier): {list(data_with_outlier)}")

Q1 = np.percentile(data_with_outlier, 25)
Q2 = np.percentile(data_with_outlier, 50)
Q3 = np.percentile(data_with_outlier, 75)
IQR = Q3 - Q1

print(f"\nStep 1 — Sort data: {sorted(data_with_outlier)}")
print(f"\nStep 2 — Compute percentiles:")
print(f"  Q1 (25th percentile) = {Q1}")
print(f"  Q2 (50th percentile) = {Q2}")
print(f"  Q3 (75th percentile) = {Q3}")
print(f"  IQR = Q3 - Q1 = {Q3} - {Q1} = {IQR}")

print(f"\nStep 3 — Apply robust scaling:")
robust_scaled = (data_with_outlier - Q2) / IQR
for i, (x, r) in enumerate(zip(data_with_outlier, robust_scaled)):
    print(f"  i={i+1}: ({x} - {Q2}) / {IQR} = {x - Q2} / {IQR} = {r:.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 5: ONE-HOT ENCODING
# ──────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 5: ONE-HOT ENCODING")
print("-" * 50)

cities = ['NY', 'LA', 'NY', 'SF', 'LA', 'SF', 'NY', 'LA', 'SF', 'NY']
unique_cities = sorted(set(cities))

print("\nConcept:")
print("  Each category becomes a binary column (0 or 1).")
print(f"  Categories: {unique_cities}")
print("  Rule: column[category] = 1 if that row's city matches, else 0")

print(f"\nEncoding table:")
print(f"  {'City':<6} | {'city_LA':<8} | {'city_NY':<8} | {'city_SF':<8}")
print(f"  {'-'*40}")
for city in cities:
    la = 1 if city == 'LA' else 0
    ny = 1 if city == 'NY' else 0
    sf = 1 if city == 'SF' else 0
    print(f"  {city:<6} | {la:<8} | {ny:<8} | {sf:<8}")

print("\nNote: Typically we DROP one column to avoid multicollinearity")
print("  (LA, NY) → SF is implied when both LA=0 and NY=0)")

# ──────────────────────────────────────────────────────────────────────────────
# SECTION 6: FEATURE SELECTION — F-STATISTIC
# ──────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 6: FEATURE SELECTION — F-STATISTIC (ANOVA)")
print("-" * 50)

print("\nSymbolic Formula:")
print("  F = (SS_between / df_between) / (SS_within / df_within)")
print("  where:")
print("    SS_between = sum of squared deviations of group means from overall mean")
print("    SS_within  = sum of squared deviations within each group")
print("    df_between = k - 1  (k = number of groups/classes)")
print("    df_within  = N - k  (N = total samples)")

# Manual example
groups = {
    'class_0': np.array([2.1, 2.5, 1.8, 2.3, 2.0]),
    'class_1': np.array([5.1, 5.5, 4.8, 5.3, 5.0]),
    'class_2': np.array([8.5, 9.0, 8.2, 8.8, 9.1])
}

all_vals = np.concatenate(list(groups.values()))
N = len(all_vals)
k = len(groups)
overall_mean = np.mean(all_vals)

print(f"\nData:")
for cls, vals in groups.items():
    print(f"  {cls}: {vals} → mean = {np.mean(vals):.4f}")

print(f"\nOverall mean (grand mean):")
print(f"  μ_grand = ({' + '.join([str(v) for v in all_vals])}) / {N}")
print(f"  μ_grand = {sum(all_vals):.1f} / {N} = {overall_mean:.4f}")

print(f"\nSS_between (variance BETWEEN groups):")
SS_between = 0
for cls, vals in groups.items():
    nj = len(vals)
    mj = np.mean(vals)
    contribution = nj * (mj - overall_mean) ** 2
    print(f"  {cls}: nⱼ={nj}, μⱼ={mj:.4f}")
    print(f"    {nj} × ({mj:.4f} - {overall_mean:.4f})²")
    print(f"    = {nj} × ({mj - overall_mean:.4f})²")
    print(f"    = {nj} × {(mj - overall_mean)**2:.4f}")
    print(f"    = {contribution:.4f}")
    SS_between += contribution

print(f"  Total SS_between = {SS_between:.4f}")

print(f"\nSS_within (variance WITHIN groups):")
SS_within = 0
for cls, vals in groups.items():
    mj = np.mean(vals)
    for v in vals:
        SS_within += (v - mj) ** 2
        print(f"  ({v} - {mj:.4f})² = ({v - mj:.4f})² = {(v-mj)**2:.4f}")

print(f"  Total SS_within = {SS_within:.4f}")

df_between = k - 1
df_within = N - k
MS_between = SS_between / df_between
MS_within = SS_within / df_within
F = MS_between / MS_within

print(f"\nDegrees of freedom:")
print(f"  df_between = k - 1 = {k} - 1 = {df_between}")
print(f"  df_within  = N - k = {N} - {k} = {df_within}")

print(f"\nMean squares:")
print(f"  MS_between = SS_between / df_between = {SS_between:.4f} / {df_between} = {MS_between:.4f}")
print(f"  MS_within  = SS_within  / df_within  = {SS_within:.4f}  / {df_within}  = {MS_within:.4f}")

print(f"\nF-statistic:")
print(f"  F = MS_between / MS_within = {MS_between:.4f} / {MS_within:.4f} = {F:.4f}")
print(f"\n  → Higher F-score = feature better separates classes")
print(f"  → F = {F:.4f} is very high → this feature is very informative")

print("\n" + "=" * 70)
print("ALL PREPROCESSING MATH COMPLETE")
print("=" * 70)
