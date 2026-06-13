"""
Dimensionality Reduction — Complete Step-by-Step Mathematical Walkthrough
PCA covariance matrix, eigenvectors, projection all computed numerically.
"""
import numpy as np

print("=" * 70)
print("DIMENSIONALITY REDUCTION — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: PCA STEP BY STEP
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: PCA — COMPLETE STEP-BY-STEP")
print("-" * 50)
print("\nAlgorithm:")
print("  1. Standardize data (zero mean, unit variance)")
print("  2. Compute covariance matrix C")
print("  3. Compute eigenvectors and eigenvalues of C")
print("  4. Sort eigenvectors by eigenvalue (descending)")
print("  5. Project data onto top-k eigenvectors")

X_raw = np.array([
    [2.5, 2.4],
    [0.5, 0.7],
    [2.2, 2.9],
    [1.9, 2.2],
    [3.1, 3.0],
    [2.3, 2.7],
    [2.0, 1.6],
    [1.0, 1.1],
    [1.5, 1.6],
    [1.1, 0.9]
])
n_samples, n_features = X_raw.shape

print(f"\nOriginal data X (n={n_samples}, d={n_features}):")
for i, x in enumerate(X_raw):
    print(f"  x_{i+1} = {x}")

# STEP 1: Mean centering
print(f"\n{'='*50}")
print(f"STEP 1: MEAN CENTERING")
mu = np.mean(X_raw, axis=0)
print(f"\nCompute mean for each feature:")
for j in range(n_features):
    vals = X_raw[:, j]
    total = sum(vals)
    mean_j = total / n_samples
    print(f"  Feature {j+1}: ({' + '.join([str(v) for v in vals])}) / {n_samples}")
    print(f"           = {total:.2f} / {n_samples} = {mean_j:.4f}")
print(f"\nμ = {mu}")

X_centered = X_raw - mu
print(f"\nCentered data X' = X - μ:")
for i, (x, xc) in enumerate(zip(X_raw, X_centered)):
    print(f"  x_{i+1} centered: {x} - {mu} = {xc.round(4)}")

# STEP 2: Covariance Matrix
print(f"\n{'='*50}")
print(f"STEP 2: COVARIANCE MATRIX")
print(f"\nSymbolic Formula:")
print(f"  C = (1/(n-1)) × X'ᵀ X'")
print(f"  Cᵢⱼ = (1/(n-1)) × Σₖ x'ₖᵢ × x'ₖⱼ")
print(f"\nManual computation:")
C = np.zeros((n_features, n_features))
for i in range(n_features):
    for j in range(n_features):
        terms = X_centered[:, i] * X_centered[:, j]
        C[i, j] = sum(terms) / (n_samples - 1)
        if i <= j:
            print(f"  C[{i+1},{j+1}] = ({' + '.join([f'{t:.4f}' for t in terms])}) / {n_samples-1}")
            print(f"         = {sum(terms):.4f} / {n_samples-1} = {C[i,j]:.6f}")

print(f"\nCovariance Matrix C:")
print(f"  [{C[0,0]:.6f}  {C[0,1]:.6f}]")
print(f"  [{C[1,0]:.6f}  {C[1,1]:.6f}]")

# STEP 3: Eigendecomposition
print(f"\n{'='*50}")
print(f"STEP 3: EIGENDECOMPOSITION")
print(f"\nSolve: C × v = λ × v")
print(f"where λ = eigenvalue, v = eigenvector")
print(f"\nFor 2×2 matrix: det(C - λI) = 0")
print(f"  (C₁₁-λ)(C₂₂-λ) - C₁₂×C₂₁ = 0")

a, b, c_val, d = C[0,0], C[0,1], C[1,0], C[1,1]
print(f"\nC₁₁={a:.6f}, C₁₂={b:.6f}, C₂₁={c_val:.6f}, C₂₂={d:.6f}")
print(f"\nCharacteristic polynomial:")
print(f"  ({a:.4f}-λ)({d:.4f}-λ) - ({b:.4f})×({c_val:.4f}) = 0")
print(f"  λ² - ({a:.4f}+{d:.4f})λ + ({a:.4f}×{d:.4f} - {b:.4f}×{c_val:.4f}) = 0")
trace = a + d
det = a*d - b*c_val
print(f"  λ² - {trace:.4f}λ + {det:.4f} = 0")
discriminant = trace**2 - 4*det
print(f"  Discriminant = {trace:.4f}² - 4×{det:.4f} = {trace**2:.4f} - {4*det:.4f} = {discriminant:.4f}")
lambda1 = (trace + np.sqrt(discriminant)) / 2
lambda2 = (trace - np.sqrt(discriminant)) / 2
print(f"  λ₁ = ({trace:.4f} + √{discriminant:.4f}) / 2 = ({trace:.4f} + {np.sqrt(discriminant):.4f}) / 2 = {lambda1:.6f}")
print(f"  λ₂ = ({trace:.4f} - √{discriminant:.4f}) / 2 = ({trace:.4f} - {np.sqrt(discriminant):.4f}) / 2 = {lambda2:.6f}")

eigenvalues, eigenvectors = np.linalg.eigh(C)
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print(f"\nEigenvalues (computed):  λ₁={eigenvalues[0]:.6f}, λ₂={eigenvalues[1]:.6f}")
print(f"Eigenvectors:")
print(f"  PC1 (λ₁={eigenvalues[0]:.4f}): v₁ = {eigenvectors[:,0].round(6)}")
print(f"  PC2 (λ₂={eigenvalues[1]:.4f}): v₂ = {eigenvectors[:,1].round(6)}")

# Explained variance ratio
total_var = sum(eigenvalues)
evr = eigenvalues / total_var
print(f"\nTotal variance = {eigenvalues[0]:.4f} + {eigenvalues[1]:.4f} = {total_var:.4f}")
print(f"EVR₁ = {eigenvalues[0]:.4f} / {total_var:.4f} = {evr[0]*100:.2f}%")
print(f"EVR₂ = {eigenvalues[1]:.4f} / {total_var:.4f} = {evr[1]*100:.2f}%")

# STEP 4: Project data
print(f"\n{'='*50}")
print(f"STEP 4: PROJECTION ONTO PC1 (dimensionality reduction)")
print(f"\nSymbolic Formula:")
print(f"  z = X' × V  (V = matrix of selected eigenvectors)")
print(f"  For 1D: zᵢ = x'ᵢ · v₁  (dot product)")

print(f"\nProjection of each point onto PC1 (v₁={eigenvectors[:,0].round(4)}):")
v1 = eigenvectors[:, 0]
for i, xc in enumerate(X_centered):
    terms = xc * v1
    z = sum(terms)
    print(f"  x'_{i+1} = {xc.round(4)}")
    print(f"    z = {xc[0]:.4f}×{v1[0]:.4f} + {xc[1]:.4f}×{v1[1]:.4f}")
    print(f"    z = {terms[0]:.4f} + {terms[1]:.4f} = {z:.4f}")

X_proj = X_centered @ v1
print(f"\nAll projections (PC1): {X_proj.round(4)}")
print(f"Variance of projections: {np.var(X_proj):.6f}")
print(f"Should equal λ₁ = {eigenvalues[0]:.6f} (verify)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: RECONSTRUCTION AND INFORMATION LOSS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: RECONSTRUCTION AND INFORMATION LOSS")
print("-" * 50)
print("\nSymbolic Formula:")
print("  X_reconstructed = Z × Vᵀ + μ")
print("  Information loss = ||X - X_reconstructed||²")

print(f"\nReconstruct from PC1 only:")
Z_1d = X_proj.reshape(-1, 1)
X_reconstructed = Z_1d @ v1.reshape(1, -1) + mu
recon_error = np.sum((X_raw - X_reconstructed) ** 2)

for i in range(n_samples):
    orig = X_raw[i]
    recon = X_reconstructed[i]
    err = sum((orig - recon)**2)
    print(f"  x_{i+1}: original={orig}, reconstructed={recon.round(4)}, err={err:.6f}")

print(f"\nTotal reconstruction error = {recon_error:.6f}")
print(f"Expected (= sum of dropped eigenvalues) = λ₂ × n = {eigenvalues[1]:.6f} × {n_samples} ≈ {eigenvalues[1]*n_samples:.6f}")

print("\n" + "=" * 70)
print("ALL DIMENSIONALITY REDUCTION MATH COMPLETE")
print("=" * 70)
