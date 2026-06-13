"""
Dimensionality Reduction — Full Implementation (PCA, t-SNE, NMF, ICA)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, NMF, FastICA
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding
from sklearn.datasets import load_digits, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

np.random.seed(42)

# ── 1. PCA ────────────────────────────────────────────────────────────────────
print("=== 1. PCA — PRINCIPAL COMPONENT ANALYSIS ===")
X, y = load_iris(return_X_y=True)
scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

# PCA — variance explained
pca_full = PCA()
pca_full.fit(X_sc)
print("Explained variance ratio (all 4 components):")
for i, (evr, evc) in enumerate(zip(pca_full.explained_variance_ratio_, pca_full.explained_variance_)):
    print(f"  PC{i+1}: variance_ratio={evr:.4f} ({evr*100:.1f}%), eigenvalue={evc:.4f}")

print(f"\nCumulative variance:")
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
for i, cv in enumerate(cumvar):
    print(f"  {i+1} components: {cv*100:.2f}%")

# PCA 2D projection
pca2 = PCA(n_components=2)
X_pca2 = pca2.fit_transform(X_sc)
print(f"\nPCA (2D) components shape: {X_pca2.shape}")
print(f"Component vectors (loadings):\n{pca2.components_.round(4)}")

# PCA as preprocessing (classification)
print("\nClassification with/without PCA:")
X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.2, random_state=42)

for n_comp in [None, 4, 3, 2, 1]:
    if n_comp is None:
        X_tr2, X_te2 = X_tr, X_te
        label = 'No PCA (4 features)'
    else:
        pca = PCA(n_components=n_comp)
        X_tr2 = pca.fit_transform(X_tr)
        X_te2 = pca.transform(X_te)
        label = f'PCA ({n_comp} components)'
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_tr2, y_tr)
    acc = accuracy_score(y_te, lr.predict(X_te2))
    print(f"  {label}: Accuracy={acc:.4f}")

# Choosing n_components by 95% variance
pca_95 = PCA(n_components=0.95)
X_pca95 = pca_95.fit_transform(X_sc)
print(f"\nPCA(n_components=0.95): kept {pca_95.n_components_} components")

# ── 2. t-SNE ─────────────────────────────────────────────────────────────────
print("\n=== 2. t-SNE ===")
digits = load_digits()
X_dig = digits.data
y_dig = digits.target
X_dig_sc = StandardScaler().fit_transform(X_dig)

for perp in [5, 30, 50]:
    tsne = TSNE(n_components=2, perplexity=perp, n_iter=1000, random_state=42)
    X_tsne = tsne.fit_transform(X_dig_sc[:300])
    print(f"  perplexity={perp}: final KL divergence={tsne.kl_divergence_:.4f}")

# ── 3. NMF ────────────────────────────────────────────────────────────────────
print("\n=== 3. NMF (Non-negative Matrix Factorization) ===")
X_nmf = np.abs(np.random.randn(100, 20))  # non-negative data

for n_comp in [2, 5, 10]:
    nmf = NMF(n_components=n_comp, random_state=42, max_iter=500)
    W = nmf.fit_transform(X_nmf)
    H = nmf.components_
    reconstruction_err = nmf.reconstruction_err_
    print(f"  n_components={n_comp}: W.shape={W.shape}, H.shape={H.shape}, recon_err={reconstruction_err:.4f}")

# ── 4. ICA ────────────────────────────────────────────────────────────────────
print("\n=== 4. FastICA ===")
np.random.seed(42)
S = np.c_[np.sin(np.linspace(0, 8, 500)), np.sign(np.sin(3*np.linspace(0, 8, 500)))]
A = np.array([[1, 1], [0.5, 2]])
X_ica = (A @ S.T).T + np.random.randn(500, 2) * 0.1

ica = FastICA(n_components=2, random_state=42, max_iter=1000)
S_recovered = ica.fit_transform(X_ica)
print(f"  Mixing matrix A:\n{A}")
print(f"  ICA recovered {S_recovered.shape[1]} independent components")

# ── 5. Isomap and LLE ────────────────────────────────────────────────────────
print("\n=== 5. ISOMAP & LLE ===")
X_mfd, _ = load_digits(return_X_y=True)
X_mfd = X_mfd[:200]
X_mfd_sc = StandardScaler().fit_transform(X_mfd)

for name, model in [
    ('Isomap',       Isomap(n_components=2, n_neighbors=10)),
    ('LLE',          LocallyLinearEmbedding(n_components=2, n_neighbors=10, method='standard')),
    ('PCA',          PCA(n_components=2)),
]:
    X_reduced = model.fit_transform(X_mfd_sc)
    print(f"  {name}: output shape={X_reduced.shape}")

# ── 6. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
class_names = ['setosa', 'versicolor', 'virginica']
colors = ['red', 'green', 'blue']

# PCA scatter
for cls, color, name in zip([0,1,2], colors, class_names):
    mask = y == cls
    axes[0,0].scatter(X_pca2[mask,0], X_pca2[mask,1], c=color, label=name, s=30, alpha=0.8)
axes[0,0].set_title('PCA — 2D Projection (Iris)')
axes[0,0].set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)')
axes[0,0].set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)')
axes[0,0].legend()

# Scree plot
axes[0,1].bar(range(1,5), pca_full.explained_variance_ratio_, color='steelblue', alpha=0.7, label='Individual')
axes[0,1].plot(range(1,5), cumvar, 'ro-', label='Cumulative')
axes[0,1].axhline(0.95, color='gray', linestyle='--', label='95% threshold')
axes[0,1].set_xlabel('Principal Component')
axes[0,1].set_ylabel('Variance Explained')
axes[0,1].set_title('Scree Plot — PCA')
axes[0,1].legend()

# t-SNE
tsne_final = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
X_tsne_final = tsne_final.fit_transform(X_dig_sc[:300])
scatter = axes[1,0].scatter(X_tsne_final[:,0], X_tsne_final[:,1],
                             c=y_dig[:300], cmap='tab10', s=20, alpha=0.8)
axes[1,0].set_title('t-SNE (Digits, 300 samples)')
plt.colorbar(scatter, ax=axes[1,0])

# ICA
axes[1,1].plot(S_recovered[:100, 0], 'b-', label='IC1 recovered')
axes[1,1].plot(S_recovered[:100, 1], 'r-', label='IC2 recovered')
axes[1,1].set_title('ICA — Recovered Components')
axes[1,1].legend()

plt.tight_layout()
plt.savefig('dimensionality_reduction.png', dpi=100)
plt.show()
print("\nPlot saved.")
