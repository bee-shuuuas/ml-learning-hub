"""
Clustering — Full Implementation (K-Means, DBSCAN, Hierarchical, GMM)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage

np.random.seed(42)

X_blobs, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X_blobs)

# ── 1. K-Means ────────────────────────────────────────────────────────────────
print("=== 1. K-MEANS CLUSTERING ===")
for k in range(2, 8):
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X)
    sil  = silhouette_score(X, km.labels_)
    dbi  = davies_bouldin_score(X, km.labels_)
    iner = km.inertia_
    print(f"  k={k}: Inertia={iner:.2f}, Silhouette={sil:.4f}, DBI={dbi:.4f}")

best_km = KMeans(n_clusters=4, init='k-means++', n_init=20, random_state=42)
best_km.fit(X)
print(f"\nBest k=4: Labels={np.unique(best_km.labels_)}, Inertia={best_km.inertia_:.2f}")
print(f"Cluster sizes: {[np.sum(best_km.labels_==c) for c in range(4)]}")

# ── 2. DBSCAN ─────────────────────────────────────────────────────────────────
print("\n=== 2. DBSCAN ===")
X_moon, _ = make_moons(n_samples=300, noise=0.1, random_state=42)
X_moon_sc = StandardScaler().fit_transform(X_moon)

for eps, min_s in [(0.2, 3), (0.3, 5), (0.5, 5), (0.5, 10)]:
    db = DBSCAN(eps=eps, min_samples=min_s)
    labels = db.fit_predict(X_moon_sc)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = list(labels).count(-1)
    if n_clusters > 1:
        sil = silhouette_score(X_moon_sc, labels)
    else:
        sil = float('nan')
    print(f"  eps={eps}, min_samples={min_s}: clusters={n_clusters}, noise={n_noise}, sil={sil:.4f}" if not np.isnan(sil) else
          f"  eps={eps}, min_samples={min_s}: clusters={n_clusters}, noise={n_noise}")

# ── 3. Hierarchical Clustering ────────────────────────────────────────────────
print("\n=== 3. HIERARCHICAL CLUSTERING ===")
X_small = X[:50]
for linkage_type in ['ward', 'complete', 'average', 'single']:
    hc = AgglomerativeClustering(n_clusters=4, linkage=linkage_type)
    labels = hc.fit_predict(X_small)
    sil = silhouette_score(X_small, labels)
    print(f"  linkage={linkage_type:<10}: Silhouette={sil:.4f}")

# ── 4. Gaussian Mixture Model ─────────────────────────────────────────────────
print("\n=== 4. GAUSSIAN MIXTURE MODEL ===")
for cov_type in ['full', 'tied', 'diag', 'spherical']:
    gmm = GaussianMixture(n_components=4, covariance_type=cov_type,
                           n_init=5, random_state=42)
    gmm.fit(X)
    labels = gmm.predict(X)
    bic = gmm.bic(X)
    aic = gmm.aic(X)
    sil = silhouette_score(X, labels)
    print(f"  covariance={cov_type:<12}: BIC={bic:.1f}, AIC={aic:.1f}, Sil={sil:.4f}")

best_gmm = GaussianMixture(n_components=4, covariance_type='full', n_init=10, random_state=42)
best_gmm.fit(X)
proba = best_gmm.predict_proba(X)
print(f"\nGMM soft assignments (first 5 rows):")
print(proba[:5].round(4))

# ── 5. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# K-Means
colors = plt.cm.tab10(np.linspace(0, 1, 4))
for k in range(4):
    mask = best_km.labels_ == k
    axes[0,0].scatter(X[mask,0], X[mask,1], c=[colors[k]], s=30, alpha=0.7, label=f'Cluster {k}')
axes[0,0].scatter(best_km.cluster_centers_[:,0], best_km.cluster_centers_[:,1],
                  c='red', marker='X', s=200, zorder=5, label='Centroids')
axes[0,0].set_title('K-Means (k=4)')
axes[0,0].legend()

# Elbow method
inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X).inertia_ for k in range(1, 11)]
axes[0,1].plot(range(1, 11), inertias, 'bX-', markersize=8)
axes[0,1].set_xlabel('k')
axes[0,1].set_ylabel('Inertia')
axes[0,1].set_title('Elbow Method')
axes[0,1].axvline(4, color='r', linestyle='--', label='Optimal k=4')
axes[0,1].legend()

# DBSCAN
best_db = DBSCAN(eps=0.3, min_samples=5)
db_labels = best_db.fit_predict(X_moon_sc)
unique_labels = set(db_labels)
for label in unique_labels:
    mask = db_labels == label
    color = 'k' if label == -1 else plt.cm.tab10(label / max(unique_labels))
    name  = 'Noise' if label == -1 else f'Cluster {label}'
    axes[1,0].scatter(X_moon_sc[mask,0], X_moon_sc[mask,1],
                      c=[color], s=20, alpha=0.7, label=name)
axes[1,0].set_title('DBSCAN (Moons)')
axes[1,0].legend()

# Dendrogram
Z = linkage(X_small, method='ward')
dendrogram(Z, ax=axes[1,1], color_threshold=5, leaf_rotation=90, no_labels=True)
axes[1,1].set_title('Hierarchical Clustering Dendrogram')
axes[1,1].set_ylabel('Distance')

plt.tight_layout()
plt.savefig('clustering.png', dpi=100)
plt.show()
print("\nPlot saved.")
