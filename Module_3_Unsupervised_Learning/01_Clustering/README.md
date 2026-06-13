# 01 - Clustering

Clustering groups data points so that points **within the same group are more similar** to each other than to points in other groups. No labels needed.

---

## Real-World Examples

- Customer segmentation (group shoppers by behavior)
- Document grouping (categorize news articles)
- Image segmentation (group pixels by color/region)
- Anomaly detection (identify outliers)

---

## Clustering Algorithm Families

| Family | Idea | Algorithms |
|--------|------|-----------|
| Centroid-based | Assign to nearest center | K-Means, K-Modes, FCM |
| Distribution-based | Fit statistical distributions | Gaussian Mixture, EM |
| Connectivity-based | Merge similar neighbors | Hierarchical, Agglomerative |
| Density-based | Find dense regions | DBSCAN, OPTICS |

---

## Centroid-Based Methods

### K-Means Clustering
Groups data into k clusters by minimizing within-cluster variance.

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
model.fit(X_scaled)

labels = model.labels_
centroids = model.cluster_centers_

plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis')
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200, c='red')
plt.title('K-Means Clustering')
plt.show()
```

---

### Elbow Method — Finding Optimal k

```python
inertias = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.plot(k_range, inertias, 'bX-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia (Within-cluster sum of squares)')
plt.title('Elbow Method — Find Optimal k')
plt.show()

# Also use Silhouette Score
from sklearn.metrics import silhouette_score
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    print(f'k={k}: Silhouette Score = {score:.4f}')
```

---

### K-Means++ Clustering
Smarter initialization — spreads initial centroids to reduce bad random starts.

```python
model = KMeans(n_clusters=3, init='k-means++', random_state=42)
```

---

### K-Mode Clustering
K-Means variant for **categorical data** (uses mode instead of mean).

```python
from kmodes.kmodes import KModes

model = KModes(n_clusters=3, init='Huang', random_state=42)
clusters = model.fit_predict(X_categorical)
```

---

### Fuzzy C-Means (FCM)
Soft clustering — each point has a **membership degree** to each cluster (0 to 1).

```python
import skfuzzy as fuzz
import numpy as np

# X must be (features × samples)
X_T = X_scaled.T
cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
    X_T, c=3, m=2, error=0.005, maxiter=1000
)
labels = np.argmax(u, axis=0)
```

---

## Distribution-Based Methods

### Gaussian Mixture Models (GMM)
Assumes data is generated from a mix of Gaussian distributions. Soft assignments.

```python
from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
gmm.fit(X_scaled)
labels = gmm.predict(X_scaled)
proba = gmm.predict_proba(X_scaled)  # soft membership
```

---

## Connectivity-Based (Hierarchical) Methods

### Agglomerative Clustering
Bottom-up: starts with each point as its own cluster, merges until k clusters remain.

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Dendrogram to see the hierarchy
Z = linkage(X_scaled, method='ward')
plt.figure(figsize=(10, 5))
dendrogram(Z)
plt.title('Hierarchical Clustering Dendrogram')
plt.show()

# Fit with specific number of clusters
model = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = model.fit_predict(X_scaled)
```

---

## Density-Based Methods

### DBSCAN
Groups points that are closely packed together. Marks low-density points as **outliers** (noise).

```python
from sklearn.cluster import DBSCAN

model = DBSCAN(eps=0.5, min_samples=5)
labels = model.fit_predict(X_scaled)

# Label -1 means outlier/noise
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
print(f'Clusters: {n_clusters}, Noise points: {n_noise}')
```

Key Parameters:
- `eps`: Maximum distance to be considered a neighbor
- `min_samples`: Minimum neighbors to form a core point

---

## Evaluation Metrics for Clustering

| Metric | Range | Best Value | Notes |
|--------|-------|-----------|-------|
| Silhouette Score | -1 to 1 | 1 | Higher = better separated |
| Davies-Bouldin Index | 0 to ∞ | 0 | Lower = better |
| Calinski-Harabasz | 0 to ∞ | Higher | Higher = better |
| Inertia | 0 to ∞ | 0 | Within-cluster sum of squares |

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score

print('Silhouette:', silhouette_score(X_scaled, labels))
print('Davies-Bouldin:', davies_bouldin_score(X_scaled, labels))
```

---

## Practice Checklist

- [ ] Apply K-Means to a 2D dataset and visualize clusters
- [ ] Use the Elbow Method and Silhouette Score to choose k
- [ ] Plot an Agglomerative Clustering dendrogram
- [ ] Apply DBSCAN and identify noise points
- [ ] Compare GMM vs. K-Means on the same data
- [ ] Apply K-Modes to a categorical dataset

---

## Notes

> Add your own notes here as you study this topic.
