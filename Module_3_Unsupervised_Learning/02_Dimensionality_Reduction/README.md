# 02 - Dimensionality Reduction

Dimensionality reduction reduces the number of features (dimensions) in a dataset while retaining the most important information. Less noise, faster training, better visualization.

---

## Why Reduce Dimensions?

- **Curse of Dimensionality**: More features → harder to learn, more data needed
- **Visualization**: Reduce to 2D or 3D to plot and understand data
- **Speed**: Fewer features = faster model training
- **Noise reduction**: Remove irrelevant or redundant features
- **Storage**: Smaller data footprint

---

## Two Approaches

| Type | Description |
|------|-------------|
| **Feature Extraction** | Create new features (combinations of originals) |
| **Feature Selection** | Keep the most informative original features |

This module covers **feature extraction** methods.

---

## Topics to Study

### Principal Component Analysis (PCA)
The most widely used technique. Finds new axes (principal components) that capture maximum variance.

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Always scale before PCA
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print('Explained variance ratio:', pca.explained_variance_ratio_)
print('Total variance explained:', sum(pca.explained_variance_ratio_))

# 2D scatter plot
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='viridis')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA — 2D Projection')
plt.colorbar()
plt.show()

# Scree plot — how many components to keep?
pca_full = PCA()
pca_full.fit(X_scaled)
plt.plot(range(1, len(pca_full.explained_variance_ratio_)+1),
         pca_full.explained_variance_ratio_.cumsum(), 'b-o')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.axhline(0.95, color='r', linestyle='--', label='95% threshold')
plt.legend()
plt.show()
```

---

### t-SNE (t-distributed Stochastic Neighbor Embedding)
Non-linear technique — excellent for **visualization** of high-dimensional data in 2D/3D. Preserves local structure.

```python
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
X_tsne = tsne.fit_transform(X_scaled)

plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap='tab10')
plt.title('t-SNE 2D Visualization')
plt.colorbar()
plt.show()
```

> t-SNE is only for visualization. Do NOT use it as a preprocessing step for classification/regression.

---

### Non-negative Matrix Factorization (NMF)
Decomposes data into non-negative components. Useful for topics in text, features in images.

```python
from sklearn.decomposition import NMF

nmf = NMF(n_components=10, random_state=42)
X_nmf = nmf.fit_transform(X)  # X must be non-negative
components = nmf.components_
```

---

### Independent Component Analysis (ICA)
Separates a multivariate signal into independent components. Classic use: "cocktail party problem" (separate voices from mixed audio).

```python
from sklearn.decomposition import FastICA

ica = FastICA(n_components=3, random_state=42)
X_ica = ica.fit_transform(X_scaled)
```

---

### Isomap
Non-linear technique that preserves **geodesic distances** (distances along the manifold surface).

```python
from sklearn.manifold import Isomap

isomap = Isomap(n_components=2, n_neighbors=10)
X_isomap = isomap.fit_transform(X_scaled)
```

---

### Locally Linear Embedding (LLE)
Preserves local neighborhood structure. Good for data that lies on a curved manifold.

```python
from sklearn.manifold import LocallyLinearEmbedding

lle = LocallyLinearEmbedding(n_components=2, n_neighbors=10, method='standard')
X_lle = lle.fit_transform(X_scaled)
```

---

## Method Comparison

| Method | Type | Best For | Can Use for ML? |
|--------|------|---------|-----------------|
| PCA | Linear | Preprocessing, general | Yes |
| t-SNE | Non-linear | Visualization only | No (only viz) |
| NMF | Non-linear | Text/image topics | Yes |
| ICA | Linear | Signal separation | Yes |
| Isomap | Non-linear | Curved manifolds | Yes |
| LLE | Non-linear | Local structure | Yes |

---

## How Many Components for PCA?

Choose the number of components that explain ≥ 95% of variance:

```python
pca = PCA(n_components=0.95)  # automatically keeps 95% variance
X_reduced = pca.fit_transform(X_scaled)
print(f'Components kept: {pca.n_components_}')
```

---

## Practice Checklist

- [ ] Apply PCA to Iris (4D → 2D) and visualize the scatter plot
- [ ] Plot cumulative explained variance and choose the right number of components
- [ ] Apply t-SNE to MNIST or another dataset and visualize digit clusters
- [ ] Apply NMF to a text corpus and interpret the topics
- [ ] Compare PCA vs. t-SNE vs. Isomap on the same dataset
- [ ] Use PCA as preprocessing before training a classifier — compare accuracy

---

## Notes

> Add your own notes here as you study this topic.
