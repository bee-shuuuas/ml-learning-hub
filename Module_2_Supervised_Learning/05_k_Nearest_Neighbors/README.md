# 05 - k-Nearest Neighbors (k-NN)

k-NN is one of the simplest ML algorithms — it makes predictions based on the **k most similar (nearest) data points** in the training set. No training required — it memorizes the data.

---

## Real-World Examples

- Movie/product recommendations ("users similar to you liked...")
- Medical diagnosis based on similar patient records
- Image recognition
- Anomaly detection

---

## Core Concept

```
Query Point: ★

Training Data:
   ●  ●
●        ○  ○
   ●  ★  ○
●     ↑  ○  ○
      |
  Find k=3 nearest neighbors
  2 ● and 1 ○
  → Predict: ●
```

**Steps:**
1. Choose a value of k
2. For each new point, calculate distance to all training points
3. Find the k nearest points
4. For classification: vote (majority class wins)
5. For regression: average their values

---

## Topics to Study

### Introduction to k-NN

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling is crucial for k-NN
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
```

---

### Distance Metrics

k-NN relies entirely on how distance is measured:

| Metric | Formula | Best For |
|--------|---------|---------|
| Euclidean | √Σ(xᵢ - yᵢ)² | Continuous data |
| Manhattan | Σ\|xᵢ - yᵢ\| | Grid-like data |
| Minkowski | (Σ\|xᵢ-yᵢ\|^p)^(1/p) | General case (Euclidean when p=2) |
| Cosine | 1 - (x·y)/(||x||·||y||) | Text/high-dimensional |

```python
# Euclidean (default)
knn_euclidean = KNeighborsClassifier(n_neighbors=5, metric='euclidean')

# Manhattan
knn_manhattan = KNeighborsClassifier(n_neighbors=5, metric='manhattan')
```

---

### Decision Boundaries in k-NN

How k affects the decision boundary:

- **Small k (e.g., k=1)**: Very flexible, complex boundary → prone to overfitting
- **Large k (e.g., k=100)**: Smooth boundary → prone to underfitting

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def plot_decision_boundary(model, X, y, title=''):
    h = 0.02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                          np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.4)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k')
    plt.title(title)
    plt.show()
```

---

## Choosing the Best k

```python
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt

k_range = range(1, 31)
cv_scores = []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_train, y_train, cv=10, scoring='accuracy')
    cv_scores.append(scores.mean())

plt.plot(k_range, cv_scores)
plt.xlabel('Value of k')
plt.ylabel('Cross-validated Accuracy')
plt.title('Choosing Optimal k')
plt.show()

best_k = k_range[cv_scores.index(max(cv_scores))]
print(f'Best k: {best_k}')
```

---

## k-NN for Regression

```python
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

model = KNeighborsRegressor(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(f'RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}')
```

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Simple and intuitive | Slow prediction on large datasets |
| No training phase | High memory usage |
| Naturally handles multiclass | Sensitive to irrelevant features |
| Adapts to new data easily | Needs feature scaling |
| Non-parametric (no assumptions) | Poor with high-dimensional data (curse of dimensionality) |

---

## Key Terms

| Term | Definition |
|------|-----------|
| k | Number of nearest neighbors to consider |
| Euclidean Distance | Straight-line distance between two points |
| Curse of Dimensionality | Performance degrades as number of features grows |
| Lazy Learner | Algorithm stores training data, no explicit training |

---

## Practice Checklist

- [ ] Apply k-NN classifier to Iris dataset
- [ ] Experiment with k=1, 5, 15, 50 — observe changes
- [ ] Plot decision boundaries for different k values
- [ ] Use cross-validation to select the optimal k
- [ ] Compare Euclidean vs. Manhattan distance
- [ ] Apply k-NN regressor and evaluate with RMSE

---

## Notes

> Add your own notes here as you study this topic.
