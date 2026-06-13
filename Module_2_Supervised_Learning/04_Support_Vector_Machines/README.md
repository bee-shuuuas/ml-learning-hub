# 04 - Support Vector Machines (SVM)

SVM finds the **optimal boundary (hyperplane)** that best separates classes by maximizing the margin between them. It's particularly powerful for high-dimensional data.

---

## Real-World Examples

- Image classification
- Text categorization (spam detection)
- Bioinformatics (gene classification)
- Face recognition

---

## Core Concept

```
        Class A (●)     Class B (○)
            ●                 ○
         ●     ●         ○       ○
            ●  |margin|  ○
         ●  ←—————————→  ○
            ●             ○
        
        ← Support Vectors →
        (closest points to the boundary)
```

- **Hyperplane**: Decision boundary (line in 2D, plane in 3D, hyperplane in nD)
- **Margin**: Distance between the hyperplane and nearest data points
- **Support Vectors**: The data points closest to the hyperplane — they define it

---

## Topics to Study

### Understanding SVMs

The goal is to find w and b such that:

```
Maximize: 2 / ||w||     (maximize margin)
Subject to: yᵢ(wᵀxᵢ + b) ≥ 1  for all i
```

**Soft Margin SVM** — allows some misclassification using parameter C:
- High C → Small margin, tries to classify everything correctly (may overfit)
- Low C → Large margin, allows more errors (may underfit)

```python
from sklearn.svm import SVC
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

X, y = make_classification(n_samples=500, n_features=2, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling is REQUIRED for SVM
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = SVC(C=1.0, kernel='linear')
model.fit(X_train, y_train)
print(f'Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}')
```

---

### SVM Hyperparameter Tuning with GridSearchCV

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10, 100],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto', 0.1, 0.01]
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)

print('Best Parameters:', grid.best_params_)
print('Best CV Score:', grid.best_score_)
```

---

### Non-Linear SVM — The Kernel Trick

When data is not linearly separable, SVM uses **kernels** to map data to a higher dimension where it becomes separable.

| Kernel | Formula | Use Case |
|--------|---------|---------|
| Linear | xᵀy | Linearly separable data |
| RBF (Gaussian) | exp(-γ||x-y||²) | Most general purpose |
| Polynomial | (xᵀy + r)^d | Polynomial relationships |
| Sigmoid | tanh(αxᵀy + c) | Neural network-like |

```python
# RBF kernel for non-linear data
model_rbf = SVC(C=10, kernel='rbf', gamma=0.1)
model_rbf.fit(X_train, y_train)

# Polynomial kernel
model_poly = SVC(C=1, kernel='poly', degree=3)
model_poly.fit(X_train, y_train)
```

---

## SVM for Regression (SVR)

```python
from sklearn.svm import SVR

svr = SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr.fit(X_train, y_train)
y_pred = svr.predict(X_test)
```

---

## Key Parameters

| Parameter | Description |
|-----------|------------|
| `C` | Regularization: higher = smaller margin, fewer errors |
| `kernel` | Type of kernel function |
| `gamma` | RBF kernel width: higher = more complex boundary |
| `degree` | Polynomial degree (for poly kernel) |

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Effective in high dimensions | Slow on very large datasets |
| Works well with clear margin | Sensitive to feature scaling |
| Versatile with kernels | Hard to interpret |
| Memory efficient (uses support vectors only) | Hyperparameter tuning is crucial |

---

## Important: Always Scale Features!

SVM is sensitive to feature magnitudes. Always apply StandardScaler before training.

---

## Practice Checklist

- [ ] Train a linear SVM on a 2D dataset and visualize the margin
- [ ] Compare linear vs. RBF kernel on non-linearly separable data
- [ ] Use GridSearchCV to find best C and gamma
- [ ] Check what happens with very high vs. very low C values
- [ ] Apply SVM to a text classification problem
- [ ] Try SVR on a regression problem

---

## Notes

> Add your own notes here as you study this topic.
