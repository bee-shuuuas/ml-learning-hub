"""
k-Nearest Neighbors (k-NN) — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.datasets import load_iris, make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error

np.random.seed(42)

# ── 1. KNN Classifier ─────────────────────────────────────────────────────────
print("=== 1. KNN CLASSIFIER ===")
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

for k in [1, 3, 5, 7, 11, 15, 21]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, knn.predict(X_te))
    print(f"  k={k:<3}: Accuracy = {acc:.4f}")

# Best k via cross-validation
k_range = range(1, 31)
cv_scores = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    scores = cross_val_score(knn, X_tr, y_tr, cv=10, scoring='accuracy')
    cv_scores.append(scores.mean())
best_k = list(k_range)[np.argmax(cv_scores)]
print(f"\nBest k by CV: {best_k}, Accuracy={max(cv_scores):.4f}")

best_knn = KNeighborsClassifier(n_neighbors=best_k)
best_knn.fit(X_tr, y_tr)
print(f"\nClassification Report (k={best_k}):")
print(classification_report(y_te, best_knn.predict(X_te), target_names=['setosa','versicolor','virginica']))

# ── 2. Distance Metrics ───────────────────────────────────────────────────────
print("\n=== 2. DISTANCE METRICS COMPARISON ===")
X_moon, y_moon = make_moons(n_samples=300, noise=0.2, random_state=42)
X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X_moon, y_moon, test_size=0.2, random_state=42)
sc_m = StandardScaler()
X_tr_m = sc_m.fit_transform(X_tr_m)
X_te_m = sc_m.transform(X_te_m)

for metric in ['euclidean', 'manhattan', 'chebyshev']:
    knn_m = KNeighborsClassifier(n_neighbors=5, metric=metric)
    knn_m.fit(X_tr_m, y_tr_m)
    acc = accuracy_score(y_te_m, knn_m.predict(X_te_m))
    print(f"  metric={metric:<12}: Accuracy={acc:.4f}")

# ── 3. KNN Regressor ─────────────────────────────────────────────────────────
print("\n=== 3. KNN REGRESSOR ===")
X_r = np.linspace(0, 10, 100).reshape(-1, 1)
y_r = np.sin(X_r).ravel() + np.random.normal(0, 0.2, 100)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

for k in [1, 3, 5, 10, 20]:
    knn_r = KNeighborsRegressor(n_neighbors=k)
    knn_r.fit(X_tr_r, y_tr_r)
    y_pred_r = knn_r.predict(X_te_r)
    rmse = np.sqrt(mean_squared_error(y_te_r, y_pred_r))
    print(f"  k={k:<3}: RMSE={rmse:.4f}")

# ── 4. Effect of Feature Scaling ─────────────────────────────────────────────
print("\n=== 4. SCALING EFFECT ON KNN ===")
X_raw = np.column_stack([np.random.uniform(0, 1, 200), np.random.uniform(0, 1000, 200)])
y_raw = (X_raw[:, 0] > 0.5).astype(int)
X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(X_raw, y_raw, test_size=0.2)

knn_unscaled = KNeighborsClassifier(n_neighbors=5)
knn_unscaled.fit(X_tr_raw, y_tr_raw)
acc_unscaled = accuracy_score(y_te_raw, knn_unscaled.predict(X_te_raw))

sc_raw = StandardScaler()
X_tr_scaled_raw = sc_raw.fit_transform(X_tr_raw)
X_te_scaled_raw = sc_raw.transform(X_te_raw)
knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_tr_scaled_raw, y_tr_scaled_raw if 'y_tr_scaled_raw' in dir() else y_tr_raw)
acc_scaled = accuracy_score(y_te_raw, knn_scaled.predict(X_te_scaled_raw))

print(f"  Without scaling: {acc_unscaled:.4f}")
print(f"  With scaling:    {acc_scaled:.4f}")
print("  → KNN is very sensitive to feature scale!")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# CV score vs k
axes[0].plot(list(k_range), cv_scores, 'b-o', markersize=4)
axes[0].axvline(best_k, color='r', linestyle='--', label=f'Best k={best_k}')
axes[0].set_xlabel('k')
axes[0].set_ylabel('CV Accuracy')
axes[0].set_title('Choosing Optimal k')
axes[0].legend()
axes[0].grid(True)

# Decision boundary for 2D
def plot_db(ax, model, X, y, title):
    h = 0.05
    x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
    y_min, y_max = X[:,1].min()-1, X[:,1].max()+1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    ax.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm', edgecolors='k', s=30)
    ax.set_title(title)

for k_plot, ax in zip([1, 15], axes[1:]):
    knn_plot = KNeighborsClassifier(n_neighbors=k_plot)
    knn_plot.fit(X_tr_m, y_tr_m)
    plot_db(ax, knn_plot, X_tr_m, y_tr_m, f'k-NN Decision Boundary (k={k_plot})')

plt.tight_layout()
plt.savefig('knn.png', dpi=100)
plt.show()
print("\nPlot saved.")
