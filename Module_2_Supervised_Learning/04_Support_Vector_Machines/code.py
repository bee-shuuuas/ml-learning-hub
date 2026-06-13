"""
Support Vector Machines (SVM) — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC, SVR
from sklearn.datasets import make_classification, make_circles, make_moons
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

np.random.seed(42)

# ── 1. Linear SVM ─────────────────────────────────────────────────────────────
print("=== 1. LINEAR SVM ===")
X, y = make_classification(n_samples=300, n_features=2, n_redundant=0,
                           n_informative=2, random_state=42, n_clusters_per_class=1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

for C in [0.01, 0.1, 1, 10, 100]:
    svm = SVC(C=C, kernel='linear', random_state=42)
    svm.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, svm.predict(X_te))
    n_sv = svm.support_vectors_.shape[0]
    print(f"  C={C:<6}: Accuracy={acc:.4f}, Support_Vectors={n_sv}")

best_linear = SVC(C=1.0, kernel='linear', random_state=42)
best_linear.fit(X_tr, y_tr)

# ── 2. Non-Linear SVM — Kernels ───────────────────────────────────────────────
print("\n=== 2. NON-LINEAR SVM — KERNEL COMPARISON ===")
X_nl, y_nl = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=42)
X_tr_nl, X_te_nl, y_tr_nl, y_te_nl = train_test_split(X_nl, y_nl, test_size=0.2, random_state=42)
sc_nl = StandardScaler()
X_tr_nl = sc_nl.fit_transform(X_tr_nl)
X_te_nl = sc_nl.transform(X_te_nl)

for kernel, params in [('linear',  {'C': 1.0}),
                        ('poly',    {'C': 1.0, 'degree': 3}),
                        ('rbf',     {'C': 10, 'gamma': 'scale'}),
                        ('sigmoid', {'C': 1.0})]:
    svm = SVC(kernel=kernel, **params, random_state=42)
    svm.fit(X_tr_nl, y_tr_nl)
    acc = accuracy_score(y_te_nl, svm.predict(X_te_nl))
    print(f"  kernel={kernel:<10}: Accuracy={acc:.4f}")

# ── 3. GridSearchCV for SVM ───────────────────────────────────────────────────
print("\n=== 3. HYPERPARAMETER TUNING (GridSearchCV) ===")
X_moon, y_moon = make_moons(n_samples=400, noise=0.2, random_state=42)
X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X_moon, y_moon, test_size=0.2, random_state=42)
sc_m = StandardScaler()
X_tr_m = sc_m.fit_transform(X_tr_m)
X_te_m = sc_m.transform(X_te_m)

param_grid = {
    'C':     [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.01, 0.1],
    'kernel': ['rbf']
}
grid = GridSearchCV(SVC(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_tr_m, y_tr_m)
print(f"  Best params: {grid.best_params_}")
print(f"  Best CV:     {grid.best_score_:.4f}")
print(f"  Test acc:    {accuracy_score(y_te_m, grid.best_estimator_.predict(X_te_m)):.4f}")

# ── 4. SVR (Regression) ───────────────────────────────────────────────────────
print("\n=== 4. SUPPORT VECTOR REGRESSION (SVR) ===")
X_svr = np.linspace(-3, 3, 100).reshape(-1, 1)
y_svr = np.sin(X_svr).ravel() + np.random.normal(0, 0.1, 100)

sc_svr = StandardScaler()
X_svr_scaled = sc_svr.fit_transform(X_svr)

for eps in [0.05, 0.1, 0.5]:
    svr = SVR(kernel='rbf', C=100, epsilon=eps, gamma='scale')
    svr.fit(X_svr_scaled, y_svr)
    y_p = svr.predict(X_svr_scaled)
    rmse = np.sqrt(mean_squared_error(y_svr, y_p))
    r2 = r2_score(y_svr, y_p)
    print(f"  epsilon={eps}: RMSE={rmse:.4f}, R²={r2:.4f}")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
def plot_decision_boundary(ax, model, X, y, title):
    h = 0.02
    x_min, x_max = X[:, 0].min()-1, X[:, 0].max()+1
    y_min, y_max = X[:, 1].min()-1, X[:, 1].max()+1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='coolwarm', edgecolors='k', s=30)
    ax.set_title(title)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
plot_decision_boundary(axes[0], best_linear, X_tr, y_tr, 'Linear SVM (C=1)')

best_rbf = SVC(C=10, kernel='rbf', gamma='scale')
best_rbf.fit(X_tr_nl, y_tr_nl)
plot_decision_boundary(axes[1], best_rbf, X_tr_nl, y_tr_nl, 'RBF SVM — Circles')

best_moon = grid.best_estimator_
plot_decision_boundary(axes[2], best_moon, X_tr_m, y_tr_m, 'RBF SVM — Moons (tuned)')

plt.tight_layout()
plt.savefig('svm.png', dpi=100)
plt.show()
print("\nPlot saved.")
