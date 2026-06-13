"""
Random Forest — Full Implementation (Classifier + Regressor + Tuning)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.datasets import load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeClassifier

np.random.seed(42)

# ── 1. Random Forest Classifier ───────────────────────────────────────────────
print("=== 1. RANDOM FOREST CLASSIFIER ===")
data = load_breast_cancer()
X, y = data.data, data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Effect of n_estimators
print("Effect of number of trees:")
for n_trees in [1, 5, 10, 50, 100, 200, 500]:
    rf = RandomForestClassifier(n_estimators=n_trees, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, rf.predict(X_te))
    print(f"  n_estimators={n_trees:<4}: Accuracy={acc:.4f}")

best_rf = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42, n_jobs=-1)
best_rf.fit(X_tr, y_tr)
print(f"\nBest RF (200 trees):")
print(f"  Test Accuracy: {accuracy_score(y_te, best_rf.predict(X_te)):.4f}")
print(f"  OOB Score:     {best_rf.oob_score_:.4f}")
print(f"\n  Classification Report:\n{classification_report(y_te, best_rf.predict(X_te))}")

# Feature importance
importances = best_rf.feature_importances_
feat_names  = data.feature_names
top_n = 10
sorted_idx = np.argsort(importances)[::-1][:top_n]
print(f"\nTop {top_n} Feature Importances:")
for rank, idx in enumerate(sorted_idx):
    print(f"  {rank+1:<3} {feat_names[idx]:<30}: {importances[idx]:.4f}")

# ── 2. Compare RF vs Single Tree ─────────────────────────────────────────────
print("\n=== 2. RANDOM FOREST vs SINGLE DECISION TREE ===")
for name, model in [
    ('Decision Tree (depth=5)', DecisionTreeClassifier(max_depth=5, random_state=42)),
    ('Decision Tree (no limit)', DecisionTreeClassifier(random_state=42)),
    ('Random Forest (100 trees)', RandomForestClassifier(n_estimators=100, random_state=42))
]:
    scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
    print(f"  {name:<32}: {scores.mean():.4f} ± {scores.std():.4f}")

# ── 3. Random Forest Regressor ────────────────────────────────────────────────
print("\n=== 3. RANDOM FOREST REGRESSOR ===")
X_r, y_r = make_regression(n_samples=500, n_features=15, noise=25, random_state=42)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

for n_trees in [10, 50, 100, 200]:
    rfr = RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)
    rfr.fit(X_tr_r, y_tr_r)
    y_pred_r = rfr.predict(X_te_r)
    rmse = np.sqrt(mean_squared_error(y_te_r, y_pred_r))
    r2 = r2_score(y_te_r, y_pred_r)
    print(f"  n_estimators={n_trees:<4}: RMSE={rmse:.2f}, R²={r2:.4f}")

# ── 4. Hyperparameter Tuning ──────────────────────────────────────────────────
print("\n=== 4. HYPERPARAMETER TUNING (RandomizedSearchCV) ===")
param_dist = {
    'n_estimators': [50, 100, 200, 300],
    'max_depth':    [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
}
search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    param_dist,
    n_iter=30,
    cv=5,
    scoring='accuracy',
    random_state=42,
    n_jobs=-1
)
search.fit(X_tr, y_tr)
print(f"  Best params: {search.best_params_}")
print(f"  Best CV:     {search.best_score_:.4f}")
print(f"  Test acc:    {accuracy_score(y_te, search.best_estimator_.predict(X_te)):.4f}")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Feature importance
top_importances = importances[sorted_idx]
top_names = feat_names[sorted_idx]
axes[0].barh(range(top_n), top_importances[::-1], color='steelblue')
axes[0].set_yticks(range(top_n))
axes[0].set_yticklabels(top_names[::-1], fontsize=8)
axes[0].set_title('Top Feature Importances')
axes[0].set_xlabel('Importance Score')

# n_estimators vs accuracy
n_tree_range = [1, 5, 10, 20, 50, 100, 200, 300]
accs = []
for n in n_tree_range:
    rf_tmp = RandomForestClassifier(n_estimators=n, random_state=42)
    rf_tmp.fit(X_tr, y_tr)
    accs.append(accuracy_score(y_te, rf_tmp.predict(X_te)))

axes[1].plot(n_tree_range, accs, 'b-o', markersize=5)
axes[1].set_xlabel('Number of Trees')
axes[1].set_ylabel('Test Accuracy')
axes[1].set_title('Accuracy vs Number of Trees')
axes[1].grid(True)
axes[1].set_xscale('log')

# Actual vs predicted (regression)
best_rfr = RandomForestRegressor(n_estimators=200, random_state=42)
best_rfr.fit(X_tr_r, y_tr_r)
y_pred_best = best_rfr.predict(X_te_r)
axes[2].scatter(y_te_r, y_pred_best, alpha=0.5, color='coral')
axes[2].plot([y_te_r.min(), y_te_r.max()], [y_te_r.min(), y_te_r.max()], 'r--')
axes[2].set_xlabel('Actual')
axes[2].set_ylabel('Predicted')
axes[2].set_title('RF Regressor — Actual vs Predicted')

plt.tight_layout()
plt.savefig('random_forest.png', dpi=100)
plt.show()
print("\nPlot saved.")
