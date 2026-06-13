"""
Decision Trees — Full Implementation (Classification + Regression)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score

np.random.seed(42)

# ── 1. Classification Tree ────────────────────────────────────────────────────
print("=== 1. DECISION TREE CLASSIFIER ===")
X, y = load_iris(return_X_y=True)
feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
class_names = ['setosa', 'versicolor', 'virginica']

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Compare criteria
for criterion in ['gini', 'entropy']:
    for max_d in [2, 3, None]:
        dt = DecisionTreeClassifier(criterion=criterion, max_depth=max_d, random_state=42)
        dt.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, dt.predict(X_te))
        n_leaves = dt.get_n_leaves()
        depth = dt.get_depth()
        print(f"  criterion={criterion:<8} max_depth={str(max_d):<5} → acc={acc:.4f}, leaves={n_leaves}, depth={depth}")

# Best model
best_dt = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
best_dt.fit(X_tr, y_tr)
print(f"\nBest Model Classification Report:")
print(classification_report(y_te, best_dt.predict(X_te), target_names=class_names))

# Text representation of tree
print("\nTree Structure (text):")
print(export_text(best_dt, feature_names=feature_names, max_depth=3))

# Feature importances
print("Feature Importances:")
for name, imp in zip(feature_names, best_dt.feature_importances_):
    bar = '#' * int(imp * 40)
    print(f"  {name:<16}: {imp:.4f} {bar}")

# ── 2. Regression Tree ────────────────────────────────────────────────────────
print("\n=== 2. DECISION TREE REGRESSOR ===")
X_r, y_r = make_regression(n_samples=300, n_features=5, noise=20, random_state=42)
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(X_r, y_r, test_size=0.2, random_state=42)

for max_d in [2, 4, 6, None]:
    dt_r = DecisionTreeRegressor(max_depth=max_d, random_state=42)
    dt_r.fit(X_tr_r, y_tr_r)
    y_pred_r = dt_r.predict(X_te_r)
    rmse = np.sqrt(mean_squared_error(y_te_r, y_pred_r))
    r2 = r2_score(y_te_r, y_pred_r)
    print(f"  max_depth={str(max_d):<5}: RMSE={rmse:.2f}, R²={r2:.4f}")

# ── 3. Overfitting Demonstration ─────────────────────────────────────────────
print("\n=== 3. OVERFITTING DEMONSTRATION ===")
X2, y2 = make_classification(n_samples=200, n_features=10, random_state=42)
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X2, y2, test_size=0.3, random_state=42)

train_accs, test_accs = [], []
depths = range(1, 20)
for d in depths:
    dt2 = DecisionTreeClassifier(max_depth=d, random_state=42)
    dt2.fit(X_tr2, y_tr2)
    train_accs.append(accuracy_score(y_tr2, dt2.predict(X_tr2)))
    test_accs.append(accuracy_score(y_te2, dt2.predict(X_te2)))

best_depth_idx = np.argmax(test_accs)
print(f"  Best depth by test accuracy: {depths[best_depth_idx]}")
print(f"  Train accuracy at best: {train_accs[best_depth_idx]:.4f}")
print(f"  Test  accuracy at best: {test_accs[best_depth_idx]:.4f}")
print(f"  Depth=None train: {train_accs[-1]:.4f}, test: {test_accs[-1]:.4f} ← overfitting")

# ── 4. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Tree visualization
plot_tree(best_dt, feature_names=feature_names, class_names=class_names,
          filled=True, rounded=True, fontsize=9, ax=axes[0])
axes[0].set_title('Decision Tree (depth=3, Iris dataset)')

# Overfitting plot
axes[1].plot(list(depths), train_accs, 'b-o', label='Train', markersize=4)
axes[1].plot(list(depths), test_accs,  'r-o', label='Test',  markersize=4)
axes[1].axvline(depths[best_depth_idx], color='g', linestyle='--', label='Best depth')
axes[1].set_xlabel('Max Depth')
axes[1].set_ylabel('Accuracy')
axes[1].set_title('Overfitting with Deep Trees')
axes[1].legend()

# Feature importance
importances = best_dt.feature_importances_
axes[2].barh(feature_names, importances, color='steelblue')
axes[2].set_xlabel('Importance')
axes[2].set_title('Feature Importances')

plt.tight_layout()
plt.savefig('decision_trees.png', dpi=100)
plt.show()
print("\nPlot saved.")
