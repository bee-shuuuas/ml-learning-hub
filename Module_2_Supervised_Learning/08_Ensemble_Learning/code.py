"""
Ensemble Learning — Full Implementation (Bagging, Boosting, Stacking, Voting)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import (BaggingClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier, StackingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

np.random.seed(42)

X, y = make_classification(n_samples=1000, n_features=20, n_informative=10,
                           n_redundant=5, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_te_sc  = scaler.transform(X_te)

# ── 1. Bagging ────────────────────────────────────────────────────────────────
print("=== 1. BAGGING ===")
for n_est in [1, 5, 10, 50, 100]:
    bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n_est,
                             max_samples=0.8, random_state=42, n_jobs=-1)
    bag.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, bag.predict(X_te))
    print(f"  n_estimators={n_est:<4}: Accuracy={acc:.4f}")

# ── 2. AdaBoost ───────────────────────────────────────────────────────────────
print("\n=== 2. ADABOOST ===")
for lr in [0.01, 0.1, 0.5, 1.0]:
    ada = AdaBoostClassifier(n_estimators=200, learning_rate=lr, random_state=42)
    ada.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, ada.predict(X_te))
    print(f"  learning_rate={lr}: Accuracy={acc:.4f}")

# Training curve for AdaBoost
ada_best = AdaBoostClassifier(n_estimators=300, learning_rate=0.1, random_state=42)
ada_best.fit(X_tr, y_tr)
print(f"\nBest AdaBoost: {accuracy_score(y_te, ada_best.predict(X_te)):.4f}")

# ── 3. Gradient Boosting ──────────────────────────────────────────────────────
print("\n=== 3. GRADIENT BOOSTING ===")
for depth, lr in [(2, 0.1), (3, 0.05), (4, 0.01)]:
    gb = GradientBoostingClassifier(n_estimators=300, max_depth=depth,
                                     learning_rate=lr, subsample=0.8,
                                     random_state=42)
    gb.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, gb.predict(X_te))
    print(f"  depth={depth}, lr={lr}: Accuracy={acc:.4f}")

# ── 4. XGBoost (if installed) ─────────────────────────────────────────────────
print("\n=== 4. XGBoost ===")
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=5,
                         subsample=0.8, colsample_bytree=0.8,
                         eval_metric='logloss', random_state=42, verbosity=0)
    xgb.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
    print(f"  XGBoost Accuracy: {accuracy_score(y_te, xgb.predict(X_te)):.4f}")
except ImportError:
    print("  XGBoost not installed. Run: pip install xgboost")

# ── 5. Voting Classifier ──────────────────────────────────────────────────────
print("\n=== 5. VOTING CLASSIFIER ===")
estimators = [
    ('lr',  LogisticRegression(max_iter=1000)),
    ('knn', KNeighborsClassifier(n_neighbors=5)),
    ('rf',  RandomForestClassifier(n_estimators=100, random_state=42))
]

for voting in ['hard', 'soft']:
    vc = VotingClassifier(estimators=estimators, voting=voting, n_jobs=-1)
    vc.fit(X_tr_sc, y_tr)
    acc = accuracy_score(y_te, vc.predict(X_te_sc))
    print(f"  voting={voting}: Accuracy={acc:.4f}")

# Individual base models for comparison
print("\n  Individual base models:")
for name, mdl in estimators:
    mdl.fit(X_tr_sc, y_tr)
    acc = accuracy_score(y_te, mdl.predict(X_te_sc))
    print(f"    {name}: {acc:.4f}")

# ── 6. Stacking ───────────────────────────────────────────────────────────────
print("\n=== 6. STACKING ===")
base_learners = [
    ('rf',  RandomForestClassifier(n_estimators=100, random_state=42)),
    ('svc', SVC(probability=True, kernel='rbf', C=10, random_state=42)),
    ('knn', KNeighborsClassifier(n_neighbors=5))
]

for meta in [LogisticRegression(), DecisionTreeClassifier(max_depth=3)]:
    stack = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta,
        cv=5,
        n_jobs=-1
    )
    stack.fit(X_tr_sc, y_tr)
    acc = accuracy_score(y_te, stack.predict(X_te_sc))
    print(f"  meta={type(meta).__name__}: Accuracy={acc:.4f}")

# ── 7. Comparison Table ───────────────────────────────────────────────────────
print("\n=== 7. COMPREHENSIVE COMPARISON ===")
models = {
    'Single DT (depth=3)':     DecisionTreeClassifier(max_depth=3, random_state=42),
    'Single DT (no limit)':    DecisionTreeClassifier(random_state=42),
    'Bagging (100 trees)':     BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=42),
    'Random Forest (100)':     RandomForestClassifier(n_estimators=100, random_state=42),
    'AdaBoost (200)':          AdaBoostClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
    'GradientBoost (300)':     GradientBoostingClassifier(n_estimators=300, max_depth=3, random_state=42),
}
for name, mdl in models.items():
    scores = cross_val_score(mdl, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"  {name:<28}: {scores.mean():.4f} ± {scores.std():.4f}")

# ── 8. Visualization ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# AdaBoost staged accuracy
staged_accs = [accuracy_score(y_te, pred) for pred in ada_best.staged_predict(X_te)]
axes[0].plot(staged_accs, 'b-', lw=1.5)
axes[0].set_xlabel('Number of Estimators')
axes[0].set_ylabel('Test Accuracy')
axes[0].set_title('AdaBoost — Staged Test Accuracy')
axes[0].grid(True)

# GradientBoosting staged
gb_best = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
gb_best.fit(X_tr, y_tr)
staged_gb = [accuracy_score(y_te, pred) for pred in gb_best.staged_predict(X_te)]
axes[1].plot(staged_gb, 'r-', lw=1.5)
axes[1].set_xlabel('Number of Estimators')
axes[1].set_ylabel('Test Accuracy')
axes[1].set_title('Gradient Boosting — Staged Test Accuracy')
axes[1].grid(True)

plt.tight_layout()
plt.savefig('ensemble_learning.png', dpi=100)
plt.show()
print("\nPlot saved.")
