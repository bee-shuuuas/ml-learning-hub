"""
Model Evaluation — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score,
                             accuracy_score, roc_auc_score, roc_curve,
                             classification_report, mean_squared_error,
                             mean_absolute_error, r2_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

# ── 1. Dataset ────────────────────────────────────────────────────────────────
X, y = make_classification(n_samples=500, n_features=10, n_classes=2,
                           random_state=42, weights=[0.7, 0.3])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ── 2. Confusion Matrix ───────────────────────────────────────────────────────
print("=== CONFUSION MATRIX ===")
cm = confusion_matrix(y_test, y_pred)
TN, FP, FN, TP = cm.ravel()
print(f"  True Negatives  (TN) = {TN}")
print(f"  False Positives (FP) = {FP}")
print(f"  False Negatives (FN) = {FN}")
print(f"  True Positives  (TP) = {TP}")
print(f"\n  Matrix:\n{cm}")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
ConfusionMatrixDisplay(cm, display_labels=['No Churn', 'Churn']).plot(ax=axes[0])
axes[0].set_title('Confusion Matrix')

# ── 3. Classification Metrics ─────────────────────────────────────────────────
print("\n=== CLASSIFICATION METRICS ===")
acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)

print(f"  Accuracy  = (TP+TN)/(TP+TN+FP+FN) = ({TP}+{TN})/({TP}+{TN}+{FP}+{FN}) = {acc:.4f}")
print(f"  Precision = TP/(TP+FP) = {TP}/({TP}+{FP}) = {prec:.4f}")
print(f"  Recall    = TP/(TP+FN) = {TP}/({TP}+{FN}) = {rec:.4f}")
print(f"  F1-Score  = 2×(P×R)/(P+R) = 2×({prec:.4f}×{rec:.4f})/({prec:.4f}+{rec:.4f}) = {f1:.4f}")
print(f"\n  Full Report:\n{classification_report(y_test, y_pred)}")

# ── 4. ROC-AUC Curve ──────────────────────────────────────────────────────────
print("=== ROC-AUC ===")
auc = roc_auc_score(y_test, y_prob)
print(f"  AUC-ROC Score = {auc:.4f}")

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
axes[1].plot(fpr, tpr, 'b-', lw=2, label=f'AUC = {auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'r--', label='Random Classifier')
axes[1].fill_between(fpr, tpr, alpha=0.1)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend()

# ── 5. Cross-Validation ───────────────────────────────────────────────────────
print("\n=== CROSS-VALIDATION (5-Fold) ===")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=skf, scoring='f1')
for i, s in enumerate(cv_scores):
    print(f"  Fold {i+1}: F1 = {s:.4f}")
print(f"  Mean F1 = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── 6. Regularization Comparison ─────────────────────────────────────────────
print("\n=== REGULARIZATION COMPARISON ===")
from sklearn.linear_model import Ridge, Lasso
from sklearn.datasets import make_regression

X_reg, y_reg = make_regression(n_samples=200, n_features=20, noise=10, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

for name, mdl in [('No Reg', LogisticRegression(C=1e10, max_iter=1000)),
                  ('Ridge (L2)', Ridge(alpha=1.0)),
                  ('Lasso (L1)', Lasso(alpha=0.1))]:
    if name == 'No Reg':
        continue
    mdl.fit(X_tr, y_tr)
    y_p = mdl.predict(X_te)
    rmse = np.sqrt(mean_squared_error(y_te, y_p))
    r2 = r2_score(y_te, y_p)
    print(f"  {name}: RMSE={rmse:.4f}, R²={r2:.4f}")

# ── 7. Hyperparameter Tuning ──────────────────────────────────────────────────
print("\n=== HYPERPARAMETER TUNING (GridSearchCV) ===")
param_grid = {'C': [0.1, 1, 10], 'penalty': ['l1', 'l2']}
grid = GridSearchCV(LogisticRegression(solver='liblinear', max_iter=1000),
                    param_grid, cv=5, scoring='f1', n_jobs=-1)
grid.fit(X_train, y_train)
print(f"  Best params: {grid.best_params_}")
print(f"  Best F1:     {grid.best_score_:.4f}")

# Threshold tuning
print("\n=== THRESHOLD TUNING ===")
for thresh in [0.3, 0.4, 0.5, 0.6, 0.7]:
    y_pred_t = (y_prob >= thresh).astype(int)
    p = precision_score(y_test, y_pred_t, zero_division=0)
    r = recall_score(y_test, y_pred_t, zero_division=0)
    f = f1_score(y_test, y_pred_t, zero_division=0)
    print(f"  Threshold={thresh}: Precision={p:.3f}, Recall={r:.3f}, F1={f:.3f}")

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=100)
plt.show()
print("\nPlots saved.")
