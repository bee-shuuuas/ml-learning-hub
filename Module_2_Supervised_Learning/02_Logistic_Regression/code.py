"""
Logistic Regression — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve, precision_recall_curve)

np.random.seed(42)

# ── 1. Sigmoid Function ───────────────────────────────────────────────────────
print("=== 1. SIGMOID FUNCTION ===")
z_vals = [-5, -2, -1, 0, 1, 2, 5]
for z in z_vals:
    sigma = 1 / (1 + np.exp(-z))
    print(f"  σ({z:>4}) = 1/(1+e^{-z}) = {sigma:.4f}")

# ── 2. Binary Logistic Regression ─────────────────────────────────────────────
print("\n=== 2. BINARY LOGISTIC REGRESSION ===")
data = load_breast_cancer()
X, y = data.data, data.target

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_tr = scaler.fit_transform(X_tr)
X_te = scaler.transform(X_te)

model = LogisticRegression(C=1.0, max_iter=10000, random_state=42)
model.fit(X_tr, y_tr)

y_pred = model.predict(X_te)
y_prob = model.predict_proba(X_te)[:, 1]

print(f"  Accuracy:  {accuracy_score(y_te, y_pred):.4f}")
print(f"  AUC-ROC:   {roc_auc_score(y_te, y_prob):.4f}")
print(f"\n  Classification Report:\n{classification_report(y_te, y_pred)}")

# ── 3. Effect of C (Regularization) ──────────────────────────────────────────
print("\n=== 3. EFFECT OF REGULARIZATION PARAMETER C ===")
print("  (C = 1/λ → smaller C = stronger regularization)")
for C in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = LogisticRegression(C=C, max_iter=10000, random_state=42)
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    coef_norm = np.linalg.norm(m.coef_)
    print(f"  C={C:<6}: Accuracy={acc:.4f}, ||w||={coef_norm:.4f}")

# ── 4. Threshold Tuning ───────────────────────────────────────────────────────
from sklearn.metrics import f1_score, precision_score, recall_score
print("\n=== 4. THRESHOLD TUNING ===")
for thresh in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    y_pred_t = (y_prob >= thresh).astype(int)
    p = precision_score(y_te, y_pred_t, zero_division=0)
    r = recall_score(y_te, y_pred_t, zero_division=0)
    f = f1_score(y_te, y_pred_t, zero_division=0)
    print(f"  t={thresh}: Precision={p:.3f} Recall={r:.3f} F1={f:.3f}")

# # ── 5. Multiclass Logistic Regression ────────────────────────────────────────
# print("\n=== 5. MULTICLASS LOGISTIC REGRESSION ===")
# from sklearn.datasets import load_iris
# Xi, yi = load_iris(return_X_y=True)
# X_tri, X_tei, y_tri, y_tei = train_test_split(Xi, yi, test_size=0.2, random_state=42)
# sc = StandardScaler()
# X_tri = sc.fit_transform(X_tri)
# X_tei = sc.transform(X_tei)

# for strategy in ['ovr', 'multinomial']:
#     mi = LogisticRegression(multi_class=strategy, solver='lbfgs', max_iter=1000)
#     mi.fit(X_tri, y_tri)
#     acc = accuracy_score(y_tei, mi.predict(X_tei))
#     print(f"  {strategy}: Accuracy={acc:.4f}")

# ── 5. Multiclass Logistic Regression ────────────────────────────────────────
print("\n=== 5. MULTICLASS LOGISTIC REGRESSION ===")

from sklearn.datasets import load_iris
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

Xi, yi = load_iris(return_X_y=True)

X_tri, X_tei, y_tri, y_tei = train_test_split(
    Xi, yi, test_size=0.2, random_state=42
)

sc = StandardScaler()
X_tri = sc.fit_transform(X_tri)
X_tei = sc.transform(X_tei)

# 1. One-vs-Rest Logistic Regression
ovr_model = OneVsRestClassifier(
    LogisticRegression(solver='lbfgs', max_iter=1000)
)
ovr_model.fit(X_tri, y_tri)
ovr_acc = accuracy_score(y_tei, ovr_model.predict(X_tei))
print(f"  ovr: Accuracy={ovr_acc:.4f}")

# 2. Multinomial Logistic Regression
multi_model = LogisticRegression(
    solver='lbfgs',
    max_iter=1000
)
multi_model.fit(X_tri, y_tri)
multi_acc = accuracy_score(y_tei, multi_model.predict(X_tei))
print(f"  multinomial: Accuracy={multi_acc:.4f}")

# ── 6. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

z = np.linspace(-7, 7, 200)
sigma = 1 / (1 + np.exp(-z))
axes[0].plot(z, sigma, 'b-', lw=2)
axes[0].axhline(0.5, color='r', linestyle='--', label='Decision boundary (σ=0.5)')
axes[0].axvline(0, color='g', linestyle='--')
axes[0].fill_between(z, sigma, 0.5, where=sigma > 0.5, alpha=0.1, color='green', label='Class 1')
axes[0].fill_between(z, sigma, 0.5, where=sigma < 0.5, alpha=0.1, color='red', label='Class 0')
axes[0].set_title('Sigmoid Function')
axes[0].set_xlabel('z = wx + b')
axes[0].set_ylabel('σ(z)')
axes[0].legend()
axes[0].grid(True)

fpr, tpr, _ = roc_curve(y_te, y_prob)
auc = roc_auc_score(y_te, y_prob)
axes[1].plot(fpr, tpr, 'b-', lw=2, label=f'AUC={auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'r--')
axes[1].set_title('ROC Curve')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].legend()

precision_vals, recall_vals, _ = precision_recall_curve(y_te, y_prob)
axes[2].plot(recall_vals, precision_vals, 'g-', lw=2)
axes[2].set_title('Precision-Recall Curve')
axes[2].set_xlabel('Recall')
axes[2].set_ylabel('Precision')

plt.tight_layout()
plt.savefig('logistic_regression.png', dpi=100)
plt.show()
print("\nPlot saved.")
