"""
Semi-Supervised Learning — Full Implementation
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.semi_supervised import LabelPropagation, LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC
from sklearn.datasets import make_moons, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

np.random.seed(42)

# ── 1. Label Propagation ──────────────────────────────────────────────────────
print("=== 1. LABEL PROPAGATION ===")
X, y = make_moons(n_samples=400, noise=0.15, random_state=42)
scaler = StandardScaler()
X = scaler.fit_transform(X)

def mask_labels(y, labeled_fraction, seed=42):
    """Mark (1-labeled_fraction) of labels as -1 (unlabeled)."""
    np.random.seed(seed)
    y_partial = np.copy(y)
    n = len(y)
    n_unlabeled = int(n * (1 - labeled_fraction))
    unlabeled_idx = np.random.choice(n, n_unlabeled, replace=False)
    y_partial[unlabeled_idx] = -1
    return y_partial

print("Effect of labeled data fraction:")
print(f"  {'Fraction':<12} {'n_labeled':<12} {'LabelProp':<14} {'LabelSpread':<14} {'Supervised only':<16}")
print(f"  {'-'*68}")
for frac in [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]:
    y_partial = mask_labels(y, frac)
    n_labeled = sum(y_partial != -1)

    # Label Propagation
    lp = LabelPropagation(kernel='rbf', gamma=20, max_iter=1000)
    lp.fit(X, y_partial)
    acc_lp = accuracy_score(y, lp.predict(X))

    # Label Spreading
    ls = LabelSpreading(kernel='rbf', gamma=20, alpha=0.2)
    ls.fit(X, y_partial)
    acc_ls = accuracy_score(y, ls.predict(X))

    # Supervised only (on labeled subset)
    X_labeled = X[y_partial != -1]
    y_labeled  = y[y_partial != -1]
    if len(X_labeled) >= 5:
        from sklearn.svm import SVC as SVC2
        sv = SVC2(kernel='rbf', C=10)
        sv.fit(X_labeled, y_labeled)
        acc_sup = accuracy_score(y, sv.predict(X))
    else:
        acc_sup = float('nan')

    print(f"  {frac:<12} {n_labeled:<12} {acc_lp:<14.4f} {acc_ls:<14.4f} {acc_sup:<16.4f}")

# ── 2. Self-Training ──────────────────────────────────────────────────────────
print("\n=== 2. SELF-TRAINING ===")
X2, y2 = make_classification(n_samples=500, n_features=10, random_state=42)
X2_sc = StandardScaler().fit_transform(X2)
y_partial2 = mask_labels(y2, 0.1)

print("Self-Training with different confidence thresholds:")
for thresh in [0.6, 0.7, 0.8, 0.9, 0.95]:
    base = SVC(probability=True, kernel='rbf', C=10)
    st = SelfTrainingClassifier(base_estimator=base, threshold=thresh, max_iter=20)
    st.fit(X2_sc, y_partial2)
    acc = accuracy_score(y2, st.predict(X2_sc))
    n_iter = st.n_iter_
    n_labeled_final = sum(st.labeled_iter_ != 0)
    print(f"  threshold={thresh}: accuracy={acc:.4f}, iterations={n_iter}, pseudo-labeled={n_labeled_final}")

# ── 3. Comparing All Methods ──────────────────────────────────────────────────
print("\n=== 3. COMPARISON: 5% LABELED DATA ===")
X3, y3 = make_moons(n_samples=600, noise=0.1, random_state=42)
X3_sc = StandardScaler().fit_transform(X3)
y3_partial = mask_labels(y3, 0.05)
n_lab = sum(y3_partial != -1)
print(f"Total: {len(y3)}, Labeled: {n_lab}, Unlabeled: {len(y3)-n_lab}")

# Supervised on labeled only
X_lab = X3_sc[y3_partial != -1]
y_lab = y3[y3_partial != -1]
sv_only = SVC(kernel='rbf', C=10)
sv_only.fit(X_lab, y_lab)
print(f"\n  Supervised (labeled only):  {accuracy_score(y3, sv_only.predict(X3_sc)):.4f}")

lp3 = LabelPropagation(kernel='rbf', gamma=20, max_iter=1000)
lp3.fit(X3_sc, y3_partial)
print(f"  Label Propagation:          {accuracy_score(y3, lp3.predict(X3_sc)):.4f}")

ls3 = LabelSpreading(kernel='rbf', gamma=20, alpha=0.2)
ls3.fit(X3_sc, y3_partial)
print(f"  Label Spreading:            {accuracy_score(y3, ls3.predict(X3_sc)):.4f}")

st3 = SelfTrainingClassifier(SVC(probability=True, kernel='rbf', C=10), threshold=0.8)
st3.fit(X3_sc, y3_partial)
print(f"  Self-Training:              {accuracy_score(y3, st3.predict(X3_sc)):.4f}")

sv_all = SVC(kernel='rbf', C=10)
sv_all.fit(X3_sc, y3)
print(f"  Supervised (ALL labels):    {accuracy_score(y3, sv_all.predict(X3_sc)):.4f} (upper bound)")

# ── 4. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

def plot_decision(ax, model, X, y, title, labeled_mask=None):
    h = 0.05
    xmin, xmax = X[:,0].min()-0.5, X[:,0].max()+0.5
    ymin, ymax = X[:,1].min()-0.5, X[:,1].max()+0.5
    xx, yy = np.meshgrid(np.arange(xmin,xmax,h), np.arange(ymin,ymax,h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    if labeled_mask is not None:
        ax.scatter(X[~labeled_mask,0], X[~labeled_mask,1], c='gray', s=10, alpha=0.3, label='unlabeled')
        ax.scatter(X[labeled_mask,0],  X[labeled_mask,1],  c=y[labeled_mask], cmap='coolwarm',
                   s=50, edgecolors='k', label='labeled')
    else:
        ax.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm', s=20, alpha=0.7)
    ax.set_title(title)

labeled_mask = y3_partial != -1
plot_decision(axes[0], sv_only, X3_sc, y3, 'Supervised Only (5% labels)', labeled_mask)
plot_decision(axes[1], lp3,     X3_sc, y3, 'Label Propagation (5% labels)', labeled_mask)
plot_decision(axes[2], st3,     X3_sc, y3, 'Self-Training (5% labels)', labeled_mask)

plt.tight_layout()
plt.savefig('semi_supervised.png', dpi=100)
plt.show()
print("\nPlot saved.")
