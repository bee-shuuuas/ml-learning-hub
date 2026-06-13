"""
Semi-Supervised Learning — Complete Step-by-Step Mathematical Walkthrough
Label propagation graph, self-training iterations, all computed numerically.
"""
import numpy as np

print("=" * 70)
print("SEMI-SUPERVISED LEARNING — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: LABEL PROPAGATION — GRAPH CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: LABEL PROPAGATION — GRAPH CONSTRUCTION")
print("-" * 50)
print("""
Key Idea: Build a similarity graph over ALL data (labeled + unlabeled).
  Nodes = data points
  Edges = similarity between points (weighted by distance)

  Similarity (RBF kernel): w(i,j) = exp(-γ × ||xᵢ - xⱼ||²)

Then "propagate" labels along high-similarity edges.
""")

# 6 points: 2 labeled, 4 unlabeled
X_pts = np.array([
    [0.0, 0.0],   # 0: labeled class 0
    [5.0, 5.0],   # 1: labeled class 1
    [0.5, 0.3],   # 2: unlabeled
    [1.0, 0.5],   # 3: unlabeled
    [4.5, 5.2],   # 4: unlabeled
    [4.8, 4.7],   # 5: unlabeled
])
y_labels = np.array([0, 1, -1, -1, -1, -1])  # -1 = unlabeled
n_pts = len(X_pts)
gamma = 0.5

labeled_idx   = np.where(y_labels != -1)[0]
unlabeled_idx = np.where(y_labels == -1)[0]

print(f"Points: {n_pts} total ({len(labeled_idx)} labeled, {len(unlabeled_idx)} unlabeled)")
print(f"\nLabeled:   {[(i, y_labels[i]) for i in labeled_idx]}")
print(f"Unlabeled: {list(unlabeled_idx)}")
print(f"\nγ = {gamma}")

# Compute weight matrix W
print(f"\nStep 1 — Compute similarity weights W[i,j] = exp(-γ × ||xᵢ-xⱼ||²):")
W = np.zeros((n_pts, n_pts))
for i in range(n_pts):
    for j in range(n_pts):
        if i != j:
            diff = X_pts[i] - X_pts[j]
            sq_dist = sum(d**2 for d in diff)
            W[i,j] = np.exp(-gamma * sq_dist)
            if i < j:
                print(f"  W[{i},{j}]: ||x{i}-x{j}||² = {sq_dist:.4f}, W = exp(-{gamma}×{sq_dist:.4f}) = {W[i,j]:.4f}")

print(f"\nWeight matrix W:")
print(np.round(W, 4))

# Degree matrix D
D = np.diag(W.sum(axis=1))
print(f"\nDegree matrix D (diagonal):")
for i in range(n_pts):
    print(f"  D[{i},{i}] = Σⱼ W[{i},j] = {W[i].sum():.4f}")

# Normalized graph Laplacian: T = D^(-1) W
D_inv = np.diag(1.0 / D.diagonal())
T = D_inv @ W

print(f"\nTransition matrix T = D⁻¹W (row-normalized):")
print(np.round(T, 4))
print("(Each row sums to 1 — it's a probability transition matrix)")
for i in range(n_pts):
    print(f"  Row {i} sum = {T[i].sum():.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: LABEL PROPAGATION ITERATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: LABEL PROPAGATION — ITERATIVE UPDATE")
print("-" * 50)
print("""
Algorithm:
  F = label matrix (n × k), F[i,c] = probability point i is class c
  Initialize: F[labeled, c] = 1 if label=c, 0 otherwise

  Iterate:
    F ← T × F               (propagate labels through graph)
    F[labeled] = Y_labeled   (clamp labeled points back to true labels)

  Convergence: F*(unlabeled) = (I - T_uu)⁻¹ × T_ul × Y_l
""")

n_classes = 2
F = np.zeros((n_pts, n_classes))
for i in labeled_idx:
    F[i, y_labels[i]] = 1.0

print(f"\nInitial label matrix F (columns=class probabilities):")
print(f"  {'Point':<8} {'Class0':<10} {'Class1':<10} {'Status':<15}")
print(f"  {'-'*45}")
for i in range(n_pts):
    status = f"labeled({y_labels[i]})" if i in labeled_idx else "unlabeled"
    print(f"  {i:<8} {F[i,0]:<10.4f} {F[i,1]:<10.4f} {status:<15}")

Y_labeled = F[labeled_idx].copy()

print(f"\nRunning label propagation for 10 iterations:")
for iteration in range(10):
    F_old = F.copy()
    F = T @ F
    # Clamp labeled nodes
    F[labeled_idx] = Y_labeled

    print(f"\n  Iteration {iteration+1}:")
    print(f"  {'Point':<8} {'Class0':<10} {'Class1':<10} {'Predicted class':<15}")
    print(f"  {'-'*45}")
    for i in range(n_pts):
        pred = np.argmax(F[i])
        status = f"labeled({y_labels[i]})" if i in labeled_idx else f"→ Class {pred}"
        print(f"  {i:<8} {F[i,0]:<10.4f} {F[i,1]:<10.4f} {status:<15}")

    delta = np.max(np.abs(F - F_old))
    print(f"  Max change: {delta:.6f}")
    if delta < 1e-5:
        print(f"  CONVERGED at iteration {iteration+1}!")
        break

print(f"\nFinal predictions for unlabeled points:")
for i in unlabeled_idx:
    pred = np.argmax(F[i])
    confidence = F[i, pred]
    print(f"  Point {i}: P(class0)={F[i,0]:.4f}, P(class1)={F[i,1]:.4f} → Predict Class {pred} (conf={confidence:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: SELF-TRAINING ALGORITHM
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: SELF-TRAINING — ITERATION BY ITERATION")
print("-" * 50)
print("""
Algorithm:
  1. Train classifier on labeled data only
  2. Predict on all unlabeled data
  3. Add high-confidence predictions as pseudo-labels
  4. Retrain on expanded labeled set
  5. Repeat until no more confident predictions
""")

# Simulate with simple 1D data
X_self = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6])
y_self = np.array([ 0,   0,   1,   1,  -1,  -1,  -1,  -1])  # -1=unlabeled
threshold = 0.8

print(f"\nData: X={list(X_self)}, y={list(y_self)}")
print(f"Confidence threshold = {threshold}")

# Simulate predictions using a distance-based model
def predict_with_confidence(X_labeled, y_labeled, X_all):
    """Simple 1-NN classifier with confidence based on distance."""
    predictions = []
    confidences = []
    for x in X_all:
        dists = [abs(x - xl) for xl in X_labeled]
        nearest_idx = np.argmin(dists)
        min_dist = dists[nearest_idx]
        pred = y_labeled[nearest_idx]
        conf = 1 / (1 + min_dist * 5)
        predictions.append(pred)
        confidences.append(conf)
    return np.array(predictions), np.array(confidences)

labeled_mask = y_self != -1
X_lab_self = X_self[labeled_mask]
y_lab_self = y_self[labeled_mask]
y_pseudo = y_self.copy()

for iteration in range(1, 6):
    print(f"\n{'='*50}")
    print(f"ITERATION {iteration}:")

    X_curr = X_self[y_pseudo != -1]
    y_curr = y_pseudo[y_pseudo != -1]
    X_unlab = X_self[y_pseudo == -1]
    unlab_indices = np.where(y_pseudo == -1)[0]

    print(f"  Currently labeled: {len(X_curr)} points")
    print(f"  Unlabeled:         {len(X_unlab)} points")

    if len(X_unlab) == 0:
        print("  No more unlabeled points → DONE")
        break

    preds, confs = predict_with_confidence(X_curr, y_curr, X_unlab)

    print(f"\n  Predictions on unlabeled points:")
    print(f"    {'idx':<6} {'x':<8} {'pred':<8} {'confidence':<12} {'add?':<8}")
    print(f"    {'-'*42}")
    added = False
    for j, (orig_idx, x, pred, conf) in enumerate(zip(unlab_indices, X_unlab, preds, confs)):
        add = conf >= threshold
        if add:
            y_pseudo[orig_idx] = pred
            added = True
        print(f"    {orig_idx:<6} {x:<8.2f} {pred:<8} {conf:<12.4f} {'YES ✓' if add else 'no':<8}")

    if not added:
        print(f"\n  No confident predictions above {threshold} → STOP")
        break

print(f"\nFinal pseudo-labels: {list(y_pseudo)}")
correct = sum(1 for t, p in zip([0,0,1,1,0,1,0,1], y_pseudo) if t == p)
print(f"Accuracy: {correct}/{len(y_pseudo)} = {correct/len(y_pseudo):.4f}")

print("\n" + "=" * 70)
print("ALL SEMI-SUPERVISED LEARNING MATH COMPLETE")
print("=" * 70)
