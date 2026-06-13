"""
Model Evaluation — Complete Step-by-Step Mathematical Walkthrough
Every metric formula shown symbolically then computed numerically.
"""
import numpy as np

print("=" * 70)
print("MODEL EVALUATION — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# Ground truth and predictions (small example for full transparency)
y_true = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0])
y_pred = np.array([1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1])
y_prob = np.array([0.9,0.1,0.8,0.4,0.2,0.85,0.6,0.3,0.75,0.15,0.45,0.95,0.05,0.88,0.55])
n = len(y_true)

print(f"\ny_true = {list(y_true)}")
print(f"y_pred = {list(y_pred)}")
print(f"n      = {n}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: CONFUSION MATRIX")
print("-" * 50)
print("\nDefinitions:")
print("  TP (True Positive):  actual=1, predicted=1")
print("  TN (True Negative):  actual=0, predicted=0")
print("  FP (False Positive): actual=0, predicted=1  [Type I Error]")
print("  FN (False Negative): actual=1, predicted=0  [Type II Error]")

print("\nStep-by-step classification of each sample:")
print(f"  {'i':<4} {'actual':<8} {'pred':<8} {'outcome':<15}")
print(f"  {'-'*38}")
TP = TN = FP = FN = 0
for i in range(n):
    a, p = y_true[i], y_pred[i]
    if a == 1 and p == 1:
        outcome = "TP"; TP += 1
    elif a == 0 and p == 0:
        outcome = "TN"; TN += 1
    elif a == 0 and p == 1:
        outcome = "FP"; FP += 1
    else:
        outcome = "FN"; FN += 1
    print(f"  {i+1:<4} {a:<8} {p:<8} {outcome:<15}")

print(f"\nCounts:")
print(f"  TP = {TP}")
print(f"  TN = {TN}")
print(f"  FP = {FP}")
print(f"  FN = {FN}")
print(f"  Total = TP+TN+FP+FN = {TP}+{TN}+{FP}+{FN} = {TP+TN+FP+FN} (should = {n})")
print(f"\nConfusion Matrix:")
print(f"  [TN={TN}  FP={FP}]   ← Predicted Negative | Predicted Positive")
print(f"  [FN={FN}  TP={TP}]   ← Actual Positive")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: ACCURACY
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: ACCURACY")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Accuracy = (TP + TN) / (TP + TN + FP + FN)")
print(f"\nSubstitution:")
print(f"  Accuracy = ({TP} + {TN}) / ({TP} + {TN} + {FP} + {FN})")
print(f"  Accuracy = {TP+TN} / {TP+TN+FP+FN}")
acc = (TP + TN) / (TP + TN + FP + FN)
print(f"  Accuracy = {acc:.4f} = {acc*100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: PRECISION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: PRECISION")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Precision = TP / (TP + FP)")
print("  Meaning: Of all predicted positives, how many are actually positive?")
print(f"\nSubstitution:")
print(f"  Precision = {TP} / ({TP} + {FP})")
print(f"  Precision = {TP} / {TP+FP}")
prec = TP / (TP + FP) if (TP + FP) > 0 else 0
print(f"  Precision = {prec:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: RECALL (SENSITIVITY / TRUE POSITIVE RATE)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: RECALL")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Recall = TP / (TP + FN)")
print("  Meaning: Of all actual positives, how many did we correctly identify?")
print(f"\nSubstitution:")
print(f"  Recall = {TP} / ({TP} + {FN})")
print(f"  Recall = {TP} / {TP+FN}")
rec = TP / (TP + FN) if (TP + FN) > 0 else 0
print(f"  Recall = {rec:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: F1-SCORE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: F1-SCORE")
print("-" * 50)
print("\nSymbolic Formula:")
print("  F1 = 2 × (Precision × Recall) / (Precision + Recall)")
print("  (Harmonic mean of Precision and Recall)")
print(f"\nSubstitution:")
print(f"  F1 = 2 × ({prec:.4f} × {rec:.4f}) / ({prec:.4f} + {rec:.4f})")
numerator_f1 = 2 * prec * rec
denominator_f1 = prec + rec
print(f"  F1 = 2 × {prec*rec:.4f} / {denominator_f1:.4f}")
print(f"  F1 = {numerator_f1:.4f} / {denominator_f1:.4f}")
f1 = numerator_f1 / denominator_f1 if denominator_f1 > 0 else 0
print(f"  F1 = {f1:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: ROC CURVE — MANUAL COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: ROC CURVE (Manual Threshold Sweep)")
print("-" * 50)
print("\nConcept:")
print("  At each threshold t, classify: ŷ = 1 if P(y=1|x) >= t, else 0")
print("  Plot TPR (True Positive Rate = Recall) vs FPR (False Positive Rate)")
print("  TPR = TP / (TP + FN)")
print("  FPR = FP / (FP + TN)")

P_total = sum(y_true)       # actual positives
N_total = n - P_total       # actual negatives

print(f"\nActual positives (P) = {P_total}")
print(f"Actual negatives (N) = {N_total}")

print(f"\nSorting samples by predicted probability (descending):")
sorted_idx = np.argsort(y_prob)[::-1]
print(f"  {'rank':<6} {'prob':<8} {'actual':<8} {'TP_so_far':<12} {'FP_so_far':<12} {'TPR':<8} {'FPR':<8}")
print(f"  {'-'*62}")

tp_count = 0
fp_count = 0
prev_tpr, prev_fpr = 0, 0
auc_area = 0

thresholds_demo = [0.95, 0.88, 0.9, 0.85, 0.8, 0.75, 0.6, 0.55, 0.45, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05]
for rank, idx in enumerate(sorted_idx):
    if y_true[idx] == 1:
        tp_count += 1
    else:
        fp_count += 1
    tpr = tp_count / P_total
    fpr = fp_count / N_total
    auc_area += (fpr - prev_fpr) * tpr  # trapezoidal approximation
    print(f"  {rank+1:<6} {y_prob[idx]:<8.2f} {y_true[idx]:<8} {tp_count:<12} {fp_count:<12} {tpr:<8.4f} {fpr:<8.4f}")
    prev_tpr, prev_fpr = tpr, fpr

print(f"\nApproximate AUC (area under ROC curve) = {auc_area:.4f}")
print("  AUC = 0.5 → random classifier")
print("  AUC = 1.0 → perfect classifier")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: CROSS-VALIDATION (MANUAL K-FOLD)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 7: K-FOLD CROSS-VALIDATION (k=5, manual)")
print("-" * 50)
print("\nConcept:")
print("  Split data into k equal folds.")
print("  For each fold i: train on all other folds, test on fold i.")
print("  Final score = mean of k test scores")

data_size = 20
k = 5
fold_size = data_size // k
indices = np.arange(data_size)
np.random.seed(42)
np.random.shuffle(indices)

print(f"\nTotal samples: {data_size}")
print(f"k = {k}, fold size = {fold_size}")
print(f"Shuffled indices: {list(indices)}")

scores = []
for fold in range(k):
    test_idx  = indices[fold*fold_size : (fold+1)*fold_size]
    train_idx = np.concatenate([indices[:fold*fold_size], indices[(fold+1)*fold_size:]])
    # Simulate scores
    score = round(np.random.uniform(0.75, 0.92), 4)
    scores.append(score)
    print(f"\n  Fold {fold+1}:")
    print(f"    Train indices: {list(train_idx)}")
    print(f"    Test  indices: {list(test_idx)}")
    print(f"    Score (F1)   : {score:.4f}")

mean_score = np.mean(scores)
std_score  = np.std(scores)
print(f"\nAll fold scores: {scores}")
print(f"\nMean F1 = ({' + '.join([str(s) for s in scores])}) / {k}")
print(f"       = {sum(scores):.4f} / {k}")
print(f"       = {mean_score:.4f}")
print(f"\nStd Dev = {std_score:.4f}")
print(f"Final CV result: {mean_score:.4f} ± {std_score:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: L1 AND L2 REGULARIZATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 8: L1 AND L2 REGULARIZATION")
print("-" * 50)

weights = np.array([3.0, -2.5, 0.8, -1.2, 4.5])
lambda_reg = 0.5

print("\nOriginal weights (w):", list(weights))
print(f"Regularization strength: λ = {lambda_reg}")

print("\n--- L2 Regularization (Ridge) ---")
print("Symbolic:")
print("  Loss_L2 = MSE + λ × Σwᵢ²")
print("  Penalty  = λ × (w₁² + w₂² + ... + wₙ²)")

l2_penalty = lambda_reg * sum(w**2 for w in weights)
print(f"\nStep-by-step L2 penalty:")
for i, w in enumerate(weights):
    print(f"  w{i+1}² = ({w})² = {w**2:.4f}")
print(f"  Σwᵢ² = {sum(w**2 for w in weights):.4f}")
print(f"  L2 Penalty = {lambda_reg} × {sum(w**2 for w in weights):.4f} = {l2_penalty:.4f}")
print("  Effect: Shrinks all weights toward 0, but NONE become exactly 0")

print("\n--- L1 Regularization (Lasso) ---")
print("Symbolic:")
print("  Loss_L1 = MSE + λ × Σ|wᵢ|")
print("  Penalty  = λ × (|w₁| + |w₂| + ... + |wₙ|)")

l1_penalty = lambda_reg * sum(abs(w) for w in weights)
print(f"\nStep-by-step L1 penalty:")
for i, w in enumerate(weights):
    print(f"  |w{i+1}| = |{w}| = {abs(w):.4f}")
print(f"  Σ|wᵢ| = {sum(abs(w) for w in weights):.4f}")
print(f"  L1 Penalty = {lambda_reg} × {sum(abs(w) for w in weights):.4f} = {l1_penalty:.4f}")
print("  Effect: Shrinks weights AND pushes some to EXACTLY 0 (feature selection)")

print("\nSummary:")
print(f"  L2 Penalty = {l2_penalty:.4f}  (adds squared weights)")
print(f"  L1 Penalty = {l1_penalty:.4f}  (adds absolute weights)")

print("\n" + "=" * 70)
print("ALL MODEL EVALUATION MATH COMPLETE")
print("=" * 70)
