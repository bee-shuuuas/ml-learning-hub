"""
Random Forest — Complete Step-by-Step Mathematical Walkthrough
Bootstrap sampling, OOB, aggregation, and feature importance all computed.
"""
import numpy as np

print("=" * 70)
print("RANDOM FOREST — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: BOOTSTRAP SAMPLING
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: BOOTSTRAP SAMPLING")
print("-" * 50)
print("\nConcept:")
print("  Bootstrap: sample n points WITH REPLACEMENT from n training points")
print("  ~63.2% of original samples appear in each bootstrap sample")
print("  ~36.8% are left out → these become Out-Of-Bag (OOB) samples")

print("\nProof that ~63.2% are included:")
print("  P(sample i is NOT chosen in one draw) = (n-1)/n = 1 - 1/n")
print("  P(sample i is NOT chosen in any of n draws) = (1 - 1/n)^n")
print("  As n→∞: (1 - 1/n)^n → 1/e ≈ 0.3679")
print("  P(included) = 1 - 0.3679 = 0.6321 ≈ 63.2%")

n = 5
print(f"  For n={n}: (1-1/{n})^{n} = ({(n-1)/n:.4f})^{n} = {((n-1)/n)**n:.4f}")
print(f"           P(included) = 1 - {((n-1)/n)**n:.4f} = {1-((n-1)/n)**n:.4f}")

# Manual bootstrap
data_idx = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
X_data = np.array([[2.1, 3.5], [4.2, 1.8], [1.5, 5.2], [6.3, 2.1], [3.8, 4.5],
                   [5.1, 1.2], [2.9, 3.8], [7.2, 2.5], [1.8, 6.1], [4.5, 3.2]])
y_data = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
n_data = len(data_idx)

print(f"\nOriginal dataset indices: {list(data_idx)}")

print(f"\nGenerating 3 bootstrap samples:")
for tree_num in range(1, 4):
    np.random.seed(tree_num * 10)
    sample_idx = np.random.choice(n_data, size=n_data, replace=True)
    oob_idx = sorted(set(data_idx) - set(sample_idx))
    print(f"\n  Tree {tree_num}:")
    print(f"    Bootstrap sample (WITH replacement): {sorted(sample_idx)}")
    print(f"    Unique indices in sample: {sorted(set(sample_idx))}")
    print(f"    OOB indices (not sampled): {oob_idx}")
    print(f"    Coverage: {len(set(sample_idx))}/{n_data} = {len(set(sample_idx))/n_data:.2%}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: RANDOM FEATURE SELECTION AT EACH SPLIT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: RANDOM FEATURE SELECTION AT EACH SPLIT")
print("-" * 50)
print("\nConcept:")
print("  At each node split, consider only a RANDOM SUBSET of features")
print("  This decorrelates the trees → better ensemble")
print("  Default for classification: √n_features")
print("  Default for regression:     n_features/3")

n_features_total = 10
print(f"\nExample: n_features = {n_features_total}")
n_features_split_class = int(np.sqrt(n_features_total))
n_features_split_reg = max(1, n_features_total // 3)
print(f"  Classification: √{n_features_total} = {np.sqrt(n_features_total):.2f} → use {n_features_split_class} features per split")
print(f"  Regression:     {n_features_total}/3 = {n_features_total/3:.2f} → use {n_features_split_reg} features per split")

print(f"\nSimulating random feature selection across nodes:")
all_features = list(range(n_features_total))
for node_num in range(1, 6):
    np.random.seed(node_num)
    selected = sorted(np.random.choice(all_features, size=n_features_split_class, replace=False))
    print(f"  Node {node_num}: from {all_features} → selected {selected}")
    print(f"           → evaluate splits ONLY on features {selected}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: AGGREGATION — MAJORITY VOTING
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: AGGREGATION — MAJORITY VOTING (CLASSIFICATION)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  ŷ_forest = argmax_c Σₜ 𝟙[hₜ(x) = c]")
print("  where hₜ(x) = prediction of tree t for input x")
print("  We pick the class with the most votes")

# Simulate 7 tree predictions
n_trees = 7
tree_predictions = [0, 1, 0, 1, 0, 0, 1]  # 7 trees voted
print(f"\nExample: {n_trees} trees, 2 classes (0 and 1)")
print(f"Tree predictions: {tree_predictions}")

votes = {0: tree_predictions.count(0), 1: tree_predictions.count(1)}
print(f"\nStep-by-step vote counting:")
for t_idx, pred in enumerate(tree_predictions):
    print(f"  Tree {t_idx+1} voted: {pred}")

print(f"\nFinal vote counts:")
for cls, count in votes.items():
    print(f"  Class {cls}: {count} votes")

winner = max(votes, key=votes.get)
print(f"\nFinal prediction: Class {winner} (most votes: {votes[winner]}/{n_trees})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: AGGREGATION — AVERAGING (REGRESSION)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: AGGREGATION — AVERAGING (REGRESSION)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  ŷ_forest = (1/T) × Σₜ hₜ(x)")
print("  where T = number of trees")

tree_preds_reg = [45.2, 47.8, 43.1, 46.5, 48.9, 44.6, 45.7]
T = len(tree_preds_reg)
print(f"\n{T} tree predictions: {tree_preds_reg}")
total = sum(tree_preds_reg)
avg = total / T

print(f"\nStep 1 — Sum all predictions:")
print(f"  Σhₜ(x) = {' + '.join([str(p) for p in tree_preds_reg])}")
print(f"         = {total:.1f}")
print(f"\nStep 2 — Average:")
print(f"  ŷ_forest = {total:.1f} / {T} = {avg:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: OUT-OF-BAG (OOB) EVALUATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: OOB SCORE COMPUTATION")
print("-" * 50)
print("\nConcept:")
print("  Each sample i was not used in ~36.8% of trees")
print("  We use ONLY those trees to predict for sample i")
print("  OOB score = accuracy of these predictions → free cross-validation!")

print("\nSimulation with 5 samples, 5 trees:")
n_samples = 5
n_trees_sim = 5
y_true_sim = np.array([1, 0, 1, 0, 1])

# Which samples are OOB for each tree
np.random.seed(42)
bootstrap_sets = []
oob_sets = []
for t in range(n_trees_sim):
    boot_idx = np.random.choice(n_samples, n_samples, replace=True)
    bootstrap_sets.append(set(boot_idx))
    oob_sets.append(set(range(n_samples)) - set(boot_idx))

print(f"\n  {'Tree':<6} {'Bootstrap':<20} {'OOB':<15}")
print(f"  {'-'*40}")
for t in range(n_trees_sim):
    print(f"  {t+1:<6} {str(sorted(bootstrap_sets[t])):<20} {str(sorted(oob_sets[t])):<15}")

# Simulate tree predictions (binary)
np.random.seed(99)
tree_preds_sim = np.random.randint(0, 2, size=(n_trees_sim, n_samples))
print(f"\nSimulated tree predictions (rows=trees, cols=samples):")
for t in range(n_trees_sim):
    print(f"  Tree {t+1}: {list(tree_preds_sim[t])}")

print(f"\nOOB prediction for each sample (majority vote over OOB trees only):")
oob_preds = []
for i in range(n_samples):
    oob_tree_indices = [t for t in range(n_trees_sim) if i in oob_sets[t]]
    if oob_tree_indices:
        votes = [tree_preds_sim[t, i] for t in oob_tree_indices]
        oob_vote = max(set(votes), key=votes.count)
        oob_preds.append(oob_vote)
        print(f"  Sample {i}: OOB trees={[t+1 for t in oob_tree_indices]}, "
              f"votes={votes}, OOB pred={oob_vote}, true={y_true_sim[i]}")
    else:
        oob_preds.append(None)
        print(f"  Sample {i}: No OOB trees (included in all bootstraps)")

valid = [(pred, true) for pred, true in zip(oob_preds, y_true_sim) if pred is not None]
correct = sum(1 for pred, true in valid if pred == true)
oob_score = correct / len(valid) if valid else 0
print(f"\nOOB Score = correct/total = {correct}/{len(valid)} = {oob_score:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: FEATURE IMPORTANCE (GINI IMPORTANCE)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Importance(feature f) = Σₜ Σₙ∈tree_t [p(n) × ΔGini(n, f)] / T")
print("  where:")
print("    p(n) = fraction of samples reaching node n")
print("    ΔGini(n, f) = Gini impurity decrease at node n using feature f")

print("\nSimulated importance calculation for 2 features across 3 trees:")
np.random.seed(42)

total_imp = {0: 0.0, 1: 0.0}
n_trees_imp = 3

for t in range(n_trees_imp):
    imp_f0 = np.random.uniform(0.1, 0.6)
    imp_f1 = np.random.uniform(0.1, 0.6)
    norm = imp_f0 + imp_f1
    imp_f0 /= norm
    imp_f1 /= norm
    total_imp[0] += imp_f0
    total_imp[1] += imp_f1
    print(f"  Tree {t+1}: feature_0 raw_imp={imp_f0:.4f}, feature_1 raw_imp={imp_f1:.4f}")

avg_imp_0 = total_imp[0] / n_trees_imp
avg_imp_1 = total_imp[1] / n_trees_imp
total_sum = avg_imp_0 + avg_imp_1

print(f"\nAverage raw importance:")
print(f"  feature_0: {total_imp[0]:.4f} / {n_trees_imp} = {avg_imp_0:.4f}")
print(f"  feature_1: {total_imp[1]:.4f} / {n_trees_imp} = {avg_imp_1:.4f}")

print(f"\nNormalized (sum to 1):")
print(f"  feature_0: {avg_imp_0:.4f} / {total_sum:.4f} = {avg_imp_0/total_sum:.4f}")
print(f"  feature_1: {avg_imp_1:.4f} / {total_sum:.4f} = {avg_imp_1/total_sum:.4f}")

print("\n" + "=" * 70)
print("ALL RANDOM FOREST MATH COMPLETE")
print("=" * 70)
