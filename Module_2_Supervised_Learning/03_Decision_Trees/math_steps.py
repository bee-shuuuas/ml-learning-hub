"""
Decision Trees — Complete Step-by-Step Mathematical Walkthrough
Every split computed with Gini and Entropy, information gain shown fully.
"""
import numpy as np

print("=" * 70)
print("DECISION TREES — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: GINI IMPURITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: GINI IMPURITY")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Gini(node) = 1 - Σₖ pₖ²")
print("  where pₖ = proportion of class k in the node")
print("  Range: [0, 0.5] for binary, [0, 1-1/K] for K classes")
print("  Gini=0 → pure (all same class)")
print("  Gini=0.5 → perfectly impure (50/50 split)")

# Example node: 6 Class-A, 4 Class-B
node_counts = {'A': 6, 'B': 4}
total = sum(node_counts.values())

print(f"\nNode contents: {node_counts}, total={total}")
print(f"\nStep 1 — Compute proportions pₖ:")
probs = {}
for cls, count in node_counts.items():
    p = count / total
    probs[cls] = p
    print(f"  p_{cls} = {count}/{total} = {p:.4f}")

print(f"\nStep 2 — Compute pₖ² for each class:")
sq_probs = {}
for cls, p in probs.items():
    sq = p ** 2
    sq_probs[cls] = sq
    print(f"  p_{cls}² = {p:.4f}² = {sq:.4f}")

print(f"\nStep 3 — Sum pₖ²:")
sum_sq = sum(sq_probs.values())
print(f"  Σpₖ² = {' + '.join([f'{v:.4f}' for v in sq_probs.values()])}")
print(f"       = {sum_sq:.4f}")

print(f"\nStep 4 — Gini = 1 - Σpₖ²:")
gini = 1 - sum_sq
print(f"  Gini = 1 - {sum_sq:.4f} = {gini:.4f}")

# Compare with pure and impure nodes
print(f"\nComparison:")
print(f"  Pure node [10A, 0B]:   Gini = 1 - (1²+0²) = {1-(1**2+0**2):.4f}")
print(f"  Mixed [6A, 4B]:        Gini = 1 - ({6/10:.1f}²+{4/10:.1f}²) = {gini:.4f}")
print(f"  Equal mix [5A, 5B]:    Gini = 1 - (0.5²+0.5²) = {1-2*(0.5**2):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: ENTROPY
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: ENTROPY")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Entropy(node) = -Σₖ pₖ × log₂(pₖ)")
print("  Range: [0, log₂(K)]")
print("  Entropy=0 → pure node")
print("  Entropy=1 → perfectly impure (binary, 50/50)")

print(f"\nNode: {node_counts}")
print(f"\nStep 1 — Compute pₖ × log₂(pₖ) for each class:")
terms = []
for cls, p in probs.items():
    if p > 0:
        log2p = np.log2(p)
        term = p * log2p
        terms.append(term)
        print(f"  p_{cls} × log₂(p_{cls}) = {p:.4f} × log₂({p:.4f})")
        print(f"                         = {p:.4f} × {log2p:.4f}")
        print(f"                         = {term:.4f}")

print(f"\nStep 2 — Sum all terms:")
sum_terms = sum(terms)
print(f"  Σ = {' + '.join([f'{t:.4f}' for t in terms])}")
print(f"  Σ = {sum_terms:.4f}")

entropy = -sum_terms
print(f"\nStep 3 — Entropy = -Σ:")
print(f"  Entropy = -({sum_terms:.4f}) = {entropy:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: INFORMATION GAIN
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: INFORMATION GAIN")
print("-" * 50)
print("\nSymbolic Formula:")
print("  IG = Entropy(parent) - Σⱼ (|child_j|/|parent|) × Entropy(child_j)")
print("  We choose the feature that MAXIMIZES information gain")

# Example: split on feature 'Temperature'
# Parent: 14 samples (9 Yes, 5 No) — PlayTennis dataset
parent_yes, parent_no = 9, 5
parent_total = parent_yes + parent_no

def entropy(pos, total):
    if total == 0: return 0
    p = pos / total
    q = 1 - p
    if p == 0 or q == 0: return 0
    return -(p * np.log2(p) + q * np.log2(q))

E_parent = entropy(parent_yes, parent_total)
p_parent = parent_yes / parent_total
q_parent = parent_no / parent_total

print(f"\nParent node: {parent_yes} Yes, {parent_no} No, total={parent_total}")
print(f"  p_Yes = {parent_yes}/{parent_total} = {p_parent:.4f}")
print(f"  p_No  = {parent_no}/{parent_total} = {q_parent:.4f}")
print(f"  E(parent) = -({p_parent:.4f}×log₂({p_parent:.4f})) - ({q_parent:.4f}×log₂({q_parent:.4f}))")
print(f"            = -({p_parent:.4f}×{np.log2(p_parent):.4f}) - ({q_parent:.4f}×{np.log2(q_parent):.4f})")
print(f"            = {E_parent:.4f}")

# Split on 'Temperature': Hot=4(2Y,2N), Mild=6(4Y,2N), Cool=4(3Y,1N)
splits = {
    'Hot':  {'yes': 2, 'no': 2},
    'Mild': {'yes': 4, 'no': 2},
    'Cool': {'yes': 3, 'no': 1}
}

print(f"\nSplit on 'Temperature' feature:")
weighted_entropy = 0
for val, counts in splits.items():
    child_yes = counts['yes']
    child_no = counts['no']
    child_total = child_yes + child_no
    E_child = entropy(child_yes, child_total)
    weight = child_total / parent_total
    contribution = weight * E_child
    weighted_entropy += contribution

    p_c = child_yes / child_total if child_total > 0 else 0
    q_c = child_no / child_total if child_total > 0 else 0
    print(f"\n  {val}: {child_yes}Yes, {child_no}No, total={child_total}")
    print(f"    p_Yes = {child_yes}/{child_total} = {p_c:.4f}")
    print(f"    p_No  = {child_no}/{child_total} = {q_c:.4f}")
    print(f"    E({val}) = {E_child:.4f}")
    print(f"    Weight = {child_total}/{parent_total} = {weight:.4f}")
    print(f"    Contribution = {weight:.4f} × {E_child:.4f} = {contribution:.4f}")

print(f"\nWeighted Entropy after split:")
print(f"  = {weighted_entropy:.4f}")

IG = E_parent - weighted_entropy
print(f"\nInformation Gain:")
print(f"  IG(Temperature) = E(parent) - Weighted_E")
print(f"  IG(Temperature) = {E_parent:.4f} - {weighted_entropy:.4f}")
print(f"  IG(Temperature) = {IG:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: GINI GAIN (GINI-BASED SPLIT)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: GINI GAIN — CHOOSING THE BEST SPLIT")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Gini_split = Σⱼ (|child_j|/|parent|) × Gini(child_j)")
print("  Gini_gain  = Gini(parent) - Gini_split")
print("  Choose split with MAXIMUM Gini gain")

# Dataset: 10 samples, feature X (threshold = 2.5)
# [x=1,y=0], [x=2,y=0], [x=3,y=1], [x=4,y=1], [x=1.5,y=0],
# [x=3.5,y=1], [x=2.0,y=0], [x=4.5,y=1], [x=1.8,y=0], [x=3.2,y=1]
data_x = np.array([1, 2, 3, 4, 1.5, 3.5, 2.0, 4.5, 1.8, 3.2])
data_y = np.array([0, 0, 1, 1, 0,   1,   0,   1,   0,   1])
n_data = len(data_x)

def gini(labels):
    if len(labels) == 0: return 0
    total = len(labels)
    classes = np.unique(labels)
    return 1 - sum((np.sum(labels == c) / total)**2 for c in classes)

parent_gini = gini(data_y)
print(f"\nDataset: x={list(data_x)}")
print(f"         y={list(data_y)}")
print(f"Parent Gini = {parent_gini:.4f}")

print(f"\nTrying threshold splits on x:")
thresholds = [1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25]
best_gain = -1
best_thresh = None

for t in thresholds:
    left_y  = data_y[data_x <= t]
    right_y = data_y[data_x > t]
    n_left  = len(left_y)
    n_right = len(right_y)
    if n_left == 0 or n_right == 0:
        continue
    g_left   = gini(left_y)
    g_right  = gini(right_y)
    weighted = (n_left/n_data)*g_left + (n_right/n_data)*g_right
    gain     = parent_gini - weighted

    print(f"\n  x ≤ {t}:")
    print(f"    Left  ({n_left} samples): y={list(left_y)} → Gini={g_left:.4f}")
    print(f"    Right ({n_right} samples): y={list(right_y)} → Gini={g_right:.4f}")
    print(f"    Weighted Gini = ({n_left}/{n_data})×{g_left:.4f} + ({n_right}/{n_data})×{g_right:.4f}")
    print(f"                 = {(n_left/n_data)*g_left:.4f} + {(n_right/n_data)*g_right:.4f}")
    print(f"                 = {weighted:.4f}")
    print(f"    Gini Gain = {parent_gini:.4f} - {weighted:.4f} = {gain:.4f}")

    if gain > best_gain:
        best_gain = gain
        best_thresh = t

print(f"\nBest split: x ≤ {best_thresh} (Gini Gain = {best_gain:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: RECURSIVE TREE BUILDING
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: RECURSIVE TREE BUILDING")
print("-" * 50)
print("\nAlgorithm:")
print("  BUILD_TREE(node):")
print("    1. If all labels same → leaf node, return majority class")
print("    2. If max_depth reached → leaf node")
print("    3. Find best split (max Gini gain / max IG)")
print("    4. Split data into left and right")
print("    5. BUILD_TREE(left_child)")
print("    6. BUILD_TREE(right_child)")

print("\nExample trace (our dataset, threshold=2.75):")
print("  Root node (n=10, Gini=0.5):")
print("    → Split: x ≤ 2.75")
left_mask = data_x <= 2.75
right_mask = ~left_mask
left_y = data_y[left_mask]
right_y = data_y[right_mask]
print(f"      Left  child (n={len(left_y)}): y={list(left_y)}, Gini={gini(left_y):.4f}")
print(f"      Right child (n={len(right_y)}): y={list(right_y)}, Gini={gini(right_y):.4f}")

print(f"\n      Left child:")
if gini(left_y) == 0:
    print(f"        All labels = {left_y[0]} → LEAF: predict {left_y[0]}")
else:
    print(f"        Still impure → continue splitting...")

print(f"\n      Right child:")
if gini(right_y) == 0:
    print(f"        All labels = {right_y[0]} → LEAF: predict {right_y[0]}")
else:
    print(f"        Still impure → continue splitting...")

print("\n" + "=" * 70)
print("ALL DECISION TREE MATH COMPLETE")
print("=" * 70)
