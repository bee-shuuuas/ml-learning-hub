"""
k-NN — Complete Step-by-Step Mathematical Walkthrough
Every distance computed symbolically and numerically, voting shown explicitly.
"""
import numpy as np

print("=" * 70)
print("k-NEAREST NEIGHBORS — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: EUCLIDEAN DISTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: EUCLIDEAN DISTANCE")
print("-" * 50)
print("\nSymbolic Formula:")
print("  d_Euclidean(xᵢ, xⱼ) = √(Σₖ (xᵢₖ - xⱼₖ)²)")
print("  = √((xᵢ₁-xⱼ₁)² + (xᵢ₂-xⱼ₂)² + ... + (xᵢₙ-xⱼₙ)²)")

# Training data (2 features: [study_hours, previous_score])
X_train = np.array([
    [2.0, 50.0],
    [4.0, 60.0],
    [1.5, 40.0],
    [5.0, 75.0],
    [3.0, 55.0],
    [6.0, 80.0],
    [1.0, 45.0],
])
y_train = np.array([0, 1, 0, 1, 0, 1, 0])  # 0=fail, 1=pass

query = np.array([3.5, 65.0])

print(f"\nTraining data:")
print(f"  {'i':<4} {'study_h':<10} {'prev_score':<12} {'label':<8}")
print(f"  {'-'*36}")
for i, (x, lbl) in enumerate(zip(X_train, y_train)):
    print(f"  {i+1:<4} {x[0]:<10} {x[1]:<12} {'pass' if lbl==1 else 'fail':<8}")

print(f"\nQuery point: {query}")
print(f"\nStep-by-step Euclidean distance from query to each training point:")
distances = []
for i, x in enumerate(X_train):
    print(f"\n  Point {i+1}: {x}")
    diffs = query - x
    print(f"    Differences: query - point_{i+1}")
    for k in range(len(query)):
        print(f"      dim {k+1}: {query[k]} - {x[k]} = {diffs[k]:.2f}")
    sq_diffs = diffs ** 2
    print(f"    Squared: {[round(s,4) for s in sq_diffs]}")
    sum_sq = sum(sq_diffs)
    dist = np.sqrt(sum_sq)
    distances.append(dist)
    print(f"    Sum of squares = {' + '.join([f'{s:.4f}' for s in sq_diffs])} = {sum_sq:.4f}")
    print(f"    d = √{sum_sq:.4f} = {dist:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: MANHATTAN DISTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: MANHATTAN DISTANCE")
print("-" * 50)
print("\nSymbolic Formula:")
print("  d_Manhattan(xᵢ, xⱼ) = Σₖ |xᵢₖ - xⱼₖ|")
print("  = |xᵢ₁-xⱼ₁| + |xᵢ₂-xⱼ₂| + ... + |xᵢₙ-xⱼₙ|")

print(f"\nManhattan distances from query={query}:")
for i, x in enumerate(X_train):
    diffs = np.abs(query - x)
    d_manhattan = sum(diffs)
    print(f"  Point {i+1} {x}: |{query[0]}-{x[0]}| + |{query[1]}-{x[1]}| = {diffs[0]:.2f} + {diffs[1]:.2f} = {d_manhattan:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: MINKOWSKI DISTANCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: MINKOWSKI DISTANCE")
print("-" * 50)
print("\nSymbolic Formula:")
print("  d_Minkowski(xᵢ, xⱼ, p) = (Σₖ |xᵢₖ - xⱼₖ|^p)^(1/p)")
print("  p=1 → Manhattan distance")
print("  p=2 → Euclidean distance")
print("  p→∞ → Chebyshev (max absolute difference)")

x_a = np.array([1.0, 2.0])
x_b = np.array([4.0, 6.0])

print(f"\nx_a={x_a}, x_b={x_b}")
for p in [1, 2, 3, 10]:
    diffs = np.abs(x_a - x_b)
    powered = diffs ** p
    summed = sum(powered)
    d = summed ** (1/p)
    print(f"\n  p={p}:")
    print(f"    |{x_a[0]}-{x_b[0]}|^{p} = {diffs[0]}^{p} = {powered[0]:.4f}")
    print(f"    |{x_a[1]}-{x_b[1]}|^{p} = {diffs[1]}^{p} = {powered[1]:.4f}")
    print(f"    Sum = {powered[0]:.4f} + {powered[1]:.4f} = {summed:.4f}")
    print(f"    d_{p} = {summed:.4f}^(1/{p}) = {d:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: k-NN PREDICTION (CLASSIFICATION)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: k-NN PREDICTION — CLASSIFICATION VOTING")
print("-" * 50)

distances = []
for x in X_train:
    d = np.sqrt(sum((query - x)**2))
    distances.append(d)

# Sort by distance
dist_label = sorted(zip(distances, y_train, range(1, len(y_train)+1)))

print(f"\nQuery point: {query}")
print(f"\nAll training points sorted by distance:")
print(f"  {'rank':<6} {'train_i':<10} {'distance':<12} {'label':<8}")
print(f"  {'-'*38}")
for rank, (d, lbl, idx) in enumerate(dist_label):
    print(f"  {rank+1:<6} {idx:<10} {d:<12.4f} {'pass(1)' if lbl==1 else 'fail(0)':<8}")

for k in [1, 3, 5]:
    k_neighbors = dist_label[:k]
    labels_k = [lbl for _, lbl, _ in k_neighbors]
    votes = {0: labels_k.count(0), 1: labels_k.count(1)}
    pred = max(votes, key=votes.get)

    print(f"\n  k={k}:")
    print(f"    Nearest {k} neighbors:")
    for rank, (d, lbl, idx) in enumerate(k_neighbors):
        print(f"      rank {rank+1}: point_{idx}, d={d:.4f}, label={'pass' if lbl==1 else 'fail'}")
    print(f"    Votes: fail(0)={votes[0]}, pass(1)={votes[1]}")
    print(f"    Majority vote → Predict: {'pass(1)' if pred==1 else 'fail(0)'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: k-NN PREDICTION (REGRESSION)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: k-NN PREDICTION — REGRESSION (AVERAGING)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  ŷ = (1/k) × Σᵢ∈N_k yᵢ")
print("  where N_k = set of k nearest neighbors")

y_continuous = np.array([35.0, 72.0, 28.0, 88.0, 55.0, 95.0, 30.0])
print(f"\nTraining labels (continuous): {list(y_continuous)}")
print(f"Query: {query}")

for k in [1, 3, 5]:
    k_neighbors = sorted(zip(distances, y_continuous, range(1, len(y_continuous)+1)))[:k]
    labels_k = [lbl for _, lbl, _ in k_neighbors]
    y_pred = sum(labels_k) / k

    print(f"\n  k={k}:")
    print(f"    Nearest neighbors:")
    for rank, (d, lbl, idx) in enumerate(k_neighbors):
        print(f"      rank {rank+1}: point_{idx}, d={d:.4f}, y={lbl}")
    print(f"    ŷ = ({' + '.join([str(l) for l in labels_k])}) / {k}")
    print(f"    ŷ = {sum(labels_k)} / {k}")
    print(f"    ŷ = {y_pred:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: CURSE OF DIMENSIONALITY
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 6: CURSE OF DIMENSIONALITY")
print("-" * 50)
print("\nConcept: In high dimensions, all points become equidistant.")
print("  Average distance between random points in d-dimensional unit hypercube:")
print("  Grows with d, making 'nearest' neighbors not very near")

print("\nSimulation — average nearest-neighbor distance vs. dimensions:")
np.random.seed(42)
for d in [2, 5, 10, 50, 100, 500]:
    points = np.random.uniform(0, 1, (100, d))
    query_pt = np.random.uniform(0, 1, d)
    dists = [np.sqrt(sum((query_pt - p)**2)) for p in points]
    min_d = min(dists)
    avg_d = np.mean(dists)
    ratio = min_d / avg_d
    print(f"  d={d:<5}: min_dist={min_d:.4f}, avg_dist={avg_d:.4f}, ratio={ratio:.4f}")

print("\nObservation: As d increases, min/avg → 1, meaning all neighbors are")
print("equally 'near' — k-NN loses discriminative power!")

print("\n" + "=" * 70)
print("ALL k-NN MATH COMPLETE")
print("=" * 70)
