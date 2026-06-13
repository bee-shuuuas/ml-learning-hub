"""
Clustering — Complete Step-by-Step Mathematical Walkthrough
K-Means every iteration, Silhouette score, DBSCAN core point logic all computed.
"""
import numpy as np

print("=" * 70)
print("CLUSTERING — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: K-MEANS — FULL ITERATION TRACE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: K-MEANS ALGORITHM — EVERY STEP")
print("-" * 50)
print("\nAlgorithm:")
print("  1. Initialize k centroids (randomly or k-means++)")
print("  2. Assignment step: assign each point to nearest centroid")
print("  3. Update step: recompute each centroid as mean of its cluster")
print("  4. Repeat 2-3 until no assignments change (convergence)")

# Simple 2D example with k=2
X = np.array([
    [1.0, 1.0], [1.5, 1.5], [2.0, 1.0],
    [7.0, 7.0], [8.0, 7.5], [7.5, 8.0]
])
k = 2
n = len(X)

print(f"\nDataset (n={n} points, k={k} clusters):")
for i, x in enumerate(X):
    print(f"  x_{i+1} = {x}")

# Initialize centroids
centroids = np.array([[1.0, 1.0], [7.0, 7.0]])  # first two points
print(f"\nInitial centroids:")
for j, c in enumerate(centroids):
    print(f"  μ_{j+1} = {c}")

def euclidean(a, b):
    return np.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))

prev_labels = None
for iteration in range(1, 6):
    print(f"\n{'='*50}")
    print(f"ITERATION {iteration}")
    print(f"{'='*50}")

    # STEP 1: Assignment
    print(f"\nASSIGNMENT STEP — assign each point to nearest centroid:")
    labels = np.zeros(n, dtype=int)
    for i, x in enumerate(X):
        dists = []
        for j, c in enumerate(centroids):
            d = euclidean(x, c)
            dists.append(d)
            sq_terms = [(xi - ci)**2 for xi, ci in zip(x, c)]
            print(f"  d(x_{i+1}, μ_{j+1}) = √({x[0]}-{c[0]})²+({x[1]}-{c[1]})²")
            print(f"                     = √{sq_terms[0]:.4f}+{sq_terms[1]:.4f}")
            print(f"                     = √{sum(sq_terms):.4f}")
            print(f"                     = {d:.4f}")
        nearest = int(np.argmin(dists))
        labels[i] = nearest
        print(f"  → x_{i+1} assigned to cluster {nearest+1} (dist={dists[nearest]:.4f})")

    print(f"\nCluster assignments: {[l+1 for l in labels]}")

    # Check convergence
    if prev_labels is not None and np.all(labels == prev_labels):
        print(f"\nNo change in assignments → CONVERGED after {iteration} iterations")
        break
    prev_labels = labels.copy()

    # STEP 2: Update centroids
    print(f"\nUPDATE STEP — recompute centroids as cluster means:")
    new_centroids = np.zeros((k, X.shape[1]))
    for j in range(k):
        cluster_points = X[labels == j]
        print(f"\n  Cluster {j+1} points:")
        for pt in cluster_points:
            print(f"    {pt}")
        if len(cluster_points) > 0:
            for dim in range(X.shape[1]):
                vals = cluster_points[:, dim]
                mean_dim = np.mean(vals)
                print(f"    dim {dim+1}: ({' + '.join([str(v) for v in vals])}) / {len(vals)} = {mean_dim:.4f}")
            new_centroids[j] = np.mean(cluster_points, axis=0)
            print(f"  μ_{j+1} = {new_centroids[j].round(4)}")
        else:
            new_centroids[j] = centroids[j]
            print(f"  μ_{j+1} = UNCHANGED (empty cluster)")

    centroids = new_centroids

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: K-MEANS OBJECTIVE FUNCTION (INERTIA/WCSS)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: K-MEANS OBJECTIVE — WCSS (WITHIN-CLUSTER SUM OF SQUARES)")
print("-" * 50)
print("\nSymbolic Formula:")
print("  WCSS = Σⱼ Σᵢ∈Cⱼ ||xᵢ - μⱼ||²")
print("  where Cⱼ = set of points in cluster j, μⱼ = centroid of cluster j")
print("  Goal: minimize WCSS over all assignments and centroids")

print(f"\nFinal centroids: μ₁={centroids[0].round(4)}, μ₂={centroids[1].round(4)}")
WCSS = 0
print(f"\nComputing WCSS:")
for i, (x, lbl) in enumerate(zip(X, labels)):
    c = centroids[lbl]
    sq_dist = sum((xi - ci)**2 for xi, ci in zip(x, c))
    WCSS += sq_dist
    print(f"  x_{i+1}={x} → cluster {lbl+1} (μ={c.round(4)}): ||x_{i+1}-μ_{lbl+1}||² = {sq_dist:.4f}")

print(f"\nWCSS = {WCSS:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: SILHOUETTE SCORE — MANUAL
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: SILHOUETTE SCORE — MANUAL COMPUTATION")
print("-" * 50)
print("\nSymbolic Formulas:")
print("  a(i) = mean distance from i to all OTHER points in its cluster")
print("  b(i) = mean distance from i to all points in the NEAREST other cluster")
print("  s(i) = (b(i) - a(i)) / max(a(i), b(i))")
print("  s(i) ranges from -1 (bad) to 1 (good)")
print("  Mean Silhouette = mean of all s(i)")

print(f"\nDataset: {[list(x) for x in X]}")
print(f"Labels:  {list(labels + 1)}")

silhouette_vals = []
for i in range(n):
    xi = X[i]
    li = labels[i]

    # a(i): mean distance to same-cluster points
    same_cluster = X[labels == li]
    other_same = np.delete(same_cluster, np.where(np.all(same_cluster == xi, axis=1))[0], axis=0)
    if len(other_same) == 0:
        a_i = 0
    else:
        dists_same = [euclidean(xi, xj) for xj in other_same]
        a_i = sum(dists_same) / len(dists_same)

    print(f"\n  Point x_{i+1} = {xi}, cluster={li+1}")
    if len(other_same) > 0:
        print(f"    Same-cluster points: {[list(p) for p in other_same]}")
        print(f"    Distances to same cluster: {[round(d,4) for d in dists_same]}")
        print(f"    a({i+1}) = {' + '.join([f'{d:.4f}' for d in dists_same])} / {len(dists_same)}")
        print(f"    a({i+1}) = {sum(dists_same):.4f} / {len(dists_same)} = {a_i:.4f}")
    else:
        print(f"    Only point in cluster → a({i+1}) = 0")

    # b(i): mean distance to nearest other cluster
    b_i = float('inf')
    best_cluster = None
    for j in range(k):
        if j == li: continue
        other_cluster = X[labels == j]
        dists_other = [euclidean(xi, xj) for xj in other_cluster]
        mean_dist = sum(dists_other) / len(dists_other)
        print(f"    Cluster {j+1} mean distance: {[round(d,4) for d in dists_other]} → mean={mean_dist:.4f}")
        if mean_dist < b_i:
            b_i = mean_dist
            best_cluster = j

    print(f"    b({i+1}) = {b_i:.4f} (nearest other cluster: {best_cluster+1})")

    s_i = (b_i - a_i) / max(a_i, b_i) if max(a_i, b_i) > 0 else 0
    silhouette_vals.append(s_i)
    print(f"    s({i+1}) = (b-a)/max(a,b) = ({b_i:.4f}-{a_i:.4f})/max({a_i:.4f},{b_i:.4f}) = {s_i:.4f}")

mean_sil = sum(silhouette_vals) / len(silhouette_vals)
print(f"\nSilhouette scores: {[round(s,4) for s in silhouette_vals]}")
print(f"Mean Silhouette  = ({' + '.join([f'{s:.4f}' for s in silhouette_vals])}) / {n}")
print(f"                 = {sum(silhouette_vals):.4f} / {n}")
print(f"                 = {mean_sil:.4f}")
print(f"\nInterpretation: {mean_sil:.4f} {'(very good)' if mean_sil > 0.7 else '(acceptable)' if mean_sil > 0.5 else '(check cluster count)'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: DBSCAN — CORE POINT LOGIC
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: DBSCAN — CORE POINT IDENTIFICATION")
print("-" * 50)
print("\nSymbolic Definitions:")
print("  ε-neighborhood(p) = {q | dist(p,q) ≤ ε}")
print("  Core point: |ε-neighborhood(p)| ≥ MinPts")
print("  Border point: not core, but within ε of a core point")
print("  Noise point: neither core nor border")

pts = np.array([[1.0], [1.2], [1.1], [5.0], [5.2], [9.0]])
eps = 0.5
min_pts = 2

print(f"\nPoints: {list(pts.flatten())}")
print(f"ε = {eps}, MinPts = {min_pts}")

print(f"\nε-neighborhoods:")
for i, p in enumerate(pts):
    neighbors = [j for j, q in enumerate(pts) if abs(p[0]-q[0]) <= eps]
    n_neighbors = len(neighbors)
    is_core = n_neighbors >= min_pts
    print(f"  p_{i+1} (x={p[0]}): neighbors within ε={eps} → {[j+1 for j in neighbors]} "
          f"({n_neighbors} pts) → {'CORE' if is_core else 'not core'}")

print("\nCluster expansion:")
print("  Core points connected by ε → form a cluster")
print("  Border points: not core, but reachable from a core point → same cluster")
print("  Noise: not reachable from any core point → label=-1")

print("\n" + "=" * 70)
print("ALL CLUSTERING MATH COMPLETE")
print("=" * 70)
