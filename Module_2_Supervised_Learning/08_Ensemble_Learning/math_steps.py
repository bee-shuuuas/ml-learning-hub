"""
Ensemble Learning — Complete Step-by-Step Mathematical Walkthrough
AdaBoost weight updates, boosting residuals, all computed numerically.
"""
import numpy as np

print("=" * 70)
print("ENSEMBLE LEARNING — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: ADABOOST — STEP BY STEP
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: ADABOOST — COMPLETE WALKTHROUGH")
print("-" * 50)
print("\nAlgorithm:")
print("  1. Initialize equal weights: wᵢ = 1/n for all i")
print("  2. For each round t = 1, 2, ..., T:")
print("     a. Train weak learner hₜ on weighted data")
print("     b. Compute weighted error: εₜ = Σᵢ wᵢ × 𝟙[hₜ(xᵢ) ≠ yᵢ] / Σwᵢ")
print("     c. Compute learner weight: αₜ = 0.5 × log((1-εₜ)/εₜ)")
print("     d. Update sample weights:")
print("        wᵢ ← wᵢ × exp(-αₜ × yᵢ × hₜ(xᵢ))")
print("     e. Normalize weights: wᵢ ← wᵢ / Σwᵢ")
print("  3. Final prediction: H(x) = sign(Σₜ αₜ × hₜ(x))")

# Dataset: 10 samples, labels y ∈ {-1, +1}
X_ada = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y_ada = np.array([-1, -1, 1, -1, 1, 1, -1, 1, 1, -1])
n = len(y_ada)

print(f"\nDataset:")
print(f"  X = {list(X_ada)}")
print(f"  y = {list(y_ada)}")
print(f"  n = {n}")

print(f"\nStep 1 — Initialize weights:")
w = np.ones(n) / n
print(f"  wᵢ = 1/n = 1/{n} = {1/n:.4f} for all i")
print(f"  w = {w.round(4)}")

# Simulate 3 rounds with simple threshold classifiers
# Round 1: h₁(x) = sign(x - 5.5), classifies 1-5 as -1, 6-10 as +1
stumps = [
    lambda x: np.sign(x - 5.5),   # split at 5.5
    lambda x: np.sign(x - 3.5),   # split at 3.5
    lambda x: np.sign(x - 7.5),   # split at 7.5
]
stump_names = ["x ≤ 5.5 → -1, x > 5.5 → +1",
               "x ≤ 3.5 → -1, x > 3.5 → +1",
               "x ≤ 7.5 → -1, x > 7.5 → +1"]

alphas = []
H_x = np.zeros(n)

for t, (stump, stump_name) in enumerate(zip(stumps, stump_names)):
    print(f"\n{'='*50}")
    print(f"ROUND {t+1}: Stump: {stump_name}")
    print(f"{'='*50}")

    # Predictions
    h = stump(X_ada)
    print(f"\nPredictions hₜ(xᵢ): {list(h.astype(int))}")
    print(f"True labels  yᵢ:    {list(y_ada)}")

    # Correct/incorrect
    correct = (h == y_ada)
    incorrect = ~correct
    print(f"\nCorrect predictions: {list(correct)}")

    # Weighted error
    weighted_error = np.sum(w[incorrect])
    total_weight = np.sum(w)
    epsilon = weighted_error / total_weight

    print(f"\nWeighted error εₜ:")
    print(f"  εₜ = Σᵢ wᵢ × 𝟙[hₜ(xᵢ)≠yᵢ] / Σwᵢ")
    print(f"  Misclassified samples:")
    for i in range(n):
        if not correct[i]:
            print(f"    i={i+1}: w={w[i]:.4f}, hₜ={int(h[i])}, y={y_ada[i]}")
    print(f"  Σ(misclassified weights) = {weighted_error:.4f}")
    print(f"  Σ(all weights) = {total_weight:.4f}")
    print(f"  εₜ = {weighted_error:.4f} / {total_weight:.4f} = {epsilon:.4f}")

    # Learner weight
    alpha_t = 0.5 * np.log((1 - epsilon) / epsilon)
    alphas.append(alpha_t)
    print(f"\nLearner weight αₜ:")
    print(f"  αₜ = 0.5 × log((1-εₜ)/εₜ)")
    print(f"  αₜ = 0.5 × log((1-{epsilon:.4f})/{epsilon:.4f})")
    print(f"  αₜ = 0.5 × log({(1-epsilon):.4f}/{epsilon:.4f})")
    ratio = (1-epsilon)/epsilon
    print(f"  αₜ = 0.5 × log({ratio:.4f})")
    print(f"  αₜ = 0.5 × {np.log(ratio):.4f}")
    print(f"  αₜ = {alpha_t:.4f}")

    # Update weights
    print(f"\nUpdate weights: wᵢ ← wᵢ × exp(-αₜ × yᵢ × hₜ(xᵢ))")
    print(f"  αₜ = {alpha_t:.4f}")
    new_w = np.zeros(n)
    print(f"\n  {'i':<4} {'wᵢ':<10} {'yᵢ':<6} {'hₜ':<6} {'exp_arg':<14} {'exp(arg)':<12} {'new_wᵢ':<12}")
    print(f"  {'-'*64}")
    for i in range(n):
        exp_arg = -alpha_t * y_ada[i] * h[i]
        exp_val = np.exp(exp_arg)
        new_w[i] = w[i] * exp_val
        print(f"  {i+1:<4} {w[i]:<10.4f} {y_ada[i]:<6} {int(h[i]):<6} "
              f"{-alpha_t:.4f}×{y_ada[i]}×{int(h[i])}={exp_arg:<8.4f} {exp_val:<12.4f} {new_w[i]:<12.4f}")

    # Normalize
    sum_new_w = np.sum(new_w)
    print(f"\nNormalize: Σ wᵢ = {sum_new_w:.4f}")
    w = new_w / sum_new_w
    print(f"  Normalized weights:")
    for i in range(n):
        print(f"    w_{i+1} = {new_w[i]:.4f} / {sum_new_w:.4f} = {w[i]:.4f}")

    # Update ensemble
    H_x += alpha_t * h

print(f"\n{'='*50}")
print(f"FINAL PREDICTION:")
print(f"{'='*50}")
print(f"\nH(x) = sign(Σₜ αₜ × hₜ(x))")
print(f"\nAlphas: {[round(a,4) for a in alphas]}")
print(f"\nCumulative weighted votes:")
for t in range(len(alphas)):
    h_t = stumps[t](X_ada)
    contrib = alphas[t] * h_t
    print(f"  Round {t+1}: α={alphas[t]:.4f} × h={list(h_t.astype(int))} = {contrib.round(4)}")

print(f"\nTotal H(x) = {H_x.round(4)}")
final_pred = np.sign(H_x)
print(f"sign(H(x)) = {list(final_pred.astype(int))}")
print(f"True y     = {list(y_ada)}")
correct_final = sum(final_pred == y_ada)
print(f"\nFinal accuracy: {correct_final}/{n} = {correct_final/n:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: GRADIENT BOOSTING — RESIDUAL FITTING
# ─────────────────────────────────────────────────────────────────────────────
print("\n\n>>> SECTION 2: GRADIENT BOOSTING — RESIDUAL FITTING")
print("-" * 50)
print("\nKey Idea: Each tree fits the RESIDUALS of the previous model")
print("\nSymbolic Algorithm:")
print("  F₀(x) = initial prediction (e.g., mean of y)")
print("  For m = 1, 2, ..., M:")
print("    rᵢ = -∂L(yᵢ, F(xᵢ))/∂F(xᵢ)  ← pseudo-residuals (gradient)")
print("    Fit tree hₘ to residuals rᵢ")
print("    Fₘ(x) = Fₘ₋₁(x) + η × hₘ(x)  ← update model with step η")

# MSE loss: pseudo-residuals = yᵢ - F(xᵢ)
y_gb = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
X_gb = np.array([1.0,  2.0,  3.0,  4.0,  5.0])
n_gb = len(y_gb)
eta = 0.5  # learning rate

print(f"\nDataset: X={list(X_gb)}, y={list(y_gb)}")
print(f"Learning rate η = {eta}")

# Round 0: F₀ = mean(y)
F0 = np.mean(y_gb)
print(f"\nRound 0 — Initial prediction F₀ = mean(y):")
print(f"  F₀ = ({' + '.join([str(v) for v in y_gb])}) / {n_gb}")
print(f"  F₀ = {sum(y_gb)} / {n_gb} = {F0}")

F = np.full(n_gb, F0)
for m in range(1, 4):
    residuals = y_gb - F
    print(f"\n{'='*40}")
    print(f"Round {m}:")
    print(f"  Current predictions F_{m-1}: {F.round(2)}")
    print(f"  True values y:              {list(y_gb)}")
    print(f"\n  Compute residuals rᵢ = yᵢ - F_{m-1}(xᵢ):")
    for i in range(n_gb):
        print(f"    i={i+1}: r={y_gb[i]} - {F[i]:.2f} = {residuals[i]:.2f}")

    # Simple tree: predict mean of residuals (trivial tree)
    # In practice, tree fits to all residuals
    tree_pred = np.mean(residuals)
    print(f"\n  Tree {m} prediction (mean of residuals): {tree_pred:.4f}")
    print(f"  Update: F_{m}(x) = F_{m-1}(x) + η × h_{m}(x)")
    print(f"          F_{m}(x) = F_{m-1}(x) + {eta} × {tree_pred:.4f}")
    F_new = F + eta * tree_pred
    for i in range(n_gb):
        print(f"    i={i+1}: F_{m} = {F[i]:.2f} + {eta}×{tree_pred:.4f} = {F_new[i]:.4f}")
    F = F_new
    loss = np.mean((y_gb - F)**2)
    print(f"\n  MSE Loss after round {m}: {loss:.4f}")

print("\n" + "=" * 70)
print("ALL ENSEMBLE LEARNING MATH COMPLETE")
print("=" * 70)
