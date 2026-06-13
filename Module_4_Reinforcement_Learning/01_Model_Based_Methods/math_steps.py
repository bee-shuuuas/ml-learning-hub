"""
Model-Based RL — Complete Step-by-Step Mathematical Walkthrough
Bellman equation, Value Iteration every sweep computed numerically.
"""
import numpy as np

print("=" * 70)
print("MODEL-BASED RL — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: MDP FORMAL DEFINITION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: MDP FORMAL DEFINITION")
print("-" * 50)
print("""
Formal MDP = (S, A, P, R, γ)

  S = {s₁, s₂, ..., sₙ}  — finite set of states
  A = {a₁, a₂, ..., aₘ}  — finite set of actions
  P(s'|s,a) = P[sₜ₊₁=s' | sₜ=s, aₜ=a]  — transition probability
  R(s,a)    = E[rₜ | sₜ=s, aₜ=a]         — expected reward
  γ ∈ [0,1)                               — discount factor

Total Return:
  Gₜ = rₜ + γ rₜ₊₁ + γ² rₜ₊₂ + ... = Σₖ₌₀^∞ γᵏ rₜ₊ₖ

Why discount factor γ?
  γ=0: only immediate reward counts (greedy)
  γ=1: all future rewards count equally (problematic for infinite horizons)
  γ=0.9: rewards 10 steps away are worth 0.9¹⁰ ≈ 0.35 of immediate reward
""")

gamma = 0.9
print(f"γ = {gamma}")
print("Future reward discount by time step:")
for t in range(1, 11):
    disc = gamma ** t
    print(f"  γ^{t:<3} = {gamma}^{t} = {disc:.6f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: BELLMAN EQUATIONS
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: BELLMAN EQUATIONS")
print("-" * 50)
print("""
Bellman Expectation Equation (for policy π):
  Vᵖ(s) = Σₐ π(a|s) [R(s,a) + γ Σₛ' P(s'|s,a) Vᵖ(s')]

Bellman Optimality Equation:
  V*(s) = max_a [R(s,a) + γ Σₛ' P(s'|s,a) V*(s')]

Q-value (state-action value) function:
  Q*(s,a) = R(s,a) + γ Σₛ' P(s'|s,a) V*(s')
  V*(s)   = max_a Q*(s,a)
""")

# Simple 3-state example
# States: s1=start, s2=middle, s3=goal (terminal)
# Actions: a1=go_right, a2=stay
# Transitions (deterministic):
#   s1, a1 → s2  (reward -1)
#   s1, a2 → s1  (reward -1)
#   s2, a1 → s3  (reward +10)
#   s2, a2 → s1  (reward -1)
#   s3 → terminal (reward 0)

states  = ['s1', 's2', 's3(goal)']
actions = ['right', 'stay']
S, A = 3, 2

# Transition and reward tables
P_mat = np.zeros((S, A, S))
R_mat = np.zeros((S, A))

# s1, right → s2
P_mat[0, 0, 1] = 1.0; R_mat[0, 0] = -1
# s1, stay → s1
P_mat[0, 1, 0] = 1.0; R_mat[0, 1] = -1
# s2, right → s3
P_mat[1, 0, 2] = 1.0; R_mat[1, 0] = 10
# s2, stay → s1
P_mat[1, 1, 0] = 1.0; R_mat[1, 1] = -1
# s3 (terminal)
P_mat[2, 0, 2] = 1.0; R_mat[2, 0] = 0
P_mat[2, 1, 2] = 1.0; R_mat[2, 1] = 0

print("MDP Definition:")
print(f"  States:  {states}")
print(f"  Actions: {actions}")
print(f"  Discount: γ = {gamma}")
print("\nTransitions and Rewards:")
for s in range(S-1):
    for a in range(A):
        next_state = np.argmax(P_mat[s, a])
        r = R_mat[s, a]
        print(f"  ({states[s]}, {actions[a]}) → {states[next_state]}, reward={r}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: VALUE ITERATION — EVERY ITERATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: VALUE ITERATION — COMPLETE TRACE")
print("-" * 50)
print("\nUpdate rule:")
print("  V_{k+1}(s) = max_a [R(s,a) + γ × Σₛ' P(s'|s,a) × V_k(s')]")

V = np.zeros(S)
print(f"\nInitial V₀ = {V}")
print(f"\nRunning Value Iteration:")

for k in range(10):
    V_new = np.zeros(S)
    print(f"\n{'='*50}")
    print(f"Iteration k={k+1}:")
    print(f"  Current V_{k} = {V}")
    for s in range(S):
        q_vals = []
        print(f"\n  State {states[s]}:")
        for a in range(A):
            r = R_mat[s, a]
            expected_v = sum(P_mat[s, a, s2] * V[s2] for s2 in range(S))
            q = r + gamma * expected_v
            q_vals.append(q)
            next_state = np.argmax(P_mat[s, a])
            print(f"    a={actions[a]}:")
            print(f"      Q(s,a) = R + γ × Σ P(s'|s,a) × V(s')")
            print(f"             = {r} + {gamma} × {expected_v:.4f}")
            print(f"             = {r} + {gamma*expected_v:.4f}")
            print(f"             = {q:.4f}")
        V_new[s] = max(q_vals)
        best_action = actions[np.argmax(q_vals)]
        print(f"    V_{k+1}({states[s]}) = max({[round(q,4) for q in q_vals]}) = {V_new[s]:.4f} (action: {best_action})")
    delta = np.max(np.abs(V_new - V))
    print(f"\n  V_{k+1} = {V_new.round(4)}")
    print(f"  Δ = max|V_{k+1} - V_{k}| = {delta:.6f}")
    V = V_new.copy()
    if delta < 1e-6:
        print(f"\nCONVERGED at iteration {k+1}")
        break

print(f"\nFinal V* = {V.round(4)}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: POLICY EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: POLICY EXTRACTION")
print("-" * 50)
print("\nExtract policy: π*(s) = argmax_a Q*(s,a)")
print("\nFor each state, compute Q*(s,a) using final V*:")

for s in range(S):
    q_vals = []
    print(f"\n  State {states[s]}:")
    for a in range(A):
        r = R_mat[s, a]
        expected_v = sum(P_mat[s, a, s2] * V[s2] for s2 in range(S))
        q = r + gamma * expected_v
        q_vals.append(q)
        print(f"    Q*({states[s]}, {actions[a]}) = {r} + {gamma}×{expected_v:.4f} = {q:.4f}")
    best = np.argmax(q_vals)
    print(f"    π*({states[s]}) = {actions[best]} (Q*={q_vals[best]:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: DISCOUNT FACTOR EFFECT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 5: EFFECT OF DISCOUNT FACTOR γ")
print("-" * 50)

for g in [0.0, 0.5, 0.9, 0.99]:
    V_g = np.zeros(S)
    for _ in range(1000):
        V_new = np.zeros(S)
        for s in range(S):
            q_vals = [R_mat[s,a] + g * sum(P_mat[s,a,s2]*V_g[s2] for s2 in range(S))
                      for a in range(A)]
            V_new[s] = max(q_vals)
        if np.max(np.abs(V_new - V_g)) < 1e-8:
            break
        V_g = V_new
    print(f"  γ={g}: V*(s1)={V_g[0]:.4f}, V*(s2)={V_g[1]:.4f}, V*(goal)={V_g[2]:.4f}")

print("\nObservation: Higher γ means the agent values future rewards more,")
print("so V*(s1) and V*(s2) increase as γ grows closer to 1.")

print("\n" + "=" * 70)
print("ALL MODEL-BASED RL MATH COMPLETE")
print("=" * 70)
