"""
Model-Free RL — Complete Step-by-Step Mathematical Walkthrough
Q-Learning every update computed, SARSA difference shown, TD error explained.
"""
import numpy as np

print("=" * 70)
print("MODEL-FREE RL — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: TD ERROR (TEMPORAL DIFFERENCE)
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: TD ERROR")
print("-" * 50)
print("""
TD Error (δ) = the "surprise" or "prediction error":

  δ = r + γ × V(s') - V(s)
      └─── TD target ───┘   └── current estimate ──┘

  If δ > 0: actual reward + future value > current estimate → update UP
  If δ < 0: actual reward + future value < current estimate → update DOWN
  If δ = 0: our estimate was perfect → no update

TD Update Rule:
  V(s) ← V(s) + α × δ
  V(s) ← V(s) + α × [r + γ × V(s') - V(s)]
""")

V_example = {'s1': 5.0, 's2': 8.0, 's3': 0.0}
alpha = 0.1
gamma = 0.9
r     = 2.0

s, s_prime = 's1', 's2'
V_s = V_example[s]
V_s_prime = V_example[s_prime]
td_target = r + gamma * V_s_prime
td_error  = td_target - V_s
V_new = V_s + alpha * td_error

print(f"Example: V(s1)={V_s}, V(s2)={V_s_prime}, r={r}, α={alpha}, γ={gamma}")
print(f"\nStep 1 — TD target:")
print(f"  r + γ × V(s') = {r} + {gamma} × {V_s_prime}")
print(f"               = {r} + {gamma*V_s_prime:.4f}")
print(f"               = {td_target:.4f}")
print(f"\nStep 2 — TD error:")
print(f"  δ = TD_target - V(s)")
print(f"  δ = {td_target:.4f} - {V_s}")
print(f"  δ = {td_error:.4f}")
print(f"\nStep 3 — Update V(s1):")
print(f"  V(s1) ← V(s1) + α × δ")
print(f"  V(s1) ← {V_s} + {alpha} × {td_error:.4f}")
print(f"  V(s1) ← {V_s} + {alpha*td_error:.4f}")
print(f"  V(s1) ← {V_new:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Q-LEARNING — COMPLETE TRACE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: Q-LEARNING — COMPLETE STEP-BY-STEP TRACE")
print("-" * 50)
print("""
Q-Learning Update Rule (OFF-policy):
  Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') - Q(s,a)]
                           └─── TD target (optimal) ─────────┘

"Off-policy" means we UPDATE toward the BEST possible next action,
even if we didn't actually take that action (exploration may have chosen another).
""")

n_states  = 4   # s0, s1, s2, s3(goal)
n_actions = 2   # 0=right, 1=stay

# Define simple MDP
transitions = {
    (0, 0): (1, -1),   # s0, right → s1, reward=-1
    (0, 1): (0, -1),   # s0, stay  → s0, reward=-1
    (1, 0): (2, -1),   # s1, right → s2, reward=-1
    (1, 1): (0, -1),   # s1, stay  → s0, reward=-1
    (2, 0): (3, 10),   # s2, right → s3(goal), reward=+10
    (2, 1): (0, -1),   # s2, stay  → s0, reward=-1
    (3, 0): (3, 0),    # s3, terminal
    (3, 1): (3, 0),
}

Q = np.zeros((n_states, n_actions))
alpha = 0.5
gamma = 0.9

# Simulate an episode with specific actions
episode = [(0, 0), (1, 1), (0, 1), (0, 0), (1, 0), (2, 0)]  # (state, action) pairs
print(f"\nSimulated episode path: {episode}")
print(f"\nInitial Q-table:")
print(f"  {'State':<8} {'Q(s,right)':<14} {'Q(s,stay)':<14}")
print(f"  {'-'*36}")
for s in range(n_states):
    print(f"  s{s:<7} {Q[s,0]:<14.4f} {Q[s,1]:<14.4f}")

print(f"\nRunning Q-Learning updates:")
for step_num, (s, a) in enumerate(episode):
    ns, r = transitions[(s, a)]
    a_name = 'right' if a == 0 else 'stay'
    max_q_ns = np.max(Q[ns])
    td_target = r + gamma * max_q_ns
    td_error  = td_target - Q[s, a]
    Q_old = Q[s, a]
    Q[s, a] = Q_old + alpha * td_error

    print(f"\n  Step {step_num+1}: ({s}, {a_name}) → s'={ns}, r={r}")
    print(f"    Q(s{s},{a_name}) old = {Q_old:.4f}")
    print(f"    max_a' Q(s{ns}, ·) = max({Q[ns].round(4)}) = {max_q_ns:.4f}")
    print(f"    TD target = r + γ × max_a' Q(s',·)")
    print(f"              = {r} + {gamma} × {max_q_ns:.4f}")
    print(f"              = {r} + {gamma*max_q_ns:.4f}")
    print(f"              = {td_target:.4f}")
    print(f"    TD error  = TD_target - Q(s{s},{a_name})")
    print(f"              = {td_target:.4f} - {Q_old:.4f}")
    print(f"              = {td_error:.4f}")
    print(f"    Q(s{s},{a_name}) ← {Q_old:.4f} + {alpha} × {td_error:.4f}")
    print(f"    Q(s{s},{a_name}) ← {Q_old:.4f} + {alpha*td_error:.4f}")
    print(f"    Q(s{s},{a_name}) ← {Q[s,a]:.4f}  ✓")

print(f"\nFinal Q-table after episode:")
print(f"  {'State':<8} {'Q(s,right)':<14} {'Q(s,stay)':<14} {'Best action':<14}")
print(f"  {'-'*50}")
for s in range(n_states):
    best = 'right' if Q[s,0] >= Q[s,1] else 'stay'
    print(f"  s{s:<7} {Q[s,0]:<14.4f} {Q[s,1]:<14.4f} {best:<14}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: SARSA vs Q-LEARNING — THE KEY DIFFERENCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: SARSA vs Q-LEARNING — KEY DIFFERENCE")
print("-" * 50)
print("""
SARSA (ON-policy):
  Q(s,a) ← Q(s,a) + α × [r + γ × Q(s', a') - Q(s,a)]
                                       ↑
                            Uses the ACTUAL next action a'
                            (the one the policy chose, possibly random)

Q-Learning (OFF-policy):
  Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') - Q(s,a)]
                                       ↑
                            Uses the BEST possible next action
                            (regardless of what was actually chosen)

Consequence:
  Q-Learning → learns optimal policy even with random exploration
  SARSA      → learns a safer policy (penalizes risky exploration)
""")

# Numerical comparison
Q_ql   = np.array([[0.0, 0.0], [0.0, 0.0]])
Q_sarsa = np.array([[0.0, 0.0], [0.0, 0.0]])

s, a, r, ns = 0, 0, 2.0, 1
actual_next_a = 1  # SARSA actually chose 'stay' (random exploration)

# Q-Learning update
max_q_next = max(Q_ql[ns])
q_ql_new = Q_ql[s,a] + alpha * (r + gamma * max_q_next - Q_ql[s,a])

# SARSA update (uses a'=1, not max)
q_next_sarsa = Q_sarsa[ns, actual_next_a]
q_sarsa_new = Q_sarsa[s,a] + alpha * (r + gamma * q_next_sarsa - Q_sarsa[s,a])

print(f"Scenario: s={s}, a={a}, r={r}, s'={ns}")
print(f"  SARSA actual next action a' = {actual_next_a} (randomly chosen)")
print(f"\nQ-Learning update:")
print(f"  Target = r + γ × max Q(s',·) = {r} + {gamma} × max{list(Q_ql[ns])} = {r + gamma*max_q_next:.4f}")
print(f"  Q(s,a) ← {Q_ql[s,a]} + {alpha} × ({r + gamma*max_q_next:.4f} - {Q_ql[s,a]}) = {q_ql_new:.4f}")

print(f"\nSARSA update:")
print(f"  Target = r + γ × Q(s',a') = {r} + {gamma} × Q({ns},{actual_next_a}) = {r} + {gamma} × {q_next_sarsa} = {r + gamma*q_next_sarsa:.4f}")
print(f"  Q(s,a) ← {Q_sarsa[s,a]} + {alpha} × ({r + gamma*q_next_sarsa:.4f} - {Q_sarsa[s,a]}) = {q_sarsa_new:.4f}")

print(f"\nResult: Q-Learning updated to {q_ql_new:.4f} (optimistic)")
print(f"        SARSA updated to {q_sarsa_new:.4f} (conservative, based on actual behavior)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: EPSILON-GREEDY EXPLORATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: EPSILON-GREEDY EXPLORATION MATH")
print("-" * 50)
print("""
Epsilon-Greedy Policy:
  With probability ε:    choose random action  (explore)
  With probability 1-ε:  choose best action    (exploit)

  P(a = random)   = ε / |A|   (each random action equally likely)
  P(a = greedy)   = (1-ε) + ε/|A|  (greedy action gets extra probability)
""")

epsilon = 0.3
n_act = 4
Q_state = np.array([2.1, 5.3, 1.8, 3.9])  # Q-values for 4 actions
greedy_action = np.argmax(Q_state)

print(f"Q-values for state s: {Q_state}")
print(f"Greedy action: a* = {greedy_action} (Q={Q_state[greedy_action]:.1f})")
print(f"ε = {epsilon}")
print(f"\nProbability of choosing each action:")
for a in range(n_act):
    if a == greedy_action:
        p = (1 - epsilon) + epsilon / n_act
        why = "(greedy + random share)"
    else:
        p = epsilon / n_act
        why = "(random share only)"
    print(f"  a={a}: P = {p:.4f} {why}")

print(f"\nVerification: Σ P(a) = {sum([(1-epsilon)+epsilon/n_act if a==greedy_action else epsilon/n_act for a in range(n_act)]):.4f} (should = 1.0)")

print(f"\nDecay schedule (ε annealing):")
eps = 1.0
decay = 0.99
eps_min = 0.01
print(f"  ε_start={eps}, decay={decay}, ε_min={eps_min}")
for ep in [1, 10, 50, 100, 200, 500, 1000]:
    eps_at_ep = max(eps_min, 1.0 * decay**ep)
    print(f"  Episode {ep:<6}: ε = max({eps_min}, 1.0 × {decay}^{ep}) = {eps_at_ep:.6f}")

print("\n" + "=" * 70)
print("ALL MODEL-FREE RL MATH COMPLETE")
print("=" * 70)
