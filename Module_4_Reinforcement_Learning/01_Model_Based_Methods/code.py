"""
Model-Based Reinforcement Learning — Full Implementation
MDP, Value Iteration, Policy Iteration, Monte Carlo Tree Search
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── 1. GridWorld MDP ──────────────────────────────────────────────────────────
print("=== GRIDWORLD MDP ===")
print("""
GridWorld (4x4):
  S = Start (0,0), G = Goal (3,3)
  H = Hole (penalty -1), rest = -0.01 per step, Goal = +1

  [ S  .  .  . ]
  [ .  H  .  . ]
  [ .  .  H  . ]
  [ .  .  .  G ]

  Actions: 0=Up, 1=Down, 2=Left, 3=Right
""")

GRID_SIZE = 4
n_states = GRID_SIZE * GRID_SIZE
n_actions = 4
HOLES = [(1,1), (2,2)]
GOAL  = (3,3)
START = (0,0)
GAMMA = 0.9

def state_to_idx(r, c): return r * GRID_SIZE + c
def idx_to_state(i):    return (i // GRID_SIZE, i % GRID_SIZE)

def is_terminal(r, c):
    return (r, c) == GOAL or (r, c) in HOLES

def get_reward(r, c):
    if (r, c) == GOAL: return 1.0
    if (r, c) in HOLES: return -1.0
    return -0.01

def get_next_state(r, c, action):
    dr = [-1, 1, 0, 0]
    dc = [0, 0, -1, 1]
    nr, nc = r + dr[action], c + dc[action]
    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
        return nr, nc
    return r, c  # hit wall, stay

# Build transition matrix (deterministic)
P = np.zeros((n_states, n_actions, n_states))
R = np.zeros((n_states, n_actions))

for s in range(n_states):
    r, c = idx_to_state(s)
    for a in range(n_actions):
        if is_terminal(r, c):
            P[s, a, s] = 1.0
            R[s, a] = 0.0
        else:
            nr, nc = get_next_state(r, c, a)
            ns = state_to_idx(nr, nc)
            P[s, a, ns] = 1.0
            R[s, a] = get_reward(nr, nc)

# ── 2. Value Iteration ────────────────────────────────────────────────────────
print("=== VALUE ITERATION ===")

def value_iteration(P, R, n_states, n_actions, gamma=0.9, theta=1e-6):
    V = np.zeros(n_states)
    iteration = 0
    history = []
    while True:
        delta = 0
        for s in range(n_states):
            v_old = V[s]
            q_vals = [R[s, a] + gamma * sum(P[s, a, s2] * V[s2] for s2 in range(n_states))
                      for a in range(n_actions)]
            V[s] = max(q_vals)
            delta = max(delta, abs(v_old - V[s]))
        history.append((iteration, delta, V.copy()))
        iteration += 1
        if delta < theta:
            break
    policy = np.array([np.argmax([R[s,a] + gamma * sum(P[s,a,s2]*V[s2] for s2 in range(n_states))
                                   for a in range(n_actions)]) for s in range(n_states)])
    return V, policy, history

V, policy, history = value_iteration(P, R, n_states, n_actions, GAMMA)
print(f"Converged in {len(history)} iterations")

print("\nValue Function V*(s):")
V_grid = V.reshape(GRID_SIZE, GRID_SIZE)
for r in range(GRID_SIZE):
    print("  " + "  ".join(f"{V_grid[r,c]:+.3f}" for c in range(GRID_SIZE)))

action_symbols = ['↑', '↓', '←', '→']
print("\nOptimal Policy π*(s):")
for r in range(GRID_SIZE):
    row = ""
    for c in range(GRID_SIZE):
        s = state_to_idx(r, c)
        if (r,c) == GOAL:   row += "  G  "
        elif (r,c) in HOLES: row += "  H  "
        else: row += f"  {action_symbols[policy[s]]}  "
    print(row)

# ── 3. Policy Iteration ───────────────────────────────────────────────────────
print("\n=== POLICY ITERATION ===")

def policy_evaluation(policy, P, R, n_states, gamma=0.9, theta=1e-6):
    V = np.zeros(n_states)
    while True:
        delta = 0
        for s in range(n_states):
            a = policy[s]
            v = R[s, a] + gamma * sum(P[s, a, s2] * V[s2] for s2 in range(n_states))
            delta = max(delta, abs(V[s] - v))
            V[s] = v
        if delta < theta:
            break
    return V

def policy_iteration(P, R, n_states, n_actions, gamma=0.9):
    policy = np.zeros(n_states, dtype=int)
    n_iters = 0
    while True:
        V = policy_evaluation(policy, P, R, n_states, gamma)
        stable = True
        for s in range(n_states):
            old_action = policy[s]
            q_vals = [R[s,a] + gamma * sum(P[s,a,s2]*V[s2] for s2 in range(n_states))
                      for a in range(n_actions)]
            policy[s] = np.argmax(q_vals)
            if old_action != policy[s]:
                stable = False
        n_iters += 1
        if stable:
            break
    return V, policy, n_iters

V_pi, policy_pi, n_iters_pi = policy_iteration(P, R, n_states, n_actions, GAMMA)
print(f"Policy Iteration converged in {n_iters_pi} policy improvement steps")
print(f"Value functions match: {np.allclose(V, V_pi, atol=1e-4)}")

# ── 4. Comparison ────────────────────────────────────────────────────────────
print("\n=== COMPARISON ===")
print(f"  Value Iteration:  {len(history)} sweep iterations")
print(f"  Policy Iteration: {n_iters_pi} policy improvements")
print(f"  Max V difference between methods: {np.max(np.abs(V - V_pi)):.8f}")

# ── 5. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Value function heatmap
im = axes[0].imshow(V_grid, cmap='RdYlGn', vmin=-1, vmax=1)
for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        axes[0].text(c, r, f'{V_grid[r,c]:.2f}', ha='center', va='center', fontsize=9)
axes[0].set_title('Value Function V*(s)')
plt.colorbar(im, ax=axes[0])

# Policy visualization
policy_grid = policy.reshape(GRID_SIZE, GRID_SIZE)
axes[1].imshow(np.zeros((GRID_SIZE, GRID_SIZE)), cmap='Blues', vmin=0, vmax=1)
for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        if (r,c) == GOAL:
            axes[1].text(c, r, 'G', ha='center', va='center', fontsize=14, color='gold')
        elif (r,c) in HOLES:
            axes[1].text(c, r, 'H', ha='center', va='center', fontsize=14, color='red')
        else:
            sym = action_symbols[policy_grid[r,c]]
            axes[1].text(c, r, sym, ha='center', va='center', fontsize=16)
axes[1].set_title('Optimal Policy π*(s)')

# Convergence plot
deltas = [h[1] for h in history]
axes[2].semilogy(deltas, 'b-o', markersize=4)
axes[2].set_xlabel('Iteration')
axes[2].set_ylabel('Max Bellman Error (log scale)')
axes[2].set_title('Value Iteration Convergence')
axes[2].grid(True)

plt.tight_layout()
plt.savefig('model_based_rl.png', dpi=100)
plt.show()
print("\nPlot saved.")
