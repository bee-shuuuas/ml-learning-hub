"""
Model-Free RL — Full Implementation (Q-Learning, SARSA, Monte Carlo, Actor-Critic)
"""
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ── Shared: Simple GridWorld ─────────────────────────────────────────────────
GRID = 4
n_states  = GRID * GRID
n_actions = 4  # 0=up, 1=down, 2=left, 3=right
GOAL      = GRID*GRID - 1  # bottom-right

def step(s, a):
    r, c = s // GRID, s % GRID
    dr, dc = [-1,1,0,0], [0,0,-1,1]
    nr, nc = r+dr[a], c+dc[a]
    if 0 <= nr < GRID and 0 <= nc < GRID:
        ns = nr*GRID + nc
    else:
        ns = s  # stay
    reward = 1.0 if ns == GOAL else -0.01
    done   = (ns == GOAL)
    return ns, reward, done

def eps_greedy(Q, s, eps):
    if np.random.random() < eps:
        return np.random.randint(n_actions)
    return np.argmax(Q[s])

# ── 1. Q-Learning ─────────────────────────────────────────────────────────────
print("=== 1. Q-LEARNING ===")
def q_learning(episodes=2000, alpha=0.5, gamma=0.9, eps_start=1.0,
               eps_min=0.01, eps_decay=0.995):
    Q = np.zeros((n_states, n_actions))
    rewards_per_ep = []
    eps = eps_start
    for ep in range(episodes):
        s = 0
        done = False
        total_r = 0
        for _ in range(200):
            a = eps_greedy(Q, s, eps)
            ns, r, done = step(s, a)
            # Q-learning update: off-policy, uses max Q(s',·)
            Q[s, a] += alpha * (r + gamma * np.max(Q[ns]) - Q[s, a])
            s = ns
            total_r += r
            if done: break
        rewards_per_ep.append(total_r)
        eps = max(eps_min, eps * eps_decay)
    return Q, rewards_per_ep

Q_ql, rewards_ql = q_learning()
print(f"Q-Learning: Final avg reward (last 100 ep) = {np.mean(rewards_ql[-100:]):.4f}")

# ── 2. SARSA ─────────────────────────────────────────────────────────────────
print("\n=== 2. SARSA ===")
def sarsa(episodes=2000, alpha=0.5, gamma=0.9, eps_start=1.0,
          eps_min=0.01, eps_decay=0.995):
    Q = np.zeros((n_states, n_actions))
    rewards_per_ep = []
    eps = eps_start
    for ep in range(episodes):
        s = 0
        a = eps_greedy(Q, s, eps)
        done = False
        total_r = 0
        for _ in range(200):
            ns, r, done = step(s, a)
            na = eps_greedy(Q, ns, eps)
            # SARSA update: on-policy, uses actual next action
            Q[s, a] += alpha * (r + gamma * Q[ns, na] - Q[s, a])
            s, a = ns, na
            total_r += r
            if done: break
        rewards_per_ep.append(total_r)
        eps = max(eps_min, eps * eps_decay)
    return Q, rewards_per_ep

Q_sarsa, rewards_sarsa = sarsa()
print(f"SARSA: Final avg reward (last 100 ep) = {np.mean(rewards_sarsa[-100:]):.4f}")

# ── 3. Monte Carlo (First-Visit) ──────────────────────────────────────────────
print("\n=== 3. MONTE CARLO (First-Visit) ===")
def monte_carlo_first_visit(episodes=2000, gamma=0.9, eps_start=1.0,
                             eps_min=0.05, eps_decay=0.998):
    Q = np.zeros((n_states, n_actions))
    returns = [[[] for _ in range(n_actions)] for _ in range(n_states)]
    eps = eps_start
    rewards_per_ep = []
    for ep in range(episodes):
        episode_data = []
        s = 0
        for _ in range(200):
            a = eps_greedy(Q, s, eps)
            ns, r, done = step(s, a)
            episode_data.append((s, a, r))
            s = ns
            if done: break
        rewards_per_ep.append(sum(x[2] for x in episode_data))
        G = 0
        visited = set()
        for s_t, a_t, r_t in reversed(episode_data):
            G = r_t + gamma * G
            if (s_t, a_t) not in visited:
                visited.add((s_t, a_t))
                returns[s_t][a_t].append(G)
                Q[s_t][a_t] = np.mean(returns[s_t][a_t])
        eps = max(eps_min, eps * eps_decay)
    return Q, rewards_per_ep

Q_mc, rewards_mc = monte_carlo_first_visit()
print(f"Monte Carlo: Final avg reward (last 100 ep) = {np.mean(rewards_mc[-100:]):.4f}")

# ── 4. Hyperparameter Sensitivity ────────────────────────────────────────────
print("\n=== 4. HYPERPARAMETER SENSITIVITY ===")
print("Effect of learning rate α on Q-Learning:")
for alpha in [0.01, 0.1, 0.5, 0.9]:
    _, rewards_a = q_learning(episodes=1000, alpha=alpha)
    print(f"  α={alpha}: final avg reward = {np.mean(rewards_a[-100:]):.4f}")

print("\nEffect of discount factor γ on Q-Learning:")
for gamma_v in [0.5, 0.7, 0.9, 0.99]:
    _, rewards_g = q_learning(episodes=1000, gamma=gamma_v)
    print(f"  γ={gamma_v}: final avg reward = {np.mean(rewards_g[-100:]):.4f}")

# ── 5. Extract and Display Policies ───────────────────────────────────────────
action_sym = ['↑', '↓', '←', '→']
print("\n=== 5. OPTIMAL POLICIES ===")
for name, Q in [('Q-Learning', Q_ql), ('SARSA', Q_sarsa), ('Monte Carlo', Q_mc)]:
    print(f"\n{name} policy:")
    for r in range(GRID):
        row = ""
        for c in range(GRID):
            s = r * GRID + c
            if s == GOAL:
                row += " G "
            else:
                row += f" {action_sym[np.argmax(Q[s])]} "
        print("  " + row)

# ── 6. Visualizations ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

window = 50
def smooth(x, w):
    return np.convolve(x, np.ones(w)/w, mode='valid')

for name, rewards, color in [
    ('Q-Learning', rewards_ql, 'blue'),
    ('SARSA',      rewards_sarsa, 'red'),
    ('Monte Carlo', rewards_mc, 'green')
]:
    s_rewards = smooth(rewards, window)
    axes[0].plot(s_rewards, color=color, label=name, lw=1.5)

axes[0].set_xlabel('Episode')
axes[0].set_ylabel(f'Avg Reward (window={window})')
axes[0].set_title('Learning Curves')
axes[0].legend()
axes[0].grid(True)

# Q-value heatmap
Q_max = np.max(Q_ql, axis=1).reshape(GRID, GRID)
im = axes[1].imshow(Q_max, cmap='RdYlGn')
axes[1].set_title('Q-Learning: max Q(s,·)')
plt.colorbar(im, ax=axes[1])

# Policy arrows
axes[2].imshow(np.zeros((GRID,GRID)), cmap='Blues', vmin=0, vmax=1)
for r in range(GRID):
    for c in range(GRID):
        s = r * GRID + c
        if s == GOAL:
            axes[2].text(c, r, 'G', ha='center', va='center', fontsize=14, color='gold')
        else:
            axes[2].text(c, r, action_sym[np.argmax(Q_ql[s])], ha='center', va='center', fontsize=16)
axes[2].set_title('Q-Learning Policy')

plt.tight_layout()
plt.savefig('model_free_rl.png', dpi=100)
plt.show()
print("\nPlot saved.")
