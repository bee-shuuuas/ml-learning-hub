# 02 - Model-Free Reinforcement Learning

Model-free RL methods learn directly from **experience** — the agent interacts with the environment, observes rewards, and updates its policy **without knowing the environment's transition model**.

---

## Topics to Study

### Q-Learning
Off-policy TD learning. The agent learns the **Q-value** (action-value) for each state-action pair.

```
Q(s,a) = expected total reward for taking action a in state s
          and then acting optimally afterwards
```

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') - Q(s,a)]
                         ←─── TD target ───────────────→
```

Where:
- `α` = learning rate
- `γ` = discount factor
- `r` = reward received
- `s'` = next state

```python
import numpy as np
import gymnasium as gym

env = gym.make('FrozenLake-v1', is_slippery=False)
n_states = env.observation_space.n
n_actions = env.action_space.n

Q = np.zeros((n_states, n_actions))

alpha = 0.8      # learning rate
gamma = 0.95     # discount factor
epsilon = 1.0    # exploration rate
epsilon_min = 0.01
epsilon_decay = 0.995
episodes = 2000

for ep in range(episodes):
    state, _ = env.reset()
    done = False
    
    while not done:
        # Epsilon-greedy: explore or exploit
        if np.random.random() < epsilon:
            action = env.action_space.sample()      # explore
        else:
            action = np.argmax(Q[state])            # exploit
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Q-Learning update
        best_next = np.max(Q[next_state])
        Q[state, action] += alpha * (reward + gamma * best_next - Q[state, action])
        
        state = next_state
    
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

print("Q-table learned:")
print(Q)
```

---

### SARSA (State-Action-Reward-State-Action)
On-policy TD learning. Unlike Q-Learning, SARSA updates Q based on the **actual action taken** (not the best possible action).

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α × [r + γ × Q(s',a') - Q(s,a)]
```

```python
for ep in range(episodes):
    state, _ = env.reset()
    action = env.action_space.sample() if np.random.random() < epsilon \
             else np.argmax(Q[state])
    done = False
    
    while not done:
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        # Choose NEXT action (on-policy)
        next_action = env.action_space.sample() if np.random.random() < epsilon \
                      else np.argmax(Q[next_state])
        
        # SARSA update (uses actual next action)
        Q[state, action] += alpha * (
            reward + gamma * Q[next_state, next_action] - Q[state, action]
        )
        
        state, action = next_state, next_action
    
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

**Q-Learning vs SARSA:**
- Q-Learning: learns optimal policy (off-policy) — aggressive
- SARSA: learns safer policy (on-policy) — conservative

---

### Monte Carlo Methods
Learn from **complete episodes** (not step-by-step like TD methods). Average the returns over many episodes.

```python
def monte_carlo_first_visit(env, episodes=1000, gamma=0.95):
    Q = {}
    returns = {}
    
    for _ in range(episodes):
        episode = []
        state, _ = env.reset()
        done = False
        
        while not done:
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode.append((state, action, reward))
            state = next_state
            done = terminated or truncated
        
        # Calculate returns from the end
        G = 0
        visited = set()
        for s, a, r in reversed(episode):
            G = r + gamma * G
            if (s, a) not in visited:
                visited.add((s, a))
                if (s, a) not in returns:
                    returns[(s, a)] = []
                returns[(s, a)].append(G)
                Q[(s, a)] = np.mean(returns[(s, a)])
    
    return Q
```

---

### REINFORCE Algorithm (Policy Gradient)
Directly learns a **policy** (not a value function). Uses gradient ascent on expected reward.

```python
import torch
import torch.nn as nn
import torch.optim as optim

class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x):
        return self.net(x)

policy = PolicyNetwork(state_dim=4, action_dim=2)
optimizer = optim.Adam(policy.parameters(), lr=1e-3)

def reinforce_update(log_probs, rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    
    returns = torch.tensor(returns)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)  # normalize
    
    loss = -sum(lp * R for lp, R in zip(log_probs, returns))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

### Actor-Critic Algorithm
Combines policy gradient (Actor) with value function (Critic). The Critic evaluates the Actor's actions to reduce variance.

```
Actor:  Learns the policy π(a|s) — what action to take
Critic: Learns V(s) — how good is this state
        Provides "advantage" signal to the actor
```

```python
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.shared = nn.Linear(state_dim, 128)
        self.actor = nn.Linear(128, action_dim)    # policy head
        self.critic = nn.Linear(128, 1)            # value head
    
    def forward(self, x):
        x = torch.relu(self.shared(x))
        action_probs = torch.softmax(self.actor(x), dim=-1)
        value = self.critic(x)
        return action_probs, value
```

---

### A3C (Asynchronous Advantage Actor-Critic)
Multiple agents run in parallel, each exploring different parts of the environment. Updates a global network asynchronously.

- **Asynchronous**: Multiple workers train in parallel
- **Advantage**: Uses A(s,a) = Q(s,a) - V(s) instead of raw reward
- **Actor-Critic**: Combined policy + value network

---

## Epsilon-Greedy Exploration

Balances exploration vs. exploitation:

```python
def choose_action(Q, state, epsilon):
    if np.random.random() < epsilon:
        return env.action_space.sample()   # explore (random)
    else:
        return np.argmax(Q[state])         # exploit (best known)

# Decay epsilon over time
epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

---

## Algorithm Comparison

| Algorithm | Type | Updates | Best For |
|-----------|------|---------|---------|
| Q-Learning | Value-based | Per step | Discrete action spaces |
| SARSA | Value-based | Per step | Conservative/safe policies |
| Monte Carlo | Value-based | Per episode | Episodic tasks |
| REINFORCE | Policy-based | Per episode | Continuous actions |
| Actor-Critic | Both | Per step | General purpose |
| A3C | Both | Parallel | Large-scale problems |

---

## Practice Checklist

- [ ] Install Gymnasium: `pip install gymnasium`
- [ ] Solve FrozenLake with Q-Learning
- [ ] Compare Q-Learning vs SARSA on a cliffwalking environment
- [ ] Implement Monte Carlo prediction on a simple environment
- [ ] Implement REINFORCE on CartPole-v1
- [ ] Visualize the training reward curve over episodes

---

## Notes

> Add your own notes here as you study this topic.
