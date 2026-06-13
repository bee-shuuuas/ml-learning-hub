# 01 - Model-Based Reinforcement Learning

Model-based RL methods use a **model of the environment** — the agent knows (or learns) the transition probabilities and rewards, and uses this to plan optimal actions.

---

## Topics to Study

### Markov Decision Processes (MDPs)
The mathematical framework for decision-making under uncertainty.

**Formal Definition:**
- **S**: Set of states
- **A**: Set of actions
- **P(s'|s,a)**: Transition probability — probability of reaching state s' from state s with action a
- **R(s,a)**: Reward function
- **γ (gamma)**: Discount factor (0-1) — how much to value future rewards

**Markov Property**: The future depends only on the current state, not the history.

```
MDP = (S, A, P, R, γ)
```

---

### Bellman Equation
The fundamental recursive equation that defines the optimal value of a state:

```
V*(s) = max_a [ R(s,a) + γ × Σ P(s'|s,a) × V*(s') ]
```

In plain English: "The best value of a state = the best reward I can get NOW + discounted value of where I'll end up."

```python
# Simple Bellman update
def bellman_update(V, states, actions, P, R, gamma):
    V_new = {}
    for s in states:
        V_new[s] = max(
            R[s][a] + gamma * sum(P[s][a][s_next] * V[s_next] for s_next in states)
            for a in actions
        )
    return V_new
```

---

### Value Iteration Algorithm
Repeatedly applies the Bellman equation until the value function converges.

```
Initialize: V(s) = 0 for all states
Repeat until convergence:
    For each state s:
        V(s) = max_a [ R(s,a) + γ × Σ P(s'|s,a) × V(s') ]
Extract policy:
    π(s) = argmax_a [ R(s,a) + γ × Σ P(s'|s,a) × V(s') ]
```

```python
import numpy as np

def value_iteration(num_states, num_actions, P, R, gamma=0.9, theta=1e-6):
    V = np.zeros(num_states)
    
    while True:
        delta = 0
        for s in range(num_states):
            v = V[s]
            # Bellman optimality update
            V[s] = max(
                sum(P[s, a, s_next] * (R[s, a, s_next] + gamma * V[s_next])
                    for s_next in range(num_states))
                for a in range(num_actions)
            )
            delta = max(delta, abs(v - V[s]))
        
        if delta < theta:
            break
    
    # Extract policy
    policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        policy[s] = np.argmax([
            sum(P[s, a, s_next] * (R[s, a, s_next] + gamma * V[s_next])
                for s_next in range(num_states))
            for a in range(num_actions)
        ])
    
    return V, policy
```

---

### Policy Iteration
Alternative to Value Iteration. Alternates between **policy evaluation** and **policy improvement**.

```
1. Initialize random policy π
2. Policy Evaluation:
   Compute V(s) for current π until convergence
3. Policy Improvement:
   π(s) = argmax_a [R + γ Σ P(s'|s,a) × V(s')]
4. If policy changed: go to Step 2
   Else: DONE (optimal policy found)
```

---

### Monte Carlo Tree Search (MCTS)
Used by AlphaGo and modern game AIs. Simulates many random games ("rollouts") from the current state to estimate which actions are best.

**Four phases per iteration:**
1. **Selection**: Navigate the tree using UCB1 formula
2. **Expansion**: Add a new node
3. **Simulation**: Random rollout to terminal state
4. **Backpropagation**: Update statistics up the tree

```
UCB1(node) = Q(node)/N(node) + C × √(ln(N_parent)/N(node))
             ← exploitation →   ← exploration →
```

```python
import math
import random

class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = []
        self.wins = 0
        self.visits = 0

    def ucb1(self, C=1.41):
        if self.visits == 0:
            return float('inf')
        return (self.wins / self.visits) + C * math.sqrt(
            math.log(self.parent.visits) / self.visits
        )
```

---

## Discount Factor (γ)

Controls how much the agent values future rewards:

| γ value | Behavior |
|---------|---------|
| γ = 0 | Only immediate reward matters (greedy) |
| γ = 0.9 | Future rewards matter but less so |
| γ = 1 | All rewards valued equally (infinite horizon) |

---

## Key Terms

| Term | Definition |
|------|-----------|
| MDP | Mathematical framework for sequential decision making |
| State | Complete description of the environment at a moment |
| Policy | Mapping from states to actions |
| Value Function | Expected cumulative reward from a state |
| Discount Factor | How much future rewards are valued vs. immediate |
| Bellman Equation | Recursive relationship defining optimal values |
| Convergence | When values stop changing between iterations |

---

## Practice Checklist

- [ ] Implement and solve a simple GridWorld MDP by hand
- [ ] Implement Value Iteration and find the optimal policy
- [ ] Try different discount factors (0.5, 0.9, 0.99) and compare policies
- [ ] Use OpenAI Gym's FrozenLake environment with Value Iteration
- [ ] Implement Policy Iteration and compare convergence speed to Value Iteration
- [ ] Read about how MCTS was used in AlphaGo

---

## Useful Library

```python
# OpenAI Gym for RL environments
# pip install gymnasium
import gymnasium as gym

env = gym.make('FrozenLake-v1', is_slippery=True)
state, info = env.reset()
action = env.action_space.sample()  # random action
next_state, reward, terminated, truncated, info = env.step(action)
```

---

## Notes

> Add your own notes here as you study this topic.
