# Module 4: Reinforcement Learning

Reinforcement Learning (RL) trains an **agent** to make sequential decisions by interacting with an **environment** and receiving **rewards** or **penalties**.

---

## The Core Idea

```
Agent ──action──→ Environment
  ↑                    ↓
  └──── reward + state ←┘

The agent learns: what actions lead to the most reward over time?
```

---

## Key Concepts

| Term | Definition |
|------|-----------|
| **Agent** | The learner / decision maker |
| **Environment** | The world the agent interacts with |
| **State (s)** | Current situation the agent is in |
| **Action (a)** | What the agent can do |
| **Reward (r)** | Feedback signal (+good, -bad) |
| **Policy (π)** | The strategy: state → action mapping |
| **Value Function (V)** | Expected total reward from a state |
| **Q-Function (Q)** | Expected total reward from a state-action pair |

---

## Two Categories

| Type | Uses Environment Model? | Examples |
|------|------------------------|---------|
| **Model-Based** | Yes (has a map of transitions/rewards) | Value Iteration, MCTS |
| **Model-Free** | No (learns from experience) | Q-Learning, SARSA |

---

## Subfolders

- [01_Model_Based_Methods](./01_Model_Based_Methods/README.md)
- [02_Model_Free_Methods](./02_Model_Free_Methods/README.md)

---

## Real-World Applications

- Game playing (Chess, Go, Atari)
- Robot locomotion
- Self-driving cars
- Trading algorithms
- Recommendation systems
- Resource allocation
