# Module 5: Semi-Supervised Learning

Semi-supervised learning uses a **small amount of labeled data** together with a **large amount of unlabeled data** for training. It bridges the gap between supervised and unsupervised learning.

---

## Why Semi-Supervised Learning?

Labeling data is expensive, time-consuming, and requires expert knowledge. But unlabeled data is usually abundant and cheap to collect.

| Scenario | Cost |
|----------|------|
| Collecting images | Cheap |
| Labeling each image | Expensive (needs human expert) |
| Semi-supervised: label 10%, use rest unlabeled | Affordable |

---

## Core Assumption

Semi-supervised methods rely on one or more assumptions:
- **Smoothness**: Nearby points likely share the same label
- **Cluster**: Points in the same cluster likely share a label
- **Manifold**: Data lies on a low-dimensional manifold

---

## Topics to Study

### Semi-Supervised Classification

Uses both labeled and unlabeled data simultaneously.

```python
from sklearn.semi_supervised import LabelPropagation, LabelSpreading
import numpy as np
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=300, noise=0.1, random_state=42)

# Simulate having only 20 labels — mark rest as -1 (unlabeled)
y_partial = np.copy(y)
rng = np.random.RandomState(42)
random_unlabeled = rng.rand(len(y)) < 0.93  # 93% unlabeled
y_partial[random_unlabeled] = -1  # -1 means unlabeled

# Label Propagation
lp = LabelPropagation(kernel='rbf', gamma=20, max_iter=1000)
lp.fit(X, y_partial)
print(f'Accuracy: {lp.score(X, y):.4f}')

# Label Spreading (more robust to outliers)
ls = LabelSpreading(kernel='rbf', gamma=20, alpha=0.2)
ls.fit(X, y_partial)
print(f'Label Spreading Accuracy: {ls.score(X, y):.4f}')
```

---

### Self-Training in Semi-Supervised Learning

Train on labeled data, then iteratively add high-confidence predictions as pseudo-labels.

```
Step 1: Train a model on labeled data
Step 2: Predict on unlabeled data
Step 3: Add high-confidence predictions to the labeled set (as pseudo-labels)
Step 4: Retrain on the expanded labeled set
Step 5: Repeat until no more confident predictions remain
```

```python
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import SVC

# Base model that outputs probabilities
base_clf = SVC(probability=True, kernel='rbf', C=1.0)

# Self-training wrapper
self_training = SelfTrainingClassifier(
    base_estimator=base_clf,
    threshold=0.8,      # confidence threshold for pseudo-labeling
    criterion='threshold',
    max_iter=10
)

self_training.fit(X, y_partial)  # y_partial has -1 for unlabeled
print(f'Self-Training Accuracy: {self_training.score(X, y):.4f}')
```

---

### Few-Shot Learning

Train a model to learn new tasks from very few labeled examples (1-shot, 5-shot, etc.).

**Key Approaches:**
- **Siamese Networks**: Learn similarity between pairs of examples
- **Prototypical Networks**: Learn class prototypes (average embeddings)
- **Model-Agnostic Meta-Learning (MAML)**: Learn to quickly adapt to new tasks

```
Normal learning: 1000 examples per class
Few-shot: 1-5 examples per class (1-shot, 5-shot)
Zero-shot: 0 examples — relies on semantic descriptions
```

```python
# Conceptual example: Prototypical Networks
# For each class, compute the mean embedding (prototype)
# Classify by finding the nearest prototype

import numpy as np

def compute_prototypes(embeddings, labels):
    prototypes = {}
    for label in np.unique(labels):
        prototypes[label] = embeddings[labels == label].mean(axis=0)
    return prototypes

def predict_with_prototypes(query, prototypes):
    distances = {label: np.linalg.norm(query - proto)
                 for label, proto in prototypes.items()}
    return min(distances, key=distances.get)
```

---

## Label Propagation vs. Label Spreading

| Feature | Label Propagation | Label Spreading |
|---------|-----------------|----------------|
| Hard labels | Original labels never change | Original labels can be changed |
| Robustness | Sensitive to outliers | More robust (uses clamping α) |
| Formula | P = D⁻¹W | P = D⁻^(1/2) W D⁻^(1/2) |
| Best for | Clean labeled data | Noisy labeled data |

---

## Comparison with Pure Supervised / Unsupervised

| | Supervised | Semi-Supervised | Unsupervised |
|-|-----------|----------------|-------------|
| Labels needed | All | Few | None |
| Accuracy | Highest (given enough data) | Good with limited labels | No ground truth |
| Data cost | High | Low | Very Low |
| Common use | Large labeled datasets | Limited labels available | Pattern discovery |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Pseudo-label | A predicted label added to unlabeled data |
| Self-training | Iteratively label confident unlabeled examples |
| Label Propagation | Spread labels through a similarity graph |
| Few-shot Learning | Learn from very few labeled examples |
| Prototype | Mean embedding representing a class |
| MAML | Meta-learning that enables quick adaptation |

---

## Practice Checklist

- [ ] Apply LabelPropagation to a dataset with 5% labeled data
- [ ] Compare LabelPropagation vs LabelSpreading accuracy
- [ ] Implement SelfTrainingClassifier and tune the threshold
- [ ] Test: how accuracy changes as you increase labeled data from 1% to 50%
- [ ] Read the original few-shot learning paper: "Siamese Neural Networks"
- [ ] Implement a simple prototypical network for 5-way, 5-shot classification

---

## Notes

> Add your own notes here as you study this topic.
