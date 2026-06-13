# 03 - Decision Trees

A Decision Tree is a flowchart-like model that makes decisions by asking a series of yes/no questions about the data features. It's one of the most **interpretable** ML algorithms.

---

## Real-World Examples

- Medical diagnosis: "Is fever > 38°C? → Is cough present? → Likely flu"
- Loan approval based on income, credit score, debt
- Customer churn prediction

---

## Core Concept

```
                [Feature A > 5?]
               /               \
            YES                 NO
       [Feature B = 'cat'?]    [Predict: Class 0]
        /           \
      YES             NO
[Predict: Class 1] [Predict: Class 2]
```

The tree splits data at each node using the feature and threshold that best separates the classes.

---

## How Splitting Works

The algorithm chooses splits that maximize **purity** — keeping similar classes together.

| Criterion | Used For | Formula |
|-----------|---------|---------|
| Gini Impurity | Classification | 1 - Σ(pᵢ²) |
| Entropy / Information Gain | Classification | -Σ(pᵢ × log₂(pᵢ)) |
| MSE / Variance Reduction | Regression | Minimize variance in child nodes |

---

## Topics to Study

### Decision Tree in Machine Learning (Concepts)
- Root node, internal nodes, leaf nodes
- Depth of tree
- Splitting criteria: Gini vs. Entropy
- Pruning to prevent overfitting

### Types of Decision Tree Algorithms
| Algorithm | Description |
|-----------|------------|
| ID3 | Uses Entropy/Information Gain |
| C4.5 | Improvement of ID3, handles continuous features |
| CART | Uses Gini, supports both classification and regression |

---

### Decision Tree — Classification

```python
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(criterion='gini', max_depth=3, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')

# Visualize the tree
plt.figure(figsize=(15, 8))
plot_tree(model, feature_names=load_iris().feature_names,
          class_names=load_iris().target_names, filled=True)
plt.show()
```

---

### Decision Tree — Regression

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

model = DecisionTreeRegressor(max_depth=4, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}')
```

---

## Controlling Overfitting

Decision trees easily overfit if unconstrained. Use these parameters:

| Parameter | Effect |
|-----------|--------|
| `max_depth` | Limits tree depth |
| `min_samples_split` | Min samples required to split a node |
| `min_samples_leaf` | Min samples required at a leaf |
| `max_features` | Number of features considered for splits |

---

## Feature Importance

Decision trees automatically rank features by how much they reduce impurity:

```python
import pandas as pd

importance = pd.Series(model.feature_importances_, index=feature_names)
importance.sort_values().plot(kind='barh')
plt.title('Feature Importances')
plt.show()
```

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Easy to understand and visualize | Prone to overfitting |
| No feature scaling needed | High variance (unstable) |
| Handles both types of data | Biased toward features with more levels |
| Fast training | Not great for complex relationships |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Root Node | Top split — the most important feature |
| Leaf Node | Final prediction (no further splits) |
| Gini Impurity | Probability of misclassifying a random sample |
| Pruning | Removing branches to reduce overfitting |
| Depth | Number of levels from root to deepest leaf |

---

## Practice Checklist

- [ ] Train a decision tree classifier on the Iris dataset
- [ ] Visualize the tree using plot_tree
- [ ] Try Gini vs. Entropy criterion and compare
- [ ] Experiment with max_depth values (3, 5, None)
- [ ] Plot feature importances
- [ ] Train a regression tree and evaluate with RMSE

---

## Notes

> Add your own notes here as you study this topic.
