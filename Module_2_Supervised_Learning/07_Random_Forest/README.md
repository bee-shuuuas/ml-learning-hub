# 07 - Random Forest

Random Forest is an **ensemble** method that builds many decision trees and combines their predictions. The result is more accurate and robust than any single tree.

---

## Real-World Examples

- Credit risk scoring
- Medical diagnosis
- Stock market prediction
- Feature selection in genomics

---

## Core Concept — Bagging (Bootstrap Aggregating)

```
Training Data
     ↓
  Sample 1  →  Tree 1  →  Prediction 1
  Sample 2  →  Tree 2  →  Prediction 2
  Sample 3  →  Tree 3  →  Prediction 3
     ...           ...        ...
  Sample N  →  Tree N  →  Prediction N
                               ↓
                    Majority Vote / Average
                               ↓
                       Final Prediction
```

**Two sources of randomness:**
1. **Bootstrap sampling**: Each tree trains on a random subset of training rows (with replacement)
2. **Feature subsampling**: Each split considers only a random subset of features

This decorrelates the trees, making the ensemble much more reliable.

---

## Topics to Study

### Introduction to Random Forest

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(
    n_estimators=100,     # number of trees
    max_depth=None,       # trees grow until pure
    random_state=42,
    n_jobs=-1             # use all CPU cores
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
print(classification_report(y_test, y_pred))
```

---

### Random Forest Classifier

```python
# Out-of-Bag (OOB) score — free validation without test set
model = RandomForestClassifier(n_estimators=200, oob_score=True, random_state=42)
model.fit(X_train, y_train)
print(f'OOB Score: {model.oob_score_:.4f}')

# Predict probabilities
y_prob = model.predict_proba(X_test)
```

---

### Random Forest Regression

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f'RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}')
print(f'R²: {r2_score(y_test, y_pred):.4f}')
```

---

### Feature Importance

Random Forest provides built-in feature importance scores:

```python
import pandas as pd
import matplotlib.pyplot as plt

feature_names = load_iris().feature_names
importances = pd.Series(model.feature_importances_, index=feature_names)
importances.sort_values().plot(kind='barh', color='steelblue')
plt.title('Random Forest Feature Importances')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.show()
```

---

### Hyperparameter Tuning in Random Forest

```python
from sklearn.model_selection import RandomizedSearchCV
import numpy as np

param_distributions = {
    'n_estimators': [50, 100, 200, 500],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions,
    n_iter=50,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    random_state=42
)
search.fit(X_train, y_train)

print('Best Params:', search.best_params_)
print('Best CV Score:', search.best_score_)
```

---

## Key Hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `n_estimators` | 100 | More trees = better accuracy, slower training |
| `max_depth` | None | Deeper = more complex, may overfit |
| `max_features` | 'sqrt' | Features per split: 'sqrt', 'log2', or int |
| `min_samples_split` | 2 | Larger = simpler trees |
| `min_samples_leaf` | 1 | Larger = more generalization |
| `oob_score` | False | Free cross-validation using out-of-bag samples |

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Very high accuracy | Slower to predict than single tree |
| Resistant to overfitting | Less interpretable (black box) |
| Handles missing values well | Higher memory usage |
| Built-in feature importance | Slower training with many trees |
| No feature scaling needed | Not ideal for very sparse data |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Bagging | Training multiple models on random data subsets |
| Bootstrap | Sampling with replacement |
| OOB Score | Accuracy on samples not used in each tree's training |
| Feature Importance | How much each feature contributes to reducing impurity |
| Ensemble | Combining multiple models for better predictions |

---

## Practice Checklist

- [ ] Train a Random Forest classifier and compare to a single Decision Tree
- [ ] Enable oob_score and interpret it
- [ ] Plot feature importances
- [ ] Tune n_estimators: observe accuracy vs. training time tradeoff
- [ ] Run RandomizedSearchCV for full hyperparameter tuning
- [ ] Apply Random Forest Regressor to a continuous prediction problem

---

## Notes

> Add your own notes here as you study this topic.
