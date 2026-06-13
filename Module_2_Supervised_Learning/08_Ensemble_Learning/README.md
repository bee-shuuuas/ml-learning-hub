# 08 - Ensemble Learning

Ensemble learning combines multiple models ("weak learners") to produce a stronger, more accurate model. The idea: many imperfect models working together outperform any single model.

---

## Why Ensemble?

A single model may:
- Overfit to the training data
- Be biased toward certain patterns
- Be sensitive to noise

Combining diverse models **averages out errors** and **reduces variance**.

---

## Two Main Types

| Type | Strategy | Examples |
|------|----------|---------|
| **Bagging** | Train models independently on random subsets | Random Forest, Extra Trees |
| **Boosting** | Train models sequentially, each fixing the previous one's errors | AdaBoost, Gradient Boosting, XGBoost, LightGBM |

---

## Bagging (Bootstrap Aggregating)

Models train independently, in parallel, on different data samples.

```
Training Data → [Subset 1, Subset 2, ..., Subset N]
                      ↓         ↓            ↓
                  Model 1   Model 2  ...  Model N
                      ↓         ↓            ↓
                      ←─── Aggregate ────────→
                         (Vote / Average)
```

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

model = BaggingClassifier(
    base_estimator=DecisionTreeClassifier(),
    n_estimators=100,
    max_samples=0.8,
    random_state=42
)
model.fit(X_train, y_train)
```

---

## Boosting

Models train sequentially. Each new model focuses on examples that the previous model got wrong.

```
Round 1: Train model → identify errors (give them higher weight)
Round 2: Train model on weighted data → fix previous errors
Round 3: Train model → correct Round 2's errors
...
Final: Weighted combination of all models
```

---

### AdaBoost (Adaptive Boosting)

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

model = AdaBoostClassifier(
    base_estimator=DecisionTreeClassifier(max_depth=1),  # weak learner = "stump"
    n_estimators=200,
    learning_rate=0.1,
    random_state=42
)
model.fit(X_train, y_train)
print(f'Accuracy: {model.score(X_test, y_test):.4f}')
```

---

### Gradient Boosting

Minimizes a loss function by adding trees that predict the residual errors.

```python
from sklearn.ensemble import GradientBoostingClassifier

model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
model.fit(X_train, y_train)
```

---

### XGBoost (Extreme Gradient Boosting)

Highly optimized, regularized version of gradient boosting. Industry standard for tabular data competitions.

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
print(f'Accuracy: {model.score(X_test, y_test):.4f}')
```

---

## Stacking (Stacked Generalization)

Uses predictions of base models as features for a "meta-model":

```
Level 0:  Model A, Model B, Model C  (base learners)
               ↓         ↓        ↓
          Predictions on validation set
               ↓         ↓        ↓
Level 1:      Meta-Model (e.g. Logistic Regression)
                          ↓
                   Final Prediction
```

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

base_learners = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42)),
    ('svc', SVC(probability=True, random_state=42))
]

stack = StackingClassifier(
    estimators=base_learners,
    final_estimator=LogisticRegression()
)
stack.fit(X_train, y_train)
```

---

## Voting Classifier

Simple ensemble — takes majority vote (hard) or average probabilities (soft):

```python
from sklearn.ensemble import VotingClassifier

ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression()),
        ('rf', RandomForestClassifier()),
        ('svc', SVC(probability=True))
    ],
    voting='soft'  # 'hard' = majority vote, 'soft' = avg probabilities
)
ensemble.fit(X_train, y_train)
```

---

## Comparison

| Method | Parallel? | Reduces | Best For |
|--------|-----------|---------|---------|
| Bagging | Yes | Variance | High-variance models (deep trees) |
| Boosting | No (sequential) | Bias | Weak learners (shallow trees) |
| Stacking | Yes | Both | Combining diverse model types |
| Voting | Yes | Variance | Quick improvement over single models |

---

## Practice Checklist

- [ ] Compare single Decision Tree vs. Bagging vs. Random Forest accuracy
- [ ] Train AdaBoost and vary n_estimators and learning_rate
- [ ] Train GradientBoostingClassifier and tune max_depth
- [ ] Install and use XGBoost on a tabular dataset
- [ ] Build a StackingClassifier with 3 base learners
- [ ] Create a VotingClassifier with hard and soft voting, compare results

---

## Notes

> Add your own notes here as you study this topic.
