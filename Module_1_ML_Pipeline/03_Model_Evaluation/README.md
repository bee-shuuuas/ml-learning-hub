# 03 - Model Evaluation

Model evaluation tells you how well your model actually works — not just on training data, but on new, unseen data. Choosing the wrong metric leads to misleading results.

---

## Topics to Study

### Regularization in Machine Learning
Regularization reduces overfitting by penalizing model complexity.

| Type | Also Called | Behavior |
|------|------------|---------|
| L1 | LASSO | Shrinks some weights to exactly 0 (feature selection) |
| L2 | Ridge | Shrinks all weights toward 0 but not to 0 |
| Elastic Net | L1 + L2 | Combination of both |

```python
from sklearn.linear_model import Ridge, Lasso

ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)
```

---

### Confusion Matrix
Used for classification problems. Shows how predictions compare to actual values.

```
                Predicted: No    Predicted: Yes
Actual: No      True Negative    False Positive
Actual: Yes     False Negative   True Positive
```

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm).plot()
```

---

### Precision, Recall, and F1-Score

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Precision** | TP / (TP + FP) | Of all predicted positives, how many were actually positive? |
| **Recall** | TP / (TP + FN) | Of all actual positives, how many did we catch? |
| **F1-Score** | 2 × (P × R) / (P + R) | Harmonic mean of Precision and Recall |
| **Accuracy** | (TP + TN) / Total | Overall correctness (misleading on imbalanced data) |

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))
```

> Use **Recall** when missing positives is costly (cancer detection).
> Use **Precision** when false alarms are costly (spam filter).
> Use **F1** when you need balance.

---

### AUC-ROC Curve
Measures how well a classifier separates classes across all thresholds.

- **ROC Curve**: True Positive Rate vs. False Positive Rate
- **AUC** (Area Under Curve): Score between 0.5 (random) and 1.0 (perfect)

```python
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.show()

print('AUC:', roc_auc_score(y_test, y_prob))
```

---

### Cross-Validation
Evaluates model performance more reliably by testing on multiple data splits.

- **K-Fold**: Split data into K parts, train on K-1, test on 1, rotate
- **Stratified K-Fold**: Preserves class distribution in each fold

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='f1')
print(f'CV F1: {scores.mean():.3f} ± {scores.std():.3f}')
```

---

### Hyperparameter Tuning
Finding the best model settings through systematic search.

| Method | Description |
|--------|------------|
| Grid Search | Try every combination of parameters |
| Random Search | Try random combinations — faster |
| Bayesian Optimization | Smart search guided by previous results |

```python
from sklearn.model_selection import GridSearchCV

param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='f1')
grid.fit(X_train, y_train)

print('Best Params:', grid.best_params_)
print('Best Score:', grid.best_score_)
```

---

## Regression Metrics (for predicting numbers)

| Metric | Formula | Meaning |
|--------|---------|---------|
| MAE | Mean(|actual - predicted|) | Average absolute error |
| MSE | Mean((actual - predicted)²) | Penalizes large errors more |
| RMSE | √MSE | Same unit as target |
| R² Score | 1 - (SS_res / SS_tot) | % of variance explained (1 = perfect) |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
```

---

## Practice Checklist

- [ ] Build a confusion matrix and interpret TP, FP, TN, FN
- [ ] Compute Precision, Recall, F1 for a classifier
- [ ] Plot and interpret an ROC curve
- [ ] Run 5-fold cross-validation on a model
- [ ] Use GridSearchCV to tune at least 2 hyperparameters
- [ ] Apply Ridge and Lasso to a regression problem

---

## Notes

> Add your own notes here as you study this topic.
