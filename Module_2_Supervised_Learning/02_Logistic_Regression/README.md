# 02 - Logistic Regression

Despite the name, Logistic Regression is a **classification** algorithm — not regression. It predicts the **probability** that an input belongs to a category, typically binary (yes/no, 0/1).

---

## Real-World Examples

- Email: Spam or Not Spam?
- Medical: Disease or No Disease?
- Loan: Approved or Rejected?
- Exam: Pass or Fail?

---

## Core Concept

Instead of fitting a straight line like Linear Regression, Logistic Regression applies the **Sigmoid function** to squash output between 0 and 1:

```
σ(z) = 1 / (1 + e^(-z))

Where: z = w₁x₁ + w₂x₂ + ... + b
```

- Output close to **1** → Positive class
- Output close to **0** → Negative class
- **Threshold** (default 0.5): above = class 1, below = class 0

---

## Topics to Study

### Understanding Logistic Regression

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Sigmoid function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

z = np.linspace(-10, 10, 100)
plt.plot(z, sigmoid(z))
plt.title('Sigmoid Function')
plt.xlabel('z')
plt.ylabel('σ(z)')
plt.grid(True)
plt.show()
```

```python
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
print(classification_report(y_test, y_pred))
```

---

### Cost Function in Logistic Regression
Cannot use MSE (non-convex). Instead uses **Log Loss** (Binary Cross-Entropy):

```
J(w) = -(1/m) × Σ [ y×log(ŷ) + (1-y)×log(1-ŷ) ]
```

- When actual y=1 and predicted ŷ→1: loss → 0 (correct)
- When actual y=1 and predicted ŷ→0: loss → ∞ (wrong, penalized heavily)

---

## Decision Boundary

The model draws a boundary separating classes. Adjusting the threshold changes the boundary:

```python
# Default threshold = 0.5
y_pred_default = (y_prob >= 0.5).astype(int)

# Lower threshold for higher recall (catch more positives)
y_pred_sensitive = (y_prob >= 0.3).astype(int)
```

---

## Multiclass Logistic Regression

For more than 2 classes, use `multi_class='ovr'` or `'multinomial'`:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
model = LogisticRegression(multi_class='multinomial', max_iter=1000)
model.fit(X_train, y_train)
```

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Fast and simple | Assumes linear decision boundary |
| Outputs probabilities | Can underperform on complex patterns |
| Interpretable coefficients | Sensitive to outliers |
| Works well with many features | Needs feature scaling |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Sigmoid | S-shaped function squashing output to [0, 1] |
| Log Loss | Cost function for logistic regression |
| Decision Boundary | The line/surface separating classes |
| Threshold | Cutoff probability to assign a class label |
| Odds Ratio | exp(coefficient) — how the feature changes the odds |

---

## Practice Checklist

- [ ] Implement logistic regression on a binary classification dataset
- [ ] Plot the sigmoid function
- [ ] Evaluate with confusion matrix, precision, recall, F1
- [ ] Adjust decision threshold and observe the tradeoff
- [ ] Try multiclass logistic regression on Iris dataset
- [ ] Regularize with C parameter (C=1/λ)

---

## Notes

> Add your own notes here as you study this topic.
