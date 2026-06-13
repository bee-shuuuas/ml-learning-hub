# Module 2: Supervised Learning

Supervised learning is the most widely used type of ML. You train a model on labeled data (input + correct answer), and it learns to predict answers for new, unseen inputs.

---

## Two Categories

| Category | Goal | Output Type | Examples |
|----------|------|-------------|---------|
| **Classification** | Predict a category/label | Discrete (classes) | Spam/Not spam, Cat/Dog |
| **Regression** | Predict a numeric value | Continuous | House price, Temperature |

---

## Algorithms Covered in This Module

| # | Algorithm | Best For | Type |
|---|-----------|---------|------|
| 1 | Linear Regression | Predicting numbers with linear relationships | Regression |
| 2 | Logistic Regression | Binary classification (yes/no) | Classification |
| 3 | Decision Trees | Interpretable rule-based predictions | Both |
| 4 | Support Vector Machines | High-dimensional data, clear margins | Both |
| 5 | k-Nearest Neighbors | Simple, small datasets | Both |
| 6 | Naive Bayes | Text classification, fast training | Classification |
| 7 | Random Forest | High accuracy, handles noise well | Both |
| 8 | Ensemble Learning | Combining models for better performance | Both |

---

## General Workflow

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print(accuracy_score(y_test, y_pred))
```

---

## How to Choose an Algorithm

```
Is the output a number?
    YES → Use Regression algorithms (Linear Regression, Random Forest Regressor)
    NO  → Use Classification algorithms

How much data do you have?
    Small  → KNN, Naive Bayes, Logistic Regression
    Medium → SVM, Decision Tree
    Large  → Random Forest, Ensemble methods

Do you need to explain your model?
    YES → Decision Tree, Logistic Regression (interpretable)
    NO  → SVM, Random Forest (black-box but powerful)
```

---

## Subfolders

- [01_Linear_Regression](./01_Linear_Regression/README.md)
- [02_Logistic_Regression](./02_Logistic_Regression/README.md)
- [03_Decision_Trees](./03_Decision_Trees/README.md)
- [04_Support_Vector_Machines](./04_Support_Vector_Machines/README.md)
- [05_k_Nearest_Neighbors](./05_k_Nearest_Neighbors/README.md)
- [06_Naive_Bayes](./06_Naive_Bayes/README.md)
- [07_Random_Forest](./07_Random_Forest/README.md)
- [08_Ensemble_Learning](./08_Ensemble_Learning/README.md)
