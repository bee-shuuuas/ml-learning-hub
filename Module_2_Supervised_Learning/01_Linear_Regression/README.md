# 01 - Linear Regression

Linear Regression is the simplest and most foundational ML algorithm. It predicts a **continuous numerical value** by fitting a straight line through data points.

---

## Real-World Examples

- Predict house prices based on size and location
- Forecast sales based on advertising spend
- Estimate a student's score based on study hours

---

## Core Concept

Linear regression assumes a linear relationship between input features (X) and the output (y):

```
y = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
```

Where:
- `y` = predicted value
- `x₁, x₂, ...` = input features
- `w₁, w₂, ...` = weights (coefficients) the model learns
- `b` = bias (intercept)

---

## Topics to Study

### Introduction to Linear Regression
- Simple Linear Regression (1 input feature)
- Multiple Linear Regression (many input features)
- Assumptions: linearity, independence, homoscedasticity, normality of errors

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2.2, 4.1, 5.8, 8.0, 10.1])

model = LinearRegression()
model.fit(X, y)

print(f'Slope (w): {model.coef_[0]:.2f}')
print(f'Intercept (b): {model.intercept_:.2f}')
print(f'Prediction for x=6: {model.predict([[6]])[0]:.2f}')
```

---

### Gradient Descent in Linear Regression
The algorithm that learns the best weights by minimizing the **cost function** (Mean Squared Error).

**How it works:**
1. Start with random weights
2. Calculate MSE (error)
3. Compute gradient (direction of steepest error)
4. Move weights in the opposite direction
5. Repeat until error is minimized

```
Cost Function (MSE):
J(w) = (1/2m) × Σ(predicted - actual)²

Weight Update Rule:
w = w - α × (∂J/∂w)
```

Where `α` (alpha) is the **learning rate** — how big each step is.

```python
# Manual gradient descent (educational)
def gradient_descent(X, y, lr=0.01, epochs=1000):
    w, b = 0, 0
    m = len(y)
    for _ in range(epochs):
        y_pred = w * X + b
        dw = (-2/m) * sum(X * (y - y_pred))
        db = (-2/m) * sum(y - y_pred)
        w -= lr * dw
        b -= lr * db
    return w, b
```

---

### Multiple Linear Regression
Uses more than one input feature.

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Example: predict house price
df = pd.read_csv('housing.csv')
X = df[['size', 'bedrooms', 'age']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f'R² Score: {r2_score(y_test, y_pred):.4f}')
print(f'RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.2f}')
```

---

## Evaluation Metrics for Regression

| Metric | What It Measures |
|--------|----------------|
| MAE | Average absolute error |
| MSE | Penalizes large errors |
| RMSE | Error in same units as target |
| R² | % of variance explained (closer to 1 is better) |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Coefficient | Weight applied to each feature |
| Intercept | Baseline prediction when all features = 0 |
| Cost Function | Measures how wrong the model's predictions are |
| Gradient Descent | Optimization algorithm to minimize cost |
| Learning Rate | Step size in gradient descent |
| Overfitting | Model fits training data too closely |
| Underfitting | Model is too simple to capture patterns |

---

## Practice Checklist

- [ ] Implement simple linear regression on a 1-feature dataset
- [ ] Visualize the regression line with matplotlib
- [ ] Implement gradient descent from scratch
- [ ] Apply multiple linear regression to a real dataset
- [ ] Evaluate with MAE, MSE, RMSE, and R²
- [ ] Try regularization: Ridge vs. Lasso

---

## Notes

> Add your own notes here as you study this topic.
