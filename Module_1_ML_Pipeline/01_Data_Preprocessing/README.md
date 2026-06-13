# 01 - Data Preprocessing

Data preprocessing transforms raw, messy data into clean, structured input that ML algorithms can actually learn from.

---

## Why Preprocessing?

Real-world data is almost always:
- Incomplete (missing values)
- Inconsistent (different formats)
- Noisy (errors, outliers)
- Unscaled (features with very different ranges)

---

## Topics to Study

### Introduction to ML Workflow
- Understand the end-to-end pipeline from data collection to deployment
- Learn where preprocessing fits in the overall workflow

### Data Cleaning
- **Missing values**: Drop rows, fill with mean/median/mode, or use imputation
- **Duplicate removal**: Identify and drop duplicate rows
- **Outlier handling**: Z-score, IQR method to detect and handle outliers
- **Inconsistent data**: Standardize formats (dates, categories, text case)

### Data Preprocessing in Python
```python
import pandas as pd
from sklearn.impute import SimpleImputer

df = pd.read_csv('data.csv')

# Check missing values
print(df.isnull().sum())

# Fill missing numerical values with mean
imputer = SimpleImputer(strategy='mean')
df['age'] = imputer.fit_transform(df[['age']])
```

### Feature Scaling
Ensures all features contribute equally to the model.

| Method | Formula | When to Use |
|--------|---------|-------------|
| Min-Max Normalization | (x - min) / (max - min) | Neural networks, KNN |
| Standardization (Z-score) | (x - mean) / std | SVM, Linear models |
| Robust Scaling | (x - median) / IQR | Data with outliers |

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
```

### Feature Extraction
Deriving new meaningful features from existing raw data.
- Text → TF-IDF, Bag of Words
- Images → Pixel histograms, CNN features
- Dates → Day of week, month, quarter

### Feature Engineering
Creating new features that better represent the underlying problem.
- Combining existing features (e.g., `age * income`)
- Polynomial features
- Log transformations for skewed data
- One-hot encoding for categorical variables

```python
from sklearn.preprocessing import OneHotEncoder
import numpy as np

# Log transform to reduce skew
df['log_income'] = np.log1p(df['income'])

# One-hot encode categorical column
encoder = OneHotEncoder()
encoded = encoder.fit_transform(df[['city']])
```

### Feature Selection Techniques
Keep only the features that matter most — removes noise and reduces overfitting.

| Technique | Description |
|-----------|-------------|
| Filter Methods | Statistical tests (correlation, chi-square) |
| Wrapper Methods | RFE (Recursive Feature Elimination) |
| Embedded Methods | LASSO regularization selects features during training |

```python
from sklearn.feature_selection import SelectKBest, f_classif

selector = SelectKBest(score_func=f_classif, k=5)
X_best = selector.fit_transform(X, y)
```

---

## Key Terms

| Term | Definition |
|------|-----------|
| Imputation | Filling missing values with estimated values |
| Normalization | Scaling features to a [0, 1] range |
| Standardization | Scaling features to mean=0, std=1 |
| One-Hot Encoding | Converting categories into binary columns |
| Overfitting | Model memorizes training data, fails on new data |

---

## Practice Checklist

- [ ] Load a dataset with missing values and clean it
- [ ] Apply StandardScaler and MinMaxScaler and compare results
- [ ] Encode a categorical column using one-hot encoding
- [ ] Create at least one engineered feature
- [ ] Apply SelectKBest to select top features

---

## Notes

> Add your own notes here as you study this topic.
