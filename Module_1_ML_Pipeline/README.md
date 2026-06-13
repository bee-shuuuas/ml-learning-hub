# Module 1: Machine Learning Pipeline

Before training any model, your data must be prepared and your evaluation strategy must be set. This module covers the three essential stages of an ML pipeline.

---

## Why This Module Matters

Even the best algorithm will fail on dirty, unprocessed data. This module is the foundation of every ML project — you cannot skip it.

---

## Topics in This Module

### 1. Data Preprocessing
Cleaning and transforming raw data into a format suitable for ML algorithms.

- Handling missing values
- Encoding categorical variables
- Feature scaling (normalization, standardization)
- Feature extraction and engineering
- Feature selection

### 2. Exploratory Data Analysis (EDA)
Understanding your data before modeling through statistics and visualization.

- Distribution analysis
- Correlation analysis
- Outlier detection
- Time series visualization

### 3. Model Evaluation
Measuring how well your model performs and tuning it for best results.

- Confusion matrix, Precision, Recall, F1-Score
- AUC-ROC Curve
- Cross-validation
- Regularization (L1, L2)
- Hyperparameter tuning

---

## The ML Workflow

```
Raw Data
   ↓
Data Cleaning        ← Remove noise, handle missing values
   ↓
Feature Engineering  ← Create/select the best features
   ↓
EDA                  ← Understand the data visually
   ↓
Train / Test Split   ← Keep test data unseen
   ↓
Train Model          ← Fit algorithm to training data
   ↓
Evaluate Model       ← Measure performance on test data
   ↓
Tune & Repeat        ← Hyperparameter tuning, cross-validation
```

---

## Key Libraries

| Library | Purpose |
|---------|---------|
| `pandas` | Data manipulation and cleaning |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualization |
| `scikit-learn` | Preprocessing, scaling, evaluation |

---

## Subfolders

- [01_Data_Preprocessing](./01_Data_Preprocessing/README.md)
- [02_Exploratory_Data_Analysis](./02_Exploratory_Data_Analysis/README.md)
- [03_Model_Evaluation](./03_Model_Evaluation/README.md)
