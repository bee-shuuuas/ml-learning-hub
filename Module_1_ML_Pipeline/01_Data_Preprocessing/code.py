"""
Data Preprocessing - Full Implementation
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# ── 1. Create sample raw dataset ─────────────────────────────────────────────
np.random.seed(42)
data = {
    'age':    [25, np.nan, 35, 28, np.nan, 45, 22, 38, np.nan, 50],
    'income': [50000, 60000, np.nan, 55000, 72000, 80000, 45000, np.nan, 62000, 90000],
    'gender': ['M', 'F', 'M', 'F', 'M', 'F', 'M', 'F', 'M', np.nan],
    'city':   ['NY', 'LA', 'NY', 'SF', 'LA', 'SF', 'NY', 'LA', 'SF', 'NY'],
    'score':  [70, 85, 90, 60, 88, 95, 55, 78, 82, 91]
}
df = pd.DataFrame(data)
print("=== Original Data ===")
print(df)
print("\nMissing values:\n", df.isnull().sum())

# ── 2. Data Cleaning ──────────────────────────────────────────────────────────
# Fill numeric missing values with mean
num_imputer = SimpleImputer(strategy='mean')
df[['age', 'income']] = num_imputer.fit_transform(df[['age', 'income']])

# Fill categorical missing values with most frequent
cat_imputer = SimpleImputer(strategy='most_frequent')
df[['gender']] = cat_imputer.fit_transform(df[['gender']])

print("\n=== After Imputation ===")
print(df)

# ── 3. Encoding Categorical Variables ────────────────────────────────────────
# Label Encoding for binary category
le = LabelEncoder()
df['gender_encoded'] = le.fit_transform(df['gender'])  # M=1, F=0

# One-Hot Encoding for multi-class category
ohe = pd.get_dummies(df['city'], prefix='city')
df = pd.concat([df.drop('city', axis=1), ohe], axis=1)

print("\n=== After Encoding ===")
print(df)

# ── 4. Feature Scaling ────────────────────────────────────────────────────────
X = df.drop(['score', 'gender'], axis=1)
y = df['score']

# Standardization (Z-score)
std_scaler = StandardScaler()
X_std = std_scaler.fit_transform(X)
print("\n=== Standardized Features (first 3 rows) ===")
print(pd.DataFrame(X_std, columns=X.columns).round(4).head(3))

# Min-Max Normalization
mm_scaler = MinMaxScaler()
X_norm = mm_scaler.fit_transform(X)
print("\n=== Normalized Features (first 3 rows) ===")
print(pd.DataFrame(X_norm, columns=X.columns).round(4).head(3))

# Robust Scaling (resistant to outliers)
rb_scaler = RobustScaler()
X_robust = rb_scaler.fit_transform(X)

# ── 5. Feature Engineering ────────────────────────────────────────────────────
df['age_income_ratio'] = df['age'] / df['income'] * 1000
df['log_income'] = np.log1p(df['income'])

print("\n=== After Feature Engineering ===")
print(df[['age', 'income', 'age_income_ratio', 'log_income']].round(4))

# ── 6. Feature Selection ─────────────────────────────────────────────────────
X_final = X_std  # use standardized
selector = SelectKBest(score_func=f_classif, k=3)
X_selected = selector.fit_transform(X_final, y)
selected_mask = selector.get_support()
selected_features = X.columns[selected_mask].tolist()
print("\n=== Top 3 Features (SelectKBest) ===")
print(selected_features)
print("F-scores:", selector.scores_.round(4))

# ── 7. Full Pipeline ──────────────────────────────────────────────────────────
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('selector', SelectKBest(f_classif, k=3)),
    ('model', LogisticRegression(max_iter=1000))
])
pipeline.fit(X_final, y)
print("\n=== Pipeline trained successfully ===")
print("Pipeline steps:", [step[0] for step in pipeline.steps])
