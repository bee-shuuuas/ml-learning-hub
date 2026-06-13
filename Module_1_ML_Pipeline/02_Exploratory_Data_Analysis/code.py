"""
Exploratory Data Analysis (EDA) — Full Implementation
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)

# ── 1. Create Dataset ─────────────────────────────────────────────────────────
df = pd.DataFrame({
    'age':    np.random.randint(20, 65, 100),
    'income': np.random.normal(60000, 15000, 100).clip(20000),
    'score':  np.random.randint(40, 100, 100),
    'gender': np.random.choice(['M', 'F'], 100),
    'city':   np.random.choice(['NY', 'LA', 'SF'], 100),
    'churn':  np.random.choice([0, 1], 100, p=[0.7, 0.3])
})

# ── 2. Basic Overview ─────────────────────────────────────────────────────────
print("=== SHAPE ===")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe().round(2))

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

# ── 3. Distribution Analysis ──────────────────────────────────────────────────
print("\n=== DISTRIBUTION STATS ===")
for col in ['age', 'income', 'score']:
    print(f"\n{col}:")
    print(f"  Mean:     {df[col].mean():.2f}")
    print(f"  Median:   {df[col].median():.2f}")
    print(f"  Std Dev:  {df[col].std():.2f}")
    print(f"  Skewness: {df[col].skew():.4f}")
    print(f"  Kurtosis: {df[col].kurtosis():.4f}")

# ── 4. Outlier Detection (IQR method) ────────────────────────────────────────
print("\n=== OUTLIER DETECTION (IQR Method) ===")
for col in ['age', 'income', 'score']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"{col}: Q1={Q1:.1f}, Q3={Q3:.1f}, IQR={IQR:.1f}, "
          f"Bounds=[{lower:.1f}, {upper:.1f}], Outliers={len(outliers)}")

# ── 5. Correlation Analysis ───────────────────────────────────────────────────
print("\n=== CORRELATION MATRIX (numeric columns) ===")
corr_matrix = df[['age', 'income', 'score', 'churn']].corr()
print(corr_matrix.round(4))

# Find highest correlated pairs
print("\n=== TOP CORRELATIONS ===")
corr_pairs = corr_matrix.unstack().sort_values(key=abs, ascending=False)
seen = set()
for (col1, col2), val in corr_pairs.items():
    if col1 != col2 and (col2, col1) not in seen:
        print(f"  {col1} <-> {col2}: r = {val:.4f}")
        seen.add((col1, col2))

# ── 6. Categorical Analysis ───────────────────────────────────────────────────
print("\n=== CATEGORICAL VALUE COUNTS ===")
for col in ['gender', 'city', 'churn']:
    print(f"\n{col}:")
    print(df[col].value_counts())
    print(f"  Value proportions:\n{df[col].value_counts(normalize=True).round(3)}")

# ── 7. Group Analysis ─────────────────────────────────────────────────────────
print("\n=== GROUP ANALYSIS: income by city ===")
print(df.groupby('city')['income'].agg(['mean', 'median', 'std', 'count']).round(2))

print("\n=== CHURN RATE BY GENDER ===")
print(df.groupby('gender')['churn'].mean().round(4))

# ── 8. Visualizations ────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle('EDA — Complete Visual Analysis', fontsize=14, fontweight='bold')

# Histograms
for i, col in enumerate(['age', 'income', 'score']):
    axes[0, i].hist(df[col], bins=20, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0, i].set_title(f'Distribution of {col}')
    axes[0, i].set_xlabel(col)
    axes[0, i].set_ylabel('Frequency')

# Boxplots
for i, col in enumerate(['age', 'income', 'score']):
    axes[1, i].boxplot(df[col], vert=True, patch_artist=True,
                       boxprops=dict(facecolor='lightblue'))
    axes[1, i].set_title(f'Boxplot of {col}')

# Correlation heatmap
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f', ax=axes[2, 0])
axes[2, 0].set_title('Correlation Heatmap')

# Scatter plot
axes[2, 1].scatter(df['age'], df['income'], c=df['churn'],
                   cmap='coolwarm', alpha=0.6)
axes[2, 1].set_xlabel('Age')
axes[2, 1].set_ylabel('Income')
axes[2, 1].set_title('Age vs Income (color=churn)')

# Category bar
df['city'].value_counts().plot(kind='bar', ax=axes[2, 2], color='coral')
axes[2, 2].set_title('City Distribution')
axes[2, 2].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig('eda_analysis.png', dpi=100, bbox_inches='tight')
plt.show()
print("\nPlot saved as eda_analysis.png")

# ── 9. Normality Test ─────────────────────────────────────────────────────────
print("\n=== NORMALITY TEST (Shapiro-Wilk) ===")
for col in ['age', 'income', 'score']:
    stat, p_value = stats.shapiro(df[col])
    result = "NORMAL" if p_value > 0.05 else "NOT NORMAL"
    print(f"  {col}: W={stat:.4f}, p={p_value:.4f} → {result} (α=0.05)")
