# 02 - Exploratory Data Analysis (EDA)

EDA is the process of visually and statistically exploring your dataset to understand its structure, patterns, and anomalies — before building any model.

---

## Why EDA?

- Understand what your data actually contains
- Spot problems early (missing data, outliers, class imbalance)
- Choose the right algorithm and features
- Avoid building a model on misunderstood data

---

## Topics to Study

### Exploratory Data Analysis (Concepts)
- Summary statistics: mean, median, mode, standard deviation, skewness, kurtosis
- Distributions: normal, skewed, bimodal
- Correlations between features
- Class balance for classification problems

### EDA in Python

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data.csv')

# Basic overview
print(df.shape)          # rows, columns
print(df.dtypes)         # data types
print(df.describe())     # stats summary
print(df.isnull().sum()) # missing values

# Distribution of a feature
df['age'].hist(bins=30)
plt.title('Age Distribution')
plt.show()

# Correlation heatmap
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

# Count of categories
sns.countplot(x='target', data=df)
plt.show()
```

### Advanced EDA
- Pairplots to visualize feature relationships
- Box plots for outlier visualization
- Violin plots for distribution comparison
- Pivot tables and group-by analysis

```python
# Pairplot
sns.pairplot(df, hue='target')
plt.show()

# Boxplot for outliers
sns.boxplot(x='target', y='income', data=df)
plt.show()
```

### Time Series Data Visualization
- Line plots for trends over time
- Rolling averages for smoothing
- Seasonal decomposition

```python
import pandas as pd
import matplotlib.pyplot as plt

df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Plot time series
df['sales'].plot(figsize=(12, 4), title='Sales Over Time')
plt.show()

# Rolling average
df['sales'].rolling(window=7).mean().plot()
plt.title('7-Day Rolling Average')
plt.show()
```

---

## Common EDA Visualizations

| Plot Type | Purpose |
|-----------|---------|
| Histogram | Distribution of a single variable |
| Box Plot | Spread and outliers |
| Scatter Plot | Relationship between two variables |
| Heatmap | Correlation between all features |
| Bar Chart | Category counts or comparisons |
| Line Plot | Trends over time |
| Pairplot | All feature combinations at once |

---

## Key Questions During EDA

1. How many rows and columns?
2. What are the data types?
3. Are there missing values? How many?
4. What is the distribution of each feature?
5. Are there outliers?
6. Are any features strongly correlated?
7. Is the target variable balanced or imbalanced?

---

## Practice Checklist

- [ ] Load a dataset and print shape, dtypes, describe()
- [ ] Find and visualize missing values
- [ ] Plot histograms for all numeric features
- [ ] Build a correlation heatmap
- [ ] Identify at least 2 outliers using boxplots
- [ ] If classification: check class balance

---

## Notes

> Add your own notes here as you study this topic.
