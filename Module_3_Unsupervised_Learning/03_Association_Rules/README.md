# 03 - Association Rules

Association Rule Mining discovers **frequent co-occurrences** between items in large datasets. Classic use: "customers who buy bread also buy butter."

---

## Real-World Examples

- Supermarket basket analysis ("People who bought X also bought Y")
- Movie/music recommendations
- Web clickstream analysis
- Medical diagnosis (symptoms that occur together)
- Cross-selling and product placement

---

## Key Metrics

| Metric | Formula | Meaning |
|--------|---------|---------|
| **Support** | P(A ∩ B) | How often A and B appear together |
| **Confidence** | P(B\|A) = P(A ∩ B) / P(A) | Given A, how often does B appear? |
| **Lift** | Confidence / P(B) | Is A → B better than random? |

- **Lift > 1**: Positive association (items co-occur more than expected)
- **Lift = 1**: Independent (no association)
- **Lift < 1**: Negative association

---

## Topics to Study

### Apriori Algorithm
Generates frequent itemsets by iteratively building on smaller frequent sets.

**The Apriori Principle**: If an itemset is frequent, all its subsets must also be frequent.

```
Step 1: Find all items with support ≥ min_support
Step 2: Combine them into pairs, filter by min_support
Step 3: Combine into triples, filter... and so on
Step 4: Generate rules from frequent itemsets
```

```python
# Install: pip install mlxtend
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import pandas as pd

# Sample transactions
transactions = [
    ['bread', 'milk', 'butter'],
    ['bread', 'butter'],
    ['milk', 'eggs'],
    ['bread', 'milk', 'eggs'],
    ['butter', 'eggs'],
    ['bread', 'milk'],
]

# Encode
te = TransactionEncoder()
te_array = te.fit_transform(transactions)
df = pd.DataFrame(te_array, columns=te.columns_)

# Find frequent itemsets
frequent_items = apriori(df, min_support=0.4, use_colnames=True)
print(frequent_items)

# Generate rules
rules = association_rules(frequent_items, metric='lift', min_threshold=1.2)
rules = rules.sort_values('lift', ascending=False)
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])
```

---

### FP-Growth (Frequent Pattern-Growth)
More efficient than Apriori — uses a compact FP-Tree structure and avoids repeated dataset scans.

```python
from mlxtend.frequent_patterns import fpgrowth

frequent_items = fpgrowth(df, min_support=0.4, use_colnames=True)
rules = association_rules(frequent_items, metric='confidence', min_threshold=0.6)
print(rules.sort_values('lift', ascending=False).head(10))
```

**Advantages over Apriori:**
- Much faster on large datasets
- Does not generate candidate itemsets explicitly

---

### ECLAT (Equivalence Class Clustering and bottom-up Lattice Traversal)
Uses vertical data format — stores transaction IDs (TID lists) for each item. Very fast for dense datasets.

```python
# ECLAT is not in scikit-learn; use pyECLAT or implement manually
# pip install pyECLAT
from pyECLAT import ECLAT

eclat = ECLAT(data=transactions, verbose=True)
rule_indices, rule_supports = eclat.fit(min_support=0.4, min_combination=1, max_combination=3)
```

---

## Choosing the Right Algorithm

| Algorithm | Speed | Memory | Best For |
|-----------|-------|--------|---------|
| Apriori | Slow | Low | Small datasets, easy to understand |
| FP-Growth | Fast | Higher | Large datasets (most common choice) |
| ECLAT | Very fast | Medium | Dense datasets with many items |

---

## Interpreting Rules

A rule: `{bread, milk} → {butter}`

| Metric | Value | Interpretation |
|--------|-------|---------------|
| Support = 0.4 | 40% of transactions contain all three | Common pattern |
| Confidence = 0.8 | 80% of bread+milk transactions also have butter | Strong rule |
| Lift = 2.5 | 2.5× more likely than random | Positive association |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Itemset | A set of one or more items |
| Frequent Itemset | Itemset with support ≥ min_support |
| Association Rule | If-then statement: {A} → {B} |
| Antecedent | Left-hand side of the rule (the "if") |
| Consequent | Right-hand side of the rule (the "then") |
| FP-Tree | Compressed tree structure of frequent patterns |

---

## Practice Checklist

- [ ] Run Apriori on a grocery dataset (e.g., Market Basket dataset from Kaggle)
- [ ] Generate rules with min_support=0.01, min_confidence=0.5
- [ ] Filter rules by Lift > 2 and interpret the top 10
- [ ] Run FP-Growth on the same dataset and compare speed
- [ ] Try different support and confidence thresholds and observe tradeoffs
- [ ] Visualize rule counts in a scatter plot (support vs. confidence, size=lift)

---

## Notes

> Add your own notes here as you study this topic.
