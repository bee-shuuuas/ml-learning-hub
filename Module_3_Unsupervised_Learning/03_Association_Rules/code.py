"""
Association Rule Mining — Full Implementation (Apriori, FP-Growth)
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ── Install check ─────────────────────────────────────────────────────────────
try:
    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    MLXTEND_AVAILABLE = True
except ImportError:
    print("mlxtend not installed. Run: pip install mlxtend")
    MLXTEND_AVAILABLE = False

# ── 1. Dataset ────────────────────────────────────────────────────────────────
transactions = [
    ['bread', 'milk', 'butter'],
    ['bread', 'butter'],
    ['milk', 'eggs'],
    ['bread', 'milk', 'eggs'],
    ['butter', 'eggs'],
    ['bread', 'milk'],
    ['bread', 'butter', 'eggs'],
    ['milk', 'butter', 'eggs'],
    ['bread', 'milk', 'butter', 'eggs'],
    ['bread', 'eggs'],
    ['milk', 'butter'],
    ['bread', 'milk', 'butter'],
    ['eggs', 'butter'],
    ['bread', 'eggs', 'milk'],
    ['butter', 'bread'],
]

print(f"Transactions ({len(transactions)} total):")
for i, t in enumerate(transactions):
    print(f"  T{i+1:02d}: {t}")

if MLXTEND_AVAILABLE:
    # ── 2. Encode ─────────────────────────────────────────────────────────────
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    df = pd.DataFrame(te_array, columns=te.columns_)
    print(f"\nOne-hot encoded shape: {df.shape}")
    print(f"Items: {list(te.columns_)}")

    # ── 3. Apriori ────────────────────────────────────────────────────────────
    print("\n=== APRIORI ===")
    for min_sup in [0.3, 0.4, 0.5, 0.6]:
        freq_items = apriori(df, min_support=min_sup, use_colnames=True)
        rules = association_rules(freq_items, metric='confidence', min_threshold=0.5) if len(freq_items) > 0 else pd.DataFrame()
        print(f"  min_support={min_sup}: {len(freq_items)} frequent itemsets, {len(rules)} rules")

    best_freq = apriori(df, min_support=0.3, use_colnames=True)
    best_freq['length'] = best_freq['itemsets'].apply(len)
    print(f"\nFrequent itemsets (min_support=0.3):")
    print(best_freq.sort_values('support', ascending=False).to_string(index=False))

    # Generate association rules
    rules = association_rules(best_freq, metric='lift', min_threshold=1.0)
    rules = rules.sort_values('lift', ascending=False)
    print(f"\nTop Association Rules (sorted by lift):")
    pd.set_option('display.float_format', '{:.3f}'.format)
    print(rules[['antecedents','consequents','support','confidence','lift']].to_string(index=False))

    # ── 4. FP-Growth ──────────────────────────────────────────────────────────
    print("\n=== FP-GROWTH ===")
    for min_sup in [0.3, 0.4, 0.5]:
        freq_fp = fpgrowth(df, min_support=min_sup, use_colnames=True)
        print(f"  min_support={min_sup}: {len(freq_fp)} frequent itemsets")

    # ── 5. Rule Metrics Analysis ──────────────────────────────────────────────
    print("\n=== RULE METRICS ===")
    rules_all = association_rules(best_freq, metric='confidence', min_threshold=0.3)
    print(f"Total rules: {len(rules_all)}")

    print("\nTop 10 by SUPPORT (most common):")
    print(rules_all.sort_values('support', ascending=False).head(10)[
        ['antecedents','consequents','support','confidence','lift']].to_string())

    print("\nTop 10 by LIFT (strongest association):")
    print(rules_all.sort_values('lift', ascending=False).head(10)[
        ['antecedents','consequents','support','confidence','lift']].to_string())

    print("\nTop 10 by CONFIDENCE (most reliable rules):")
    print(rules_all.sort_values('confidence', ascending=False).head(10)[
        ['antecedents','consequents','support','confidence','lift']].to_string())

    # ── 6. Visualization ──────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(rules_all['support'], rules_all['confidence'],
                    c=rules_all['lift'], cmap='YlOrRd', s=50, alpha=0.7)
    plt.colorbar(axes[0].scatter(rules_all['support'], rules_all['confidence'],
                                  c=rules_all['lift'], cmap='YlOrRd'), ax=axes[0])
    axes[0].set_xlabel('Support')
    axes[0].set_ylabel('Confidence')
    axes[0].set_title('Support vs Confidence (color=Lift)')

    # Itemset lengths
    length_counts = best_freq['length'].value_counts().sort_index()
    axes[1].bar(length_counts.index, length_counts.values, color='steelblue')
    axes[1].set_xlabel('Itemset Length')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Frequent Itemsets by Length')
    axes[1].set_xticks(length_counts.index)

    plt.tight_layout()
    plt.savefig('association_rules.png', dpi=100)
    plt.show()
    print("\nPlot saved.")
else:
    print("\nSkipping mlxtend examples — install with: pip install mlxtend")
    print("Showing manual implementation below:")

    # Manual support calculation
    print("\n=== MANUAL SUPPORT CALCULATION ===")
    n_trans = len(transactions)
    all_items = set(item for t in transactions for item in t)
    print(f"\nVocabulary: {sorted(all_items)}")
    print(f"\nItem supports:")
    for item in sorted(all_items):
        count = sum(1 for t in transactions if item in t)
        support = count / n_trans
        print(f"  {item}: {count}/{n_trans} = {support:.3f}")
