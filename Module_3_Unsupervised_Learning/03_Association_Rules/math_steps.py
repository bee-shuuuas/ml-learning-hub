"""
Association Rules — Complete Step-by-Step Mathematical Walkthrough
Support, confidence, lift computed manually for every itemset and rule.
"""
import numpy as np
from itertools import combinations

print("=" * 70)
print("ASSOCIATION RULES — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────────────────────
transactions = [
    {'bread', 'milk', 'butter'},
    {'bread', 'butter'},
    {'milk', 'eggs'},
    {'bread', 'milk', 'eggs'},
    {'butter', 'eggs'},
    {'bread', 'milk'},
    {'bread', 'butter', 'eggs'},
    {'milk', 'butter', 'eggs'},
    {'bread', 'milk', 'butter', 'eggs'},
    {'bread', 'eggs'},
]
N = len(transactions)
all_items = sorted(set(item for t in transactions for item in t))

print(f"\nTransactions (N={N}):")
for i, t in enumerate(transactions):
    print(f"  T{i+1}: {sorted(t)}")

print(f"\nItems: {all_items}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: SUPPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: SUPPORT")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Support(A) = P(A) = |{T : A ⊆ T}| / N")
print("  = (# transactions containing itemset A) / (total transactions)")

def support(itemset, transactions, N):
    count = sum(1 for t in transactions if itemset.issubset(t))
    return count, count / N

print(f"\nSingle item supports:")
for item in all_items:
    count, sup = support({item}, transactions, N)
    print(f"  Support({{{item}}}) = {count}/{N} = {sup:.4f}")

print(f"\nPair item supports:")
for pair in combinations(all_items, 2):
    itemset = set(pair)
    count, sup = support(itemset, transactions, N)
    if sup > 0:
        print(f"  Support({{{', '.join(sorted(pair))}}}) = {count}/{N} = {sup:.4f}")

print(f"\nTriple item supports:")
for triple in combinations(all_items, 3):
    itemset = set(triple)
    count, sup = support(itemset, transactions, N)
    if sup > 0:
        print(f"  Support({{{', '.join(sorted(triple))}}}) = {count}/{N} = {sup:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: CONFIDENCE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: CONFIDENCE")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Confidence(A → B) = P(A ∪ B) / P(A) = Support(A ∪ B) / Support(A)")
print("  Meaning: Given A in a transaction, what fraction also contain B?")

rules_to_check = [
    ({'bread'}, {'milk'}),
    ({'milk'}, {'bread'}),
    ({'bread'}, {'butter'}),
    ({'eggs'}, {'milk'}),
    ({'bread', 'milk'}, {'butter'}),
    ({'butter'}, {'bread', 'milk'}),
]

print(f"\nConfidence calculations:")
for A, B in rules_to_check:
    AB = A | B
    count_A,  sup_A  = support(A,  transactions, N)
    count_AB, sup_AB = support(AB, transactions, N)
    conf = sup_AB / sup_A if sup_A > 0 else 0

    A_str  = ', '.join(sorted(A))
    B_str  = ', '.join(sorted(B))
    AB_str = ', '.join(sorted(AB))

    print(f"\n  Rule: {{{A_str}}} → {{{B_str}}}")
    print(f"    Support({{{AB_str}}}) = {count_AB}/{N} = {sup_AB:.4f}")
    print(f"    Support({{{A_str}}})  = {count_A}/{N} = {sup_A:.4f}")
    print(f"    Confidence = {sup_AB:.4f} / {sup_A:.4f} = {conf:.4f}")
    print(f"    Interpretation: In {conf*100:.1f}% of transactions containing {{{A_str}}},")
    print(f"                    we also find {{{B_str}}}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: LIFT
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: LIFT")
print("-" * 50)
print("\nSymbolic Formula:")
print("  Lift(A → B) = Confidence(A → B) / Support(B)")
print("             = P(A ∪ B) / (P(A) × P(B))")
print("\nInterpretation:")
print("  Lift > 1: A and B appear together MORE than random → positive association")
print("  Lift = 1: Independent (no association)")
print("  Lift < 1: A and B appear together LESS than random → negative association")

print(f"\nLift calculations:")
for A, B in rules_to_check:
    AB = A | B
    _, sup_A  = support(A,  transactions, N)
    _, sup_B  = support(B,  transactions, N)
    _, sup_AB = support(AB, transactions, N)
    conf = sup_AB / sup_A if sup_A > 0 else 0
    lift = conf / sup_B if sup_B > 0 else 0

    A_str = ', '.join(sorted(A))
    B_str = ', '.join(sorted(B))

    print(f"\n  Rule: {{{A_str}}} → {{{B_str}}}")
    print(f"    Confidence({{{A_str}}} → {{{B_str}}}) = {conf:.4f}")
    print(f"    Support({{{B_str}}})               = {sup_B:.4f}")
    print(f"    Lift = {conf:.4f} / {sup_B:.4f} = {lift:.4f}")
    if lift > 1.0:
        print(f"    → Lift={lift:.4f} > 1: POSITIVE association ✓")
    elif abs(lift - 1.0) < 0.05:
        print(f"    → Lift={lift:.4f} ≈ 1: INDEPENDENT")
    else:
        print(f"    → Lift={lift:.4f} < 1: NEGATIVE association")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: APRIORI ALGORITHM TRACE
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: APRIORI ALGORITHM — STEP BY STEP TRACE")
print("-" * 50)
print("\nApriori Principle: If an itemset is frequent, ALL subsets must be frequent")
print("                   If an itemset is infrequent, NONE of its supersets can be frequent")

min_support = 0.4
print(f"\nmin_support = {min_support} (= {int(min_support*N)} transactions)")

# C1 — candidate 1-itemsets
print(f"\n{'='*40}")
print(f"PASS 1 — Generate and prune 1-itemsets:")
L1 = {}
for item in all_items:
    count, sup = support({item}, transactions, N)
    status = "FREQUENT" if sup >= min_support else "pruned"
    print(f"  {{{item}}}: support={count}/{N}={sup:.4f} → {status}")
    if sup >= min_support:
        L1[frozenset({item})] = sup

print(f"\nL1 (frequent 1-itemsets): {[set(k) for k in L1.keys()]}")

# C2 — generate 2-itemset candidates from L1
print(f"\n{'='*40}")
print(f"PASS 2 — Generate 2-itemset candidates from L1:")
L1_items = list(L1.keys())
candidates_2 = []
for i in range(len(L1_items)):
    for j in range(i+1, len(L1_items)):
        cand = L1_items[i] | L1_items[j]
        if len(cand) == 2:
            candidates_2.append(cand)

L2 = {}
for cand in candidates_2:
    count, sup = support(cand, transactions, N)
    status = "FREQUENT" if sup >= min_support else "pruned"
    print(f"  {set(cand)}: support={count}/{N}={sup:.4f} → {status}")
    if sup >= min_support:
        L2[cand] = sup

print(f"\nL2 (frequent 2-itemsets): {[set(k) for k in L2.keys()]}")

# C3 — generate 3-itemset candidates from L2
print(f"\n{'='*40}")
print(f"PASS 3 — Generate 3-itemset candidates from L2:")
L2_list = list(L2.keys())
L3 = {}
for i in range(len(L2_list)):
    for j in range(i+1, len(L2_list)):
        cand = L2_list[i] | L2_list[j]
        if len(cand) == 3:
            # Check all 2-subsets are in L2
            subsets_ok = all(
                frozenset(s) in L2
                for s in combinations(cand, 2)
            )
            count, sup = support(cand, transactions, N)
            if subsets_ok:
                status = "FREQUENT" if sup >= min_support else "pruned"
                print(f"  {set(cand)}: all 2-subsets frequent={subsets_ok}, support={count}/{N}={sup:.4f} → {status}")
                if sup >= min_support:
                    L3[cand] = sup
            else:
                print(f"  {set(cand)}: pruned by Apriori principle (subset not frequent)")

print(f"\nL3 (frequent 3-itemsets): {[set(k) for k in L3.keys()]}")

# Summary
all_frequent = {**L1, **L2, **L3}
print(f"\nTotal frequent itemsets found: {len(all_frequent)}")
print(f"\nAll frequent itemsets:")
for iset, sup in sorted(all_frequent.items(), key=lambda x: -x[1]):
    print(f"  {set(iset)}: support={sup:.4f}")

print("\n" + "=" * 70)
print("ALL ASSOCIATION RULES MATH COMPLETE")
print("=" * 70)
