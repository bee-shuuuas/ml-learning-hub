"""
Naive Bayes — Complete Step-by-Step Mathematical Walkthrough
Bayes theorem applied numerically, every probability computed explicitly.
"""
import numpy as np

print("=" * 70)
print("NAIVE BAYES — FULL MATHEMATICAL WALKTHROUGH")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: BAYES' THEOREM
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 1: BAYES' THEOREM")
print("-" * 50)
print("\nSymbolic Formula:")
print("  P(Class|Features) = P(Features|Class) × P(Class) / P(Features)")
print("  Posterior = Likelihood × Prior / Evidence")
print("\nIn classification, we compare posteriors for each class:")
print("  Predict class C* = argmax_C [ P(x|C) × P(C) ]")
print("  (P(x) is constant across classes, so we can drop it)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: MULTINOMIAL NAIVE BAYES — MANUAL
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 2: MULTINOMIAL NAIVE BAYES (TEXT) — MANUAL")
print("-" * 50)

# Training corpus
train = [
    ("spam", ["free", "money", "click", "win", "free"]),
    ("spam", ["prize", "free", "offer", "win"]),
    ("spam", ["click", "link", "earn", "money"]),
    ("ham",  ["meeting", "tomorrow", "office"]),
    ("ham",  ["report", "deadline", "submit"]),
    ("ham",  ["schedule", "call", "discuss"]),
]

# Count documents per class
n_spam = sum(1 for lbl, _ in train if lbl == "spam")
n_ham  = sum(1 for lbl, _ in train if lbl == "ham")
n_total = len(train)

print(f"\nTraining data: {n_total} documents")
print(f"  Spam: {n_spam}")
print(f"  Ham:  {n_ham}")

print(f"\nStep 1 — Prior Probabilities P(Class):")
P_spam = n_spam / n_total
P_ham  = n_ham  / n_total
print(f"  P(spam) = {n_spam}/{n_total} = {P_spam:.4f}")
print(f"  P(ham)  = {n_ham}/{n_total}  = {P_ham:.4f}")

# Build vocabulary
vocab = set()
for _, words in train:
    vocab.update(words)
vocab = sorted(vocab)
V = len(vocab)

# Count word occurrences per class
spam_words = [w for lbl, words in train if lbl=="spam" for w in words]
ham_words  = [w for lbl, words in train if lbl=="ham"  for w in words]

spam_total = len(spam_words)
ham_total  = len(ham_words)

spam_counts = {w: spam_words.count(w) for w in vocab}
ham_counts  = {w: ham_words.count(w)  for w in vocab}

alpha = 1  # Laplace smoothing

print(f"\nStep 2 — Vocabulary (V={V}): {vocab}")
print(f"\nWord counts in SPAM: {spam_counts}")
print(f"Word counts in HAM:  {ham_counts}")
print(f"\nTotal words in SPAM: {spam_total}")
print(f"Total words in HAM:  {ham_total}")

print(f"\nStep 3 — Compute P(word|class) WITH Laplace smoothing (α={alpha}):")
print(f"  Formula: P(word|class) = (count(word in class) + α) / (total_words_in_class + α×V)")

P_word_spam = {w: (spam_counts[w] + alpha) / (spam_total + alpha * V) for w in vocab}
P_word_ham  = {w: (ham_counts[w]  + alpha) / (ham_total  + alpha * V) for w in vocab}

print(f"\n  {'word':<12} {'spam_count':<12} {'P(w|spam)':<14} {'ham_count':<12} {'P(w|ham)':<12}")
print(f"  {'-'*64}")
for w in vocab:
    spam_num = spam_counts[w] + alpha
    spam_den = spam_total + alpha * V
    ham_num  = ham_counts[w]  + alpha
    ham_den  = ham_total  + alpha * V
    p_s = P_word_spam[w]
    p_h = P_word_ham[w]
    print(f"  {w:<12} ({spam_counts[w]}+{alpha})/{spam_den}={p_s:<14.4f} ({ham_counts[w]}+{alpha})/{ham_den}={p_h:<12.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: PREDICTION WITH LOG-PROBABILITIES
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 3: PREDICTION — LOG PROBABILITIES")
print("-" * 50)
print("\nWhy log? Products of small probabilities can underflow to 0.")
print("  log(P(x|C)×P(C)) = log(P(C)) + Σᵢ log(P(xᵢ|C))")

query = ["free", "win", "meeting"]
print(f"\nQuery document: {query}")
print(f"\nComputing log-posterior for each class:")

for cls_name, P_cls, P_word_cls in [("SPAM", P_spam, P_word_spam),
                                      ("HAM",  P_ham,  P_word_ham)]:
    print(f"\n  Class = {cls_name}:")
    log_prob = np.log(P_cls)
    print(f"    log P({cls_name}) = log({P_cls:.4f}) = {log_prob:.4f}")

    for word in query:
        if word in P_word_cls:
            p = P_word_cls[word]
            lp = np.log(p)
        else:
            p = alpha / (spam_total + alpha * V)
            lp = np.log(p)
        print(f"    log P('{word}'|{cls_name}) = log({p:.6f}) = {lp:.6f}")
        log_prob += lp

    print(f"    Total log-posterior = {log_prob:.6f}")

# Final classification
log_spam = np.log(P_spam) + sum(np.log(P_word_spam.get(w, alpha/(spam_total+alpha*V))) for w in query)
log_ham  = np.log(P_ham)  + sum(np.log(P_word_ham.get(w,  alpha/(ham_total +alpha*V))) for w in query)

print(f"\nFinal log-posteriors:")
print(f"  log P(spam|doc) = {log_spam:.6f}")
print(f"  log P(ham |doc) = {log_ham:.6f}")
print(f"\n  Decision: Predict {'SPAM' if log_spam > log_ham else 'HAM'} (higher log-posterior wins)")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: GAUSSIAN NAIVE BAYES
# ─────────────────────────────────────────────────────────────────────────────
print("\n>>> SECTION 4: GAUSSIAN NAIVE BAYES")
print("-" * 50)
print("\nSymbolic Formula:")
print("  P(xᵢ|class) = (1/√(2πσ²)) × exp(-(xᵢ-μ)² / (2σ²))")
print("  Assumes each feature follows a Gaussian distribution per class")

# Simple example: 1 feature, 2 classes
class_data = {
    'A': np.array([2.5, 3.0, 2.8, 3.2, 2.7]),
    'B': np.array([5.5, 6.0, 5.8, 6.2, 5.7])
}

print(f"\nTraining data (1 feature):")
for cls, vals in class_data.items():
    print(f"  Class {cls}: {list(vals)}")

stats = {}
for cls, vals in class_data.items():
    mu = np.mean(vals)
    var = np.var(vals)
    std = np.sqrt(var)
    stats[cls] = {'mu': mu, 'var': var, 'std': std, 'n': len(vals)}

    print(f"\n  Class {cls} statistics:")
    print(f"    μ = ({' + '.join([str(v) for v in vals])}) / {len(vals)}")
    print(f"    μ = {sum(vals):.1f} / {len(vals)}")
    print(f"    μ = {mu:.4f}")
    devs = vals - mu
    sq_devs = devs ** 2
    print(f"    σ² = ({' + '.join([f'({v}-{mu:.2f})²' for v in vals])}) / {len(vals)}")
    print(f"    σ² = ({' + '.join([f'{s:.4f}' for s in sq_devs])}) / {len(vals)}")
    print(f"    σ² = {sum(sq_devs):.4f} / {len(vals)} = {var:.4f}")
    print(f"    σ  = {std:.4f}")

# Predict for new point x=4.0
x_new = 4.0
P_A = len(class_data['A']) / sum(len(v) for v in class_data.values())
P_B = len(class_data['B']) / sum(len(v) for v in class_data.values())

print(f"\nClassifying x_new = {x_new}:")
print(f"  P(A) = {P_A:.4f}")
print(f"  P(B) = {P_B:.4f}")

for cls in ['A', 'B']:
    mu  = stats[cls]['mu']
    var = stats[cls]['var']
    std = stats[cls]['std']
    coef = 1 / (std * np.sqrt(2 * np.pi))
    exp_arg = -0.5 * ((x_new - mu) / std) ** 2
    likelihood = coef * np.exp(exp_arg)
    P_cls = P_A if cls == 'A' else P_B
    posterior = likelihood * P_cls

    print(f"\n  P(x={x_new}|class={cls}):")
    print(f"    μ={mu:.4f}, σ={std:.4f}, σ²={var:.4f}")
    print(f"    = 1/(√(2π)×{std:.4f}) × exp(-(({x_new}-{mu:.4f})²)/(2×{var:.4f}))")
    print(f"    = {coef:.6f} × exp({exp_arg:.6f})")
    print(f"    = {coef:.6f} × {np.exp(exp_arg):.6f}")
    print(f"    = {likelihood:.6f}")
    print(f"    Posterior ∝ {likelihood:.6f} × {P_cls:.4f} = {posterior:.6f}")

print("\n" + "=" * 70)
print("ALL NAIVE BAYES MATH COMPLETE")
print("=" * 70)
