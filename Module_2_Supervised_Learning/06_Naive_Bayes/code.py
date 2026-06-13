"""
Naive Bayes — Full Implementation (all 4 variants)
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB, ComplementNB
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import Pipeline

np.random.seed(42)

# ── 1. Gaussian Naive Bayes ───────────────────────────────────────────────────
print("=== 1. GAUSSIAN NAIVE BAYES ===")
X, y = load_iris(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

gnb = GaussianNB()
gnb.fit(X_tr, y_tr)
y_pred = gnb.predict(X_te)

print(f"  Accuracy: {accuracy_score(y_te, y_pred):.4f}")
print(f"\n  Learned class priors (P(y)):")
for cls, prior in zip(gnb.classes_, gnb.class_prior_):
    print(f"    P(y={cls}) = {prior:.4f}")
print(f"\n  Class means (μ per feature per class):")
for cls, means in zip(gnb.classes_, gnb.theta_):
    print(f"    Class {cls}: {means.round(4)}")
print(f"\n  Class variances (σ² per feature per class):")
for cls, vars_ in zip(gnb.classes_, gnb.var_):
    print(f"    Class {cls}: {vars_.round(4)}")

print(f"\n  Classification Report:\n{classification_report(y_te, y_pred, target_names=['setosa','versicolor','virginica'])}")

# ── 2. Multinomial Naive Bayes (Text) ─────────────────────────────────────────
print("\n=== 2. MULTINOMIAL NAIVE BAYES (TEXT) ===")
texts = [
    "win free money now click here",
    "buy discount medicine online",
    "you have won a prize claim now",
    "limited offer free gift today",
    "let us meet tomorrow at office",
    "project deadline is next week",
    "can we schedule the meeting?",
    "please review the document",
    "the quarterly report is ready",
    "budget approval needed soon"
]
labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]  # 1=spam, 0=ham

for alpha_val in [0.01, 0.1, 1.0, 10.0]:
    pipe = Pipeline([
        ('vec', CountVectorizer()),
        ('clf', MultinomialNB(alpha=alpha_val))
    ])
    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(pipe, texts, labels, cv=3, scoring='accuracy')
    print(f"  alpha={alpha_val:<5}: CV Accuracy={scores.mean():.4f}")

pipe_best = Pipeline([('vec', CountVectorizer()), ('clf', MultinomialNB(alpha=1.0))])
pipe_best.fit(texts, labels)

test_msgs = ["free money win prize", "meet me at office tomorrow"]
for msg in test_msgs:
    pred = pipe_best.predict([msg])[0]
    prob = pipe_best.predict_proba([msg])[0]
    print(f"\n  Message: '{msg}'")
    print(f"  Prediction: {'SPAM' if pred==1 else 'HAM'}")
    print(f"  Probabilities: P(ham)={prob[0]:.4f}, P(spam)={prob[1]:.4f}")

# ── 3. Bernoulli Naive Bayes ──────────────────────────────────────────────────
print("\n=== 3. BERNOULLI NAIVE BAYES ===")
pipe_bern = Pipeline([
    ('vec', CountVectorizer(binary=True)),  # binary=True → presence/absence
    ('clf', BernoulliNB(alpha=1.0))
])
pipe_bern.fit(texts, labels)

for msg in test_msgs:
    pred = pipe_bern.predict([msg])[0]
    prob = pipe_bern.predict_proba([msg])[0]
    print(f"  '{msg}' → {'SPAM' if pred==1 else 'HAM'}, probs={prob.round(4)}")

# ── 4. Complement Naive Bayes ─────────────────────────────────────────────────
print("\n=== 4. COMPLEMENT NAIVE BAYES ===")
pipe_comp = Pipeline([
    ('vec', TfidfVectorizer()),
    ('clf', ComplementNB(alpha=1.0))
])
pipe_comp.fit(texts, labels)

for msg in test_msgs:
    pred = pipe_comp.predict([msg])[0]
    prob = pipe_comp.predict_proba([msg])[0]
    print(f"  '{msg}' → {'SPAM' if pred==1 else 'HAM'}, probs={prob.round(4)}")

# ── 5. Comparison ─────────────────────────────────────────────────────────────
print("\n=== 5. COMPARISON ON IRIS ===")
X_bin = (X > X.mean(axis=0)).astype(float)  # binary version for Bernoulli
for name, model, X_data in [
    ('GaussianNB',     GaussianNB(), X),
    ('BernoulliNB',    BernoulliNB(), X_bin),
]:
    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_data, y, test_size=0.2, random_state=42)
    model.fit(X_tr2, y_tr2)
    acc = accuracy_score(y_te2, model.predict(X_te2))
    print(f"  {name:<16}: Accuracy={acc:.4f}")

# ── 6. Visualize Gaussian Distributions ──────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
colors = ['blue', 'green', 'red']

for feat_idx in range(4):
    ax = axes[feat_idx // 2, feat_idx % 2]
    for cls_idx, (cls, mu, var) in enumerate(zip(gnb.classes_, gnb.theta_, gnb.var_)):
        mu_f = mu[feat_idx]
        std_f = np.sqrt(var[feat_idx])
        x_range = np.linspace(mu_f - 3*std_f, mu_f + 3*std_f, 100)
        pdf = (1/(std_f*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_range - mu_f)/std_f)**2)
        ax.plot(x_range, pdf, color=colors[cls_idx], label=f'Class {cls}', lw=2)
    ax.set_title(f'Gaussian NB — {feature_names[feat_idx]}')
    ax.set_xlabel(feature_names[feat_idx])
    ax.set_ylabel('P(x|class)')
    ax.legend()

plt.tight_layout()
plt.savefig('naive_bayes.png', dpi=100)
plt.show()
print("\nPlot saved.")
