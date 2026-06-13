# 06 - Naive Bayes

Naive Bayes is a fast, probabilistic classifier based on **Bayes' Theorem**. It's called "naive" because it assumes all features are **independent** of each other — which is rarely true but works surprisingly well in practice, especially for text.

---

## Real-World Examples

- Email spam filtering
- News article categorization (sports, politics, tech)
- Sentiment analysis (positive / negative)
- Medical diagnosis

---

## Core Concept — Bayes' Theorem

```
P(Class | Features) = P(Features | Class) × P(Class)
                      ─────────────────────────────────
                               P(Features)
```

In plain English:
> "What is the probability this email is spam, given the words it contains?"

The model picks the class with the **highest posterior probability**.

---

## The "Naive" Assumption

Naive Bayes assumes each feature is independent:

```
P(x₁, x₂, ..., xₙ | Class) = P(x₁|Class) × P(x₂|Class) × ... × P(xₙ|Class)
```

This makes computation extremely fast even with thousands of features.

---

## Topics to Study

### Gaussian Naive Bayes
For **continuous features** — assumes each feature follows a normal (Gaussian) distribution.

```python
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
print(classification_report(y_test, y_pred))
```

---

### Multinomial Naive Bayes
For **discrete count features** — best for text classification (word counts, TF-IDF).

```python
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

texts = [
    'win free money now', 'call me tomorrow',
    'free prize click here', 'meeting at 3pm',
    'you won a lottery', 'can we talk later'
]
labels = [1, 0, 1, 0, 1, 0]  # 1=spam, 0=not spam

pipeline = Pipeline([
    ('vectorizer', CountVectorizer()),
    ('classifier', MultinomialNB())
])

pipeline.fit(texts, labels)
print(pipeline.predict(['win big free cash']))  # → [1]
print(pipeline.predict(['see you tomorrow']))   # → [0]
```

---

### Bernoulli Naive Bayes
For **binary features** — each feature is present (1) or absent (0). Good for short text documents.

```python
from sklearn.naive_bayes import BernoulliNB

model = BernoulliNB()
model.fit(X_binary_train, y_train)
```

---

### Complement Naive Bayes
An improved version of Multinomial NB for **imbalanced datasets**. It fits one class using data from all OTHER classes.

```python
from sklearn.naive_bayes import ComplementNB

model = ComplementNB()
model.fit(X_train_counts, y_train)
```

---

## Comparison of Naive Bayes Variants

| Variant | Feature Type | Best For |
|---------|-------------|---------|
| GaussianNB | Continuous | Iris, sensors, measurements |
| MultinomialNB | Count / TF-IDF | Document classification |
| BernoulliNB | Binary (0/1) | Short text, binary features |
| ComplementNB | Count | Imbalanced text datasets |

---

## Laplace Smoothing

Handles the **zero-frequency problem** — when a word/feature never appeared in training, its probability would be 0, making the entire prediction 0.

Adding a smoothing parameter `alpha` (usually 1) prevents this:

```
P(word | class) = (count + alpha) / (total + alpha × vocab_size)
```

```python
model = MultinomialNB(alpha=1.0)  # Laplace smoothing
```

---

## Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Extremely fast (training + prediction) | Independence assumption rarely true |
| Works well with very few examples | Bad at capturing feature correlations |
| Handles high dimensions well | Estimated probabilities often unreliable |
| Great for text classification | Cannot learn complex patterns |
| Requires minimal data | Sensitive to feature representation |

---

## Key Terms

| Term | Definition |
|------|-----------|
| Prior Probability | P(Class) — probability of a class before seeing features |
| Likelihood | P(Features \| Class) — how likely these features given this class |
| Posterior | P(Class \| Features) — updated probability after seeing features |
| Laplace Smoothing | Adding a small count to avoid zero probabilities |

---

## Practice Checklist

- [ ] Apply GaussianNB to the Iris dataset
- [ ] Build a text spam classifier using MultinomialNB + CountVectorizer
- [ ] Test BernoulliNB on binary feature data
- [ ] Compare accuracy of all four Naive Bayes variants on the same dataset
- [ ] Experiment with different alpha values for smoothing
- [ ] Try TF-IDF features instead of raw counts in MultinomialNB

---

## Notes

> Add your own notes here as you study this topic.
