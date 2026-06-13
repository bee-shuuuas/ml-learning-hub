# Module 3: Unsupervised Learning

Unsupervised learning finds **hidden structure** in data that has no labels. The algorithm discovers patterns on its own.

---

## When to Use Unsupervised Learning

- You have data but no labels (labeling is expensive or impossible)
- You want to discover natural groupings in your data
- You want to reduce the complexity of your data before supervised learning
- You want to find frequent patterns or associations

---

## Three Main Categories

| Category | Goal | Examples |
|----------|------|---------|
| **Clustering** | Group similar data points together | Customer segmentation |
| **Dimensionality Reduction** | Reduce features while keeping information | Visualize high-dim data |
| **Association Rules** | Find items that frequently occur together | Market basket analysis |

---

## Subfolders

- [01_Clustering](./01_Clustering/README.md)
- [02_Dimensionality_Reduction](./02_Dimensionality_Reduction/README.md)
- [03_Association_Rules](./03_Association_Rules/README.md)

---

## Key Difference from Supervised Learning

| | Supervised | Unsupervised |
|--|-----------|-------------|
| **Labels** | Required | Not needed |
| **Goal** | Predict output | Find structure |
| **Evaluation** | Accuracy, F1, RMSE | Silhouette, Inertia |
| **Feedback** | Clear (right/wrong) | Subjective |
