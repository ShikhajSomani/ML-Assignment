# Importing Libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# LDA Class Implementation
class LDA:
    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X, y):
        n_features = X.shape[1]
        self.classes = np.unique(y)

        mean_overall = np.mean(X, axis=0)

        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))

        self.class_means = {}

        for c in self.classes:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            self.class_means[c] = mean_c

            # Within-class scatter
            S_W += (X_c - mean_c).T @ (X_c - mean_c)

            # Between-class scatter
            n_c = X_c.shape[0]
            mean_diff = (mean_c - mean_overall).reshape(n_features, 1)
            S_B += n_c * (mean_diff @ mean_diff.T)

        # Regularization
        S_W += 1e-6 * np.eye(n_features)

        # Solve eigenvalue problem
        A = np.linalg.inv(S_W) @ S_B
        eigenvalues, eigenvectors = np.linalg.eig(A)

        idxs = np.argsort(abs(eigenvalues))[::-1]
        self.linear_discriminants = eigenvectors[:, idxs[:self.n_components]]

        # Project class means
        self.projected_means = {
            c: self.class_means[c] @ self.linear_discriminants
            for c in self.classes
        }

    def transform(self, X):
        return X @ self.linear_discriminants

    def predict(self, X):
        X_proj = self.transform(X)
        y_pred = []

        for x in X_proj:
            distances = [
                np.linalg.norm(x - self.projected_means[c])
                for c in self.classes
            ]
            y_pred.append(self.classes[np.argmin(distances)])

        return np.array(y_pred)

# Loading the Iris Dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Training the model
lda = LDA(n_components=2)
lda.fit(X_train, y_train)

X_train_lda = lda.transform(X_train)
X_test_lda = lda.transform(X_test)

# Performance Metrics
y_pred = lda.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

# Comparison Before vs After LDA
plt.figure(figsize=(14,6))

colors = ['red', 'green', 'blue']

# BEFORE LDA
plt.subplot(1,2,1)
for color, i, target_name in zip(colors, [0,1,2], target_names):
    plt.scatter(X[y == i, 0], X[y == i, 1],
                color=color,
                label=target_name,
                alpha=0.8)

plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Before LDA (Original Data)")
plt.legend()

# AFTER LDA
plt.subplot(1,2,2)
for color, i, target_name in zip(colors, [0,1,2], target_names):
    plt.scatter(X_train_lda[y_train == i, 0],
                X_train_lda[y_train == i, 1],
                color=color,
                label=target_name,
                alpha=0.8)

plt.xlabel("LD1")
plt.ylabel("LD2")
plt.title("After LDA (Projected Data)")
plt.legend()

plt.tight_layout()
plt.show()

# Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=target_names,
            yticklabels=target_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()