# kfold_cross_validation.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
import numpy as np
import matplotlib.pyplot as plt

# Load dataset
X, y = load_breast_cancer(return_X_y=True)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "SVM": SVC(kernel='linear')
}

# k-Fold CV
cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    cv_results[name] = scores
    print(f"{name} CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")

# Visualize variation
plt.boxplot(cv_results.values(), labels=cv_results.keys())
plt.ylabel("Accuracy")
plt.title("5-Fold CV Comparison")
plt.show()
