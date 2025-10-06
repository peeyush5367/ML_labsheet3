# bagging_boosting_comparison.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Base learners
base_learners = [
    DecisionTreeClassifier(),
    KNeighborsClassifier(),
    LogisticRegression(max_iter=1000)
]

# Bagging
for learner in base_learners:
    bag = BaggingClassifier(base_estimator=learner, n_estimators=50, random_state=42)
    bag.fit(X_train, y_train)
    y_pred = bag.predict(X_test)
    print(f"Bagging ({learner.__class__.__name__}) Accuracy:", accuracy_score(y_test, y_pred))

# Boosting
for learner in base_learners:
    boost = AdaBoostClassifier(base_estimator=learner, n_estimators=50, random_state=42)
    boost.fit(X_train, y_train)
    y_pred = boost.predict(X_test)
    print(f"Boosting ({learner.__class__.__name__}) Accuracy:", accuracy_score(y_test, y_pred))
