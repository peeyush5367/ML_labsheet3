# hyperparameter_tuning.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import numpy as np

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest Grid Search
rf_param_grid = {'n_estimators':[50,100,200], 'max_depth':[None,5,10]}
rf_grid = GridSearchCV(RandomForestClassifier(), rf_param_grid, cv=5)
rf_grid.fit(X_train, y_train)
print("RF Best Params:", rf_grid.best_params_)
print("RF Accuracy:", accuracy_score(y_test, rf_grid.predict(X_test)))

# SVM Randomized Search
svm_param_dist = {'C':[0.1,1,10], 'kernel':['linear','rbf'], 'gamma':['scale','auto']}
svm_random = RandomizedSearchCV(SVC(), svm_param_dist, cv=5, n_iter=5, random_state=42)
svm_random.fit(X_train, y_train)
print("SVM Best Params:", svm_random.best_params_)
print("SVM Accuracy:", accuracy_score(y_test, svm_random.predict(X_test)))

# Gradient Boosting Grid Search
gb_param_grid = {'n_estimators':[50,100], 'learning_rate':[0.01,0.1], 'max_depth':[3,5]}
gb_grid = GridSearchCV(GradientBoostingClassifier(), gb_param_grid, cv=5)
gb_grid.fit(X_train, y_train)
print("GB Best Params:", gb_grid.best_params_)
print("GB Accuracy:", accuracy_score(y_test, gb_grid.predict(X_test)))
