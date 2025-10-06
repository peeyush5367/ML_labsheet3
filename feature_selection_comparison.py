# feature_selection_comparison.py

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.feature_selection import RFE
from sklearn.preprocessing import StandardScaler

# Load data
X, y = load_breast_cancer(return_X_y=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Backward elimination using RFE
logreg = LogisticRegression(solver='liblinear')
rfe = RFE(logreg, n_features_to_select=10)
rfe.fit(X_scaled, y)
print("Top features selected by RFE:", rfe.support_)

# Lasso for feature selection
lasso = Lasso(alpha=0.01)
lasso.fit(X_scaled, y)
print("Top features selected by Lasso:", lasso.coef_ != 0)
