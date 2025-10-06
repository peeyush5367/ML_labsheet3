# ridge_lasso_regression.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, Lasso
from sklearn.datasets import make_regression

# Create multicollinear dataset
X, y, coef = make_regression(n_samples=100, n_features=10, noise=20, coef=True)
X[:, 1] = X[:, 0] * 0.95  # induce multicollinearity

# Ridge and Lasso
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)

ridge.fit(X, y)
lasso.fit(X, y)

# Coefficient plots
plt.figure(figsize=(10,5))
plt.plot(ridge.coef_, 'o-', label='Ridge Coefficients')
plt.plot(lasso.coef_, 's-', label='Lasso Coefficients')
plt.legend()
plt.xlabel("Feature Index")
plt.ylabel("Coefficient Value")
plt.title("Effect of Regularization on Coefficients")
plt.show()
