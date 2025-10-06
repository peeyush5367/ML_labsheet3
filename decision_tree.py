# decision_tree_pruning.py

import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Load dataset
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train unpruned tree
tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)
print("MSE (unpruned):", mean_squared_error(y_test, y_pred))

# Pruning using max_depth
pruned_tree = DecisionTreeRegressor(max_depth=4, random_state=42)
pruned_tree.fit(X_train, y_train)
y_pred_pruned = pruned_tree.predict(X_test)
print("MSE (pruned, max_depth=4):", mean_squared_error(y_test, y_pred_pruned))

# Cost-complexity pruning
path = tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas, impurities = path.ccp_alphas, path.impurities

trees = []
for ccp_alpha in ccp_alphas:
    dt = DecisionTreeRegressor(random_state=42, ccp_alpha=ccp_alpha)
    dt.fit(X_train, y_train)
    trees.append(dt)

# Plot tree
plt.figure(figsize=(12,8))
plot_tree(pruned_tree, filled=True, feature_names=[f'X{i}' for i in range(X.shape[1])])
plt.show()
