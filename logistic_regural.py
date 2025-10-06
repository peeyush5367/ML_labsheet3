# logistic_regularization.py

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load data
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# L1 and L2 regularization
for penalty in ['l1', 'l2']:
    model = LogisticRegression(penalty=penalty, solver='liblinear')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Penalty: {penalty}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Number of non-zero coefficients:", sum(model.coef_ != 0))
