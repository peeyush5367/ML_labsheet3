# svm_multiclass.py

from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# Load dataset
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# One-vs-One
ovo = SVC(decision_function_shape='ovo')
ovo.fit(X_train, y_train)
y_pred_ovo = ovo.predict(X_test)
print("=== One-vs-One ===")
print(confusion_matrix(y_test, y_pred_ovo))
print(classification_report(y_test, y_pred_ovo))

# One-vs-Rest
ovr = SVC(decision_function_shape='ovr')
ovr.fit(X_train, y_train)
y_pred_ovr = ovr.predict(X_test)
print("=== One-vs-Rest ===")
print(confusion_matrix(y_test, y_pred_ovr))
print(classification_report(y_test, y_pred_ovr))
