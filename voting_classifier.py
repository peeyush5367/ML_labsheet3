# voting_classifier.py

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# Load dataset
X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Base models
lr = LogisticRegression(solver='liblinear')
dt = DecisionTreeClassifier()
svm = SVC(kernel='linear', probability=True)

# Voting ensemble
ensemble = VotingClassifier(estimators=[('lr', lr), ('dt', dt), ('svm', svm)], voting='soft')
ensemble.fit(X_train, y_train)

# Evaluation
y_pred = ensemble.predict(X_test)
print("Ensemble Accuracy:", accuracy_score(y_test, y_pred))

# Compare individual models
for model in [lr, dt, svm]:
    model.fit(X_train, y_train)
    print(model.__class__.__name__, "Accuracy:", accuracy_score(y_test, model.predict(X_test)))
