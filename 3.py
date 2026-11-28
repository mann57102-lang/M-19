# Step 1: Import packages, functions, and classes
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# Step 2: Get data
features = np.arange(12).reshape(-1, 1)
labels = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1])

# Step 3: Create a model and train it
classifier = LogisticRegression(
    solver="liblinear",
    C=10.0,
    random_state=42
)
classifier.fit(features, labels)

# Step 4: Evaluate the model
probabilities = classifier.predict_proba(features)
predictions = classifier.predict(features)
accuracy = classifier.score(features, labels)
conf_matrix = confusion_matrix(labels, predictions)
report = classification_report(labels, predictions)

print("features:", features, sep="\n")
print("labels:", labels, sep="\n", end="\n\n")

print("intercept:", classifier.intercept_)
print("coefficients:", classifier.coef_, end="\n\n")

print("predicted probabilities:", probabilities, sep="\n", end="\n\n")
print("predicted classes:", predictions, end="\n\n")

print("accuracy:", accuracy)
print("confusion matrix:\n", conf_matrix)
print("classification report:\n", report)
