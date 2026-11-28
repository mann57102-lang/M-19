from sklearn.datasets import make_classification
from matplotlib import pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import numpy as np

# Generate a dataset for Logistic Regression
features, target = make_classification(
    n_samples=120,
    n_features=1,
    n_classes=2,
    n_clusters_per_class=1,
    flip_y=0.02,
    n_informative=1,
    n_redundant=0,
    n_repeated=0,
    random_state=42
)

# Create a scatter plot
plt.scatter(features[:, 0], target, c=target, cmap="rainbow")
plt.title("Scatter Plot for Logistic Regression")
plt.xlabel("Feature")
plt.ylabel("Class")
plt.show()

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.25,
    random_state=42,
    stratify=target
)

# Create and train the Logistic Regression model
classifier = LogisticRegression()
classifier.fit(X_train, y_train)

# Display the coefficient and intercept
print("Coefficient:", classifier.coef_)
print("Intercept:", classifier.intercept_)

# Predict using the test dataset
predictions = classifier.predict(X_test)
print("Predictions:", predictions)

# Evaluate the model
print("Accuracy:", classifier.score(X_test, y_test))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
