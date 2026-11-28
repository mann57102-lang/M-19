# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Upload and read the dataset
uploaded = files.upload()
data = pd.read_csv("insurance_data.csv")

print(data.head())

# Plot age against insurance purchase
plt.scatter(
    data["age"],
    data["bought_insurance"],
    marker="+",
    color="red"
)
plt.xlabel("Age")
plt.ylabel("Bought Insurance (0 = No, 1 = Yes)")
plt.title("Insurance Purchase Based on Age")
plt.show()

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    data[["age"]],
    data["bought_insurance"],
    train_size=0.8,
    random_state=42
)

# Train the Logistic Regression model
classifier = LogisticRegression()
classifier.fit(X_train, y_train)

# Predict test results and probabilities
predictions = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)

print("Predictions:", predictions)
print("Probabilities:\n", probabilities)
print("Model accuracy:", classifier.score(X_test, y_test))

# Display model parameters
print("Coefficient:", classifier.coef_[0][0])
print("Intercept:", classifier.intercept_[0])

# Calculate purchase probability for a given age
def sigmoid(value):
    return 1 / (1 + np.exp(-value))

def purchase_probability(age):
    z = classifier.coef_[0][0] * age + classifier.intercept_[0]
    return sigmoid(z)

# Test ages
for age in [35, 43]:
    probability = purchase_probability(age)
    prediction = int(probability >= 0.5)

    print(
        f"Age {age}: probability = {probability:.3f}, "
        f"prediction = {prediction}"
    )
