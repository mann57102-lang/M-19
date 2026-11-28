# Import dataset and libraries
from sklearn.linear_model import LogisticRegression
from sklearn import datasets
import numpy as np
import matplotlib.pyplot as plt

# Load the Iris dataset
iris_data = datasets.load_iris()

# Use the first two features
features = iris_data.data[:, :2]
labels = iris_data.target

# Create and train the Logistic Regression model
classifier = LogisticRegression(solver="lbfgs", max_iter=200)
classifier.fit(features, labels)

# Define the plotting range
x_min, x_max = features[:, 0].min() - 0.5, features[:, 0].max() + 0.5
y_min, y_max = features[:, 1].min() - 0.5, features[:, 1].max() + 0.5

# Create a mesh grid
step_size = 0.02
grid_x, grid_y = np.meshgrid(
    np.arange(x_min, x_max, step_size),
    np.arange(y_min, y_max, step_size)
)

# Predict the class for each grid point
grid_predictions = classifier.predict(
    np.c_[grid_x.ravel(), grid_y.ravel()]
)
grid_predictions = grid_predictions.reshape(grid_x.shape)

# Plot the decision regions
plt.figure(figsize=(6, 4))
plt.pcolormesh(
    grid_x,
    grid_y,
    grid_predictions,
    cmap=plt.cm.Paired,
    shading="auto"
)

# Plot the original data points
plt.scatter(
    features[:, 0],
    features[:, 1],
    c=labels,
    edgecolors="black",
    cmap=plt.cm.Paired
)

plt.xlabel("Sepal length")
plt.ylabel("Sepal width")
plt.title("Logistic Regression Decision Boundaries")

# Clean up the axes
plt.xlim(grid_x.min(), grid_x.max())
plt.ylim(grid_y.min(), grid_y.max())
plt.xticks([])
plt.yticks([])

plt.show()

# Display model accuracy on the training data
print("Training accuracy:", classifier.score(features, labels))
