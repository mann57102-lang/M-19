# Maximum-margin separating hyperplane

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDClassifier
from sklearn.datasets import make_blobs

# Generate 60 separable points in two groups
features, labels = make_blobs(
    n_samples=60,
    centers=2,
    random_state=42,
    cluster_std=0.70
)

# Train a linear SVM-style classifier
model = SGDClassifier(
    loss="hinge",
    alpha=0.01,
    max_iter=200,
    random_state=42
)
model.fit(features, labels)

# Create a grid to display the decision boundary and margins
x_values = np.linspace(-1, 5, 100)
y_values = np.linspace(-1, 5, 100)
grid_x, grid_y = np.meshgrid(x_values, y_values)

grid_points = np.c_[grid_x.ravel(), grid_y.ravel()]
decision_scores = model.decision_function(grid_points)
decision_grid = decision_scores.reshape(grid_x.shape)

# Draw the margins (-1 and 1) and decision boundary (0)
plt.contour(
    grid_x,
    grid_y,
    decision_grid,
    levels=[-1, 0, 1],
    colors="black",
    linestyles=["dashed", "solid", "dashed"]
)

# Plot the data points
plt.scatter(
    features[:, 0],
    features[:, 1],
    c=labels,
    cmap=plt.cm.Paired,
    edgecolor="black",
    s=30
)

plt.title("Maximum-Margin Separating Hyperplane")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.axis("tight")
plt.show()
