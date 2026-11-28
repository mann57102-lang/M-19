# 1. Import Libraries
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl

from sklearn.datasets import load_wine


# 2. Load the Wine Dataset
dataset = load_wine()


# 3. Set Plot Style
sns.set_style('dark')

mpl.rcParams.update({
    "figure.figsize": (8, 6),
    "axes.titlepad": 22.0
})


# 4. Display Target Variables
print("Target variables:", dataset['target_names'])


# 5. Find Unique Target Values and Their Counts
(unique, counts) = np.unique(
    dataset['target'],
    return_counts=True
)

print("Unique values of the target variable:", unique)

print("Counts of the target variable:", counts)


# 6. Visualize Target Variable Counts
sns.barplot(
    x=dataset['target_names'],
    y=counts
)

plt.title("Target Variable Counts in Wine Dataset")

plt.xlabel("Wine Categories")
plt.ylabel("Number of Samples")

plt.show()
