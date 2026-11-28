# Recommendation Engine — Part 1

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt

# Step 2: Upload ratings data
from google.colab import files

print("Upload ratings.csv")
ratings_upload = files.upload()
ratings_file = next(iter(ratings_upload))

ratings_data = pd.read_csv(ratings_file)
display(ratings_data.head())

# Step 3: Upload movies data
print("Upload movies.csv")
movies_upload = files.upload()
movies_file = next(iter(movies_upload))

movies_data = pd.read_csv(movies_file)
display(movies_data.head())

# Step 4: Clean movie titles and extract release year
movies_data["year"] = movies_data["title"].str.extract(
    r"\((\d{4})\)",
    expand=False
)

movies_data["title"] = (
    movies_data["title"]
    .str.replace(r"\s*\(\d{4}\)\s*", "", regex=True)
    .str.strip()
)

display(movies_data.head())

# Step 5: One-hot encode movie genres
movies_data["genres"] = movies_data["genres"].str.split("|")

genre_encoded = movies_data.copy()

genre_dummies = movies_data["genres"].explode().str.get_dummies()
genre_dummies = genre_dummies.groupby(level=0).sum()

movies_encoded = pd.concat(
    [genre_encoded.drop(columns=["genres"]), genre_dummies],
    axis=1
)

display(movies_encoded.head())

# Step 6: Remove timestamp column if it exists
ratings_data = ratings_data.drop(columns=["timestamp"], errors="ignore")
display(ratings_data.head())

# Step 7: Count movies in each genre
genre_columns = movies_encoded.drop(
    columns=["movieId", "title", "year"],
    errors="ignore"
)

genre_counts = genre_columns.sum().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
plt.bar(genre_counts.index, genre_counts.values, color="steelblue")
plt.title("Number of Movies per Genre")
plt.xlabel("Genre")
plt.ylabel("Number of Movies")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()
