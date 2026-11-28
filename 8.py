# Recommendation Engine — Part 2

import pandas as pd
import matplotlib.pyplot as plt

# Step 1: Enter your ratings
user_ratings = [
    {"title": "Grand Slam", "rating": 5.6},
    {"title": "Zero", "rating": 7},
    {"title": "Jumanji", "rating": 8.5},
    {"title": "Toy Story", "rating": 4.5},
]

ratings_input = pd.DataFrame(user_ratings)

# Step 2: Match rated movies with their movie IDs
rated_movies = pd.merge(
    ratings_input,
    movies_df[["movieId", "title"]],
    on="title",
    how="inner"
)

if rated_movies.empty:
    raise ValueError("None of the entered movie titles matched movies_df.")

# Step 3: Build the user's genre taste profile
genre_columns = movies_copy.drop(
    columns=["movieId", "title", "genres", "year"],
    errors="ignore"
)

# Join ratings to the genre columns by movieId
rated_genres = rated_movies.merge(
    movies_copy[["movieId"] + genre_columns.columns.tolist()],
    on="movieId",
    how="left"
)

# Multiply each genre indicator by the user's rating
user_profile = (
    rated_genres[genre_columns.columns]
    .multiply(rated_genres["rating"], axis=0)
    .sum()
)

# Step 4: Plot the taste profile
plt.figure(figsize=(10, 5))
plt.bar(user_profile.index, user_profile.values, color="coral")
plt.title("Your Taste Profile")
plt.xlabel("Genre")
plt.ylabel("Weighted Rating")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Step 5: Score all movies based on the taste profile
genre_table = movies_copy.set_index("movieId")[genre_columns.columns]

profile_total = user_profile.sum()

if profile_total == 0:
    raise ValueError("The taste profile has a total weight of zero.")

recommendation_scores = (
    genre_table.mul(user_profile, axis=1).sum(axis=1)
    / profile_total
).sort_values(ascending=False)

# Exclude movies the user has already rated
rated_movie_ids = rated_movies["movieId"].unique()
recommendation_scores = recommendation_scores[
    ~recommendation_scores.index.isin(rated_movie_ids)
]

# Step 6: Get the top 20 recommendations
top20_scores = recommendation_scores.head(20)

recommendation_table = (
    movies_df[movies_df["movieId"].isin(top20_scores.index)]
    .set_index("movieId")
    .loc[top20_scores.index]
    .reset_index()
)

display(recommendation_table)

# Step 7: Plot the top 10 recommendations
top10_scores = recommendation_scores.head(10)

top10_titles = (
    movies_df.set_index("movieId")
    .loc[top10_scores.index, "title"]
)

plt.figure(figsize=(8, 6))
plt.barh(
    top10_titles.iloc[::-1],
    top10_scores.iloc[::-1].values,
    color="mediumseagreen"
)
plt.title("Top 10 Movie Recommendations")
plt.xlabel("Genre Match Score")
plt.tight_layout()
plt.show()
