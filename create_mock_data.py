import os
import pandas as pd
import numpy as np
import random
import itertools

data_dir = os.path.join("data", "ml-latest-small")
os.makedirs(data_dir, exist_ok=True)

print("Generating 2500+ movies data...")

# 1. Generate 2500 movies
adjectives = [
    "Dark", "Lost", "Final", "First", "Red", "Blue", "Golden", "Silent", "Hidden", "Secret",
    "Broken", "Magic", "Beautiful", "Wild", "Dead", "Crazy", "Happy", "Sad", "Lethal", "Good",
    "Bad", "Ugly", "Last", "Future", "Past", "Brave", "Cowardly", "Fierce", "Gentle", "Rough",
    "Smooth", "Loud", "Quiet", "Bright", "Dim", "Shiny", "Dull", "Sharp", "Blunt", "Hot",
    "Cold", "Warm", "Cool", "Sweet", "Bitter", "Sour", "Salty", "Spicy", "Bland", "Tasty"
]
nouns = [
    "Knight", "City", "Star", "Dream", "Journey", "Warrior", "Shadow", "King", "Queen", "Empire",
    "World", "Heart", "Soul", "Man", "Woman", "Boy", "Girl", "House", "Day", "Night",
    "Dawn", "Dusk", "Sun", "Moon", "Earth", "Mars", "Venus", "Jupiter", "Saturn", "Uranus",
    "Neptune", "Pluto", "Comet", "Asteroid", "Meteor", "Galaxy", "Universe", "Space", "Time", "Dimension",
    "Portal", "Gate", "Door", "Window", "Wall", "Floor", "Ceiling", "Roof", "House", "Home"
]

genres_list = [
    "Action", "Adventure", "Animation", "Children", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
    "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"
]

movies = []
movie_id = 1
for adj, noun in itertools.product(adjectives, nouns):
    year = random.randint(1970, 2023)
    title = f"The {adj} {noun} ({year})"
    
    # Pick 1 to 3 random genres
    num_genres = random.randint(1, 3)
    genres = "|".join(random.sample(genres_list, num_genres))
    
    movies.append((movie_id, title, genres))
    movie_id += 1

df_movies = pd.DataFrame(movies, columns=["movieId", "title", "genres"])
df_movies.to_csv(os.path.join(data_dir, "movies.csv"), index=False)
print(f"Created {len(df_movies)} movies.")

# 2. Generate 25,000 ratings
print("Generating 25,000 ratings...")
num_users = 250
ratings = []

# Generate random ratings quickly
user_ids = np.random.randint(1, num_users + 1, size=25000)
movie_ids = np.random.randint(1, len(movies) + 1, size=25000)
rating_values = np.random.choice(np.arange(0.5, 5.5, 0.5), size=25000)
timestamps = np.full(25000, 1600000000) # Dummy timestamp

df_ratings = pd.DataFrame({
    "userId": user_ids,
    "movieId": movie_ids,
    "rating": rating_values,
    "timestamp": timestamps
})
# Drop duplicates just in case a user rated the same movie twice in random generation
df_ratings = df_ratings.drop_duplicates(subset=["userId", "movieId"])
df_ratings.to_csv(os.path.join(data_dir, "ratings.csv"), index=False)
print(f"Created {len(df_ratings)} ratings.")

# 3. Generate Tags (just a few to avoid errors)
tags = []
for _ in range(2000):
    u_id = random.randint(1, num_users)
    m_id = random.randint(1, len(movies))
    tag = random.choice(["masterpiece", "boring", "sci-fi", "action-packed", "classic", "must-watch", "terrible", "funny"])
    tags.append((u_id, m_id, tag, 1600000000))

df_tags = pd.DataFrame(tags, columns=["userId", "movieId", "tag", "timestamp"])
df_tags.to_csv(os.path.join(data_dir, "tags.csv"), index=False)

# 4. Generate Links
df_links = pd.DataFrame({
    "movieId": range(1, len(movies) + 1),
    "imdbId": [f"{i:07d}" for i in range(1, len(movies) + 1)],
    "tmdbId": range(1000, 1000 + len(movies))
})
df_links.to_csv(os.path.join(data_dir, "links.csv"), index=False)

print("✅ Data generation complete! Restart or refresh your Streamlit app.")
