"""
collaborative_model.py — Collaborative Filtering Recommendation Engine

Approach:
  1. Load user-item rating data from MovieLens.
  2. Create a User-Item interaction matrix.
  3. Train an SVD model using Scipy's sparse matrix linear algebra.
  4. For a given user, predict ratings on all unseen movies → recommend top-N.
"""

import pandas as pd
import numpy as np
import streamlit as st
from scipy.sparse.linalg import svds

from utils import load_ratings, load_movies


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_collaborative_model():
    """
    Train an SVD model using Scipy (a native replacement for Surprise).
    
    Returns:
        preds_df: DataFrame of all predicted ratings (users x movies)
        rmse: Approximate Root Mean Square Error
        ratings_df: raw ratings DataFrame
        movies_df: movies DataFrame
    """
    ratings_df = load_ratings()
    movies_df = load_movies()

    # Create a user-movie matrix
    # Rows: users, Columns: movies
    user_movie_matrix = ratings_df.pivot(index='userId', columns='movieId', values='rating').fillna(0)
    
    # Convert to numpy array and demean
    matrix = user_movie_matrix.values
    user_ratings_mean = np.mean(matrix, axis=1)
    matrix_demeaned = matrix - user_ratings_mean.reshape(-1, 1)

    # Perform SVD (Singular Value Decomposition)
    # k is the number of latent factors
    # We must ensure k is strictly smaller than min(matrix.shape).
    k_factors = min(50, min(matrix.shape) - 1)
    
    if k_factors <= 0:
        k_factors = 1

    try:
        U, sigma, Vt = svds(matrix_demeaned, k=k_factors)
        sigma = np.diag(sigma)
        
        # Reconstruct matrix
        all_user_predicted_ratings = np.dot(np.dot(U, sigma), Vt) + user_ratings_mean.reshape(-1, 1)
        preds_df = pd.DataFrame(
            all_user_predicted_ratings, 
            columns=user_movie_matrix.columns, 
            index=user_movie_matrix.index
        )
        
        # Approximate RMSE
        actual = matrix[matrix.nonzero()]
        predicted = all_user_predicted_ratings[matrix.nonzero()]
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
    except Exception:
        # Fallback if SVD fails (e.g., matrix too small)
        preds_df = user_movie_matrix.copy()
        rmse = 0.0

    return preds_df, rmse, ratings_df, movies_df


# ─────────────────────────────────────────────
# Recommendation Logic
# ─────────────────────────────────────────────
def get_collaborative_recommendations(user_id, top_n=10):
    """
    Recommend top-N movies for a given user using SVD predictions.
    """
    preds_df, rmse, ratings_df, movies_df = train_collaborative_model()

    # Validate user
    if user_id not in preds_df.index:
        raise ValueError(f"User ID {user_id} not found in the dataset.")

    # Movies already rated by this user
    rated_movie_ids = set(
        ratings_df[ratings_df["userId"] == user_id]["movieId"].tolist()
    )

    # All movie IDs in the dataset (from the pivot table columns)
    all_movie_ids = set(preds_df.columns)

    # Movies the user has NOT rated yet
    unrated_ids = all_movie_ids - rated_movie_ids

    # Predict rating for each unrated movie
    predictions = []
    for mid in unrated_ids:
        pred_rating = preds_df.loc[user_id, mid]
        # Clip rating to 0.5 - 5.0 range to match standard rating scale
        pred_rating = max(0.5, min(5.0, pred_rating))
        predictions.append((mid, pred_rating))

    # Sort by predicted rating (descending) and take top-N
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_predictions = predictions[:top_n]

    # Build results
    recommendations = []
    for mid, pred_rating in top_predictions:
        movie_row = movies_df[movies_df["movieId"] == mid]
        if movie_row.empty:
            continue
        movie_row = movie_row.iloc[0]
        recommendations.append(
            {
                "title": movie_row["title"],
                "movieId": int(mid),
                "genres": movie_row["genres"],
                "predicted_rating": round(float(pred_rating), 2),
            }
        )

    return recommendations, rmse


def get_user_ids():
    """Return sorted list of unique user IDs from the ratings dataset."""
    ratings_df = load_ratings()
    return sorted(ratings_df["userId"].unique().tolist())


def get_user_history(user_id, top_n=10):
    """Return the top-rated movies for a given user (for display)."""
    ratings_df = load_ratings()
    movies_df = load_movies()

    user_ratings = ratings_df[ratings_df["userId"] == user_id].sort_values(
        "rating", ascending=False
    ).head(top_n)

    merged = user_ratings.merge(movies_df, on="movieId", how="left")
    return merged[["title", "genres", "rating"]].reset_index(drop=True)
