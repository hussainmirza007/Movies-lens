"""
content_model.py — Content-Based Movie Recommendation Engine

Approach:
  1. Combine movie genres + user-generated tags into a single text feature.
  2. Vectorize with TF-IDF (unigrams + bigrams).
  3. Compute pairwise cosine similarity.
  4. Recommend top-N most similar movies for a given title.
"""

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import build_movie_features


# ─────────────────────────────────────────────
# Model Building
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def build_content_model():
    """
    Build the TF-IDF matrix and cosine similarity matrix.
    Returns:
        df: DataFrame with movie metadata + features
        cosine_sim: NxN similarity matrix (numpy array)
    """
    df = build_movie_features()

    # TF-IDF Vectorizer — use unigrams + bigrams, ignore very rare / very common terms
    tfidf = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000,
        min_df=2,
    )
    tfidf_matrix = tfidf.fit_transform(df["features"])

    # Cosine similarity across all movies
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return df, cosine_sim


# ─────────────────────────────────────────────
# Recommendation Logic
# ─────────────────────────────────────────────
def get_content_recommendations(movie_title, top_n=10):
    """
    Return the top-N most similar movies to `movie_title`.

    Returns:
        list[dict] — each dict has keys: title, movieId, genres, year, similarity_score
    Raises:
        ValueError if the movie title is not found.
    """
    df, cosine_sim = build_content_model()

    # Find the index of the target movie
    matches = df[df["title"] == movie_title]
    if matches.empty:
        raise ValueError(f"Movie '{movie_title}' not found in the dataset.")

    idx = matches.index[0]

    # Get similarity scores for this movie against all others
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort descending by similarity, skip the movie itself (score == 1.0)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

    # Build results
    recommendations = []
    for i, score in sim_scores:
        row = df.iloc[i]
        recommendations.append(
            {
                "title": row["title"],
                "movieId": int(row["movieId"]),
                "genres": row["genres"],
                "year": row.get("year"),
                "similarity_score": round(float(score), 4),
            }
        )

    return recommendations


def get_movie_list():
    """Return a sorted list of all movie titles for the dropdown."""
    df = build_movie_features()
    return sorted(df["title"].unique().tolist())
