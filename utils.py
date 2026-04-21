"""
utils.py — Utility functions for data loading, preprocessing, and TMDB poster fetching.

This module handles:
  - Automatic download of the MovieLens Small dataset
  - Data cleaning, merging, and feature engineering
  - TMDB movie poster retrieval (optional)
"""

import os
import zipfile
import requests
import pandas as pd
import numpy as np
import streamlit as st

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
EXTRACTED_DIR = os.path.join(DATA_DIR, "ml-latest-small")

# TMDB API (free tier — optional, set your own key)
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/w500"


# ─────────────────────────────────────────────
# Dataset Download
# ─────────────────────────────────────────────
def download_dataset():
    """Download and extract the MovieLens Small dataset if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    zip_path = os.path.join(DATA_DIR, "ml-latest-small.zip")

    if os.path.isdir(EXTRACTED_DIR):
        return  # Already downloaded

    st.info("📥 Downloading MovieLens dataset… This only happens once.")
    try:
        response = requests.get(MOVIELENS_URL, stream=True, timeout=60)
        response.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

        # Clean up the zip file
        os.remove(zip_path)
        st.success("✅ Dataset downloaded and extracted successfully!")
    except Exception as e:
        st.error(f"❌ Failed to download dataset: {e}")
        st.info(
            "**Manual download:**\n"
            f"1. Visit {MOVIELENS_URL}\n"
            f"2. Extract the zip into `{DATA_DIR}`\n"
            "3. Restart the app."
        )
        st.stop()


# ─────────────────────────────────────────────
# Data Loading & Preprocessing (Cache Invalidated)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_movies():
    """Load and preprocess the movies dataset."""
    # Cache busted
    download_dataset()
    movies = pd.read_csv(os.path.join(EXTRACTED_DIR, "movies.csv"))

    # Split pipe-separated genres into a clean string
    movies["genres_clean"] = movies["genres"].apply(
        lambda x: x.replace("|", " ") if x != "(no genres listed)" else ""
    )

    # Extract year from title — e.g. "Toy Story (1995)" → 1995
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)

    return movies


@st.cache_data(show_spinner=False)
def load_ratings():
    """Load the ratings dataset."""
    # Cache busted
    download_dataset()
    ratings = pd.read_csv(os.path.join(EXTRACTED_DIR, "ratings.csv"))
    return ratings


@st.cache_data(show_spinner=False)
def load_tags():
    """Load the tags dataset and aggregate tags per movie."""
    # Cache busted
    download_dataset()
    tags = pd.read_csv(os.path.join(EXTRACTED_DIR, "tags.csv"))
    # Aggregate all tags for each movie into a single string
    tags_agg = (
        tags.groupby("movieId")["tag"]
        .apply(lambda x: " ".join(x.dropna().astype(str).str.lower()))
        .reset_index()
        .rename(columns={"tag": "tags_combined"})
    )
    return tags_agg


@st.cache_data(show_spinner=False)
def load_links():
    """Load the links dataset (for TMDB poster look-up)."""
    download_dataset()
    links = pd.read_csv(os.path.join(EXTRACTED_DIR, "links.csv"))
    return links


@st.cache_data(show_spinner=False)
def build_movie_features():
    """
    Merge movies + tags → create a combined text feature for content-based filtering.
    Returns a DataFrame with columns: movieId, title, genres, genres_clean, year, tags_combined, features
    """
    movies = load_movies()
    tags = load_tags()

    # Left-join so movies without tags still appear
    df = movies.merge(tags, on="movieId", how="left")
    df["tags_combined"] = df["tags_combined"].fillna("")

    # Combined feature: genres + tags
    df["features"] = df["genres_clean"] + " " + df["tags_combined"]
    df["features"] = df["features"].str.strip()

    return df


# ─────────────────────────────────────────────
# TMDB Poster Fetching (Optional)
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=86400)
def fetch_poster(tmdb_id):
    """Fetch movie poster URL from TMDB API. Returns None on failure."""
    if not TMDB_API_KEY or pd.isna(tmdb_id):
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}?api_key={TMDB_API_KEY}"
        resp = requests.get(url, timeout=5)
        data = resp.json()
        poster_path = data.get("poster_path")
        if poster_path:
            return f"{TMDB_IMG_BASE}{poster_path}"
    except Exception:
        pass
    return None


def get_poster_url(movie_id):
    """Look up the TMDB poster for a given MovieLens movieId."""
    links = load_links()
    row = links[links["movieId"] == movie_id]
    if row.empty:
        return None
    tmdb_id = row.iloc[0].get("tmdbId")
    return fetch_poster(tmdb_id)


# ─────────────────────────────────────────────
# Formatting Helpers
# ─────────────────────────────────────────────
def format_movie_title(title, year=None):
    """Return a cleanly formatted movie title."""
    if pd.notna(year):
        return f"{title}"
    return title


def get_rating_stats(ratings_df, movie_id):
    """Return average rating and count for a given movieId."""
    subset = ratings_df[ratings_df["movieId"] == movie_id]
    if subset.empty:
        return None, 0
    avg = round(subset["rating"].mean(), 2)
    count = len(subset)
    return avg, count
