"""
app.py — CineMatch: Intelligent Movie Recommendation System

A production-ready Streamlit application featuring:
  • Content-Based Filtering (TF-IDF + Cosine Similarity)
  • Collaborative Filtering (SVD via Surprise)
  • Modern, dark-themed UI with animations

Author: Portfolio Project for MS in Data Science / AI
"""

import streamlit as st
import pandas as pd
from content_model import get_content_recommendations, get_movie_list
from collaborative_model import (
    get_collaborative_recommendations,
    get_user_ids,
    get_user_history,
)
from utils import load_ratings, get_rating_stats, get_poster_url

# ─────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS — Premium Dark Theme
# ─────────────────────────────────────────────
st.markdown(
    """
<style>
/* ── Import Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Root Variables ── */
:root {
    --bg-primary: #0a0a0f;
    --bg-card: rgba(255,255,255,0.04);
    --bg-card-hover: rgba(255,255,255,0.07);
    --accent-purple: #a855f7;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --border: rgba(255,255,255,0.08);
    --gradient-1: linear-gradient(135deg, #a855f7 0%, #3b82f6 50%, #06b6d4 100%);
    --gradient-2: linear-gradient(135deg, #f43f5e 0%, #a855f7 100%);
    --shadow-glow: 0 0 40px rgba(168,85,247,0.15);
}

/* ── Global Styles ── */
.stApp {
    font-family: 'Inter', sans-serif !important;
}

/* ── Hero Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    margin-bottom: 1rem;
}

.hero-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    color: var(--text-secondary);
    font-size: 1.1rem;
    font-weight: 300;
    letter-spacing: 0.03em;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] .stRadio > label {
    font-weight: 600;
    letter-spacing: 0.02em;
}

/* ── Movie Card ── */
.movie-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: all 0.3s cubic-bezier(0.4,0,0.2,1);
    position: relative;
    overflow: hidden;
}

.movie-card:hover {
    background: var(--bg-card-hover);
    border-color: rgba(168,85,247,0.3);
    transform: translateY(-2px);
    box-shadow: var(--shadow-glow);
}

.movie-card::before {
    content: '';
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: var(--gradient-1);
    opacity: 0;
    transition: opacity 0.3s;
}

.movie-card:hover::before {
    opacity: 1;
}

.movie-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
}

.movie-genres {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.6rem;
}

.genre-chip {
    background: rgba(168,85,247,0.12);
    color: #c084fc;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
    border: 1px solid rgba(168,85,247,0.2);
}

/* ── Similarity Badge ── */
.sim-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(16,185,129,0.1);
    color: #34d399;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid rgba(16,185,129,0.2);
}

.pred-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    background: rgba(245,158,11,0.1);
    color: #fbbf24;
    padding: 0.35rem 0.85rem;
    border-radius: 20px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid rgba(245,158,11,0.2);
}

/* ── Rank Number ── */
.rank-num {
    font-size: 1.6rem;
    font-weight: 800;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    min-width: 2rem;
    text-align: center;
}

/* ── Metric Card ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}

.metric-value {
    font-size: 2rem;
    font-weight: 800;
    background: var(--gradient-1);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    color: var(--text-muted);
    font-size: 0.85rem;
    font-weight: 500;
    margin-top: 0.3rem;
}

/* ── Section Heading ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin: 1.5rem 0 1rem;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* ── Info Box ── */
.info-box {
    background: rgba(59,130,246,0.06);
    border: 1px solid rgba(59,130,246,0.15);
    border-radius: 12px;
    padding: 1rem 1.3rem;
    color: var(--text-secondary);
    font-size: 0.9rem;
    line-height: 1.6;
    margin-bottom: 1.5rem;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    padding: 2rem 0 1rem;
    border-top: 1px solid var(--border);
    margin-top: 3rem;
}

/* ── Rating Stars ── */
.stars {
    color: #fbbf24;
    font-size: 0.9rem;
    letter-spacing: 0.05em;
}

/* ── Smooth Animations ── */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

.animate-in {
    animation: fadeInUp 0.5s ease-out forwards;
}

/* ── Hide Streamlit Default Elements ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Helper Functions for UI Rendering
# ─────────────────────────────────────────────
def render_genre_chips(genres_str):
    """Render pipe-separated genres as styled chips."""
    genres = [g.strip() for g in genres_str.split("|") if g.strip() and g != "(no genres listed)"]
    chips = "".join(f'<span class="genre-chip">{g}</span>' for g in genres)
    return f'<div class="movie-genres">{chips}</div>'


def rating_to_stars(rating):
    """Convert numeric rating (0-5) to star display."""
    full = int(rating)
    half = 1 if (rating - full) >= 0.25 else 0
    empty = 5 - full - half
    return "★" * full + ("½" if half else "") + "☆" * empty


def render_movie_card(rank, title, genres, score_html, extra_html=""):
    """Render a single recommendation card."""
    st.markdown(
        f"""
        <div class="movie-card animate-in" style="animation-delay: {rank * 0.06}s;">
            <div style="display:flex; align-items:flex-start; gap:1.2rem;">
                <div class="rank-num">#{rank}</div>
                <div style="flex:1;">
                    <div class="movie-title">{title}</div>
                    {render_genre_chips(genres)}
                    <div style="display:flex; gap:0.8rem; flex-wrap:wrap; align-items:center;">
                        {score_html}
                        {extra_html}
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────
# Hero Header
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-header">
        <h1>🎬 CineMatch</h1>
        <p class="hero-subtitle">Intelligent Movie Recommendations · Content-Based & Collaborative Filtering</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧭 Navigation")
    mode = st.radio(
        "Choose a recommendation method:",
        ["🎯 Content-Based", "👥 Collaborative Filtering", "ℹ️ About"],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        """
        <div style="color:#94a3b8; font-size:0.82rem; line-height:1.7;">
        <strong>Tech Stack</strong><br>
        • Python & Streamlit<br>
        • Scikit-learn (TF-IDF)<br>
        • Scipy (SVD)<br>
        • MovieLens Dataset
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════
# PAGE: Content-Based Filtering
# ═══════════════════════════════════════════════
if mode == "🎯 Content-Based":
    st.markdown(
        """
        <div class="info-box">
            <strong>How it works:</strong> We analyse each movie's <em>genres</em> and <em>user-generated tags</em>
            using <strong>TF-IDF vectorization</strong>, then compute <strong>cosine similarity</strong> to find
            movies with the most similar DNA to your pick.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load movie list
    with st.spinner("Loading movie database…"):
        movie_titles = get_movie_list()

    # Movie selection
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_movie = st.selectbox(
            "🎥 Select a movie you like:",
            options=movie_titles,
            index=None,
            placeholder="Start typing a movie name…",
        )
    with col2:
        top_n = st.slider("Results", min_value=5, max_value=20, value=10, step=1)

    if selected_movie:
        try:
            with st.spinner("🔍 Computing similarity matrix…"):
                recommendations = get_content_recommendations(selected_movie, top_n=top_n)

            ratings_df = load_ratings()

            # Section header
            st.markdown(
                f'<div class="section-header">✨ Top {len(recommendations)} Recommendations for "{selected_movie}"</div>',
                unsafe_allow_html=True,
            )

            # Metrics row
            if recommendations:
                avg_sim = sum(r["similarity_score"] for r in recommendations) / len(recommendations)
                max_sim = recommendations[0]["similarity_score"]
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{len(recommendations)}</div>'
                        f'<div class="metric-label">Movies Found</div></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{max_sim:.2%}</div>'
                        f'<div class="metric-label">Top Similarity</div></div>',
                        unsafe_allow_html=True,
                    )
                with c3:
                    st.markdown(
                        f'<div class="metric-card"><div class="metric-value">{avg_sim:.2%}</div>'
                        f'<div class="metric-label">Avg Similarity</div></div>',
                        unsafe_allow_html=True,
                    )

            st.markdown("<br>", unsafe_allow_html=True)

            # Render cards
            for i, rec in enumerate(recommendations, 1):
                avg_rating, count = get_rating_stats(ratings_df, rec["movieId"])
                score_html = f'<span class="sim-badge">🎯 {rec["similarity_score"]:.2%} match</span>'
                extra = ""
                if avg_rating:
                    extra = (
                        f'<span class="stars">{rating_to_stars(avg_rating)}</span> '
                        f'<span style="color:#94a3b8;font-size:0.82rem;">'
                        f'{avg_rating}/5 ({count:,} ratings)</span>'
                    )
                render_movie_card(i, rec["title"], rec["genres"], score_html, extra)

        except ValueError as e:
            st.error(f"⚠️ {e}")
        except Exception as e:
            st.error(f"❌ An unexpected error occurred: {e}")


# ═══════════════════════════════════════════════
# PAGE: Collaborative Filtering
# ═══════════════════════════════════════════════
elif mode == "👥 Collaborative Filtering":
    st.markdown(
        """
        <div class="info-box">
            <strong>How it works:</strong> We train a <strong>Singular Value Decomposition (SVD)</strong> model
            on 100,000+ user ratings. The model learns latent factors that capture user preferences and movie
            characteristics, then predicts which unseen movies a user would rate highest.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Load user IDs
    with st.spinner("Loading user data…"):
        user_ids = get_user_ids()

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_user = st.selectbox(
            "👤 Select a User ID:",
            options=user_ids,
            index=None,
            placeholder="Choose a user…",
        )
    with col2:
        top_n = st.slider("Results", min_value=5, max_value=20, value=10, step=1, key="collab_n")

    if selected_user:
        try:
            with st.spinner("🧠 Training SVD model & generating predictions…"):
                recommendations, rmse = get_collaborative_recommendations(
                    selected_user, top_n=top_n
                )
                user_history = get_user_history(selected_user, top_n=5)

            # Metrics
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{rmse:.4f}</div>'
                    f'<div class="metric-label">Model RMSE</div></div>',
                    unsafe_allow_html=True,
                )
            with c2:
                top_pred = recommendations[0]["predicted_rating"] if recommendations else 0
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{top_pred:.2f}</div>'
                    f'<div class="metric-label">Top Predicted Rating</div></div>',
                    unsafe_allow_html=True,
                )
            with c3:
                st.markdown(
                    f'<div class="metric-card"><div class="metric-value">{len(user_ids):,}</div>'
                    f'<div class="metric-label">Total Users</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # Two-column layout: history + recommendations
            left_col, right_col = st.columns([1, 2])

            with left_col:
                st.markdown(
                    f'<div class="section-header">📚 User {selected_user}\'s Top Rated</div>',
                    unsafe_allow_html=True,
                )
                if not user_history.empty:
                    for _, row in user_history.iterrows():
                        st.markdown(
                            f"""
                            <div class="movie-card" style="padding:1rem 1.2rem;">
                                <div class="movie-title" style="font-size:0.95rem;">{row['title']}</div>
                                <span class="stars">{rating_to_stars(row['rating'])}</span>
                                <span style="color:#94a3b8;font-size:0.8rem;"> {row['rating']}/5</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No rating history found.")

            with right_col:
                st.markdown(
                    f'<div class="section-header">✨ Recommended for User {selected_user}</div>',
                    unsafe_allow_html=True,
                )
                for i, rec in enumerate(recommendations, 1):
                    score_html = (
                        f'<span class="pred-badge">⭐ Predicted: {rec["predicted_rating"]:.2f}/5</span>'
                    )
                    render_movie_card(i, rec["title"], rec["genres"], score_html)

        except ValueError as e:
            st.error(f"⚠️ {e}")
        except Exception as e:
            st.error(f"❌ An unexpected error occurred: {e}")


# ═══════════════════════════════════════════════
# PAGE: About
# ═══════════════════════════════════════════════
elif mode == "ℹ️ About":
    st.markdown(
        """
        <div class="section-header">📖 About CineMatch</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        **CineMatch** is a portfolio-grade movie recommendation system that demonstrates
        two core approaches in recommender systems:

        ---

        ### 🎯 Content-Based Filtering
        - Builds a **TF-IDF** representation of each movie using *genres* and *user-generated tags*.
        - Computes **cosine similarity** between all movie pairs.
        - Recommends movies whose feature profiles are most similar to the selected movie.

        **Best for:** *"I liked this movie — what else is similar?"*

        ---

        ### 👥 Collaborative Filtering
        - Trains a **Singular Value Decomposition (SVD)** model using **Scipy's** sparse linear algebra.
        - Learns latent factors from **100,000+ real user ratings** (MovieLens).
        - Predicts ratings for movies the user hasn't seen yet.
        - Evaluates with **RMSE** on a held-out test set.

        **Best for:** *"Based on my past ratings, what would I enjoy?"*

        ---

        ### 📊 Dataset
        - **MovieLens Small** — 100,836 ratings from 610 users on 9,742 movies.
        - Published by [GroupLens Research](https://grouplens.org/datasets/movielens/).

        ---

        ### 🚀 Future Improvements
        - **Hybrid Recommender** — combine content + collaborative signals for better accuracy.
        - **Deep Learning** — use neural collaborative filtering (NCF) or autoencoders.
        - **Real-time User Input** — let users rate movies and get live recommendations.
        - **Movie Posters** — integrate TMDB API for visual cards.
        - **Deployment** — host on Streamlit Cloud or AWS for public access.

        ---

        ### 🛠️ Tech Stack
        | Component | Technology |
        |---|---|
        | UI | Streamlit |
        | Content Model | Scikit-learn (TF-IDF + Cosine Similarity) |
        | Collaborative Model | Scipy (SVD) |
        | Data Processing | Pandas, NumPy |
        | Dataset | MovieLens Small |
        """
    )


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        Built with ❤️ using Streamlit & Python · MovieLens Dataset by GroupLens Research<br>
        <span style="font-size:0.75rem;">Portfolio Project — MS in Data Science / AI</span>
    </div>
    """,
    unsafe_allow_html=True,
)
