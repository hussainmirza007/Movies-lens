# 🎬 CineMatch — Intelligent Movie Recommendation System

A production-ready **movie recommendation engine** built with Python and Streamlit, implementing both **Content-Based** and **Collaborative Filtering** approaches. Designed as a portfolio project for MS admissions in Data Science / AI.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## 📖 Overview

**CineMatch** demonstrates two fundamental approaches in recommender systems:

| Approach | Technique | Library |
|---|---|---|
| **Content-Based Filtering** | TF-IDF + Cosine Similarity | scikit-learn |
| **Collaborative Filtering** | SVD (Matrix Factorization) | Scipy |

The app uses the **MovieLens Small** dataset (100,836 ratings, 610 users, 9,742 movies) and features an interactive Streamlit UI with a modern dark theme.

---

## ✨ Features

- 🎯 **Content-Based Recommendations** — Find similar movies based on genres & tags
- 👥 **Collaborative Filtering** — Personalized recommendations using SVD
- 📊 **Similarity Scores** — View cosine similarity percentages
- ⭐ **Predicted Ratings** — See SVD-predicted ratings for each recommendation
- 📈 **Model Evaluation** — RMSE metric displayed for collaborative model
- 📚 **User History** — View a user's top-rated movies alongside recommendations
- 🎨 **Premium UI** — Dark theme, animations, genre chips, and metric cards
- 📥 **Auto Dataset Download** — Dataset downloads automatically on first run
- ⚡ **Cached Models** — Built-in caching for fast subsequent loads

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **Streamlit** — Interactive web application
- **Pandas / NumPy** — Data processing
- **scikit-learn** — TF-IDF vectorization, cosine similarity
- **Scipy** — SVD matrix factorization
- **Requests** — Optional TMDB poster API integration

---

## 📁 Project Structure

```
movie-recommender/
├── app.py                    # Main Streamlit application
├── content_model.py          # Content-based filtering engine
├── collaborative_model.py    # Collaborative filtering engine (SVD)
├── utils.py                  # Data loading, preprocessing, utilities
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
├── README.md                 # This file
└── data/                     # Dataset directory (auto-downloaded)
    └── ml-latest-small/      # MovieLens dataset files
        ├── movies.csv
        ├── ratings.csv
        ├── tags.csv
        └── links.csv
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/movie-recommender.git
   cd movie-recommender
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser** at `http://localhost:8501`

> 📥 The MovieLens dataset downloads automatically on first launch (~1 MB).

---

## 🎯 How It Works

### Content-Based Filtering

1. **Feature Engineering** — Combines movie genres and user-generated tags into a single text feature.
2. **TF-IDF Vectorization** — Converts text features into numerical vectors using unigrams and bigrams.
3. **Cosine Similarity** — Computes pairwise similarity between all movies.
4. **Recommendation** — Returns the top-N movies most similar to the user's selection.

### Collaborative Filtering

1. **Data Loading** — Uses 100,836 real user ratings from MovieLens.
2. **SVD Training** — Trains a Singular Value Decomposition model (100 latent factors, 30 epochs).
3. **Train/Test Split** — 80/20 split with RMSE evaluation on the test set.
4. **Prediction** — For a given user, predicts ratings on all unseen movies and returns the top-N.

---

## 📸 Screenshots

<!-- Add your screenshots here -->
*Screenshots will be added after deployment.*

| Content-Based | Collaborative Filtering |
|---|---|
| ![Content-Based](screenshots/content-based.png) | ![Collaborative](screenshots/collaborative.png) |

---

## 🔮 Future Improvements

- **Hybrid Recommender** — Combine content + collaborative signals with a weighted or stacked approach
- **Deep Learning** — Implement Neural Collaborative Filtering (NCF) or autoencoders
- **Real-time User Input** — Allow users to rate movies and get live, updated recommendations
- **Movie Posters** — Integrate TMDB API for visual movie cards (set `TMDB_API_KEY` environment variable)
- **Advanced NLP** — Use word embeddings (Word2Vec / BERT) for richer content features
- **A/B Testing** — Compare recommendation quality across models
- **Deployment** — Host on Streamlit Cloud, Heroku, or AWS

---

## ☁️ Deployment (Streamlit Cloud)

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Connect your GitHub repo.
4. Set `app.py` as the main file.
5. Click **Deploy** — Streamlit will auto-install requirements and launch!

---

## 📜 License

This project is open source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- **MovieLens** dataset by [GroupLens Research](https://grouplens.org/datasets/movielens/)
- **Surprise** library by [Nicolas Hug](https://surpriselib.com/)
- **Streamlit** by [Streamlit Inc.](https://streamlit.io/)

---

<p align="center">
  Built with ❤️ as a portfolio project for MS in Data Science / AI
</p>
