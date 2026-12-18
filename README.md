# Personalised Movie Recommendation Engine

A modular Python & Machine Learning project that builds a **Personalised Movie Recommendation Engine** combining **Content-Based Filtering** (TF-IDF + Cosine Similarity on TMDB metadata) and **Collaborative Filtering** (SVD matrix factorisation on MovieLens user ratings) into a **Hybrid Recommendation System** served through an interactive **Streamlit** application.

---

## Problem Statement

Single-approach recommenders have well-known trade-offs:
- **Content-Based Filtering** recommends movies similar to ones a user likes based on genres, plot overview, keywords, cast, and crew, but cannot capture broader user taste patterns across different genres.
- **Collaborative Filtering** learns latent user preferences from historical rating patterns, but struggles with cold-start items that have few or no ratings.

By integrating both approaches into a **hybrid recommender** with proper ID mapping, leakage-free train/test evaluation, and clear fallbacks, the system aims to deliver more relevant and personalised recommendations.

---

## Datasets & Sources

1. **TMDB 5000 Movie Dataset** *(Content-Based Filtering)*
   - **Source:** [Kaggle – TMDB 5000 Movie Metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
   - **Files:** `tmdb_5000_movies.csv` (4,803 rows × 20 cols) and `tmdb_5000_credits.csv` (4,803 rows × 4 cols)
   - **Key Features:** `id`/`movie_id`, `title`, `overview`, `genres`, `keywords`, `cast`, `crew`, `release_date`, `popularity`, `vote_average`, `vote_count`

2. **MovieLens (`ml-latest-small`)** *(Collaborative Filtering)*
   - **Source:** [GroupLens – MovieLens Datasets](https://grouplens.org/datasets/movielens/)
   - **Files:** `movies.csv` (9,742 movies), `ratings.csv` (100,836 ratings), `links.csv` (9,742 link rows), `tags.csv` (3,683 tags)
   - **Observed Stage 1 Stats:** 610 unique users, 9,724 rated movies, rating scale `0.5`–`5.0`, user-item matrix sparsity of **98.30%** (1.70% density)

> **Note:** Raw and processed datasets are excluded from version control via `.gitignore`.

---

## Technology Stack

- **Language:** Python 3.14
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn (TF-IDF Vectorisation, Cosine Similarity, SVD)
- **Visualisation & Exploration:** Matplotlib, Seaborn, Jupyter Notebook
- **Application UI (Planned – Stage 7):** Streamlit
- **Tooling:** VS Code, Git, GitHub

---

## Planned Architecture & Development Roadmap

This project is being built incrementally across 8 stages:

- [x] **Stage 1: Project Setup & Dataset Exploration** — folder structure, dataset inspection (`src/explore_data.py`), and visual EDA (`notebooks/data_exploration.ipynb`)
- [ ] **Stage 2: Data Cleaning & Preprocessing** — clean metadata, parse JSON fields, match TMDB ↔ MovieLens IDs (`src/data_preprocessing.py`)
- [ ] **Stage 3: Content-Based Recommendation** — TF-IDF vectorisation & cosine similarity (`src/content_based.py`)
- [ ] **Stage 4: Collaborative Filtering** — user-item matrix & SVD rating prediction (`src/collaborative_filtering.py`)
- [ ] **Stage 5: Hybrid Recommendation System** — score blending, rated-movie filtering, fallbacks (`src/hybrid_recommender.py`)
- [ ] **Stage 6: Model Evaluation** — train/test split, Precision@K, Recall@K, RMSE & comparison (`src/evaluation.py`)
- [ ] **Stage 7: Streamlit Application** — interactive multi-page dashboard (`app/streamlit_app.py`)
- [ ] **Stage 8: Finalisation** — optimisation, error handling, final documentation & demo

---

## Current Project Structure

```text
movierec/
├── app/                         # Streamlit UI (Stage 7)
├── data/
│   ├── raw/                     # Downloaded TMDB & MovieLens datasets (git-ignored)
│   └── processed/               # Cleaned datasets & ID mappings (Stage 2, git-ignored)
├── models/                      # Saved model artifacts (git-ignored)
├── notebooks/
│   └── data_exploration.ipynb   # Stage 1 visual EDA notebook
├── src/
│   ├── __init__.py
│   └── explore_data.py          # Stage 1 dataset inspection script
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup & Installation

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/reeeT-T/Movie-Recommendations.git
   cd Movie-Recommendations
   ```

2. **Create and activate a virtual environment, then install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Download the raw datasets into `data/raw/`:**
   - Place `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` in `data/raw/`.
   - Extract `ml-latest-small.zip` so `movies.csv`, `ratings.csv`, `links.csv`, and `tags.csv` sit in `data/raw/ml-latest-small/`.

---

## Running What Is Implemented So Far (Stage 1)

Run the Stage 1 dataset inspection script:
```powershell
python src/explore_data.py
```

Or open `notebooks/data_exploration.ipynb` in VS Code / Jupyter (select the `.venv` Python kernel) to view and run the exploratory charts.

---

## Evaluation & Application Demo

*(Will be updated with actual measured Precision@K, Recall@K, RMSE results, and Streamlit app screenshots/instructions as Stages 6–8 are completed.)*
