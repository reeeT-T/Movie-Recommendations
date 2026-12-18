# Personalised Movie Recommendation Engine

A modular Python & Machine Learning movie recommender combining **Content-Based Filtering** (TF-IDF + Cosine Similarity on TMDB 5000 metadata) and **Collaborative Filtering** (SVD on MovieLens ratings) into a **Hybrid Recommendation System** with a **Streamlit** UI.

## Datasets
- **TMDB 5000** ([Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)): `4,803` movies & credits (`overview`, `genres`, `keywords`, `cast`, `crew`, `release_date`, ratings).
- **MovieLens `ml-latest-small`** ([GroupLens](https://grouplens.org/datasets/movielens/)): `100,836` ratings from `610` users across `9,742` movies (`98.30%` matrix sparsity).
- Raw datasets, processed files, and saved models are excluded via `.gitignore`.

## Progress Roadmap
- [x] **Stage 1 — Setup & Exploration:** `src/explore_data.py`, `notebooks/data_exploration.ipynb`
- [x] **Stage 2 — Data Cleaning & Integration:** `src/data_preprocessing.py` (cleans metadata, builds `metadata_soup`, matches `3,540` MovieLens ↔ TMDB links across `3,539` unique TMDB movies)
- [x] **Stage 3 — Content-Based Filtering:** `src/content_based.py` (10,000-feature TF-IDF + cosine similarity with metadata explanations)
- [ ] **Stage 4 — Collaborative Filtering:** User-item matrix & SVD (`src/collaborative_filtering.py`)
- [ ] **Stage 5 — Hybrid Recommender:** Blended scoring & cold-start handling (`src/hybrid_recommender.py`)
- [ ] **Stage 6 — Model Evaluation:** Precision@K, Recall@K, RMSE (`src/evaluation.py`)
- [ ] **Stage 7 — Streamlit App:** Interactive multi-page UI (`app/streamlit_app.py`)
- [ ] **Stage 8 — Finalisation:** Optimisation, documentation, and demo

## Project Structure
```text
movierec/
├── data/
│   ├── raw/                     # TMDB 5000 & MovieLens ml-latest-small (git-ignored)
│   └── processed/               # Cleaned CSVs & movie_id_mapping.csv (git-ignored)
├── models/                      # Saved model artifacts (git-ignored)
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── explore_data.py
│   ├── data_preprocessing.py
│   └── content_based.py
├── README.md
└── requirements.txt
```

## Quick Start
```powershell
git clone https://github.com/reeeT-T/Movie-Recommendations.git
cd Movie-Recommendations
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Place TMDB CSVs in `data/raw/` and `ml-latest-small/` inside `data/raw/`, then run:
```powershell
python src/explore_data.py
python src/data_preprocessing.py
python src/content_based.py
```
