# Personalised Movie Recommendation Engine

A full-stack Python & Machine Learning movie recommender combining **Content-Based Filtering** (TF-IDF + Cosine Similarity on TMDB 5000 metadata) and **Collaborative Filtering** (Bias + TruncatedSVD on MovieLens ratings) into a **Hybrid Recommendation System**, served via **FastAPI** and a **React (Vite)** web app.

## Datasets
- **TMDB 5000** ([Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)): `4,803` movies & credits.
- **MovieLens `ml-latest-small`** ([GroupLens](https://grouplens.org/datasets/movielens/)): `100,836` ratings from `610` users across `9,742` movies (`98.30%` sparsity).
- Raw datasets, processed files, saved models, and `frontend/node_modules` are excluded via `.gitignore`.

## Progress Roadmap
- [x] **Stage 1 — Setup & Exploration:** `src/explore_data.py`, `notebooks/data_exploration.ipynb`
- [x] **Stage 2 — Data Cleaning & Integration:** `src/data_preprocessing.py` (`3,540` MovieLens ↔ TMDB links across `3,539` unique TMDB movies)
- [x] **Stage 3 — Content-Based Filtering:** `src/content_based.py` (10,000-feature TF-IDF + cosine similarity)
- [x] **Stage 4 — Collaborative Filtering:** `src/collaborative_filtering.py` (Bias + `TruncatedSVD`, `k=40`)
- [x] **Stage 5 — Hybrid Recommender:** `src/hybrid_recommender.py` (normalized score blending + cold-start fallbacks)
- [x] **Stage 6 — Model Evaluation:** `src/evaluation.py` (chronological 80/20 split, RMSE, Precision@K, Recall@K)
- [x] **Stage 7 — React + FastAPI Web App:** `app/api.py` + `frontend/` (Overview, Content-Based, Collaborative, Hybrid, Evaluation)
- [ ] **Stage 8 — Finalisation:** Final polish, tests, and demo

## Evaluation Results (Chronological 80/20 Split)
Evaluated across `1,890` shared TMDB-mapped movies and `570` users (`test rating >= 4.0` = relevant):

| Model | Precision@5 | Recall@5 | Precision@10 | Recall@10 |
| :--- | :---: | :---: | :---: | :---: |
| Popularity Baseline | `0.0491` | `0.0281` | `0.0458` | `0.0502` |
| Content-Based (User TF-IDF) | `0.0288` | `0.0175` | `0.0274` | `0.0341` |
| Collaborative Filtering (SVD) | `0.0646` | `0.0346` | `0.0581` | `0.0616` |
| **Hybrid (`CB=0.4, CF=0.6`)** | **`0.0719`** | **`0.0411`** | **`0.0602`** | **`0.0697`** |

Rating prediction on `20,164` held-out test ratings: **Bias + TruncatedSVD (`k=40`)** achieved `RMSE = 0.8983` (`MAE = 0.6922`), beating Global Mean (`1.0696`) and Bias Baseline (`0.9035`).

## Project Structure
```text
movierec/
├── app/
│   └── api.py                   # FastAPI REST API
├── frontend/                    # React + Vite web application
│   ├── src/
│   │   ├── components/          # MovieCard, MovieSearchPicker, UserSelector
│   │   ├── App.jsx
│   │   ├── api.js
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── data/
│   ├── raw/                     # TMDB 5000 & MovieLens ml-latest-small (git-ignored)
│   └── processed/               # Cleaned CSVs & reports (git-ignored)
├── models/                      # Saved model artifacts (git-ignored)
├── notebooks/
│   └── data_exploration.ipynb
├── src/
│   ├── explore_data.py
│   ├── data_preprocessing.py
│   ├── content_based.py
│   ├── collaborative_filtering.py
│   ├── hybrid_recommender.py
│   └── evaluation.py
├── README.md
└── requirements.txt
```

## Quick Start

### 1. Python Setup & Pipeline
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Place TMDB CSVs in `data/raw/` and `ml-latest-small/` inside `data/raw/`, then run:
```powershell
python src/data_preprocessing.py
python src/evaluation.py
```

### 2. Run the Web App (FastAPI + React)
Terminal 1 (Backend API on port `8000`):
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.api:app --reload --port 8000
```

Terminal 2 (React Frontend on port `5173`):
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.
