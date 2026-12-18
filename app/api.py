"""Stage 7 Backend: FastAPI REST API for the Movie Recommendation Engine.

Loads processed TMDB and MovieLens datasets once at startup, fits the
Content-Based (TF-IDF), Collaborative Filtering (Bias + TruncatedSVD), and
Hybrid recommenders, and exposes JSON endpoints for the React frontend.

Run from the project root:
    uvicorn app.api:app --reload --port 8000
"""

from contextlib import asynccontextmanager
import math
from pathlib import Path
import re
import sys
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from content_based import ContentBasedRecommender  # noqa: E402
from collaborative_filtering import CollaborativeRecommender  # noqa: E402
from hybrid_recommender import HybridRecommender  # noqa: E402


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TMDB_PATH = PROCESSED_DIR / "tmdb_cleaned.csv"
ML_MOVIES_PATH = PROCESSED_DIR / "movielens_movies_cleaned.csv"
ML_RATINGS_PATH = PROCESSED_DIR / "movielens_ratings_cleaned.csv"
MAPPING_PATH = PROCESSED_DIR / "movie_id_mapping.csv"
EVAL_CSV_PATH = PROCESSED_DIR / "evaluation_results.csv"
EVAL_MD_PATH = PROCESSED_DIR / "evaluation_report.md"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


STATE: dict[str, Any] = {}


def _clean_scalar(val: Any) -> Any:
    """Convert pandas/NumPy scalars and NaN/NA into JSON-safe Python values."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame into a list of JSON-safe dicts."""
    if df.empty:
        return []
    records = df.to_dict(orient="records")
    return [
        {k: _clean_scalar(v) for k, v in row.items()}
        for row in records
    ]


def _series_to_dict(series: pd.Series) -> dict[str, Any]:
    """Convert a pandas Series into a JSON-safe dict."""
    return {str(k): _clean_scalar(v) for k, v in series.items()}


def _load_models() -> dict[str, Any]:
    """Load processed datasets and fit all three recommendation engines."""
    required = [TMDB_PATH, ML_MOVIES_PATH, ML_RATINGS_PATH, MAPPING_PATH]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing processed files: "
            + ", ".join(missing)
            + ". Run `python src/data_preprocessing.py` first."
        )

    tmdb_df = pd.read_csv(TMDB_PATH)
    ml_movies_df = pd.read_csv(ML_MOVIES_PATH)
    ml_ratings_df = pd.read_csv(ML_RATINGS_PATH)
    mapping_df = pd.read_csv(MAPPING_PATH)

    cb_model = ContentBasedRecommender().fit(tmdb_df)
    cf_model = CollaborativeRecommender(n_components=40).fit(ml_ratings_df, ml_movies_df)
    hybrid_model = HybridRecommender(cb_model, cf_model, mapping_df, cb_weight=0.4)

    genres: set[str] = set()
    for g_str in tmdb_df["genres_str"].dropna():
        for g in str(g_str).split(","):
            cleaned = g.strip()
            if cleaned:
                genres.add(cleaned)

    return {
        "tmdb_df": tmdb_df,
        "ml_movies_df": ml_movies_df,
        "ml_ratings_df": ml_ratings_df,
        "mapping_df": mapping_df,
        "cb_model": cb_model,
        "cf_model": cf_model,
        "hybrid_model": hybrid_model,
        "genres": ["All"] + sorted(genres),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Fit models once when the FastAPI server starts."""
    STATE.update(_load_models())
    yield
    STATE.clear()


app = FastAPI(
    title="Personalised Movie Recommendation Engine API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    """Basic health check."""
    return {"status": "ok"}


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return dataset metrics, available genres, and supported user IDs."""
    tmdb_df: pd.DataFrame = STATE["tmdb_df"]
    ml_movies_df: pd.DataFrame = STATE["ml_movies_df"]
    ml_ratings_df: pd.DataFrame = STATE["ml_ratings_df"]
    mapping_df: pd.DataFrame = STATE["mapping_df"]
    cf_model: CollaborativeRecommender = STATE["cf_model"]

    return {
        "stats": {
            "tmdb_movies": int(len(tmdb_df)),
            "movielens_movies": int(len(ml_movies_df)),
            "ratings": int(len(ml_ratings_df)),
            "users": int(len(cf_model.user_ids)),
            "matched_bridges": int(mapping_df["tmdb_id"].nunique()),
        },
        "genres": STATE["genres"],
        "user_ids": cf_model.user_ids,
        "has_evaluation": EVAL_CSV_PATH.exists() and EVAL_MD_PATH.exists(),
    }


@app.get("/api/movies/search")
def search_movies(
    q: str = Query(default="", description="Movie title search query"),
    limit: int = Query(default=15, ge=1, le=50),
) -> dict[str, Any]:
    """Search TMDB movies by title, or return top popular movies when query is empty."""
    tmdb_df: pd.DataFrame = STATE["tmdb_df"]
    cb_model: ContentBasedRecommender = STATE["cb_model"]
    cols = [
        "tmdb_id",
        "title",
        "release_year",
        "genres_str",
        "director",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    if not q.strip():
        top = tmdb_df.sort_values("popularity", ascending=False).head(limit)
        return {"movies": _df_to_records(top[cols])}

    matches = cb_model.search_movies(q, limit=limit)
    if matches.empty:
        return {"movies": []}
    return {"movies": _df_to_records(matches[cols])}


@app.get("/api/popular")
def get_popular_movies(
    genre: str = Query(default="All"),
    min_votes: int = Query(default=250, ge=0, le=10000),
    limit: int = Query(default=12, ge=1, le=40),
) -> dict[str, Any]:
    """Return popular TMDB movies filtered by genre and vote count."""
    tmdb_df: pd.DataFrame = STATE["tmdb_df"]
    filtered = tmdb_df[tmdb_df["vote_count"] >= min_votes].copy()
    if genre and genre != "All":
        filtered = filtered[
            filtered["genres_str"].str.lower().str.contains(genre.lower(), regex=False, na=False)
        ]
    filtered = filtered.sort_values(
        by=["popularity", "vote_average"], ascending=[False, False]
    ).head(limit)

    cols = [
        "tmdb_id",
        "title",
        "release_year",
        "genres_str",
        "director",
        "overview",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    return {"movies": _df_to_records(filtered[cols])}


@app.get("/api/recommend/content")
def recommend_content(
    tmdb_id: int = Query(..., description="TMDB movie ID"),
    genre: str = Query(default="All"),
    top_n: int = Query(default=10, ge=1, le=30),
) -> dict[str, Any]:
    """Return Content-Based (TF-IDF + cosine similarity) recommendations."""
    cb_model: ContentBasedRecommender = STATE["cb_model"]
    try:
        query_movie, recs = cb_model.recommend(
            tmdb_id=tmdb_id,
            top_n=top_n,
            genre_filter=genre,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    query_cols = [
        "tmdb_id",
        "title",
        "release_year",
        "genres_str",
        "director",
        "cast_str",
        "overview",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    query_dict = _series_to_dict(query_movie[[c for c in query_cols if c in query_movie.index]])
    fallback_used = bool(recs["fallback_used"].iloc[0]) if not recs.empty else False

    return {
        "query_movie": query_dict,
        "fallback_used": fallback_used,
        "recommendations": _df_to_records(recs),
    }


@app.get("/api/users/{user_id}/history")
def get_user_history(
    user_id: int,
    limit: int = Query(default=8, ge=1, le=30),
) -> dict[str, Any]:
    """Return a MovieLens user's rating count and top-rated movies."""
    cf_model: CollaborativeRecommender = STATE["cf_model"]
    is_known = cf_model.is_known_user(user_id)
    if not is_known:
        return {
            "user_id": user_id,
            "is_known": False,
            "rated_count": 0,
            "history": [],
        }

    rated_count = len(cf_model.user_rated_movies.get(user_id, set()))
    history = cf_model.get_user_history(user_id, top_n=limit)
    return {
        "user_id": user_id,
        "is_known": True,
        "rated_count": int(rated_count),
        "history": _df_to_records(history),
    }


@app.get("/api/recommend/collaborative")
def recommend_collaborative(
    user_id: int = Query(..., ge=1),
    genre: str = Query(default="All"),
    min_ratings: int = Query(default=10, ge=1, le=100),
    top_n: int = Query(default=10, ge=1, le=30),
) -> dict[str, Any]:
    """Return Collaborative Filtering (Bias + TruncatedSVD) recommendations."""
    cf_model: CollaborativeRecommender = STATE["cf_model"]
    is_known = cf_model.is_known_user(user_id)
    rated_count = len(cf_model.user_rated_movies.get(user_id, set())) if is_known else 0

    recs = cf_model.recommend_for_user(
        user_id=user_id,
        top_n=top_n,
        min_ratings_per_movie=min_ratings,
        genre_filter=genre,
    )
    return {
        "user_id": user_id,
        "is_known": is_known,
        "is_fallback": not is_known,
        "rated_count": int(rated_count),
        "recommendations": _df_to_records(recs),
    }


@app.get("/api/recommend/hybrid")
def recommend_hybrid(
    mode: str = Query(default="seed_user", pattern="^(seed_user|user_only)$"),
    user_id: int = Query(..., ge=1),
    tmdb_id: Optional[int] = Query(default=None),
    cb_weight: float = Query(default=0.4, ge=0.0, le=1.0),
    genre: str = Query(default="All"),
    min_ratings: int = Query(default=5, ge=1, le=100),
    top_n: int = Query(default=10, ge=1, le=30),
) -> dict[str, Any]:
    """Return Hybrid recommendations combining Content-Based and Collaborative Filtering."""
    hybrid_model: HybridRecommender = STATE["hybrid_model"]
    cf_model: CollaborativeRecommender = STATE["cf_model"]
    is_known = cf_model.is_known_user(user_id)

    seed_dict: Optional[dict[str, Any]] = None
    if mode == "seed_user":
        if tmdb_id is None:
            raise HTTPException(
                status_code=400,
                detail="`tmdb_id` is required when `mode='seed_user'`.",
            )
        try:
            seed_row, recs = hybrid_model.recommend_for_user_and_movie(
                tmdb_id=tmdb_id,
                user_id=user_id,
                top_n=top_n,
                cb_weight=cb_weight,
                genre_filter=genre,
                min_ratings_per_movie=min_ratings,
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        seed_cols = ["tmdb_id", "title", "release_year", "genres_str", "director"]
        seed_dict = _series_to_dict(seed_row[[c for c in seed_cols if c in seed_row.index]])
    else:
        recs = hybrid_model.recommend_for_user(
            user_id=user_id,
            top_n=top_n,
            cb_weight=cb_weight,
            genre_filter=genre,
            min_ratings_per_movie=min_ratings,
        )

    is_personalised = bool(recs["is_personalised"].iloc[0]) if not recs.empty else is_known
    return {
        "mode": mode,
        "user_id": user_id,
        "user_known": is_known,
        "is_personalised": is_personalised,
        "cb_weight": cb_weight,
        "cf_weight": round(1.0 - cb_weight, 2),
        "seed_movie": seed_dict,
        "recommendations": _df_to_records(recs),
    }


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    """Return actual Stage 6 evaluation tables if generated."""
    if not EVAL_CSV_PATH.exists() or not EVAL_MD_PATH.exists():
        return {"available": False}

    ranking_df = pd.read_csv(EVAL_CSV_PATH)
    report_md = EVAL_MD_PATH.read_text(encoding="utf-8")

    # Parse RMSE/MAE markdown table rows cleanly from evaluation_report.md
    rmse_rows: list[dict[str, Any]] = []
    in_rmse_section = False
    for line in report_md.splitlines():
        if "## 2. Rating Prediction Accuracy" in line:
            in_rmse_section = True
            continue
        if in_rmse_section and line.startswith("## 3."):
            break
        if in_rmse_section and line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) == 3 and cells[0] not in ("Model", "---"):
                try:
                    rmse_rows.append(
                        {
                            "Model": cells[0],
                            "RMSE": float(cells[1]),
                            "MAE": float(cells[2]),
                        }
                    )
                except ValueError:
                    pass

    # Extract split metadata line if present
    split_match = re.search(
        r"`([\d,]+)` training ratings, `([\d,]+)` held-out test ratings across `([\d,]+)` users",
        report_md,
    )
    catalog_match = re.search(
        r"`([\d,]+)` TMDB-mapped MovieLens movies.*?across `([\d,]+)` users",
        report_md,
    )

    return {
        "available": True,
        "split_info": {
            "train_ratings": split_match.group(1) if split_match else None,
            "test_ratings": split_match.group(2) if split_match else None,
            "total_users": split_match.group(3) if split_match else None,
            "candidate_movies": catalog_match.group(1) if catalog_match else None,
            "evaluated_users": catalog_match.group(2) if catalog_match else None,
        },
        "rmse_results": rmse_rows,
        "ranking_results": _df_to_records(ranking_df),
        "report_markdown": report_md,
    }


# Optional production static serving if `frontend/dist` has been built
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        """Serve the built React single-page application for non-API routes."""
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Frontend build not found")
