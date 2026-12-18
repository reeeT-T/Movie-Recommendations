"""Stage 4: Collaborative Filtering Recommendation Engine (Bias + TruncatedSVD).

Loads cleaned MovieLens ratings and movie metadata, builds a sparse user-item
residual matrix (without treating missing ratings as zero ratings), factorises
it with TruncatedSVD, predicts ratings for unseen movies, and generates
personalised top-N recommendations excluding movies the user has already rated.

Run from the project root to test user recommendations:
    python src/collaborative_filtering.py
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RATINGS_PATH = PROCESSED_DIR / "movielens_ratings_cleaned.csv"
MOVIES_PATH = PROCESSED_DIR / "movielens_movies_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"


class CollaborativeRecommender:
    """Matrix-factorisation collaborative recommender using baseline biases + TruncatedSVD."""

    def __init__(
        self,
        n_components: int = 40,
        item_reg: float = 10.0,
        user_reg: float = 5.0,
        random_state: int = 42,
    ) -> None:
        self.n_components = n_components
        self.item_reg = item_reg
        self.user_reg = user_reg
        self.random_state = random_state

        self.svd: Optional[TruncatedSVD] = None
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None

        self.global_mean: float = 3.5
        self.user_biases: np.ndarray = np.array([])
        self.item_biases: np.ndarray = np.array([])

        self.user_ids: list[int] = []
        self.movie_ids: list[int] = []
        self.user_to_idx: dict[int, int] = {}
        self.movie_to_idx: dict[int, int] = {}

        self.user_rated_movies: dict[int, set[int]] = {}
        self.ratings_df: pd.DataFrame = pd.DataFrame()
        self.movies_df: pd.DataFrame = pd.DataFrame()
        self.movie_stats: pd.DataFrame = pd.DataFrame()

    def fit(
        self,
        ratings_df: pd.DataFrame,
        movies_df: Optional[pd.DataFrame] = None,
    ) -> "CollaborativeRecommender":
        """Fit baseline biases and TruncatedSVD on observed ratings only."""
        if ratings_df.empty:
            raise ValueError("Cannot fit CollaborativeRecommender on an empty ratings DataFrame.")

        ratings = ratings_df[["userId", "movieId", "rating"]].copy()
        ratings["userId"] = ratings["userId"].astype(int)
        ratings["movieId"] = ratings["movieId"].astype(int)
        ratings["rating"] = ratings["rating"].astype(float)
        self.ratings_df = ratings

        if movies_df is not None:
            self.movies_df = movies_df.copy()
            self.movies_df["movieId"] = self.movies_df["movieId"].astype(int)
        else:
            unique_ids = sorted(ratings["movieId"].unique().tolist())
            self.movies_df = pd.DataFrame({"movieId": unique_ids})

        # Index users and movies appearing in the training ratings
        self.user_ids = sorted(ratings["userId"].unique().tolist())
        self.movie_ids = sorted(ratings["movieId"].unique().tolist())
        self.user_to_idx = {uid: i for i, uid in enumerate(self.user_ids)}
        self.movie_to_idx = {mid: j for j, mid in enumerate(self.movie_ids)}

        n_users = len(self.user_ids)
        n_movies = len(self.movie_ids)

        u_indices = ratings["userId"].map(self.user_to_idx).to_numpy()
        m_indices = ratings["movieId"].map(self.movie_to_idx).to_numpy()
        rating_vals = ratings["rating"].to_numpy()

        # Track movies each user has already rated (so we never recommend them again)
        self.user_rated_movies = (
            ratings.groupby("userId")["movieId"].apply(set).to_dict()
        )

        # Compute global mean and regularized item/user biases from observed ratings only
        self.global_mean = float(rating_vals.mean())

        item_sum = np.bincount(m_indices, weights=rating_vals - self.global_mean, minlength=n_movies)
        item_cnt = np.bincount(m_indices, minlength=n_movies)
        self.item_biases = item_sum / (item_cnt + self.item_reg)

        residual_after_item = rating_vals - self.global_mean - self.item_biases[m_indices]
        user_sum = np.bincount(u_indices, weights=residual_after_item, minlength=n_users)
        user_cnt = np.bincount(u_indices, minlength=n_users)
        self.user_biases = user_sum / (user_cnt + self.user_reg)

        # Build sparse matrix of residuals: missing entries are 0 residual (= baseline expectation),
        # NOT 0-star ratings!
        residuals = rating_vals - (
            self.global_mean + self.user_biases[u_indices] + self.item_biases[m_indices]
        )
        residual_matrix = csr_matrix(
            (residuals, (u_indices, m_indices)), shape=(n_users, n_movies)
        )

        effective_components = min(self.n_components, n_users - 1, n_movies - 1)
        if effective_components < 1:
            effective_components = 1

        self.svd = TruncatedSVD(
            n_components=effective_components, random_state=self.random_state
        )
        self.user_factors = self.svd.fit_transform(residual_matrix)
        self.item_factors = self.svd.components_  # shape: (k, n_movies)

        # Precompute per-movie rating counts and means for filtering & cold-start fallbacks
        stats = (
            ratings.groupby("movieId")["rating"]
            .agg(movie_rating_count="count", movie_mean_rating="mean")
            .reset_index()
        )
        stats["damped_mean"] = (
            stats["movie_rating_count"] * stats["movie_mean_rating"]
            + self.item_reg * self.global_mean
        ) / (stats["movie_rating_count"] + self.item_reg)
        self.movie_stats = self.movies_df.merge(stats, on="movieId", how="inner")

        return self

    def is_known_user(self, user_id: int) -> bool:
        """Return True if `user_id` exists in the fitted rating matrix."""
        return int(user_id) in self.user_to_idx

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict rating in [0.5, 5.0] for a single `(user_id, movie_id)` pair."""
        uid = int(user_id)
        mid = int(movie_id)
        u_idx = self.user_to_idx.get(uid)
        m_idx = self.movie_to_idx.get(mid)

        u_bias = self.user_biases[u_idx] if u_idx is not None else 0.0
        i_bias = self.item_biases[m_idx] if m_idx is not None else 0.0
        latent_term = (
            float(self.user_factors[u_idx] @ self.item_factors[:, m_idx])
            if (u_idx is not None and m_idx is not None)
            else 0.0
        )

        pred = self.global_mean + u_bias + i_bias + latent_term
        return float(np.clip(pred, 0.5, 5.0))

    def predict_for_pairs(self, pairs_df: pd.DataFrame) -> np.ndarray:
        """Vectorized rating prediction for a DataFrame with `userId` and `movieId`."""
        preds = np.empty(len(pairs_df), dtype=float)
        for idx, (uid, mid) in enumerate(
            zip(pairs_df["userId"].to_numpy(), pairs_df["movieId"].to_numpy())
        ):
            preds[idx] = self.predict_rating(int(uid), int(mid))
        return preds

    def predict_all_for_user(self, user_id: int) -> pd.Series:
        """Predict ratings for all indexed movies for a given user."""
        uid = int(user_id)
        if uid not in self.user_to_idx:
            raise KeyError(
                f"User ID {uid} has no rating history in the collaborative model."
            )

        u_idx = self.user_to_idx[uid]
        latent_scores = self.user_factors[u_idx] @ self.item_factors
        preds = self.global_mean + self.user_biases[u_idx] + self.item_biases + latent_scores
        preds = np.clip(preds, 0.5, 5.0)
        return pd.Series(preds, index=pd.Index(self.movie_ids, name="movieId"))

    def get_user_history(self, user_id: int, top_n: int = 10) -> pd.DataFrame:
        """Return the user's highest-rated movies from actual MovieLens history."""
        uid = int(user_id)
        user_rows = self.ratings_df[self.ratings_df["userId"] == uid].copy()
        if user_rows.empty:
            return pd.DataFrame()

        history = user_rows.merge(self.movies_df, on="movieId", how="left")
        history = history.sort_values(
            by=["rating", "movieId"], ascending=[False, True]
        ).head(top_n)
        cols = [
            c
            for c in ("movieId", "title", "release_year", "genres_str", "rating", "tmdb_id")
            if c in history.columns
        ]
        return history[cols].reset_index(drop=True)

    def get_popular_fallback(
        self,
        top_n: int = 10,
        min_ratings: int = 20,
        exclude_movie_ids: Optional[set[int]] = None,
        genre_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """Cold-start fallback: return popular well-rated movies by damped mean rating."""
        candidates = self.movie_stats.copy()
        if exclude_movie_ids:
            candidates = candidates[~candidates["movieId"].isin(exclude_movie_ids)]

        if genre_filter and genre_filter.strip() and genre_filter != "All":
            g = genre_filter.strip().lower()
            if "genres_str" in candidates.columns:
                candidates = candidates[
                    candidates["genres_str"].str.lower().str.contains(g, regex=False, na=False)
                ]

        filtered = candidates[candidates["movie_rating_count"] >= min_ratings]
        if filtered.empty:
            filtered = candidates

        recs = (
            filtered.sort_values(
                by=["damped_mean", "movie_rating_count"], ascending=[False, False]
            )
            .head(top_n)
            .copy()
        )
        recs["predicted_rating"] = recs["damped_mean"].round(3)
        recs["is_fallback"] = True
        cols = [
            c
            for c in (
                "movieId",
                "tmdb_id",
                "title",
                "release_year",
                "genres_str",
                "predicted_rating",
                "movie_rating_count",
                "movie_mean_rating",
                "is_fallback",
            )
            if c in recs.columns
        ]
        return recs[cols].reset_index(drop=True)

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        min_ratings_per_movie: int = 5,
        genre_filter: Optional[str] = None,
    ) -> pd.DataFrame:
        """Recommend top-N unrated movies for `user_id` sorted by predicted rating."""
        uid = int(user_id)
        if not self.is_known_user(uid):
            return self.get_popular_fallback(
                top_n=top_n, genre_filter=genre_filter
            )

        pred_series = self.predict_all_for_user(uid)
        rated_ids = self.user_rated_movies.get(uid, set())

        candidates = self.movie_stats.copy()
        candidates["predicted_rating"] = candidates["movieId"].map(pred_series)
        candidates = candidates[~candidates["movieId"].isin(rated_ids)]

        if genre_filter and genre_filter.strip() and genre_filter != "All":
            g = genre_filter.strip().lower()
            if "genres_str" in candidates.columns:
                candidates = candidates[
                    candidates["genres_str"].str.lower().str.contains(g, regex=False, na=False)
                ]

        if min_ratings_per_movie > 0:
            filtered = candidates[
                candidates["movie_rating_count"] >= min_ratings_per_movie
            ]
            if not filtered.empty:
                candidates = filtered

        recs = (
            candidates.sort_values(
                by=["predicted_rating", "movie_rating_count"], ascending=[False, False]
            )
            .head(top_n)
            .copy()
        )
        recs["predicted_rating"] = recs["predicted_rating"].round(3)
        recs["is_fallback"] = False

        cols = [
            c
            for c in (
                "movieId",
                "tmdb_id",
                "title",
                "release_year",
                "genres_str",
                "predicted_rating",
                "movie_rating_count",
                "movie_mean_rating",
                "is_fallback",
            )
            if c in recs.columns
        ]
        return recs[cols].reset_index(drop=True)

    def save(self, model_dir: Path = MODELS_DIR) -> Path:
        """Persist fitted SVD collaborative filtering artifacts to `models/`."""
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / "collaborative_svd.joblib"
        joblib.dump(
            {
                "n_components": self.n_components,
                "item_reg": self.item_reg,
                "user_reg": self.user_reg,
                "random_state": self.random_state,
                "svd": self.svd,
                "user_factors": self.user_factors,
                "item_factors": self.item_factors,
                "global_mean": self.global_mean,
                "user_biases": self.user_biases,
                "item_biases": self.item_biases,
                "user_ids": self.user_ids,
                "movie_ids": self.movie_ids,
                "user_to_idx": self.user_to_idx,
                "movie_to_idx": self.movie_to_idx,
            },
            artifact_path,
        )
        return artifact_path


def main() -> None:
    """Fit collaborative filtering SVD model and display sample user recommendations."""
    if not RATINGS_PATH.exists() or not MOVIES_PATH.exists():
        print(
            "Processed MovieLens files not found in data/processed/.\n"
            "Please run `python src/data_preprocessing.py` (Stage 2) first."
        )
        return

    ratings_df = pd.read_csv(RATINGS_PATH)
    movies_df = pd.read_csv(MOVIES_PATH)

    recommender = CollaborativeRecommender(n_components=40)
    recommender.fit(ratings_df, movies_df)
    model_path = recommender.save()

    explained_var = float(recommender.svd.explained_variance_ratio_.sum()) * 100
    n_users = len(recommender.user_ids)
    n_movies = len(recommender.movie_ids)
    density = (len(ratings_df) / (n_users * n_movies)) * 100

    print("=" * 70)
    print("STAGE 4: COLLABORATIVE FILTERING (SVD) SUMMARY")
    print("=" * 70)
    print(f"Users in matrix:         {n_users:,}")
    print(f"Movies in matrix:        {n_movies:,}")
    print(f"Observed ratings:        {len(ratings_df):,} (density: {density:.2f}%)")
    print(f"Global rating mean:      {recommender.global_mean:.3f}")
    print(f"SVD latent components:   {recommender.svd.n_components}")
    print(f"Explained variance:      {explained_var:.2f}% (on bias-centered residuals)")
    print(f"Model saved to:          {model_path}")

    for uid in (1, 42):
        history = recommender.get_user_history(uid, top_n=5)
        recs = recommender.recommend_for_user(uid, top_n=5, min_ratings_per_movie=10)
        rated_count = len(recommender.user_rated_movies.get(uid, set()))
        overlap = set(recs["movieId"]).intersection(
            recommender.user_rated_movies.get(uid, set())
        )

        print("\n" + "-" * 70)
        print(f"USER {uid} — Rated {rated_count} movies | Overlap with recs: {len(overlap)}")
        print("-" * 70)
        print("Top rated movies in User's history:")
        for row in history.itertuples(index=False):
            print(f"  * {row.title} ({row.genres_str}) -> Rated {row.rating:.1f}")

        print("\nTop 5 SVD Recommended Movies (unseen):")
        for rank, row in enumerate(recs.itertuples(index=False), start=1):
            print(
                f"  {rank}. {row.title} [{row.genres_str}]\n"
                f"     Predicted Rating: {row.predicted_rating:.2f} "
                f"(avg {row.movie_mean_rating:.2f} across {row.movie_rating_count} ratings)"
            )


if __name__ == "__main__":
    main()
