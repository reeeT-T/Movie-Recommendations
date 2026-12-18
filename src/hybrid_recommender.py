"""Stage 5: Hybrid Recommendation System (Content-Based + Collaborative Filtering).

Combines TF-IDF cosine similarity (Content-Based) with Bias + TruncatedSVD
predicted user ratings (Collaborative Filtering) via the verified Stage 2
MovieLens <-> TMDB mapping.

Documented Scoring Formula (for each candidate movie):
    1. Normalize content similarity to [0, 1]:
           cb_norm = cb_raw / max(cb_raw)   (if max > 0 else 0)
    2. Normalize SVD predicted rating to [0, 1]:
           cf_norm = (pred_rating - min_pred) / (max_pred - min_pred)
    3. Combine with configurable weight `cb_weight` (default 0.4):
           hybrid_score = cb_weight * cb_norm + (1 - cb_weight) * cf_norm
    4. If only one model has coverage for a user or movie, fall back transparently
       and label `contributing_methods` and `is_personalised`.

Run from the project root to test multiple hybrid scenarios:
    python src/hybrid_recommender.py
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeRecommender


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TMDB_PATH = PROCESSED_DIR / "tmdb_cleaned.csv"
ML_MOVIES_PATH = PROCESSED_DIR / "movielens_movies_cleaned.csv"
ML_RATINGS_PATH = PROCESSED_DIR / "movielens_ratings_cleaned.csv"
MAPPING_PATH = PROCESSED_DIR / "movie_id_mapping.csv"


def _minmax_normalize(values: pd.Series) -> pd.Series:
    """Scale a numeric Series to [0, 1] safely, handling constant or empty inputs."""
    if values.empty:
        return values.astype(float)
    valid = values.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=values.index, dtype=float)
    vmin = float(valid.min())
    vmax = float(valid.max())
    if vmax - vmin <= 1e-12:
        return pd.Series(
            np.where(values.notna(), 1.0 if vmax > 0 else 0.0, np.nan),
            index=values.index,
            dtype=float,
        )
    return (values - vmin) / (vmax - vmin)


class HybridRecommender:
    """Blends Content-Based and Collaborative Filtering with explicit fallbacks."""

    def __init__(
        self,
        content_model: ContentBasedRecommender,
        collab_model: CollaborativeRecommender,
        mapping_df: pd.DataFrame,
        cb_weight: float = 0.4,
    ) -> None:
        if not 0.0 <= cb_weight <= 1.0:
            raise ValueError("`cb_weight` must be between 0.0 and 1.0.")

        self.content_model = content_model
        self.collab_model = collab_model
        self.cb_weight = cb_weight
        self.cf_weight = 1.0 - cb_weight

        # Build bidirectional lookup dictionaries between MovieLens movieId and TMDB tmdb_id
        self.ml_to_tmdb: dict[int, int] = {}
        self.tmdb_to_ml_all: dict[int, list[int]] = {}
        self.tmdb_to_primary_ml: dict[int, int] = {}

        if not mapping_df.empty:
            rating_counts = {}
            if not collab_model.movie_stats.empty:
                rating_counts = dict(
                    zip(
                        collab_model.movie_stats["movieId"].astype(int),
                        collab_model.movie_stats["movie_rating_count"].astype(int),
                    )
                )

            for row in mapping_df.itertuples(index=False):
                ml_id = int(row.ml_movieId)
                tid = int(row.tmdb_id)
                self.ml_to_tmdb[ml_id] = tid
                self.tmdb_to_ml_all.setdefault(tid, []).append(ml_id)

            # Pick the most-rated MovieLens ID as primary if multiple ml_ids share a tmdb_id
            for tid, ml_ids in self.tmdb_to_ml_all.items():
                self.tmdb_to_primary_ml[tid] = max(
                    ml_ids, key=lambda mid: rating_counts.get(mid, 0)
                )

    def _get_rated_ids_for_user(self, user_id: int) -> tuple[set[int], set[int]]:
        """Return `(rated_ml_ids, rated_tmdb_ids)` for `user_id`."""
        rated_ml = self.collab_model.user_rated_movies.get(int(user_id), set())
        rated_tmdb = {
            self.ml_to_tmdb[mid] for mid in rated_ml if mid in self.ml_to_tmdb
        }
        return rated_ml, rated_tmdb

    def _get_user_content_scores(
        self, user_id: int, min_like_rating: float = 3.5
    ) -> tuple[Optional[np.ndarray], list[str]]:
        """Build a personalised TMDB content similarity vector from User's liked movies."""
        uid = int(user_id)
        user_ratings = self.collab_model.ratings_df
        u_df = user_ratings[user_ratings["userId"] == uid].copy()
        if u_df.empty:
            return None, []

        u_df["tmdb_id"] = u_df["movieId"].map(self.ml_to_tmdb)
        mapped = u_df.dropna(subset=["tmdb_id"]).copy()
        if mapped.empty:
            return None, []

        liked = mapped[mapped["rating"] >= min_like_rating]
        if liked.empty:
            # If user hasn't rated anything >= 3.5, use their top-rated mapped movies
            liked = mapped.sort_values("rating", ascending=False).head(5)

        indices: list[int] = []
        weights: list[float] = []
        seed_titles: list[str] = []

        for row in liked.sort_values("rating", ascending=False).itertuples(index=False):
            tid = int(row.tmdb_id)
            if tid in self.content_model.id_to_index:
                idx = self.content_model.id_to_index[tid]
                if self.content_model.tfidf_matrix[idx].nnz > 0:
                    indices.append(idx)
                    weights.append(float(row.rating))
                    seed_titles.append(
                        str(self.content_model.movies_df.iloc[idx]["title"])
                    )

        if not indices:
            return None, []

        # Weighted average of TF-IDF vectors of movies the user liked
        weight_arr = np.asarray(weights, dtype=float).reshape(-1, 1)
        weight_arr = weight_arr / weight_arr.sum()
        profile_vec = np.asarray(
            self.content_model.tfidf_matrix[indices].multiply(weight_arr).sum(axis=0)
        )
        scores = cosine_similarity(profile_vec, self.content_model.tfidf_matrix).ravel()
        return scores, seed_titles[:3]

    def _combine_scores(
        self,
        candidates: pd.DataFrame,
        cb_weight: float,
        is_personalised: bool,
        neutral_missing_score: float = 0.5,
    ) -> pd.DataFrame:
        """Normalize CB & CF scores, compute `hybrid_score`, and label sources."""
        df = candidates.copy()
        cf_weight = 1.0 - cb_weight

        df["cb_norm"] = _minmax_normalize(df["cb_score"])
        df["cf_norm"] = _minmax_normalize(df["predicted_rating"])

        has_cb = df["cb_norm"].notna()
        has_cf = df["cf_norm"].notna()

        hybrid_scores = np.zeros(len(df), dtype=float)
        methods: list[str] = []

        for i, (cb_ok, cf_ok, cb_val, cf_val) in enumerate(
            zip(has_cb, has_cf, df["cb_norm"], df["cf_norm"])
        ):
            if cb_ok and cf_ok:
                hybrid_scores[i] = cb_weight * float(cb_val) + cf_weight * float(cf_val)
                methods.append("Content-Based + Collaborative")
            elif cb_ok:
                # If user is known, blend with neutral CF baseline; if cold-start, pure CB
                if is_personalised and has_cf.any():
                    hybrid_scores[i] = (
                        cb_weight * float(cb_val) + cf_weight * neutral_missing_score
                    )
                else:
                    hybrid_scores[i] = float(cb_val)
                methods.append("Content-Based Only")
            elif cf_ok:
                if has_cb.any():
                    hybrid_scores[i] = (
                        cb_weight * neutral_missing_score + cf_weight * float(cf_val)
                    )
                else:
                    hybrid_scores[i] = float(cf_val)
                methods.append("Collaborative Only")
            else:
                hybrid_scores[i] = 0.0
                methods.append("Fallback")

        df["hybrid_score"] = hybrid_scores
        df["contributing_methods"] = methods
        df["is_personalised"] = is_personalised
        return df

    def recommend_for_user(
        self,
        user_id: int,
        top_n: int = 10,
        cb_weight: Optional[float] = None,
        genre_filter: Optional[str] = None,
        min_ratings_per_movie: int = 5,
    ) -> pd.DataFrame:
        """Personalised hybrid recommendations from a user's rating & content profile."""
        weight = self.cb_weight if cb_weight is None else cb_weight
        uid = int(user_id)

        if not self.collab_model.is_known_user(uid):
            fallback = self.collab_model.get_popular_fallback(
                top_n=top_n, genre_filter=genre_filter
            )
            fallback["cb_score"] = np.nan
            fallback["hybrid_score"] = _minmax_normalize(fallback["predicted_rating"])
            fallback["contributing_methods"] = "Popular Fallback (Cold-Start User)"
            fallback["is_personalised"] = False
            fallback["explanation"] = (
                "No rating history for this user ID — showing top-rated popular movies."
            )
            return fallback

        rated_ml, rated_tmdb = self._get_rated_ids_for_user(uid)
        cf_preds = self.collab_model.predict_all_for_user(uid)
        cb_scores, top_liked_titles = self._get_user_content_scores(uid)

        # Start from all TMDB movies mapped with their collaborative scores
        tmdb_df = self.content_model.movies_df[
            ["tmdb_id", "title", "release_year", "genres_str", "director", "popularity", "vote_average", "vote_count", "overview"]
        ].copy()
        tmdb_df["movieId"] = tmdb_df["tmdb_id"].map(self.tmdb_to_primary_ml).astype("Int64")
        tmdb_df["cb_score"] = cb_scores if cb_scores is not None else np.nan
        tmdb_df["predicted_rating"] = tmdb_df["movieId"].map(cf_preds)

        # Attach rating counts so niche 1-rating movies can be filtered consistently
        counts_map = dict(
            zip(
                self.collab_model.movie_stats["movieId"].astype(int),
                self.collab_model.movie_stats["movie_rating_count"].astype(int),
            )
        )
        tmdb_df["movie_rating_count"] = tmdb_df["movieId"].map(counts_map).fillna(0).astype(int)

        # Exclude every movie the user has already rated
        tmdb_df = tmdb_df[
            ~tmdb_df["tmdb_id"].isin(rated_tmdb)
            & ~tmdb_df["movieId"].isin(rated_ml)
        ]

        # Also include MovieLens-only movies (not in TMDB) so strong CF candidates aren't lost
        ml_only = self.collab_model.movie_stats[
            ~self.collab_model.movie_stats["movieId"].isin(self.ml_to_tmdb.keys())
            & ~self.collab_model.movie_stats["movieId"].isin(rated_ml)
        ].copy()
        ml_only_df = pd.DataFrame(
            {
                "tmdb_id": pd.Series(pd.NA, index=ml_only.index, dtype="Int64"),
                "title": ml_only["clean_title"] if "clean_title" in ml_only.columns else ml_only["title"],
                "release_year": ml_only.get("release_year", pd.NA),
                "genres_str": ml_only.get("genres_str", ""),
                "director": "",
                "popularity": np.nan,
                "vote_average": ml_only["movie_mean_rating"],
                "vote_count": ml_only["movie_rating_count"],
                "overview": "",
                "movieId": ml_only["movieId"].astype("Int64"),
                "cb_score": np.nan,
                "predicted_rating": ml_only["movieId"].map(cf_preds),
                "movie_rating_count": ml_only["movie_rating_count"].astype(int),
            }
        )

        candidates = pd.concat([tmdb_df, ml_only_df], ignore_index=True)

        if genre_filter and genre_filter.strip() and genre_filter != "All":
            g = genre_filter.strip().lower()
            candidates = candidates[
                candidates["genres_str"].str.lower().str.contains(g, regex=False, na=False)
            ]

        if min_ratings_per_movie > 0:
            # Keep either movies meeting CF min_ratings OR pure TMDB content matches
            candidates = candidates[
                (candidates["movie_rating_count"] >= min_ratings_per_movie)
                | (candidates["predicted_rating"].isna())
            ]

        scored = self._combine_scores(
            candidates, cb_weight=weight, is_personalised=True
        )
        recs = (
            scored.sort_values(
                by=["hybrid_score", "predicted_rating", "cb_score"],
                ascending=[False, False, False],
                na_position="last",
            )
            .head(top_n)
            .copy()
        )

        liked_str = ", ".join(top_liked_titles) if top_liked_titles else "your rated history"
        recs["explanation"] = recs.apply(
            lambda r: self._format_explanation(r, seed_label=liked_str), axis=1
        )
        return self._format_output(recs)

    def recommend_for_user_and_movie(
        self,
        title: Optional[str] = None,
        tmdb_id: Optional[int] = None,
        user_id: Optional[int] = None,
        release_year: Optional[int] = None,
        top_n: int = 10,
        cb_weight: Optional[float] = None,
        genre_filter: Optional[str] = None,
        min_ratings_per_movie: int = 5,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Recommend movies similar to a seed movie, personalised for `user_id` if known."""
        weight = self.cb_weight if cb_weight is None else cb_weight
        idx = self.content_model.resolve_movie_index(
            title=title, tmdb_id=tmdb_id, release_year=release_year
        )
        query_row = self.content_model.movies_df.iloc[idx]
        seed_tmdb_id = int(query_row["tmdb_id"])

        has_cb_metadata = self.content_model.tfidf_matrix[idx].nnz > 0
        cb_scores = (
            self.content_model.get_similarity_scores(seed_tmdb_id)
            if has_cb_metadata
            else np.full(len(self.content_model.movies_df), np.nan)
        )

        user_known = user_id is not None and self.collab_model.is_known_user(int(user_id))
        rated_ml: set[int] = set()
        rated_tmdb: set[int] = set()
        cf_preds: Optional[pd.Series] = None

        if user_known:
            uid = int(user_id)
            rated_ml, rated_tmdb = self._get_rated_ids_for_user(uid)
            cf_preds = self.collab_model.predict_all_for_user(uid)

        candidates = self.content_model.movies_df[
            ["tmdb_id", "title", "release_year", "genres_str", "director", "popularity", "vote_average", "vote_count", "overview"]
        ].copy()
        candidates["movieId"] = candidates["tmdb_id"].map(self.tmdb_to_primary_ml).astype("Int64")
        candidates["cb_score"] = cb_scores

        counts_map = dict(
            zip(
                self.collab_model.movie_stats["movieId"].astype(int),
                self.collab_model.movie_stats["movie_rating_count"].astype(int),
            )
        )
        candidates["movie_rating_count"] = (
            candidates["movieId"].map(counts_map).fillna(0).astype(int)
        )
        candidates["predicted_rating"] = (
            candidates["movieId"].map(cf_preds) if cf_preds is not None else np.nan
        )

        # Exclude the seed movie and anything the user already rated
        candidates = candidates[candidates["tmdb_id"] != seed_tmdb_id]
        if user_known:
            candidates = candidates[
                ~candidates["tmdb_id"].isin(rated_tmdb)
                & ~candidates["movieId"].isin(rated_ml)
            ]

        if genre_filter and genre_filter.strip() and genre_filter != "All":
            g = genre_filter.strip().lower()
            candidates = candidates[
                candidates["genres_str"].str.lower().str.contains(g, regex=False, na=False)
            ]

        if min_ratings_per_movie > 0 and user_known:
            # Filter noisy 1-rating CF predictions, while still allowing pure TMDB content matches
            candidates = candidates[
                (candidates["movie_rating_count"] >= min_ratings_per_movie)
                | (candidates["predicted_rating"].isna())
            ]

        scored = self._combine_scores(
            candidates, cb_weight=weight, is_personalised=user_known
        )
        recs = (
            scored.sort_values(
                by=["hybrid_score", "cb_score", "predicted_rating"],
                ascending=[False, False, False],
                na_position="last",
            )
            .head(top_n)
            .copy()
        )
        recs["explanation"] = recs.apply(
            lambda r: self._format_explanation(r, seed_label=str(query_row["title"])),
            axis=1,
        )
        return query_row, self._format_output(recs)

    @staticmethod
    def _format_explanation(row: pd.Series, seed_label: str) -> str:
        """Create a clear explanation of which signals produced the recommendation."""
        parts: list[str] = []
        if pd.notna(row.get("cb_score")):
            parts.append(f"Content similarity {row['cb_score']:.3f} to {seed_label}")
        if pd.notna(row.get("predicted_rating")):
            parts.append(f"Predicted user rating {row['predicted_rating']:.2f}/5.0")
        if not row.get("is_personalised", False):
            parts.append("Not personalised (no user rating history)")
        return " | ".join(parts) if parts else "Fallback recommendation"

    @staticmethod
    def _format_output(df: pd.DataFrame) -> pd.DataFrame:
        """Select and round columns cleanly for display and downstream evaluation."""
        cols = [
            "tmdb_id",
            "movieId",
            "title",
            "release_year",
            "genres_str",
            "director",
            "cb_score",
            "predicted_rating",
            "hybrid_score",
            "contributing_methods",
            "is_personalised",
            "movie_rating_count",
            "vote_average",
            "overview",
            "explanation",
        ]
        existing = [c for c in cols if c in df.columns]
        out = df[existing].reset_index(drop=True).copy()
        for num_col in ("cb_score", "predicted_rating", "hybrid_score"):
            if num_col in out.columns:
                out[num_col] = out[num_col].round(4)
        return out


def main() -> None:
    """Demonstrate and test Stage 5 Hybrid recommendations across 3 scenarios."""
    for p in (TMDB_PATH, ML_MOVIES_PATH, ML_RATINGS_PATH, MAPPING_PATH):
        if not p.exists():
            print(f"Missing processed file: {p}. Run Stage 2 (`src/data_preprocessing.py`) first.")
            return

    tmdb_df = pd.read_csv(TMDB_PATH)
    ml_movies_df = pd.read_csv(ML_MOVIES_PATH)
    ml_ratings_df = pd.read_csv(ML_RATINGS_PATH)
    mapping_df = pd.read_csv(MAPPING_PATH)

    cb_model = ContentBasedRecommender().fit(tmdb_df)
    cf_model = CollaborativeRecommender(n_components=40).fit(ml_ratings_df, ml_movies_df)
    hybrid = HybridRecommender(cb_model, cf_model, mapping_df, cb_weight=0.4)

    print("=" * 72)
    print("STAGE 5: HYBRID RECOMMENDATION SYSTEM TESTS")
    print("=" * 72)
    print(f"Mapped TMDB <-> MovieLens bridges: {len(hybrid.tmdb_to_primary_ml):,} unique TMDB movies")

    # Scenario 1: User Profile + Seed Movie
    uid = 42
    seed_row, recs_1 = hybrid.recommend_for_user_and_movie(
        title="The Dark Knight", user_id=uid, top_n=5
    )
    print(f"\n--- Scenario 1: Seed='{seed_row['title']}' + User {uid} (Personalised, cb_weight=0.4) ---")
    for rank, row in enumerate(recs_1.itertuples(index=False), start=1):
        pred_str = "N/A" if pd.isna(row.predicted_rating) else f"{row.predicted_rating:.2f}"
        cb_str = "N/A" if pd.isna(row.cb_score) else f"{row.cb_score:.3f}"
        print(
            f"{rank}. {row.title} | Hybrid: {row.hybrid_score:.3f} "
            f"(CB={cb_str}, Pred={pred_str}) [{row.contributing_methods}]"
        )

    # Scenario 2: User Profile Only (Personalised across user's liked movies + SVD)
    recs_2 = hybrid.recommend_for_user(user_id=uid, top_n=5)
    print(f"\n--- Scenario 2: User {uid} Profile-Only Hybrid (cb_weight=0.4) ---")
    for rank, row in enumerate(recs_2.itertuples(index=False), start=1):
        pred_str = "N/A" if pd.isna(row.predicted_rating) else f"{row.predicted_rating:.2f}"
        cb_str = "N/A" if pd.isna(row.cb_score) else f"{row.cb_score:.3f}"
        print(
            f"{rank}. {row.title} | Hybrid: {row.hybrid_score:.3f} "
            f"(CB={cb_str}, Pred={pred_str}) [{row.contributing_methods}]"
        )

    # Scenario 3: Cold-Start User (Unknown user ID = 99999) + Seed Movie
    _, recs_3 = hybrid.recommend_for_user_and_movie(
        title="Toy Story", user_id=99999, top_n=5
    )
    print("\n--- Scenario 3: Seed='Toy Story' + Cold-Start User 99999 (Unpersonalised Fallback) ---")
    for rank, row in enumerate(recs_3.itertuples(index=False), start=1):
        print(
            f"{rank}. {row.title} | Hybrid: {row.hybrid_score:.3f} "
            f"| Personalised={row.is_personalised} [{row.contributing_methods}]"
        )


if __name__ == "__main__":
    main()
