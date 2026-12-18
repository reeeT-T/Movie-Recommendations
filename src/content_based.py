"""Stage 3: Content-Based Movie Recommendation Engine (TF-IDF + Cosine Similarity).

Loads the cleaned TMDB dataset from `data/processed/tmdb_cleaned.csv`,
transforms `metadata_soup` into TF-IDF vectors, computes cosine similarity
between movies on demand (memory-efficient), and returns top-N similar movie
recommendations with human-readable explanations.

Run from the project root to test recommendations:
    python src/content_based.py
"""

import ast
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_TMDB_PATH = PROJECT_ROOT / "data" / "processed" / "tmdb_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"


def _safe_parse_list(value: object) -> list[str]:
    """Convert a stringified Python list from CSV back into a list of strings."""
    if isinstance(value, list):
        return [str(x) for x in value]
    if pd.isna(value) or not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


class ContentBasedRecommender:
    """Recommends movies with similar metadata using TF-IDF and cosine similarity."""

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
    ) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
        )
        self.movies_df: pd.DataFrame = pd.DataFrame()
        self.tfidf_matrix = None
        self.id_to_index: dict[int, int] = {}

    def fit(self, tmdb_df: pd.DataFrame) -> "ContentBasedRecommender":
        """Fit the TF-IDF vectoriser on `metadata_soup` and build ID lookup tables."""
        df = tmdb_df.copy().reset_index(drop=True)
        df["metadata_soup"] = df["metadata_soup"].fillna("").astype(str)
        df["overview"] = df["overview"].fillna("").astype(str)
        df["genres_str"] = df["genres_str"].fillna("").astype(str)
        df["director"] = df["director"].fillna("").astype(str)
        df["cast_str"] = df["cast_str"].fillna("").astype(str)

        for list_col in ("genres_list", "keywords_list", "cast_list", "directors_list"):
            if list_col in df.columns:
                df[list_col] = df[list_col].apply(_safe_parse_list)
            else:
                df[list_col] = [[] for _ in range(len(df))]

        self.movies_df = df
        self.tfidf_matrix = self.vectorizer.fit_transform(df["metadata_soup"])
        self.id_to_index = {
            int(tmdb_id): idx for idx, tmdb_id in enumerate(df["tmdb_id"])
        }
        return self

    def search_movies(self, query: str, limit: int = 10) -> pd.DataFrame:
        """Search movies by title substring, ranking exact matches and popularity first."""
        if self.movies_df.empty or not query or not query.strip():
            return pd.DataFrame()

        q = query.strip().lower()
        title_lower = self.movies_df["title"].str.lower()
        mask = title_lower.str.contains(q, regex=False, na=False)
        matches = self.movies_df.loc[mask].copy()
        if matches.empty:
            return matches

        matches["_exact"] = (matches["title"].str.lower() == q).astype(int)
        matches = matches.sort_values(
            by=["_exact", "popularity"], ascending=[False, False]
        ).drop(columns=["_exact"])
        return matches.head(limit)

    def resolve_movie_index(
        self,
        title: Optional[str] = None,
        tmdb_id: Optional[int] = None,
        release_year: Optional[int] = None,
    ) -> int:
        """Resolve a `tmdb_id` or `title` (plus optional year) to a row index."""
        if self.movies_df.empty:
            raise ValueError("Model is not fitted yet. Call `fit()` first.")

        if tmdb_id is not None:
            tid = int(tmdb_id)
            if tid not in self.id_to_index:
                raise KeyError(f"TMDB ID {tid} was not found in the dataset.")
            return self.id_to_index[tid]

        if not title or not title.strip():
            raise ValueError("Provide either `tmdb_id` or a non-empty `title`.")

        q = title.strip().lower()
        exact = self.movies_df[self.movies_df["title"].str.lower() == q]
        if exact.empty:
            # Fallback to partial match if exact title wasn't typed
            partial = self.search_movies(title, limit=5)
            if partial.empty:
                raise KeyError(f"No movie found matching '{title}'.")
            candidates = partial
        else:
            candidates = exact

        if release_year is not None and "release_year" in candidates.columns:
            yr_matches = candidates[candidates["release_year"] == int(release_year)]
            if not yr_matches.empty:
                candidates = yr_matches

        best_row = candidates.sort_values("popularity", ascending=False).iloc[0]
        return int(best_row.name)

    def get_similarity_scores(self, tmdb_id: int) -> np.ndarray:
        """Compute cosine similarity between a TMDB movie and all TMDB movies."""
        idx = self.resolve_movie_index(tmdb_id=tmdb_id)
        return cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()

    def _build_explanation(self, query_row: pd.Series, rec_row: pd.Series) -> str:
        """Explain why a movie was recommended based on overlapping metadata."""
        reasons: list[str] = []

        shared_directors = sorted(
            set(query_row["directors_list"]) & set(rec_row["directors_list"])
        )
        if shared_directors:
            reasons.append(f"Same director: {', '.join(shared_directors)}")

        shared_cast = [
            actor
            for actor in query_row["cast_list"]
            if actor in set(rec_row["cast_list"])
        ]
        if shared_cast:
            reasons.append(f"Shared cast: {', '.join(shared_cast[:3])}")

        shared_genres = [
            g for g in query_row["genres_list"] if g in set(rec_row["genres_list"])
        ]
        if shared_genres:
            reasons.append(f"Shared genres: {', '.join(shared_genres[:3])}")

        shared_keywords = [
            kw
            for kw in query_row["keywords_list"]
            if kw in set(rec_row["keywords_list"])
        ]
        if shared_keywords:
            reasons.append(f"Shared themes: {', '.join(shared_keywords[:3])}")

        return " | ".join(reasons) if reasons else "Similar plot overview & tone"

    def recommend(
        self,
        title: Optional[str] = None,
        tmdb_id: Optional[int] = None,
        top_n: int = 10,
        release_year: Optional[int] = None,
        genre_filter: Optional[str] = None,
        min_vote_count: int = 0,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Return `(query_movie, recommendations_df)` for the requested movie."""
        idx = self.resolve_movie_index(
            title=title, tmdb_id=tmdb_id, release_year=release_year
        )
        query_row = self.movies_df.iloc[idx]

        # Check if query movie has enough text features after TF-IDF filtering
        has_metadata = self.tfidf_matrix[idx].nnz > 0
        df = self.movies_df.copy()

        if has_metadata:
            df["similarity_score"] = cosine_similarity(
                self.tfidf_matrix[idx], self.tfidf_matrix
            ).ravel()
            df["fallback_used"] = False
        else:
            df["similarity_score"] = 0.0
            df["fallback_used"] = True

        # Exclude the selected movie itself
        candidates = df.drop(index=idx)

        if genre_filter and genre_filter.strip() and genre_filter != "All":
            g = genre_filter.strip().lower()
            candidates = candidates[
                candidates["genres_str"].str.lower().str.contains(g, regex=False, na=False)
            ]

        if min_vote_count > 0:
            candidates = candidates[candidates["vote_count"] >= min_vote_count]

        if has_metadata:
            candidates = candidates.sort_values(
                by=["similarity_score", "popularity"], ascending=[False, False]
            )
        else:
            candidates = candidates.sort_values(
                by=["popularity", "vote_average"], ascending=[False, False]
            )

        recs = candidates.head(top_n).copy()
        if not recs.empty:
            recs["explanation"] = recs.apply(
                lambda row: (
                    "Popular fallback (insufficient metadata on source movie)"
                    if not has_metadata
                    else self._build_explanation(query_row, row)
                ),
                axis=1,
            )

        output_cols = [
            "tmdb_id",
            "title",
            "release_year",
            "genres_str",
            "director",
            "vote_average",
            "vote_count",
            "popularity",
            "similarity_score",
            "explanation",
            "overview",
            "fallback_used",
        ]
        existing_cols = [c for c in output_cols if c in recs.columns]
        return query_row, recs[existing_cols].reset_index(drop=True)

    def save(self, model_dir: Path = MODELS_DIR) -> Path:
        """Persist fitted TF-IDF vectoriser and matrix to `models/`."""
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / "content_based_tfidf.joblib"
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "tfidf_matrix": self.tfidf_matrix,
                "max_features": self.max_features,
                "ngram_range": self.ngram_range,
                "min_df": self.min_df,
            },
            artifact_path,
        )
        return artifact_path


def main() -> None:
    """Fit the content-based recommender on `tmdb_cleaned.csv` and run sample tests."""
    if not PROCESSED_TMDB_PATH.exists():
        print(
            f"Processed TMDB file not found at {PROCESSED_TMDB_PATH}.\n"
            "Please run `python src/data_preprocessing.py` (Stage 2) first."
        )
        return

    print(f"Loading cleaned TMDB dataset from: {PROCESSED_TMDB_PATH}")
    tmdb_df = pd.read_csv(PROCESSED_TMDB_PATH)

    recommender = ContentBasedRecommender()
    recommender.fit(tmdb_df)
    model_path = recommender.save()

    n_movies, n_features = recommender.tfidf_matrix.shape
    zero_vec_movies = int((recommender.tfidf_matrix.getnnz(axis=1) == 0).sum())

    print("\n" + "=" * 70)
    print("STAGE 3: CONTENT-BASED MODEL SUMMARY")
    print("=" * 70)
    print(f"Movies indexed:          {n_movies:,}")
    print(f"TF-IDF vocabulary size:  {n_features:,} features (1-2 ngrams, min_df=2)")
    print(f"Matrix non-zero entries: {recommender.tfidf_matrix.nnz:,}")
    print(f"Empty-vector fallbacks:  {zero_vec_movies:,}")
    print(f"Model saved to:          {model_path}")

    sample_queries = [
        ("Avatar", None),
        ("The Dark Knight", None),
        ("Toy Story", None),
        ("Batman", 1989),
    ]

    for title, year in sample_queries:
        query_movie, recs = recommender.recommend(title=title, release_year=year, top_n=5)
        yr_label = "N/A" if pd.isna(query_movie["release_year"]) else int(query_movie["release_year"])
        print("\n" + "-" * 70)
        print(
            f"Top 5 recommendations for: {query_movie['title']} ({yr_label}) "
            f"[TMDB ID: {query_movie['tmdb_id']} | Genres: {query_movie['genres_str']}]"
        )
        print("-" * 70)
        for rank, row in enumerate(recs.itertuples(index=False), start=1):
            rec_yr = "N/A" if pd.isna(row.release_year) else int(row.release_year)
            print(
                f"{rank}. {row.title} ({rec_yr}) — Similarity: {row.similarity_score:.4f}\n"
                f"   Genres: {row.genres_str}\n"
                f"   Why: {row.explanation}"
            )


if __name__ == "__main__":
    main()
