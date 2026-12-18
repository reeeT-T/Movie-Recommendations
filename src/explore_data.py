"""Stage 1: Dataset Inspection and Initial Exploratory Data Analysis (EDA).

Run from the project root:
    python src/explore_data.py
"""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

EXPECTED_FILES = {
    "tmdb_movies": RAW_DATA_DIR / "tmdb_5000_movies.csv",
    "tmdb_credits": RAW_DATA_DIR / "tmdb_5000_credits.csv",
    "ml_movies": RAW_DATA_DIR / "ml-latest-small" / "movies.csv",
    "ml_ratings": RAW_DATA_DIR / "ml-latest-small" / "ratings.csv",
    "ml_links": RAW_DATA_DIR / "ml-latest-small" / "links.csv",
    "ml_tags": RAW_DATA_DIR / "ml-latest-small" / "tags.csv",
}


def inspect_dataframe(name: str, df: pd.DataFrame) -> None:
    """Print shape, columns, data types, missing values, and exact duplicates."""
    print("=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Exact duplicate rows: {df.duplicated().sum():,}")

    summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "non_null_count": df.notna().sum(),
        }
    )
    print("\nColumns, Data Types, and Missing Values:")
    print(summary.to_string())

    print("\nSample rows (first 2):")
    print(df.head(2).to_string())
    print()


def explore_tmdb(movies_path: Path, credits_path: Path) -> None:
    """Inspect TMDB 5000 movies and credits datasets."""
    tmdb_movies = pd.read_csv(movies_path)
    tmdb_credits = pd.read_csv(credits_path)

    inspect_dataframe("TMDB 5000 Movies (tmdb_5000_movies.csv)", tmdb_movies)
    inspect_dataframe("TMDB 5000 Credits (tmdb_5000_credits.csv)", tmdb_credits)

    print("-" * 70)
    print("TMDB INITIAL EDA & KEY CHECKS")
    print("-" * 70)
    print(f"Unique movie IDs in tmdb_movies: {tmdb_movies['id'].nunique():,}")
    print(f"Unique movie_ids in tmdb_credits: {tmdb_credits['movie_id'].nunique():,}")
    print(f"Duplicate titles in tmdb_movies: {tmdb_movies['title'].duplicated().sum():,}")

    dup_titles = tmdb_movies[tmdb_movies["title"].duplicated(keep=False)][
        ["id", "title", "release_date", "popularity"]
    ].sort_values("title")
    if not dup_titles.empty:
        print("\nMovies sharing the same title in TMDB (e.g. remakes):")
        print(dup_titles.to_string(index=False))

    num_cols = ["budget", "popularity", "revenue", "runtime", "vote_average", "vote_count"]
    existing_num_cols = [c for c in num_cols if c in tmdb_movies.columns]
    print("\nNumerical Summary (TMDB Movies):")
    print(tmdb_movies[existing_num_cols].describe().round(2).to_string())
    print()


def explore_movielens(
    movies_path: Path,
    ratings_path: Path,
    links_path: Path,
    tags_path: Path,
) -> None:
    """Inspect MovieLens small datasets and compute initial rating statistics."""
    ml_movies = pd.read_csv(movies_path)
    ml_ratings = pd.read_csv(ratings_path)

    inspect_dataframe("MovieLens Movies (movies.csv)", ml_movies)
    inspect_dataframe("MovieLens Ratings (ratings.csv)", ml_ratings)

    if links_path.exists():
        ml_links = pd.read_csv(links_path)
        inspect_dataframe("MovieLens Links (links.csv)", ml_links)

    if tags_path.exists():
        ml_tags = pd.read_csv(tags_path)
        inspect_dataframe("MovieLens Tags (tags.csv)", ml_tags)

    print("-" * 70)
    print("MOVIELENS INITIAL EDA & MATRIX SPARSITY")
    print("-" * 70)
    n_users = ml_ratings["userId"].nunique()
    n_rated_movies = ml_ratings["movieId"].nunique()
    n_total_movies = ml_movies["movieId"].nunique()
    n_ratings = len(ml_ratings)

    matrix_cells = n_users * n_rated_movies
    density = (n_ratings / matrix_cells) * 100
    sparsity = 100 - density

    print(f"Total ratings: {n_ratings:,}")
    print(f"Unique users in ratings: {n_users:,}")
    print(f"Unique movies in ratings: {n_rated_movies:,} (out of {n_total_movies:,} in movies.csv)")
    print(f"User-Item matrix size: {n_users:,} x {n_rated_movies:,} = {matrix_cells:,} cells")
    print(f"Matrix density: {density:.2f}% | Sparsity: {sparsity:.2f}%")

    dup_user_movie = ml_ratings.duplicated(subset=["userId", "movieId"]).sum()
    print(f"Duplicate (userId, movieId) pairs in ratings: {dup_user_movie:,}")
    print(f"Duplicate titles in MovieLens movies.csv: {ml_movies['title'].duplicated().sum():,}")

    print("\nRating Distribution:")
    rating_counts = ml_ratings["rating"].value_counts().sort_index()
    for score, count in rating_counts.items():
        pct = (count / n_ratings) * 100
        print(f"  Rating {score:>3}: {count:>6,} ({pct:5.2f}%)")

    user_activity = ml_ratings.groupby("userId")["rating"].count()
    movie_popularity = ml_ratings.groupby("movieId")["rating"].count()
    print("\nRatings per User summary:")
    print(user_activity.describe().round(2).to_string())
    print("\nRatings per Movie summary:")
    print(movie_popularity.describe().round(2).to_string())
    print()


def main() -> None:
    """Verify raw files exist and run Stage 1 exploration."""
    print(f"Checking raw datasets in: {RAW_DATA_DIR}\n")

    required_keys = ["tmdb_movies", "tmdb_credits", "ml_movies", "ml_ratings"]
    missing = [
        (key, EXPECTED_FILES[key])
        for key in required_keys
        if not EXPECTED_FILES[key].exists()
    ]

    if missing:
        print("Missing required dataset files:")
        for key, path in missing:
            print(f"  - [{key}] Expected at: {path}")
        print(
            "\nPlease download the TMDB 5000 CSV files and MovieLens ml-latest-small "
            "into data/raw/ as described in the Stage 1 guide, then re-run this script."
        )
        return

    explore_tmdb(EXPECTED_FILES["tmdb_movies"], EXPECTED_FILES["tmdb_credits"])
    explore_movielens(
        EXPECTED_FILES["ml_movies"],
        EXPECTED_FILES["ml_ratings"],
        EXPECTED_FILES["ml_links"],
        EXPECTED_FILES["ml_tags"],
    )
    print("Stage 1 dataset inspection complete.")


if __name__ == "__main__":
    main()
