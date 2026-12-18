"""Stage 2: Data Cleaning, Metadata Processing, and Dataset Integration.

Loads raw TMDB 5000 and MovieLens (ml-latest-small) datasets, cleans missing
values and duplicates, parses structured metadata fields, creates a combined
content representation (`metadata_soup`), establishes a documented MovieLens <->
TMDB movie ID mapping, and saves processed datasets to `data/processed/`.

Run from the project root:
    python src/data_preprocessing.py
"""

import ast
import re
import unicodedata
from pathlib import Path
from typing import Optional

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TMDB_MOVIES_PATH = RAW_DIR / "tmdb_5000_movies.csv"
TMDB_CREDITS_PATH = RAW_DIR / "tmdb_5000_credits.csv"
ML_MOVIES_PATH = RAW_DIR / "ml-latest-small" / "movies.csv"
ML_RATINGS_PATH = RAW_DIR / "ml-latest-small" / "ratings.csv"
ML_LINKS_PATH = RAW_DIR / "ml-latest-small" / "links.csv"


def parse_json_names(raw_value: object, max_items: Optional[int] = None) -> list[str]:
    """Safely parse a JSON-like list of dicts and extract each item's `name`."""
    if pd.isna(raw_value) or not isinstance(raw_value, str) or not raw_value.strip():
        return []
    try:
        items = ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(items, list):
        return []
    names = [
        str(item["name"]).strip()
        for item in items
        if isinstance(item, dict) and item.get("name")
    ]
    return names[:max_items] if max_items is not None else names


def extract_directors(crew_value: object) -> list[str]:
    """Extract director name(s) from the TMDB `crew` JSON-like column."""
    if pd.isna(crew_value) or not isinstance(crew_value, str) or not crew_value.strip():
        return []
    try:
        crew_list = ast.literal_eval(crew_value)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(crew_list, list):
        return []
    return [
        str(member["name"]).strip()
        for member in crew_list
        if isinstance(member, dict)
        and member.get("job") == "Director"
        and member.get("name")
    ]


def clean_token(text: str) -> str:
    """Lowercase and collapse spaces/punctuation inside multi-word feature tokens."""
    cleaned = re.sub(r"[^a-zA-Z0-9]", "", text.lower())
    return cleaned


def clean_overview_text(text: object) -> str:
    """Normalize overview text to lowercase alphanumeric words."""
    if pd.isna(text) or not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())).strip()


def normalize_title(title: object) -> str:
    """Normalize a movie title for cross-dataset matching (handles accents & articles)."""
    if pd.isna(title) or not isinstance(title, str):
        return ""

    text = unicodedata.normalize("NFKD", title)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.strip().lower()

    # MovieLens often places leading articles at the end: "Matrix, The" -> "the matrix"
    for article in ("the", "a", "an"):
        suffix = f", {article}"
        if text.endswith(suffix):
            text = f"{article} {text[: -len(suffix)].strip()}"
            break

    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_ml_title_and_year(raw_title: str) -> tuple[str, Optional[int]]:
    """Split a MovieLens title like 'Toy Story (1995)' into ('Toy Story', 1995)."""
    match = re.match(r"^(.*?)\s*\((\d{4})\)\s*$", str(raw_title).strip())
    if match:
        return match.group(1).strip(), int(match.group(2))
    return str(raw_title).strip(), None


def load_and_clean_tmdb() -> tuple[pd.DataFrame, dict[str, int]]:
    """Load, merge, and clean TMDB 5000 movies & credits and build `metadata_soup`."""
    movies = pd.read_csv(TMDB_MOVIES_PATH)
    credits = pd.read_csv(TMDB_CREDITS_PATH)

    stats = {
        "raw_movies_rows": len(movies),
        "raw_credits_rows": len(credits),
        "exact_dup_movies": int(movies.duplicated().sum()),
        "exact_dup_credits": int(credits.duplicated().sum()),
        "dup_movie_ids": int(movies["id"].duplicated().sum()),
        "dup_titles": int(movies["title"].duplicated().sum()),
    }

    movies = movies.drop_duplicates(subset=["id"]).copy()
    credits = credits.drop_duplicates(subset=["movie_id"]).copy()

    # Merge on numeric ID; drop redundant credits title column
    credits_clean = credits.drop(columns=["title"], errors="ignore")
    tmdb = movies.merge(
        credits_clean, left_on="id", right_on="movie_id", how="inner"
    ).drop(columns=["movie_id"])

    # Clean missing values in key text/date fields
    tmdb["overview"] = tmdb["overview"].fillna("").astype(str).str.strip()
    tmdb["tagline"] = tmdb["tagline"].fillna("").astype(str).str.strip()
    tmdb["release_year"] = pd.to_datetime(
        tmdb["release_date"], errors="coerce"
    ).dt.year.astype("Int64")

    # Parse structured JSON-like fields
    tmdb["genres_list"] = tmdb["genres"].apply(parse_json_names)
    tmdb["keywords_list"] = tmdb["keywords"].apply(parse_json_names)
    tmdb["cast_list"] = tmdb["cast"].apply(lambda x: parse_json_names(x, max_items=5))
    tmdb["directors_list"] = tmdb["crew"].apply(extract_directors)

    # Create human-readable display fields
    tmdb["genres_str"] = tmdb["genres_list"].apply(lambda xs: ", ".join(xs))
    tmdb["cast_str"] = tmdb["cast_list"].apply(lambda xs: ", ".join(xs))
    tmdb["director"] = tmdb["directors_list"].apply(lambda xs: ", ".join(xs))

    # Build combined metadata text field for TF-IDF vectorisation
    def build_soup(row: pd.Series) -> str:
        overview_part = clean_overview_text(row["overview"])
        genres_part = " ".join(clean_token(g) for g in row["genres_list"])
        keywords_part = " ".join(clean_token(k) for k in row["keywords_list"])
        cast_part = " ".join(clean_token(c) for c in row["cast_list"])
        director_part = " ".join(clean_token(d) for d in row["directors_list"])
        parts = [overview_part, genres_part, keywords_part, cast_part, director_part]
        return " ".join(part for part in parts if part).strip()

    tmdb["metadata_soup"] = tmdb.apply(build_soup, axis=1)
    tmdb["norm_title"] = tmdb["title"].apply(normalize_title)
    tmdb["norm_original_title"] = tmdb["original_title"].apply(normalize_title)

    keep_cols = [
        "id",
        "title",
        "original_title",
        "norm_title",
        "norm_original_title",
        "release_date",
        "release_year",
        "overview",
        "tagline",
        "genres_str",
        "cast_str",
        "director",
        "genres_list",
        "keywords_list",
        "cast_list",
        "directors_list",
        "metadata_soup",
        "popularity",
        "vote_average",
        "vote_count",
        "runtime",
    ]
    tmdb_cleaned = tmdb[keep_cols].rename(columns={"id": "tmdb_id"}).reset_index(drop=True)
    return tmdb_cleaned, stats


def load_and_clean_movielens() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Load and clean MovieLens movies, ratings, and links datasets."""
    ml_movies = pd.read_csv(ML_MOVIES_PATH)
    ml_ratings = pd.read_csv(ML_RATINGS_PATH)
    ml_links = pd.read_csv(ML_LINKS_PATH) if ML_LINKS_PATH.exists() else pd.DataFrame()

    stats = {
        "raw_ml_movies": len(ml_movies),
        "raw_ml_ratings": len(ml_ratings),
        "exact_dup_ml_movies": int(ml_movies.duplicated().sum()),
        "dup_ml_titles": int(ml_movies["title"].duplicated().sum()),
        "exact_dup_ml_ratings": int(ml_ratings.duplicated().sum()),
        "dup_user_movie_pairs": int(ml_ratings.duplicated(subset=["userId", "movieId"]).sum()),
    }

    ml_movies = ml_movies.drop_duplicates(subset=["movieId"]).copy()
    parsed = ml_movies["title"].apply(extract_ml_title_and_year)
    ml_movies["clean_title"] = parsed.apply(lambda x: x[0])
    ml_movies["release_year"] = pd.Series(
        [x[1] for x in parsed], index=ml_movies.index, dtype="Int64"
    )
    ml_movies["norm_title"] = ml_movies["clean_title"].apply(normalize_title)
    ml_movies["genres_str"] = ml_movies["genres"].str.replace("|", ", ", regex=False)

    if not ml_links.empty:
        ml_links = ml_links.drop_duplicates(subset=["movieId"]).copy()
        ml_links["tmdbId"] = pd.to_numeric(ml_links["tmdbId"], errors="coerce").astype("Int64")
        ml_movies = ml_movies.merge(
            ml_links[["movieId", "imdbId", "tmdbId"]].rename(columns={"tmdbId": "link_tmdb_id"}),
            on="movieId",
            how="left",
        )
    else:
        ml_movies["imdbId"] = pd.NA
        ml_movies["link_tmdb_id"] = pd.NA

    # Clean ratings: drop nulls/duplicates and keep valid MovieLens rating range [0.5, 5.0]
    ml_ratings = ml_ratings.dropna(subset=["userId", "movieId", "rating"]).copy()
    ml_ratings = ml_ratings.sort_values("timestamp").drop_duplicates(
        subset=["userId", "movieId"], keep="last"
    )
    ml_ratings = ml_ratings[
        (ml_ratings["rating"] >= 0.5) & (ml_ratings["rating"] <= 5.0)
    ].reset_index(drop=True)

    return ml_movies, ml_ratings, ml_links, stats


def build_movie_id_mapping(
    tmdb_df: pd.DataFrame, ml_movies_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Match MovieLens movies to TMDB movies using metadata and verify with links.

    Matching hierarchy:
      1. Exact normalized title + exact release year (using TMDB `title`, then `original_title`).
      2. Unique normalized title within +-1 release year (handles festival vs theatrical dates).
      3. `links.csv` `tmdbId` cross-reference (catches alternate/foreign titles present in TMDB 5000).
    """
    tmdb_ids_set = set(tmdb_df["tmdb_id"].tolist())
    tmdb_lookup = tmdb_df.set_index("tmdb_id")

    # Build lookup dictionaries for fast, deterministic matching
    exact_title_year_map: dict[tuple[str, int], list[int]] = {}
    exact_orig_year_map: dict[tuple[str, int], list[int]] = {}
    norm_title_map: dict[str, list[tuple[int, Optional[int]]]] = {}

    for row in tmdb_df.itertuples(index=False):
        yr = None if pd.isna(row.release_year) else int(row.release_year)
        if row.norm_title and yr is not None:
            exact_title_year_map.setdefault((row.norm_title, yr), []).append(row.tmdb_id)
        if row.norm_original_title and yr is not None:
            exact_orig_year_map.setdefault((row.norm_original_title, yr), []).append(row.tmdb_id)
        if row.norm_title:
            norm_title_map.setdefault(row.norm_title, []).append((row.tmdb_id, yr))

    mapping_rows: list[dict] = []

    for row in ml_movies_df.itertuples(index=False):
        ml_id = int(row.movieId)
        ml_yr = None if pd.isna(row.release_year) else int(row.release_year)
        norm_t = row.norm_title
        link_tid = None if pd.isna(row.link_tmdb_id) else int(row.link_tmdb_id)

        matched_tmdb_id: Optional[int] = None
        match_method = "unmatched"

        # Step 1a: Exact normalized title + exact release year
        if norm_t and ml_yr is not None:
            candidates = exact_title_year_map.get((norm_t, ml_yr), [])
            if len(candidates) == 1:
                matched_tmdb_id = candidates[0]
                match_method = "exact_title_year"
            elif len(candidates) > 1 and link_tid in candidates:
                matched_tmdb_id = link_tid
                match_method = "exact_title_year_disambiguated"

        # Step 1b: Exact normalized original_title + exact release year
        if matched_tmdb_id is None and norm_t and ml_yr is not None:
            candidates = exact_orig_year_map.get((norm_t, ml_yr), [])
            if len(candidates) == 1:
                matched_tmdb_id = candidates[0]
                match_method = "exact_original_title_year"
            elif len(candidates) > 1 and link_tid in candidates:
                matched_tmdb_id = link_tid
                match_method = "exact_original_title_year_disambiguated"

        # Step 2: Unique normalized title within +-1 year (avoid overriding explicit different link_tmdb_id)
        if matched_tmdb_id is None and norm_t and ml_yr is not None:
            tol_candidates = [
                tid
                for tid, tyr in norm_title_map.get(norm_t, [])
                if tyr is not None and abs(tyr - ml_yr) <= 1
            ]
            if len(tol_candidates) == 1 and (
                link_tid is None or link_tid == tol_candidates[0]
            ):
                matched_tmdb_id = tol_candidates[0]
                match_method = "title_year_tol_1"

        # Step 3: Cross-reference via links.csv tmdbId (for alternate/foreign titles)
        if matched_tmdb_id is None and link_tid is not None and link_tid in tmdb_ids_set:
            matched_tmdb_id = link_tid
            match_method = "links_tmdb_id"

        if matched_tmdb_id is not None:
            tmdb_row = tmdb_lookup.loc[matched_tmdb_id]
            link_agrees = (
                pd.NA
                if link_tid is None
                else bool(link_tid == matched_tmdb_id)
            )
            mapping_rows.append(
                {
                    "ml_movieId": ml_id,
                    "ml_title": row.title,
                    "ml_clean_title": row.clean_title,
                    "ml_year": row.release_year,
                    "tmdb_id": int(matched_tmdb_id),
                    "tmdb_title": tmdb_row["title"],
                    "tmdb_year": tmdb_row["release_year"],
                    "match_method": match_method,
                    "link_tmdb_id": row.link_tmdb_id,
                    "link_agrees": link_agrees,
                }
            )

    matched_df = pd.DataFrame(mapping_rows)

    # If a TMDB movie already has a link-verified MovieLens match, drop conflicting knockoff collisions
    if not matched_df.empty:
        verified_tmdb_ids = set(
            matched_df.loc[matched_df["link_agrees"] == True, "tmdb_id"].tolist()  # noqa: E712
        )
        conflict_mask = (
            matched_df["tmdb_id"].isin(verified_tmdb_ids)
            & (matched_df["link_agrees"] == False)  # noqa: E712
        )
        matched_df = matched_df[~conflict_mask].reset_index(drop=True)

    matched_ml_ids = set(matched_df["ml_movieId"].tolist()) if not matched_df.empty else set()
    matched_tmdb_ids = set(matched_df["tmdb_id"].tolist()) if not matched_df.empty else set()

    unmatched_ml = ml_movies_df[~ml_movies_df["movieId"].isin(matched_ml_ids)][
        ["movieId", "title", "clean_title", "release_year", "genres", "link_tmdb_id"]
    ].reset_index(drop=True)

    unmatched_tmdb = tmdb_df[~tmdb_df["tmdb_id"].isin(matched_tmdb_ids)][
        ["tmdb_id", "title", "original_title", "release_year", "vote_count", "popularity"]
    ].reset_index(drop=True)

    return matched_df, unmatched_ml, unmatched_tmdb


def save_integration_report(
    tmdb_df: pd.DataFrame,
    ml_movies_df: pd.DataFrame,
    ml_ratings_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    unmatched_ml: pd.DataFrame,
    unmatched_tmdb: pd.DataFrame,
    tmdb_stats: dict[str, int],
    ml_stats: dict[str, int],
) -> Path:
    """Write a markdown summary documenting dataset cleaning and ID matching."""
    method_counts = matched_df["match_method"].value_counts().to_dict() if not matched_df.empty else {}
    many_to_one = (
        matched_df[matched_df.duplicated(subset=["tmdb_id"], keep=False)]
        .sort_values(["tmdb_id", "ml_movieId"])
        if not matched_df.empty
        else pd.DataFrame()
    )
    disagreements = (
        matched_df[matched_df["link_agrees"] == False]  # noqa: E712
        if not matched_df.empty
        else pd.DataFrame()
    )

    lines = [
        "# Stage 2: Dataset Cleaning & Integration Report",
        "",
        "## 1. Cleaning Summary",
        f"- **TMDB 5000:** Merged {tmdb_stats['raw_movies_rows']:,} movie rows with {tmdb_stats['raw_credits_rows']:,} credit rows -> **{len(tmdb_df):,}** cleaned movies.",
        f"  - Exact duplicate rows removed/checked: movies={tmdb_stats['exact_dup_movies']}, credits={tmdb_stats['exact_dup_credits']}",
        f"  - Duplicate TMDB titles (remakes across different years): **{tmdb_stats['dup_titles']}**",
        f"- **MovieLens (`ml-latest-small`):** Loaded {ml_stats['raw_ml_movies']:,} movies and {ml_stats['raw_ml_ratings']:,} ratings -> **{len(ml_movies_df):,}** movies and **{len(ml_ratings_df):,}** cleaned ratings.",
        f"  - Duplicate MovieLens titles: **{ml_stats['dup_ml_titles']}**",
        f"  - Duplicate `(userId, movieId)` rating pairs: **{ml_stats['dup_user_movie_pairs']}**",
        "",
        "## 2. Matching Methodology",
        "TMDB IDs and MovieLens IDs come from independent databases and are **not** interchangeable. Movies were matched using:",
        "1. **Exact Normalized Title + Exact Release Year** (`exact_title_year` / `exact_original_title_year`): normalizes case, Unicode accents, punctuation, `&` -> `and`, and MovieLens trailing articles (e.g., `Matrix, The` -> `the matrix`).",
        "2. **Normalized Title with +/-1 Year Tolerance** (`title_year_tol_1`): captures unique matches where festival vs theatrical release dates differ by 1 year.",
        "3. **`links.csv` `tmdbId` Cross-Reference** (`links_tmdb_id`): captures remaining matches (such as foreign-language or alternate titles) whose `tmdbId` exists in TMDB 5000.",
        "",
        "## 3. Integration Results",
        f"- **Matched MovieLens movies:** {len(matched_df):,} / {len(ml_movies_df):,}",
        f"- **Unique TMDB movies matched:** {matched_df['tmdb_id'].nunique():,} / {len(tmdb_df):,}",
        f"- **Unmatched MovieLens movies:** {len(unmatched_ml):,}",
        f"- **Unmatched TMDB movies:** {len(unmatched_tmdb):,}",
        f"- **Many-to-one mappings (duplicate MovieLens IDs pointing to the same TMDB movie):** {len(many_to_one):,} rows",
        f"- **Metadata match vs `links.csv` `tmdbId` discrepancies:** {len(disagreements):,} rows",
        "",
        "### Matches by Method",
    ]
    for method, count in method_counts.items():
        lines.append(f"- `{method}`: {count:,}")

    report_path = PROCESSED_DIR / "integration_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    """Run Stage 2 preprocessing, ID mapping, and save processed outputs."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("1/4 Cleaning and merging TMDB 5000 datasets...")
    tmdb_df, tmdb_stats = load_and_clean_tmdb()

    print("2/4 Cleaning MovieLens datasets...")
    ml_movies_df, ml_ratings_df, _, ml_stats = load_and_clean_movielens()

    print("3/4 Building MovieLens <-> TMDB movie ID mapping...")
    matched_df, unmatched_ml, unmatched_tmdb = build_movie_id_mapping(tmdb_df, ml_movies_df)

    # Attach matched tmdb_id back to movielens_movies_cleaned for downstream convenience
    ml_movies_enriched = ml_movies_df.merge(
        matched_df[["ml_movieId", "tmdb_id", "match_method"]],
        left_on="movieId",
        right_on="ml_movieId",
        how="left",
    ).drop(columns=["ml_movieId"])
    ml_movies_enriched["tmdb_id"] = ml_movies_enriched["tmdb_id"].astype("Int64")
    ml_movies_enriched["match_method"] = ml_movies_enriched["match_method"].fillna("unmatched")

    print("4/4 Saving processed datasets and integration report...")
    tmdb_df.to_csv(PROCESSED_DIR / "tmdb_cleaned.csv", index=False)
    ml_movies_enriched.to_csv(PROCESSED_DIR / "movielens_movies_cleaned.csv", index=False)
    ml_ratings_df.to_csv(PROCESSED_DIR / "movielens_ratings_cleaned.csv", index=False)
    matched_df.to_csv(PROCESSED_DIR / "movie_id_mapping.csv", index=False)
    unmatched_ml.to_csv(PROCESSED_DIR / "unmatched_movielens.csv", index=False)
    unmatched_tmdb.to_csv(PROCESSED_DIR / "unmatched_tmdb.csv", index=False)

    report_path = save_integration_report(
        tmdb_df,
        ml_movies_enriched,
        ml_ratings_df,
        matched_df,
        unmatched_ml,
        unmatched_tmdb,
        tmdb_stats,
        ml_stats,
    )

    print("\n" + "=" * 65)
    print("STAGE 2 PREPROCESSING SUMMARY")
    print("=" * 65)
    print(f"TMDB cleaned movies saved:      {len(tmdb_df):,}")
    print(f"MovieLens cleaned movies saved: {len(ml_movies_enriched):,}")
    print(f"MovieLens cleaned ratings saved:{len(ml_ratings_df):,}")
    print(f"Matched MovieLens -> TMDB rows: {len(matched_df):,}")
    print(f"Unique TMDB movies matched:     {matched_df['tmdb_id'].nunique():,}")
    print(f"Unmatched MovieLens movies:     {len(unmatched_ml):,}")
    print(f"Unmatched TMDB movies:          {len(unmatched_tmdb):,}")
    print("\nMatch breakdown:")
    for method, cnt in matched_df["match_method"].value_counts().items():
        print(f"  - {method}: {cnt:,}")
    many_to_one = matched_df[matched_df.duplicated(subset=["tmdb_id"], keep=False)]
    disagreements = matched_df[matched_df["link_agrees"] == False]  # noqa: E712
    print(f"\nDuplicate/many-to-one mapping rows: {len(many_to_one):,}")
    print(f"Metadata vs links.csv discrepancies: {len(disagreements):,}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
