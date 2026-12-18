"""Stage 6: Leakage-Free Model Evaluation (RMSE, Precision@K, Recall@K).

Evaluates:
  1. Rating prediction accuracy (RMSE & MAE) for Global Mean, Bias Baseline,
     and Bias + TruncatedSVD on a chronological 80/20 per-user train/test split.
  2. Top-K ranking quality (Precision@K and Recall@K for K=5, 10) comparing:
       - Popularity Baseline (non-personalised)
       - Content-Based Filtering (User TF-IDF profile)
       - Collaborative Filtering (Bias + TruncatedSVD)
       - Hybrid Recommender (blended CB + CF)

All models are fitted ONLY on `train_df` so zero test-set information leaks.
Measured results are saved to `data/processed/evaluation_results.csv` and
`data/processed/evaluation_report.md`.

Run from the project root:
    python src/evaluation.py
"""

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from content_based import ContentBasedRecommender
from collaborative_filtering import CollaborativeRecommender
from hybrid_recommender import HybridRecommender


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TMDB_PATH = PROCESSED_DIR / "tmdb_cleaned.csv"
ML_MOVIES_PATH = PROCESSED_DIR / "movielens_movies_cleaned.csv"
ML_RATINGS_PATH = PROCESSED_DIR / "movielens_ratings_cleaned.csv"
MAPPING_PATH = PROCESSED_DIR / "movie_id_mapping.csv"


def chronological_user_split(
    ratings_df: pd.DataFrame, test_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings chronologically (earliest -> train, latest -> test)."""
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_df in ratings_df.groupby("userId", sort=True):
        ordered = user_df.sort_values("timestamp", kind="mergesort")
        n_total = len(ordered)
        n_test = max(1, int(round(n_total * test_ratio)))
        n_train = n_total - n_test
        if n_train < 1:
            train_parts.append(ordered)
            continue
        train_parts.append(ordered.iloc[:n_train])
        test_parts.append(ordered.iloc[n_train:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


def compute_rmse_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute Root Mean Squared Error and Mean Absolute Error."""
    errors = y_true - y_pred
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return rmse, mae


def evaluate_rating_prediction(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cf_model: CollaborativeRecommender,
) -> pd.DataFrame:
    """Compare Global Mean, Bias Baseline, and Bias + TruncatedSVD on RMSE/MAE."""
    y_true = test_df["rating"].to_numpy(dtype=float)

    # 1. Global mean baseline
    global_preds = np.full(len(test_df), cf_model.global_mean, dtype=float)
    g_rmse, g_mae = compute_rmse_mae(y_true, global_preds)

    # 2. Bias-only baseline (global_mean + user_bias + item_bias, no latent SVD terms)
    bias_preds = np.empty(len(test_df), dtype=float)
    for i, (uid, mid) in enumerate(
        zip(test_df["userId"].to_numpy(), test_df["movieId"].to_numpy())
    ):
        u_idx = cf_model.user_to_idx.get(int(uid))
        m_idx = cf_model.movie_to_idx.get(int(mid))
        u_b = cf_model.user_biases[u_idx] if u_idx is not None else 0.0
        i_b = cf_model.item_biases[m_idx] if m_idx is not None else 0.0
        bias_preds[i] = np.clip(cf_model.global_mean + u_b + i_b, 0.5, 5.0)
    b_rmse, b_mae = compute_rmse_mae(y_true, bias_preds)

    # 3. Full Bias + TruncatedSVD
    svd_preds = cf_model.predict_for_pairs(test_df)
    s_rmse, s_mae = compute_rmse_mae(y_true, svd_preds)

    return pd.DataFrame(
        [
            {"Model": "Global Mean Baseline", "RMSE": round(g_rmse, 4), "MAE": round(g_mae, 4)},
            {"Model": "User + Movie Bias Baseline", "RMSE": round(b_rmse, 4), "MAE": round(b_mae, 4)},
            {"Model": "Bias + TruncatedSVD (k=40)", "RMSE": round(s_rmse, 4), "MAE": round(s_mae, 4)},
        ]
    )


def _minmax_array(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D numpy array to [0, 1]."""
    amin = float(arr.min())
    amax = float(arr.max())
    if amax - amin <= 1e-12:
        return np.full_like(arr, 1.0 if amax > 0 else 0.0, dtype=float)
    return (arr - amin) / (amax - amin)


def evaluate_ranking_shared_catalog(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cb_model: ContentBasedRecommender,
    cf_model: CollaborativeRecommender,
    hybrid: HybridRecommender,
    k_values: tuple[int, ...] = (5, 10),
    relevance_threshold: float = 4.0,
    cb_weight: float = 0.4,
    min_train_ratings_per_movie: int = 5,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Evaluate Precision@K and Recall@K fairly over the shared TMDB-mapped catalog.

    Each model ranks the exact same pool of candidate movies (TMDB-mapped movies
    present in `train_df` with >= `min_train_ratings_per_movie`, excluding movies
    already rated by the user in `train_df`).
    """
    # Candidate pool: MovieLens movies that have both a TMDB mapping and enough training ratings
    eligible_stats = cf_model.movie_stats[
        (cf_model.movie_stats["movie_rating_count"] >= min_train_ratings_per_movie)
        & (cf_model.movie_stats["movieId"].isin(hybrid.ml_to_tmdb.keys()))
    ].copy()

    cand_ml_ids = eligible_stats["movieId"].to_numpy(dtype=int)
    cand_tmdb_ids = np.array([hybrid.ml_to_tmdb[mid] for mid in cand_ml_ids], dtype=int)
    cand_tmdb_indices = np.array(
        [cb_model.id_to_index[tid] for tid in cand_tmdb_ids], dtype=int
    )
    cand_damped_pop = eligible_stats["damped_mean"].to_numpy(dtype=float)
    cand_ml_to_pos = {mid: pos for pos, mid in enumerate(cand_ml_ids)}
    cand_set = set(cand_ml_ids.tolist())

    # Relevant test items per user (within the shared evaluable catalog)
    rel_test = test_df[
        (test_df["rating"] >= relevance_threshold)
        & (test_df["movieId"].isin(cand_set))
    ]
    user_relevant: dict[int, set[int]] = (
        rel_test.groupby("userId")["movieId"].apply(set).to_dict()
    )

    metrics: dict[str, dict[int, dict[str, list[float]]]] = {
        name: {k: {"precision": [], "recall": []} for k in k_values}
        for name in (
            "Popularity Baseline",
            "Content-Based (User TF-IDF)",
            "Collaborative Filtering (SVD)",
            f"Hybrid (CB={cb_weight:.1f}, CF={1 - cb_weight:.1f})",
        )
    }

    evaluated_users = 0
    for uid, relevant_items in user_relevant.items():
        if not relevant_items or not cf_model.is_known_user(uid):
            continue

        rated_train = cf_model.user_rated_movies.get(uid, set())
        # Mask out movies already seen in training
        valid_mask = np.array([mid not in rated_train for mid in cand_ml_ids], dtype=bool)
        if not valid_mask.any():
            continue

        # Build scores on candidate pool
        cb_full, _ = hybrid._get_user_content_scores(uid)
        if cb_full is None:
            continue

        cf_series = cf_model.predict_all_for_user(uid)
        cf_scores_all = cf_series.reindex(cand_ml_ids).to_numpy(dtype=float)
        cb_scores_all = cb_full[cand_tmdb_indices]

        valid_ml_ids = cand_ml_ids[valid_mask]
        pop_scores = cand_damped_pop[valid_mask]
        cb_scores = cb_scores_all[valid_mask]
        cf_scores = cf_scores_all[valid_mask]

        hybrid_scores = cb_weight * _minmax_array(cb_scores) + (
            1.0 - cb_weight
        ) * _minmax_array(cf_scores)

        model_rankings: dict[str, np.ndarray] = {
            "Popularity Baseline": valid_ml_ids[np.argsort(-pop_scores)],
            "Content-Based (User TF-IDF)": valid_ml_ids[np.argsort(-cb_scores)],
            "Collaborative Filtering (SVD)": valid_ml_ids[np.argsort(-cf_scores)],
            f"Hybrid (CB={cb_weight:.1f}, CF={1 - cb_weight:.1f})": valid_ml_ids[
                np.argsort(-hybrid_scores)
            ],
        }

        evaluated_users += 1
        for model_name, ranked_ids in model_rankings.items():
            for k in k_values:
                top_k = set(ranked_ids[:k].tolist())
                hits = len(top_k & relevant_items)
                metrics[model_name][k]["precision"].append(hits / k)
                metrics[model_name][k]["recall"].append(hits / len(relevant_items))

    rows: list[dict] = []
    for model_name, k_dict in metrics.items():
        row: dict[str, object] = {"Model": model_name}
        for k in k_values:
            p_mean = float(np.mean(k_dict[k]["precision"])) if k_dict[k]["precision"] else 0.0
            r_mean = float(np.mean(k_dict[k]["recall"])) if k_dict[k]["recall"] else 0.0
            row[f"Precision@{k}"] = round(p_mean, 4)
            row[f"Recall@{k}"] = round(r_mean, 4)
        rows.append(row)

    meta = {
        "evaluated_users": evaluated_users,
        "candidate_movies": len(cand_ml_ids),
    }
    return pd.DataFrame(rows), meta


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GitHub-flavored markdown table without extra deps."""
    headers = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def save_evaluation_outputs(
    rmse_df: pd.DataFrame,
    ranking_df: pd.DataFrame,
    split_info: dict[str, int],
    ranking_meta: dict[str, int],
) -> tuple[Path, Path]:
    """Save measured evaluation tables and markdown summary to `data/processed/`."""
    csv_path = PROCESSED_DIR / "evaluation_results.csv"
    ranking_df.to_csv(csv_path, index=False)

    md_lines = [
        "# Stage 6: Model Evaluation Report",
        "",
        "## 1. Evaluation Methodology (Leakage-Free)",
        f"- **Split Strategy:** Per-user chronological 80/20 split (`{split_info['train_rows']:,}` training ratings, `{split_info['test_rows']:,}` held-out test ratings across `{split_info['n_users']:,}` users).",
        "- **Zero Leakage:** Collaborative Filtering (`TruncatedSVD`, `k=40`) and the Hybrid user content profiles were fitted exclusively on training ratings.",
        f"- **Relevance Definition:** Held-out test ratings `>= 4.0` stars.",
        f"- **Shared Evaluable Catalog:** `{ranking_meta['candidate_movies']:,}` TMDB-mapped MovieLens movies (with `>= 5` training ratings), evaluated across `{ranking_meta['evaluated_users']:,}` users who had at least one relevant held-out test movie.",
        "",
        "## 2. Rating Prediction Accuracy (All Held-Out Test Ratings)",
        _df_to_markdown(rmse_df),
        "",
        "## 3. Top-K Ranking Comparison (Precision@K & Recall@K)",
        _df_to_markdown(ranking_df),
        "",
    ]
    md_path = PROCESSED_DIR / "evaluation_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return csv_path, md_path


def main() -> None:
    """Run Stage 6 leakage-free evaluation and print measured results."""
    for p in (TMDB_PATH, ML_MOVIES_PATH, ML_RATINGS_PATH, MAPPING_PATH):
        if not p.exists():
            print(f"Missing processed file: {p}. Run Stage 2 (`src/data_preprocessing.py`) first.")
            return

    tmdb_df = pd.read_csv(TMDB_PATH)
    ml_movies_df = pd.read_csv(ML_MOVIES_PATH)
    ratings_df = pd.read_csv(ML_RATINGS_PATH)
    mapping_df = pd.read_csv(MAPPING_PATH)

    print("1/4 Creating per-user chronological 80/20 train/test split...")
    train_df, test_df = chronological_user_split(ratings_df, test_ratio=0.2)
    split_info = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "n_users": int(ratings_df["userId"].nunique()),
    }

    print("2/4 Fitting Content-Based and Collaborative Filtering models on train_df...")
    cb_model = ContentBasedRecommender().fit(tmdb_df)
    cf_model = CollaborativeRecommender(n_components=40).fit(train_df, ml_movies_df)
    hybrid = HybridRecommender(cb_model, cf_model, mapping_df, cb_weight=0.4)

    print("3/4 Evaluating RMSE / MAE on held-out test ratings...")
    rmse_df = evaluate_rating_prediction(train_df, test_df, cf_model)

    print("4/4 Evaluating Precision@K and Recall@K across models...")
    ranking_df, ranking_meta = evaluate_ranking_shared_catalog(
        train_df=train_df,
        test_df=test_df,
        cb_model=cb_model,
        cf_model=cf_model,
        hybrid=hybrid,
        k_values=(5, 10),
        relevance_threshold=4.0,
        cb_weight=0.4,
        min_train_ratings_per_movie=5,
    )

    csv_path, md_path = save_evaluation_outputs(
        rmse_df, ranking_df, split_info, ranking_meta
    )

    print("\n" + "=" * 72)
    print("STAGE 6: MODEL EVALUATION RESULTS (ACTUAL MEASURED)")
    print("=" * 72)
    print(
        f"Train ratings: {split_info['train_rows']:,} | "
        f"Test ratings: {split_info['test_rows']:,} | "
        f"Users: {split_info['n_users']:,}"
    )
    print(
        f"Ranking catalog: {ranking_meta['candidate_movies']:,} TMDB-mapped movies | "
        f"Evaluated users: {ranking_meta['evaluated_users']:,}\n"
    )
    print("--- Rating Prediction (Held-Out Test Set) ---")
    print(rmse_df.to_string(index=False))
    print("\n--- Top-K Ranking Comparison (Relevant = Test Rating >= 4.0) ---")
    print(ranking_df.to_string(index=False))
    print(f"\nSaved results to: {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
