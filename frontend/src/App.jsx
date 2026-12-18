import { useEffect, useState } from "react";
import { api } from "./api";
import MovieCard from "./components/MovieCard";
import MovieSearchPicker from "./components/MovieSearchPicker";
import UserSelector from "./components/UserSelector";

const TABS = [
  { id: "overview", label: "Overview & Popular" },
  { id: "content", label: "Content-Based Filtering" },
  { id: "collaborative", label: "Collaborative Filtering" },
  { id: "hybrid", label: "Hybrid Recommender" },
  { id: "evaluation", label: "Model Evaluation" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [bootError, setBootError] = useState("");

  useEffect(() => {
    api
      .getOverview()
      .then(setOverview)
      .catch((err) => setBootError(err.message || "Failed to connect to FastAPI backend."));
  }, []);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div>
          <h1 className="app-title">Personalised Movie Recommendation Engine</h1>
          <p className="app-subtitle">
            Combining TF-IDF Content-Based Filtering (TMDB 5000) and Bias + TruncatedSVD
            Collaborative Filtering (MovieLens) into a Hybrid Recommender.
          </p>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Recommendation views">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`nav-tab ${activeTab === tab.id ? "active" : ""}`}
            onClick={() => setActiveTab(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      {bootError ? (
        <div className="banner error">
          <strong>Backend connection error:</strong> {bootError}. Make sure FastAPI is running via{" "}
          <code>uvicorn app.api:app --reload --port 8000</code>.
        </div>
      ) : !overview ? (
        <div className="loading">Loading datasets and fitting recommendation models...</div>
      ) : (
        <>
          {activeTab === "overview" && <OverviewTab overview={overview} />}
          {activeTab === "content" && <ContentTab genres={overview.genres} />}
          {activeTab === "collaborative" && (
            <CollaborativeTab genres={overview.genres} userIds={overview.user_ids} />
          )}
          {activeTab === "hybrid" && (
            <HybridTab genres={overview.genres} userIds={overview.user_ids} />
          )}
          {activeTab === "evaluation" && <EvaluationTab />}
        </>
      )}
    </div>
  );
}

function OverviewTab({ overview }) {
  const [genre, setGenre] = useState("All");
  const [minVotes, setMinVotes] = useState(250);
  const [limit, setLimit] = useState(12);
  const [movies, setMovies] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setLoading(true);
    setError("");
    api
      .getPopular(genre, minVotes, limit)
      .then((res) => setMovies(res.movies || []))
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [genre, minVotes, limit]);

  const { stats } = overview;

  return (
    <>
      <div className="banner info">
        The TMDB 5000 CSV dataset does not include <code>poster_path</code> URLs, so movie cards
        display verified metadata (title, year, genres, director, overview, and scores) without
        fabricated poster images.
      </div>

      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-label">TMDB Movies</div>
          <div className="stat-value">{stats.tmdb_movies.toLocaleString()}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">MovieLens Movies</div>
          <div className="stat-value">{stats.movielens_movies.toLocaleString()}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">User Ratings</div>
          <div className="stat-value">{stats.ratings.toLocaleString()}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Matched Bridges</div>
          <div className="stat-value">{stats.matched_bridges.toLocaleString()}</div>
        </div>
      </div>

      <div className="panel">
        <h2 className="panel-title">Popular Movies Explorer</h2>
        <div className="controls-grid">
          <div className="field">
            <label>Genre Filter</label>
            <select value={genre} onChange={(e) => setGenre(e.target.value)}>
              {overview.genres.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Min TMDB Votes: {minVotes}</label>
            <input
              type="range"
              min={0}
              max={2000}
              step={50}
              value={minVotes}
              onChange={(e) => setMinVotes(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>Movies Shown: {limit}</label>
            <input
              type="range"
              min={6}
              max={24}
              step={3}
              value={limit}
              onChange={(e) => setLimit(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}
      {loading ? (
        <div className="loading">Loading popular movies...</div>
      ) : movies.length === 0 ? (
        <div className="banner warn">No movies matched your current filters.</div>
      ) : (
        <div className="cards-grid">
          {movies.map((m, idx) => (
            <MovieCard
              key={m.tmdb_id}
              rank={idx + 1}
              title={m.title}
              year={m.release_year}
              genres={m.genres_str}
              director={m.director}
              overview={m.overview}
              badges={[
                { label: `TMDB ${m.vote_average}/10 (${m.vote_count} votes)`, tone: "teal" },
                { label: `Popularity: ${m.popularity}` },
              ]}
            />
          ))}
        </div>
      )}
    </>
  );
}

function ContentTab({ genres }) {
  const [selectedId, setSelectedId] = useState(155); // The Dark Knight
  const [genre, setGenre] = useState("All");
  const [topN, setTopN] = useState(9);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    setError("");
    api
      .recommendContent(selectedId, genre, topN)
      .then(setResult)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [selectedId, genre, topN]);

  return (
    <>
      <div className="panel">
        <h2 className="panel-title">Content-Based Filtering (TF-IDF + Cosine Similarity)</h2>
        <div className="controls-grid">
          <MovieSearchPicker selectedId={selectedId} onSelect={setSelectedId} />
          <div className="field">
            <label>Filter Recommendations by Genre</label>
            <select value={genre} onChange={(e) => setGenre(e.target.value)}>
              {genres.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Recommendations: {topN}</label>
            <input
              type="range"
              min={5}
              max={20}
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}
      {loading ? (
        <div className="loading">Computing cosine similarities...</div>
      ) : result ? (
        <>
          <div className="panel">
            <h3 className="panel-title">
              Selected: {result.query_movie.title} ({result.query_movie.release_year ?? "N/A"})
            </h3>
            <div className="movie-meta" style={{ marginBottom: "0.5rem" }}>
              <strong>Genres:</strong> {result.query_movie.genres_str || "N/A"} &middot;{" "}
              <strong>Director:</strong> {result.query_movie.director || "N/A"} &middot;{" "}
              <strong>Cast:</strong> {result.query_movie.cast_str || "N/A"}
            </div>
            <p className="movie-overview">{result.query_movie.overview}</p>
          </div>

          {result.fallback_used && (
            <div className="banner warn">
              Source movie lacked sufficient metadata; showing popular fallback movies.
            </div>
          )}

          {result.recommendations.length === 0 ? (
            <div className="banner warn">No recommendations matched this genre filter.</div>
          ) : (
            <div className="cards-grid">
              {result.recommendations.map((m, idx) => (
                <MovieCard
                  key={m.tmdb_id}
                  rank={idx + 1}
                  title={m.title}
                  year={m.release_year}
                  genres={m.genres_str}
                  director={m.director}
                  overview={m.overview}
                  explanation={m.explanation}
                  badges={[
                    { label: `Similarity: ${Number(m.similarity_score).toFixed(4)}` },
                    { label: `TMDB ${m.vote_average}/10`, tone: "teal" },
                  ]}
                />
              ))}
            </div>
          )}
        </>
      ) : null}
    </>
  );
}

function CollaborativeTab({ genres, userIds }) {
  const [userId, setUserId] = useState(userIds.includes(42) ? 42 : userIds[0] || 1);
  const [genre, setGenre] = useState("All");
  const [minRatings, setMinRatings] = useState(10);
  const [topN, setTopN] = useState(9);
  const [historyData, setHistoryData] = useState(null);
  const [recData, setRecData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setLoading(true);
    setError("");
    Promise.all([
      api.getUserHistory(userId, 6),
      api.recommendCollaborative(userId, genre, minRatings, topN),
    ])
      .then(([hist, recs]) => {
        setHistoryData(hist);
        setRecData(recs);
      })
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [userId, genre, minRatings, topN]);

  return (
    <>
      <div className="banner info">
        Recommendations for existing users depend directly on their actual{" "}
        <strong>MovieLens rating history</strong>. Movies the user already rated are excluded.
      </div>

      <div className="panel">
        <h2 className="panel-title">Collaborative Filtering (Bias + TruncatedSVD)</h2>
        <UserSelector userIds={userIds} userId={userId} onChange={setUserId} />
        <div className="controls-grid" style={{ marginTop: "0.9rem" }}>
          <div className="field">
            <label>Filter by Genre</label>
            <select value={genre} onChange={(e) => setGenre(e.target.value)}>
              {genres.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Min Ratings per Movie: {minRatings}</label>
            <input
              type="range"
              min={1}
              max={50}
              value={minRatings}
              onChange={(e) => setMinRatings(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>Recommendations: {topN}</label>
            <input
              type="range"
              min={5}
              max={20}
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}
      {loading ? (
        <div className="loading">Predicting unseen movie ratings via SVD...</div>
      ) : recData ? (
        <>
          {!recData.is_known ? (
            <div className="banner warn">
              User ID {userId} has no MovieLens rating history (supported IDs: 1–610). Showing
              non-personalised popular fallback movies.
            </div>
          ) : historyData?.history?.length > 0 ? (
            <div className="panel">
              <h3 className="panel-title">
                User #{userId} Rating History ({historyData.rated_count} movies rated &mdash; top{" "}
                {historyData.history.length} shown)
              </h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Title</th>
                      <th>Year</th>
                      <th>Genres</th>
                      <th>User Rating</th>
                    </tr>
                  </thead>
                  <tbody>
                    {historyData.history.map((h) => (
                      <tr key={h.movieId}>
                        <td>{h.title}</td>
                        <td>{h.release_year ?? "N/A"}</td>
                        <td>{h.genres_str}</td>
                        <td>
                          <strong>{Number(h.rating).toFixed(1)}</strong> / 5.0
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : null}

          {recData.recommendations.length === 0 ? (
            <div className="banner warn">No unseen movies matched your current filters.</div>
          ) : (
            <div className="cards-grid">
              {recData.recommendations.map((m, idx) => (
                <MovieCard
                  key={m.movieId}
                  rank={idx + 1}
                  title={m.title}
                  year={m.release_year}
                  genres={m.genres_str}
                  badges={[
                    {
                      label: m.is_fallback
                        ? "Popular Fallback"
                        : `Predicted: ${Number(m.predicted_rating).toFixed(2)} / 5.0`,
                      tone: m.is_fallback ? "amber" : "teal",
                    },
                    {
                      label: `Avg ${Number(m.movie_mean_rating).toFixed(2)} (${m.movie_rating_count} ratings)`,
                    },
                  ]}
                />
              ))}
            </div>
          )}
        </>
      ) : null}
    </>
  );
}

function HybridTab({ genres, userIds }) {
  const [mode, setMode] = useState("seed_user");
  const [userId, setUserId] = useState(userIds.includes(42) ? 42 : userIds[0] || 1);
  const [tmdbId, setTmdbId] = useState(155);
  const [cbWeight, setCbWeight] = useState(0.4);
  const [genre, setGenre] = useState("All");
  const [minRatings, setMinRatings] = useState(5);
  const [topN, setTopN] = useState(9);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (mode === "seed_user" && !tmdbId) return;
    setLoading(true);
    setError("");
    api
      .recommendHybrid({ mode, userId, tmdbId, cbWeight, genre, minRatings, topN })
      .then(setResult)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, [mode, userId, tmdbId, cbWeight, genre, minRatings, topN]);

  return (
    <>
      <div className="panel">
        <h2 className="panel-title">Hybrid Recommendation System</h2>
        <p className="movie-overview" style={{ marginBottom: "0.85rem" }}>
          Blends normalized Content Similarity and SVD Predicted Ratings:{" "}
          <code>
            hybrid_score = {cbWeight.toFixed(1)} * cb_norm + {(1 - cbWeight).toFixed(1)} * cf_norm
          </code>
        </p>

        <div className="radio-row">
          <button
            type="button"
            className={`pill-btn ${mode === "seed_user" ? "active" : ""}`}
            onClick={() => setMode("seed_user")}
          >
            Seed Movie + User Profile
          </button>
          <button
            type="button"
            className={`pill-btn ${mode === "user_only" ? "active" : ""}`}
            onClick={() => setMode("user_only")}
          >
            User Profile Only (For You)
          </button>
        </div>

        <UserSelector userIds={userIds} userId={userId} onChange={setUserId} />

        <div className="controls-grid" style={{ marginTop: "0.9rem" }}>
          {mode === "seed_user" && (
            <MovieSearchPicker selectedId={tmdbId} onSelect={setTmdbId} />
          )}
          <div className="field">
            <label>
              Content Weight: {cbWeight.toFixed(1)} | Collaborative Weight:{" "}
              {(1 - cbWeight).toFixed(1)}
            </label>
            <input
              type="range"
              min={0}
              max={1}
              step={0.1}
              value={cbWeight}
              onChange={(e) => setCbWeight(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>Filter by Genre</label>
            <select value={genre} onChange={(e) => setGenre(e.target.value)}>
              {genres.map((g) => (
                <option key={g} value={g}>
                  {g}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Min Ratings: {minRatings}</label>
            <input
              type="range"
              min={1}
              max={30}
              value={minRatings}
              onChange={(e) => setMinRatings(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label>Recommendations: {topN}</label>
            <input
              type="range"
              min={5}
              max={20}
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      {error && <div className="banner error">{error}</div>}
      {loading ? (
        <div className="loading">Computing hybrid recommendations...</div>
      ) : result ? (
        <>
          {!result.is_personalised && (
            <div className="banner warn">
              User ID {userId} has no rating history in MovieLens. Falling back honestly without
              personalisation.
            </div>
          )}
          {result.seed_movie && (
            <div className="banner info">
              Seed Movie: <strong>{result.seed_movie.title}</strong> (
              {result.seed_movie.release_year ?? "N/A"}) &mdash; Personalised:{" "}
              <strong>{result.is_personalised ? "Yes" : "No (Fallback)"}</strong>
            </div>
          )}

          {result.recommendations.length === 0 ? (
            <div className="banner warn">No recommendations matched your current filters.</div>
          ) : (
            <div className="cards-grid">
              {result.recommendations.map((m, idx) => {
                const badges = [
                  { label: `Hybrid: ${Number(m.hybrid_score).toFixed(3)}` },
                  {
                    label: m.contributing_methods,
                    tone:
                      m.contributing_methods === "Content-Based + Collaborative"
                        ? "teal"
                        : "amber",
                  },
                ];
                if (m.cb_score !== null && m.cb_score !== undefined) {
                  badges.push({ label: `CB Sim: ${Number(m.cb_score).toFixed(3)}` });
                }
                if (m.predicted_rating !== null && m.predicted_rating !== undefined) {
                  badges.push({
                    label: `Pred: ${Number(m.predicted_rating).toFixed(2)}/5.0`,
                    tone: "teal",
                  });
                }

                return (
                  <MovieCard
                    key={`${m.tmdb_id ?? "ml"}-${m.movieId ?? idx}`}
                    rank={idx + 1}
                    title={m.title}
                    year={m.release_year}
                    genres={m.genres_str}
                    director={m.director}
                    overview={m.overview}
                    explanation={m.explanation}
                    badges={badges}
                  />
                );
              })}
            </div>
          )}
        </>
      ) : null}
    </>
  );
}

function EvaluationTab() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    api
      .getEvaluation()
      .then(setData)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  if (loading) return <div className="loading">Loading measured evaluation results...</div>;
  if (error) return <div className="banner error">{error}</div>;
  if (!data?.available) {
    return (
      <div className="banner warn">
        Evaluation outputs not found yet. Run <code>python src/evaluation.py</code> to generate real
        metrics.
      </div>
    );
  }

  const maxP5 = Math.max(...data.ranking_results.map((r) => Number(r["Precision@5"] || 0)), 0.01);
  const maxR10 = Math.max(...data.ranking_results.map((r) => Number(r["Recall@10"] || 0)), 0.01);

  return (
    <>
      <div className="banner info">
        Evaluated with a leakage-free per-user chronological 80/20 split (
        <strong>{data.split_info.train_ratings}</strong> train ratings,{" "}
        <strong>{data.split_info.test_ratings}</strong> held-out test ratings across{" "}
        <strong>{data.split_info.total_users}</strong> users). Ranking compared fairly on{" "}
        <strong>{data.split_info.candidate_movies}</strong> shared TMDB-mapped movies across{" "}
        <strong>{data.split_info.evaluated_users}</strong> users (relevant = test rating &ge; 4.0).
      </div>

      <div className="panel">
        <h2 className="panel-title">Rating Prediction Accuracy (Held-Out Test Set)</h2>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>RMSE</th>
                <th>MAE</th>
              </tr>
            </thead>
            <tbody>
              {data.rmse_results.map((row) => (
                <tr key={row.Model}>
                  <td>{row.Model}</td>
                  <td>
                    <strong>{row.RMSE.toFixed(4)}</strong>
                  </td>
                  <td>{row.MAE.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h2 className="panel-title">Top-K Ranking Comparison (Precision@K &amp; Recall@K)</h2>
        <div className="table-wrap" style={{ marginBottom: "1.2rem" }}>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Precision@5</th>
                <th>Recall@5</th>
                <th>Precision@10</th>
                <th>Recall@10</th>
              </tr>
            </thead>
            <tbody>
              {data.ranking_results.map((row) => (
                <tr key={row.Model}>
                  <td>
                    <strong>{row.Model}</strong>
                  </td>
                  <td>{Number(row["Precision@5"]).toFixed(4)}</td>
                  <td>{Number(row["Recall@5"]).toFixed(4)}</td>
                  <td>{Number(row["Precision@10"]).toFixed(4)}</td>
                  <td>{Number(row["Recall@10"]).toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h3 className="panel-title" style={{ fontSize: "0.96rem" }}>
          Precision@5 Visual Comparison
        </h3>
        {data.ranking_results.map((row) => {
          const val = Number(row["Precision@5"]);
          const pct = Math.round((val / maxP5) * 100);
          return (
            <div className="bar-row" key={`p5-${row.Model}`}>
              <span>{row.Model}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${pct}%` }} />
              </div>
              <strong>{val.toFixed(4)}</strong>
            </div>
          );
        })}

        <h3 className="panel-title" style={{ fontSize: "0.96rem", marginTop: "1.1rem" }}>
          Recall@10 Visual Comparison
        </h3>
        {data.ranking_results.map((row) => {
          const val = Number(row["Recall@10"]);
          const pct = Math.round((val / maxR10) * 100);
          return (
            <div className="bar-row" key={`r10-${row.Model}`}>
              <span>{row.Model}</span>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${pct}%` }} />
              </div>
              <strong>{val.toFixed(4)}</strong>
            </div>
          );
        })}
      </div>
    </>
  );
}
