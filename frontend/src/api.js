const API_BASE = "/api";

async function fetchJson(path, params = {}) {
  const url = new URL(`${API_BASE}${path}`, window.location.origin);
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      url.searchParams.set(key, String(value));
    }
  });

  const response = await fetch(url.toString());
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const data = await response.json();
      if (data?.detail) message = data.detail;
    } catch {
      // ignore parse failure
    }
    throw new Error(message);
  }
  return response.json();
}

export const api = {
  getOverview: () => fetchJson("/overview"),
  searchMovies: (q, limit = 15) => fetchJson("/movies/search", { q, limit }),
  getPopular: (genre = "All", minVotes = 250, limit = 12) =>
    fetchJson("/popular", { genre, min_votes: minVotes, limit }),
  recommendContent: (tmdbId, genre = "All", topN = 10) =>
    fetchJson("/recommend/content", { tmdb_id: tmdbId, genre, top_n: topN }),
  getUserHistory: (userId, limit = 8) => fetchJson(`/users/${userId}/history`, { limit }),
  recommendCollaborative: (userId, genre = "All", minRatings = 10, topN = 10) =>
    fetchJson("/recommend/collaborative", {
      user_id: userId,
      genre,
      min_ratings: minRatings,
      top_n: topN,
    }),
  recommendHybrid: ({
    mode,
    userId,
    tmdbId,
    cbWeight = 0.4,
    genre = "All",
    minRatings = 5,
    topN = 10,
  }) =>
    fetchJson("/recommend/hybrid", {
      mode,
      user_id: userId,
      tmdb_id: mode === "seed_user" ? tmdbId : undefined,
      cb_weight: cbWeight,
      genre,
      min_ratings: minRatings,
      top_n: topN,
    }),
  getEvaluation: () => fetchJson("/evaluation"),
};
