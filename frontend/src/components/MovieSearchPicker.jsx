import { useEffect, useState } from "react";
import { api } from "../api";

export default function MovieSearchPicker({ selectedId, onSelect }) {
  const [query, setQuery] = useState("");
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;
    const timer = setTimeout(async () => {
      setLoading(true);
      try {
        const data = await api.searchMovies(query, 20);
        if (active) {
          setResults(data.movies || []);
        }
      } catch {
        if (active) setResults([]);
      } finally {
        if (active) setLoading(false);
      }
    }, 220);

    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [query]);

  return (
    <div className="field search-results-box">
      <label>Search & Select Movie</label>
      <input
        type="text"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Search TMDB title (e.g., Avatar, Toy Story, Batman)..."
      />
      <div className="search-dropdown">
        {loading ? (
          <div className="search-option">Searching...</div>
        ) : results.length === 0 ? (
          <div className="search-option">No movies matched "{query}".</div>
        ) : (
          results.map((m) => (
            <button
              key={m.tmdb_id}
              type="button"
              className={`search-option ${Number(selectedId) === Number(m.tmdb_id) ? "selected" : ""}`}
              onClick={() => onSelect(m.tmdb_id)}
            >
              <strong>{m.title}</strong> ({m.release_year ?? "N/A"}) &mdash;{" "}
              <span style={{ color: "#94a3b8" }}>{m.genres_str || "N/A"}</span>
            </button>
          ))
        )}
      </div>
    </div>
  );
}
