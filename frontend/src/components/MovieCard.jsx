export default function MovieCard({
  rank,
  title,
  year,
  genres,
  director,
  overview,
  explanation,
  badges = [],
}) {
  const shortOverview =
    overview && overview.length > 220 ? `${overview.slice(0, 217).trim()}...` : overview;

  return (
    <article className="movie-card">
      <div className="movie-card-top">
        <h3 className="movie-title">
          {rank !== undefined && <span className="movie-rank">#{rank}</span>}
          {title} ({year ?? "N/A"})
        </h3>
      </div>

      <div className="movie-meta">
        <span>{genres || "Genres: N/A"}</span>
        {director ? <span> &middot; Dir: {director}</span> : null}
      </div>

      {badges.length > 0 && (
        <div className="badges-row">
          {badges.map((b, idx) => (
            <span key={idx} className={`badge ${b.tone || ""}`}>
              {b.label}
            </span>
          ))}
        </div>
      )}

      {shortOverview ? <p className="movie-overview">{shortOverview}</p> : null}
      {explanation ? (
        <div className="movie-why">
          <strong>Why:</strong> {explanation}
        </div>
      ) : null}
    </article>
  );
}
