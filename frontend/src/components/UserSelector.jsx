import { useState } from "react";

export default function UserSelector({ userIds, userId, onChange }) {
  const [manualMode, setManualMode] = useState(false);

  return (
    <div>
      <div className="radio-row">
        <button
          type="button"
          className={`pill-btn ${!manualMode ? "active" : ""}`}
          onClick={() => {
            setManualMode(false);
            if (!userIds.includes(Number(userId))) {
              onChange(userIds.includes(42) ? 42 : userIds[0] || 1);
            }
          }}
        >
          Existing MovieLens User (1–610)
        </button>
        <button
          type="button"
          className={`pill-btn ${manualMode ? "active" : ""}`}
          onClick={() => setManualMode(true)}
        >
          Enter User ID Manually (Cold-Start Test)
        </button>
      </div>

      <div className="field">
        <label>User ID</label>
        {!manualMode ? (
          <select
            value={userId}
            onChange={(e) => onChange(Number(e.target.value))}
          >
            {userIds.map((uid) => (
              <option key={uid} value={uid}>
                User #{uid}
              </option>
            ))}
          </select>
        ) : (
          <input
            type="number"
            min={1}
            step={1}
            value={userId}
            onChange={(e) => onChange(Math.max(1, Number(e.target.value) || 1))}
            placeholder="e.g., 42 or 99999"
          />
        )}
      </div>
    </div>
  );
}
