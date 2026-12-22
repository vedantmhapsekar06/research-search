import { useEffect, useState } from "react";
import { api, type Dashboard } from "./api";
import { AskForm, EXAMPLES, useTitle } from "./parts";
import { searchLink } from "./SearchPage";

const when = (seconds: number) => {
  const days = Math.floor((Date.now() / 1000 - seconds) / 86400);
  return days < 1 ? "today" : days === 1 ? "yesterday" : `${days} days ago`;
};

export function DashboardPage() {
  useTitle("");
  const [text, setText] = useState("");
  const [data, setData] = useState<Dashboard | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let current = true;
    setError("");
    api.dashboard().then(
      (d) => current && setData(d),
      (e: Error) => current && setError(e.message),
    );
    return () => {
      current = false;
    };
  }, [attempt]);

  const clear = async () => {
    try {
      await api.clearRecent();
      setAttempt((n) => n + 1);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const recent = data?.recent ?? [];
  return (
    <main className="dashboard">
      <section className="ask">
        <h1>What are you trying to find out?</h1>
        <AskForm text={text} onText={setText} onAsk={() => (window.location.hash = searchLink({ q: text }))} />
      </section>
      {error && (
        <p className="error">
          {error} <button onClick={() => setAttempt((n) => n + 1)}>Try again</button>
        </p>
      )}
      <section aria-labelledby="recent">
        <div className="heading">
          <h2 id="recent">{recent.length ? "Recent searches" : "Try a question"}</h2>
          {recent.length > 0 && <button onClick={clear}>Clear</button>}
        </div>
        <ul className="lines">
          {recent.map((r) => (
            <li key={r.query}>
              <a
                href={searchLink({
                  q: r.query,
                  from: String(r.filters.year_from ?? ""),
                  to: String(r.filters.year_to ?? ""),
                  kind: r.filters.kind ?? "",
                  cites: String(r.filters.min_citations || ""),
                  open: r.filters.open_only,
                })}
              >
                {r.query}
              </a>
              <span className="quiet">{when(r.searched_at)}</span>
            </li>
          ))}
          {data && recent.length === 0 && EXAMPLES.map((q) => (
            <li key={q}>
              <a href={searchLink({ q })}>{q}</a>
            </li>
          ))}
        </ul>
      </section>
    </main>
  );
}
