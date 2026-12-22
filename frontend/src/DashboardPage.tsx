import { useState } from "react";
import { AskForm, EXAMPLES, useTitle } from "./parts";
import { clearRecent, useRecent } from "./recent";
import { searchLink } from "./SearchPage";

const when = (at: number) => {
  const days = Math.floor((Date.now() - at) / 86_400_000);
  return days < 1 ? "today" : days === 1 ? "yesterday" : `${days} days ago`;
};

export function DashboardPage() {
  useTitle("");
  const [text, setText] = useState("");
  const recent = useRecent();
  return (
    <main className="dashboard">
      <section className="ask">
        <h1>What are you trying to find out?</h1>
        <AskForm text={text} onText={setText} onAsk={() => (window.location.hash = searchLink({ q: text }))} />
      </section>
      <section aria-labelledby="recent">
        <div className="heading">
          <h2 id="recent">{recent.length ? "Recent searches" : "Try a question"}</h2>
          {recent.length > 0 && <button onClick={clearRecent}>Clear</button>}
        </div>
        <ul className="lines">
          {recent.map((r) => (
            <li key={r.question}>
              <a href={r.link}>{r.question}</a>
              <span className="quiet">{when(r.at)}</span>
            </li>
          ))}
          {recent.length === 0 &&
            EXAMPLES.map((q) => (
              <li key={q}>
                <a href={searchLink({ q })}>{q}</a>
              </li>
            ))}
        </ul>
      </section>
    </main>
  );
}
