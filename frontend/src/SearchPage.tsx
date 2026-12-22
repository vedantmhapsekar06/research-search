import { type FormEvent, useEffect, useRef, useState } from "react";
import { api, byline, type Explanation, type Paper, safeUrl, type SearchResult } from "./api";
import { LiteratureMap } from "./LiteratureMap";

const EXAMPLES = [
  "Why do I forget what I studied after staying up all night?",
  "Does scrolling social media make teenagers feel worse about themselves?",
  "Do plants in an office actually help people focus?",
  "Why do people believe fake news?",
];

function readUrl() {
  const params = new URLSearchParams(window.location.hash.split("?")[1] ?? "");
  return { q: params.get("q") ?? "", from: params.get("from") ?? "", open: params.get("open") === "1" };
}

export function SearchPage() {
  const [query, setQuery] = useState(readUrl);
  const [text, setText] = useState(query.q);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const [llm, setLlm] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    api.status().then((s) => setLlm(s.llm), () => {});
    const update = () => {
      const next = readUrl();
      setQuery(next);
      setText(next.q);
    };
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  useEffect(() => {
    setFocus(null);
    setError("");
    if (query.q.trim().length < 3) {
      setResult(null);
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    api
      .search(query.q, query.from, query.open, controller.signal)
      .then((r) => {
        setResult(r);
        setLoading(false);
      })
      .catch((e: Error) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setError(e.message);
        setLoading(false);
      });
    return () => controller.abort();
  }, [query, attempt]);

  const go = (q: string, from = query.from, open = query.open) => {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    if (from) params.set("from", from);
    if (open) params.set("open", "1");
    window.location.hash = `/?${params}`;
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    go(text);
  };

  const started = Boolean(result || loading || error);
  const thisYear = new Date().getFullYear();

  return (
    <main className={started ? "search started" : "search"}>
      <section className="ask">
        {!started && <h1>What are you trying to find out?</h1>}
        <form onSubmit={submit} role="search">
          <input
            type="search"
            aria-label="Your question"
            placeholder="Ask in your own words"
            value={text}
            minLength={3}
            maxLength={500}
            onChange={(e) => setText(e.target.value)}
          />
          <button className="primary" type="submit" disabled={text.trim().length < 3}>
            Find papers
          </button>
        </form>
        <div className="filters">
          <label>
            Published
            <select value={query.from} onChange={(e) => go(text, e.target.value)}>
              <option value="">any time</option>
              <option value={thisYear - 5}>last 5 years</option>
              <option value={thisYear - 10}>last 10 years</option>
              <option value={thisYear - 20}>last 20 years</option>
            </select>
          </label>
          <label>
            <input type="checkbox" checked={query.open} onChange={(e) => go(text, query.from, e.target.checked)} />
            Free to read only
          </label>
        </div>
        {!started && (
          <ul className="examples" aria-label="Example questions">
            {EXAMPLES.map((q) => (
              <li key={q}>
                <button onClick={() => go(q)}>{q}</button>
              </li>
            ))}
          </ul>
        )}
      </section>

      <div aria-live="polite" className="status">
        {loading && <p>Reading abstracts to find the closest matches…</p>}
        {error && (
          <p className="error">
            {error} <button onClick={() => setAttempt((n) => n + 1)}>Try again</button>
          </p>
        )}
        {!loading && result?.papers.length === 0 && (
          <p>No papers matched. Try describing the idea differently, or widen the date range.</p>
        )}
      </div>

      {result && result.papers.length > 0 && (
        <div className="split" aria-busy={loading}>
          <section className="results" aria-label="Papers">
            <Interpretation result={result} />
            <ol>
              {result.papers.map((p) => (
                <PaperCard key={p.id} paper={p} llm={llm} focused={focus === p.id} onFocus={setFocus} />
              ))}
            </ol>
          </section>
          <LiteratureMap papers={result.papers} focus={focus} onFocus={setFocus} />
        </div>
      )}
    </main>
  );
}

function Interpretation({ result }: { result: SearchResult }) {
  return (
    <div className="interpretation">
      {result.interpreted_as ? (
        <p>
          In research terms: <q>{result.interpreted_as}</q>
        </p>
      ) : (
        result.terms.length > 0 && <p>Also searched: {result.terms.join(", ")}</p>
      )}
      <p className="quiet">
        Best {result.papers.length} of {result.considered} papers compared with your question.
        {!result.semantic_index && " OpenAlex’s meaning index is paused, so some papers may be missing."}
      </p>
    </div>
  );
}

function Abstract({ text, highlight }: { text: string; highlight?: string }) {
  const at = highlight ? text.indexOf(highlight) : -1;
  if (at < 0 || !highlight) return <p className="abstract">{text}</p>;
  return (
    <p className="abstract">
      {text.slice(0, at)}
      <mark>{highlight}</mark>
      {text.slice(at + highlight.length)}
    </p>
  );
}

function PaperCard(props: { paper: Paper; llm: boolean; focused: boolean; onFocus: (id: string | null) => void }) {
  const { paper, llm, focused, onFocus } = props;
  const [open, setOpen] = useState(false);
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [note, setNote] = useState("");
  const card = useRef<HTMLLIElement>(null);

  // Selecting a paper on the map brings its card into view; a click here is already in view.
  useEffect(() => {
    if (focused) card.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [focused]);

  const explain = async () => {
    setNote("Reading the abstract…");
    try {
      setExplanation(await api.explain(paper.id));
      setNote("");
    } catch (e) {
      setNote((e as Error).message);
    }
  };

  const pdf = safeUrl(paper.pdf);
  return (
    <li ref={card} className={focused ? "paper focused" : "paper"}>
      <h2>
        <a href={safeUrl(paper.url)} target="_blank" rel="noreferrer">
          {paper.title}
        </a>
      </h2>
      <p className="meta">
        {byline(paper)}
        {paper.venue && `, ${paper.venue}`}. Cited {paper.citations.toLocaleString()} times.
      </p>
      {open ? (
        <Abstract text={paper.abstract} highlight={paper.highlight} />
      ) : (
        paper.highlight && <p className="highlight">{paper.highlight}</p>
      )}
      <div className="actions">
        <button aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide abstract" : "Read abstract"}
        </button>
        <button aria-pressed={focused} onClick={() => onFocus(focused ? null : paper.id)}>
          Show on map
        </button>
        {llm && !explanation && <button onClick={explain}>Explain simply</button>}
        {pdf && (
          <a href={pdf} target="_blank" rel="noreferrer">
            Free full text
          </a>
        )}
      </div>
      {note && <p className="quiet">{note}</p>}
      {explanation && (
        <dl className="explain">
          <dt>Question</dt>
          <dd>{explanation.question}</dd>
          <dt>Method</dt>
          <dd>{explanation.method}</dd>
          <dt>Finding</dt>
          <dd>{explanation.finding}</dd>
          <dt>Be careful</dt>
          <dd>{explanation.caution}</dd>
          <dd className="quiet">Written by AI from the abstract. Check the paper before citing it.</dd>
        </dl>
      )}
    </li>
  );
}
