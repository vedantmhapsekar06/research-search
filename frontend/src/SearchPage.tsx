import { useEffect, useMemo, useRef, useState } from "react";
import { api, byline, cited, type Filters, type Paper, safeUrl, type SearchResult } from "./api";
import { LiteratureMap } from "./LiteratureMap";
import { AskForm, Confidence, EXAMPLES, PickButton, useExplanation, useLlm, useTitle } from "./parts";
import { addRecent } from "./recent";
import { keepSearch, paperLink, readRoute } from "./router";

const NO_QUESTIONS: string[] = [];
const NO_PAPERS: Paper[] = [];
const FIRST = 10;
const MORE = 5;
type Query = Filters & { q: string };

// Kept while the site is open, so coming back from a paper does not repeat a slow search.
const remembered = new Map<string, SearchResult>();
const lengths = new Map<string, number>();

function readUrl(): Query {
  const { params } = readRoute();
  const get = (name: string) => params.get(name) ?? "";
  return { q: get("q"), from: get("from"), to: get("to"), kind: get("kind"), cites: get("cites"), open: get("open") === "1" };
}

export function searchLink({ q, open, ...filters }: Partial<Query> & { q: string }) {
  const params = new URLSearchParams();
  if (q.trim()) params.set("q", q.trim());
  for (const [name, value] of Object.entries(filters)) if (value) params.set(name, value);
  if (open) params.set("open", "1");
  return `#/search${params.size ? `?${params}` : ""}`;
}

export function SearchPage() {
  const [query, setQuery] = useState(readUrl);
  const [text, setText] = useState(query.q);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [focus, setFocus] = useState<string | null>(null);
  const llm = useLlm() ?? false;
  const [attempt, setAttempt] = useState(0);
  useTitle(query.q || "Search");
  const key = JSON.stringify(query);
  const [shown, setShown] = useState(() => lengths.get(key) ?? FIRST);
  const all = result?.papers ?? NO_PAPERS;
  const papers = useMemo(() => all.slice(0, shown), [all, shown]);

  const more = () => {
    const next = shown + MORE;
    lengths.set(key, next);
    setShown(next);
    // Continue reading, or tabbing, from the first new paper.
    requestAnimationFrame(() => document.getElementById(`paper-${shown + 1}`)?.focus({ preventScroll: true }));
  };

  useEffect(() => {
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
    const known = remembered.get(key);
    if (known) {
      setResult(known);
      setShown(lengths.get(key) ?? FIRST);
      setLoading(false);
      return;
    }
    const controller = new AbortController();
    setLoading(true);
    api
      .search(query.q, query, controller.signal)
      .then((r) => {
        remembered.set(key, r);
        addRecent(query.q, searchLink(query));
        setResult(r);
        setShown(lengths.get(key) ?? FIRST);
        setLoading(false);
      })
      .catch((e: Error) => {
        if (controller.signal.aborted) return;
        setResult(null);
        setError(e.message);
        setLoading(false);
      });
    return () => controller.abort();
  }, [query, key, attempt]);

  const go = (q: string, change: Partial<Filters> = {}) => {
    const link = searchLink({ ...query, q, ...change });
    if (link !== searchLink(query)) {
      window.location.hash = link;
      return;
    }
    // Asking the same again is only worth the wait when a source was busy the first time.
    if (result && result.semantic_index && result.arxiv && !result.notice) return;
    remembered.delete(key);
    setAttempt((n) => n + 1);
  };

  const clear = () => {
    keepSearch("");
    setText("");
    window.location.hash = "#/search";
  };

  const started = Boolean(result || loading || error);
  const thisYear = new Date().getFullYear();

  return (
    <main className={started ? "search started" : "search"}>
      <section className="ask">
        {!started && <h1>What are you trying to find out?</h1>}
        <AskForm text={text} onText={setText} onAsk={() => go(text)} onClear={started || text ? clear : undefined} />
        <div className="filters">
          <label>
            Published
            <select value={query.from} onChange={(e) => go(text, { from: e.target.value })}>
              <option value="">any time</option>
              <option value={thisYear - 5}>last 5 years</option>
              <option value={thisYear - 10}>last 10 years</option>
              <option value={thisYear - 20}>last 20 years</option>
              {query.from && ![5, 10, 20].includes(thisYear - Number(query.from)) && (
                <option value={query.from}>since {query.from}</option>
              )}
            </select>
          </label>
          <label>
            Up to
            <select value={query.to} onChange={(e) => go(text, { to: e.target.value })}>
              <option value="">now</option>
              {Array.from({ length: 60 }, (_, i) => thisYear - 1 - i)
                .filter((y) => !query.from || y >= Number(query.from))
                .map((y) => (
                  <option key={y}>{y}</option>
                ))}
            </select>
          </label>
          <label>
            Type
            <select value={query.kind} onChange={(e) => go(text, { kind: e.target.value })}>
              <option value="">any</option>
              <option value="article">journal article</option>
              <option value="review">review</option>
              <option value="preprint">preprint</option>
              <option value="book-chapter">book chapter</option>
            </select>
          </label>
          <label>
            Cited
            <select value={query.cites} onChange={(e) => go(text, { cites: e.target.value })}>
              <option value="">any number</option>
              <option value="10">10+ times</option>
              <option value="50">50+ times</option>
              <option value="100">100+ times</option>
              <option value="500">500+ times</option>
            </select>
          </label>
          <label>
            <input type="checkbox" checked={query.open} onChange={(e) => go(text, { open: e.target.checked })} />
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
          <p>No papers matched. Try describing the idea differently, or remove a filter.</p>
        )}
      </div>

      {result && result.papers.length > 0 && (
        <div className="split" aria-busy={loading}>
          <section className="results" aria-label="Papers">
            <Interpretation result={result} shown={papers.length} llm={llm} onAsk={(q) => go(q)} />
            <ol>
              {papers.map((p, i) => (
                <PaperCard
                  key={p.id}
                  paper={p}
                  rank={i + 1}
                  question={result.question}
                  llm={llm}
                  numbered={result.alternatives.length > 0}
                  focused={focus === p.id}
                  onFocus={setFocus}
                />
              ))}
            </ol>
            {papers.length < all.length ? (
              <button className="more" onClick={more}>
                Show {Math.min(MORE, all.length - papers.length)} more papers
              </button>
            ) : (
              all.length > FIRST && (
                <p className="quiet end">These are the {all.length} closest papers. To find others, reword your question.</p>
              )
            )}
          </section>
          <LiteratureMap
            papers={papers}
            question={result.question}
            questions={result.alternatives.length ? [result.question, ...result.alternatives] : NO_QUESTIONS}
            focus={focus}
            onFocus={setFocus}
          />
        </div>
      )}
    </main>
  );
}

function Interpretation(props: { result: SearchResult; shown: number; llm: boolean; onAsk: (q: string) => void }) {
  const { result, shown, llm, onAsk } = props;
  const fromArxiv = result.papers.slice(0, shown).filter((p) => p.source === "arxiv").length;
  return (
    <div className="interpretation">
      {result.notice && <p className="error">{result.notice}</p>}
      {result.alternatives.length > 0 && (
        <>
          <h2>Questions searched</h2>
          <ol className="asked">
            <li>{result.question}</li>
            {result.alternatives.map((q) => (
              <li key={q}>
                <button onClick={() => onAsk(q)}>{q}</button>
              </li>
            ))}
          </ol>
        </>
      )}
      {!llm && <p className="quiet">Alternative questions are not set up on this server.</p>}
      {result.interpreted_as ? (
        <p>
          In research terms: <q>{result.interpreted_as}</q>
        </p>
      ) : (
        result.terms.length > 0 && <p>Also searched: {result.terms.join(", ")}</p>
      )}
      <p className="quiet">
        The {shown} most relevant of {result.considered} papers, best match first.
        {fromArxiv > 0 && ` ${fromArxiv} from arXiv.`}
        {!result.semantic_index && " OpenAlex’s meaning index is busy, so some papers may be missing."}
        {!result.arxiv && " arXiv did not answer in time."}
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

function PaperCard(props: {
  paper: Paper;
  rank: number;
  question: string;
  llm: boolean;
  numbered: boolean;
  focused: boolean;
  onFocus: (id: string | null) => void;
}) {
  const { paper, rank, question, llm, numbered, focused, onFocus } = props;
  const [open, setOpen] = useState(false);
  const { explain, explained, view } = useExplanation(paper.id);
  const card = useRef<HTMLLIElement>(null);

  // Selecting a paper on the map brings its card into view. On a narrow screen the map is below the papers, and
  // that would pull the reader away from it.
  useEffect(() => {
    if (focused && window.matchMedia("(min-width: 901px)").matches) card.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [focused]);

  const pdf = safeUrl(paper.pdf);
  return (
    <li ref={card} id={`paper-${rank}`} tabIndex={-1} className={focused ? "paper focused" : "paper"}>
      <h2>
        <span className="rank" aria-label={`Rank ${rank}`}>
          {rank}
        </span>
        <a href={safeUrl(paper.url)} target="_blank" rel="noreferrer">
          {paper.title}
        </a>
      </h2>
      <p className="meta">
        {byline(paper)}
        {paper.venue && `, ${paper.venue}`}. {cited(paper)}
      </p>
      <p className="meta">
        <Confidence value={paper.confidence} />
      </p>
      {numbered && paper.found_by && (
        <p className="meta">
          Found by {paper.found_by.length > 1 ? "questions" : "question"} {paper.found_by.map((n) => n + 1).join(", ")}
        </p>
      )}
      {open ? (
        <Abstract text={paper.abstract} highlight={paper.highlight} />
      ) : (
        paper.highlight && <p className="highlight">{paper.highlight}</p>
      )}
      <div className="actions">
        <PickButton paper={paper} />
        <a href={paperLink(paper.id, question)}>Details</a>
        <button aria-expanded={open} onClick={() => setOpen(!open)}>
          {open ? "Hide abstract" : "Read abstract"}
        </button>
        <button
          aria-pressed={focused}
          onClick={() => {
            onFocus(focused ? null : paper.id);
            if (!focused) document.querySelector(".map")?.scrollIntoView({ block: "nearest", behavior: "smooth" });
          }}
        >
          Show on map
        </button>
        {llm && !explained && <button onClick={explain}>Explain simply</button>}
        {pdf && (
          <a href={pdf} target="_blank" rel="noreferrer">
            Free full text
          </a>
        )}
      </div>
      {view}
    </li>
  );
}
