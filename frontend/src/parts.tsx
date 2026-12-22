/** Pieces shared by several pages. */
import { type FormEvent, type ReactNode, useEffect, useRef, useState } from "react";
import { api, type Citation, type Explanation, type Paper, type Reading } from "./api";
import { currentSearch, paperLink } from "./router";
import { MAX_PICKED, selection, useSelection } from "./selection";

export const EXAMPLES = [
  "Why do I forget what I studied after staying up all night?",
  "Does scrolling social media make teenagers feel worse about themselves?",
  "Do plants in an office actually help people focus?",
  "Why do people believe fake news?",
];

export function useTitle(title: string) {
  useEffect(() => {
    document.title = title ? `${title} · Research Search` : "Research Search";
  }, [title]);
}

/** Whether the server can use its language model; null until it has answered. */
export function useLlm() {
  const [llm, setLlm] = useState<boolean | null>(null);
  useEffect(() => {
    api.status().then((s) => setLlm(s.llm), () => {});
  }, []);
  return llm;
}

export function AskForm(props: { text: string; onText: (text: string) => void; onAsk: () => void; onClear?: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const submit = (e: FormEvent) => {
    e.preventDefault();
    props.onAsk();
  };
  return (
    <form onSubmit={submit} role="search">
      <input
        ref={input}
        type="search"
        aria-label="Your question"
        placeholder="Ask in your own words"
        value={props.text}
        minLength={3}
        maxLength={500}
        onChange={(e) => props.onText(e.target.value)}
      />
      {props.onClear && (
        <button
          type="button"
          onClick={() => {
            props.onClear?.();
            input.current?.focus();
          }}
        >
          Clear
        </button>
      )}
      <button className="primary" type="submit" disabled={props.text.trim().length < 3}>
        Find papers
      </button>
    </form>
  );
}

export function PickButton({ paper }: { paper: Pick<Paper, "id" | "title" | "authors" | "author_count" | "year"> }) {
  const picked = useSelection();
  const chosen = picked.some((p) => p.id === paper.id);
  const full = !chosen && picked.length >= MAX_PICKED;
  return (
    <button
      aria-pressed={chosen}
      disabled={full}
      title={full ? `You can select up to ${MAX_PICKED} papers` : undefined}
      onClick={() => selection.toggle(paper)}
    >
      {chosen ? "✓ Selected" : "Select"}
    </button>
  );
}

export function Confidence({ value }: { value: number | null | undefined }) {
  if (value == null) return null;
  return (
    <span className="confidence" title="How well this paper matches your question, from 0 to 99. It does not rate the paper itself.">
      Confidence <strong>{value}</strong>
    </span>
  );
}

/** The papers picked so far, with a way to drop each one. */
export function PickedList({ note }: { note?: (id: string) => ReactNode }) {
  const picked = useSelection();
  if (picked.length === 0)
    return (
      <p>
        No papers selected yet. <a href={currentSearch()}>Search</a> and press “Select” on the papers you want.
      </p>
    );
  return (
    <ol className="picked">
      {picked.map((p) => (
        <li key={p.id}>
          <a href={paperLink(p.id)}>{p.title}</a> <span className="quiet">{p.byline}</span>{" "}
          <button aria-label={`Remove ${p.title}`} onClick={() => selection.remove(p.id)}>
            Remove
          </button>
          {note && <div className="quiet">{note(p.id)}</div>}
        </li>
      ))}
    </ol>
  );
}

export function SelectionBar() {
  const picked = useSelection();
  if (picked.length === 0) return null;
  return (
    <div className="selection-bar" role="region" aria-label="Selected papers">
      <span>
        {picked.length} {picked.length === 1 ? "paper" : "papers"} selected
      </span>
      <a href="#/compare">Compare</a>
      <a href="#/assistant">Ask about them</a>
      <button onClick={selection.clear}>Clear</button>
    </div>
  );
}

export function Quotes(props: { citations: Citation[]; title: (id: string) => string; pdf?: (id: string) => string | undefined }) {
  const { citations, title, pdf } = props;
  return (
    <details className="quotes">
      <summary>{citations.length === 1 ? "Show the quote" : `Show the ${citations.length} quotes`}</summary>
      {citations.map((c) => (
        <blockquote key={c.paper_id + c.quote}>
          “{c.quote}” <a href={paperLink(c.paper_id)}>{title(c.paper_id)}</a>
          {c.page === null && ", abstract"}
          {c.page != null && <>, <PageLink pdf={pdf?.(c.paper_id)} page={c.page} /></>}
        </blockquote>
      ))}
    </details>
  );
}

export function useExplanation(id: string) {
  const [explanation, setExplanation] = useState<Explanation | null>(null);
  const [note, setNote] = useState("");
  const explain = async () => {
    setNote("Reading the abstract…");
    try {
      setExplanation(await api.explain(id));
      setNote("");
    } catch (e) {
      setNote((e as Error).message);
    }
  };
  const view = (
    <>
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
    </>
  );
  return { explain, explained: explanation !== null, view };
}

export function PageLink({ pdf, page }: { pdf?: string; page: number }) {
  if (!pdf) return <>page {page}</>;
  return (
    <a href={`${pdf}#page=${page}`} target="_blank" rel="noreferrer">
      page {page}
    </a>
  );
}

/** Fetches the chosen papers in full as soon as they are chosen, so the first request does not have to wait. */
export function useReadings(papers: { id: string }[]) {
  const [readings, setReadings] = useState<Record<string, Reading>>({});
  const [problem, setProblem] = useState("");
  const ids = papers.map((p) => p.id).join(",");
  useEffect(() => {
    if (!ids) return;
    let current = true;
    setProblem("");
    api.read(ids.split(",")).then(
      (list) => current && setReadings(Object.fromEntries(list.map((r) => [r.paper_id, r]))),
      (e: Error) => current && setProblem(e.message),
    );
    return () => {
      current = false;
    };
  }, [ids]);

  const status = (id: string) => {
    const r = readings[id];
    if (!r) return problem ? "" : "Opening the full paper…";
    if (r.read === "full") return `✓ Full paper read, ${r.pages} ${r.pages === 1 ? "page" : "pages"}`;
    return r.reason === "not free"
      ? "Abstract only: no free full text is listed"
      : "Abstract only: the full text could not be opened";
  };
  return { status, problem };
}
