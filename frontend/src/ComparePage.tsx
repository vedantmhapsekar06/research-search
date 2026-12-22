import { useState } from "react";
import { api, safeUrl, type Comparison, type Quoted, type Statement } from "./api";
import { PageLink, PickedList, Quotes, useLlm, useReadings, useTitle } from "./parts";
import { paperLink } from "./router";
import { useSelection } from "./selection";

const LIMIT = 5;
const FIELDS = [
  ["methodology", "Methodology"],
  ["datasets", "Data and participants"],
  ["findings", "Findings"],
] as const;

// Kept while the site is open, so visiting a paper and coming back does not lose the table.
let last: { ids: string; result: Comparison } | null = null;

export function ComparePage() {
  useTitle("Compare papers");
  const picked = useSelection();
  const llm = useLlm();
  const { status, problem } = useReadings(picked);
  const ids = picked.map((p) => p.id).join(",");
  const [, redraw] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const result = last?.ids === ids ? last.result : null;

  const compare = async () => {
    setBusy(true);
    setError("");
    try {
      last = { ids, result: await api.compare(ids.split(",")) };
      redraw((n) => n + 1);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const title = (id: string) => picked.find((p) => p.id === id)?.byline ?? "Paper";
  const pdf = (id: string) => safeUrl(result?.papers.find((p) => p.paper_id === id)?.pdf);
  return (
    <main className="page wide">
      <h1>Compare papers</h1>
      <p className="quiet">Papers are read in full where a free copy exists, with a quote for every point.</p>
      <PickedList note={status} />
      {problem && <p className="error">{problem}</p>}
      {llm === false && <p className="quiet">Comparison is not set up on this server.</p>}
      {picked.length === 1 && <p className="quiet">Select at least one more paper to compare.</p>}
      {picked.length > LIMIT && (
        <p className="quiet">
          Up to {LIMIT} papers can be compared at once. Remove {picked.length - LIMIT} to continue.
        </p>
      )}
      {picked.length > 0 && !result && (
        <button className="primary" onClick={compare} disabled={busy || picked.length < 2 || picked.length > LIMIT}>
          {busy ? "Comparing the papers…" : "Compare"}
        </button>
      )}
      {busy && (
        <p className="quiet" role="status">
          This can take a minute or more for four or five papers. Each paper is remembered, so next time is quicker.
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {result && (
        <>
          <div className="scroll" tabIndex={0} role="region" aria-label="Comparison table">
            <table className="comparison">
              <thead>
                <tr>
                  <td />
                  {result.papers.map((p, i) => (
                    <th key={p.paper_id} scope="col">
                      {i + 1}. <a href={paperLink(p.paper_id)}>{p.title}</a>
                      <span className="quiet">{title(p.paper_id)}</span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th scope="row">Kind of paper</th>
                  {result.papers.map((p) => (
                    <td key={p.paper_id}>{p.kind[0].toUpperCase() + p.kind.slice(1)}</td>
                  ))}
                </tr>
                {FIELDS.map(([field, name]) => (
                  <tr key={field}>
                    <th scope="row">{name}</th>
                    {result.papers.map((p) => (
                      <td key={p.paper_id}>
                        <Cell part={p[field]} paper={p} />
                      </td>
                    ))}
                  </tr>
                ))}
                <tr>
                  <th scope="row">Variables</th>
                  {result.papers.map((p) => (
                    <td key={p.paper_id}>
                      {p.variables.length === 0 && <span className="quiet">{missing(p)}</span>}
                      <ul>
                        {p.variables.map((v) => (
                          <li key={v.name}>
                            {v.name} {v.role !== "other" && <span className="quiet">({v.role})</span>}
                          </li>
                        ))}
                      </ul>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
          <Statements heading="What they share" list={result.similarities} title={title} pdf={pdf} />
          <Statements heading="Where they differ" list={result.differences} title={title} pdf={pdf} />
          <p className="quiet">
            Written by AI from the most relevant passages of each paper, or its abstract where the full text could not be
            opened. Check the quotes before relying on it.
          </p>
        </>
      )}
    </main>
  );
}

const missing = (paper: { read: string }) =>
  paper.read === "full" ? "Not confirmed in the passages read" : "Not confirmed in the abstract";

function Cell({ part, paper }: { part: Quoted | null; paper: Comparison["papers"][number] }) {
  if (!part) return <span className="quiet">{missing(paper)}</span>;
  return (
    <>
      {part.text}
      <details className="quotes">
        <summary>Show the quote</summary>
        <blockquote>
          “{part.quote}” {part.page === null ? "Abstract" : <PageLink pdf={safeUrl(paper.pdf)} page={part.page} />}
        </blockquote>
      </details>
    </>
  );
}

function Statements(props: { heading: string; list: Statement[]; title: (id: string) => string; pdf: (id: string) => string | undefined }) {
  return (
    <section>
      <h2>{props.heading}</h2>
      {props.list.length === 0 && <p className="quiet">Nothing the papers clearly support.</p>}
      <ul className="statements">
        {props.list.map((s) => (
          <li key={s.text}>
            {s.text}
            <Quotes citations={s.citations} title={props.title} pdf={props.pdf} />
          </li>
        ))}
      </ul>
    </section>
  );
}
