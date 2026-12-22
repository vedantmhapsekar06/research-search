import { useEffect, useState } from "react";
import { api, type PaperDetails, safeUrl } from "./api";
import { Confidence, PickButton, useExplanation, useLlm, useTitle } from "./parts";
import { searchLink } from "./SearchPage";

const KIND: Record<string, string> = {
  article: "Journal article",
  review: "Review",
  preprint: "Preprint",
  "book-chapter": "Book chapter",
};

export function PaperPage({ id, question }: { id: string; question: string }) {
  const [paper, setPaper] = useState<PaperDetails | null>(null);
  const [error, setError] = useState("");
  const llm = useLlm();
  const { explain, explained, view } = useExplanation(id);
  useTitle(paper?.title ?? "Paper");

  useEffect(() => {
    let current = true;
    api.paper(id, question).then(
      (p) => current && setPaper(p),
      (e: Error) => current && setError(e.message),
    );
    return () => {
      current = false;
    };
  }, [id, question]);

  const link = safeUrl(paper?.url);
  const pdf = safeUrl(paper?.pdf);
  const keywords = [...(paper?.keywords ?? [])].sort((a, b) => b.score - a.score);
  return (
    <main className="page">
      <p>
        <a href={question ? searchLink({ q: question }) : "#/"}>
          {question ? `← Results for “${question}”` : "← Dashboard"}
        </a>
      </p>
      {error && <p className="error">{error}</p>}
      {!paper && !error && <p className="quiet">Loading the paper…</p>}
      {paper && (
        <article>
          <h1>{paper.title}</h1>
          <p className="authors">
            {paper.authors.join(", ") || "Unknown author"}
            {paper.author_count > paper.authors.length && ` and ${paper.author_count - paper.authors.length} more`}
          </p>
          <div className="actions">
            {pdf && (
              <a className="primary" href={pdf} target="_blank" rel="noreferrer">
                Open free full text
              </a>
            )}
            {link && (
              <a href={link} target="_blank" rel="noreferrer">
                Publisher’s page
              </a>
            )}
            <PickButton paper={paper} />
            {llm && paper.abstract && !explained && <button onClick={explain}>Explain simply</button>}
          </div>
          {!pdf && <p className="quiet">No free full text is listed for this paper.</p>}
          {view}
          <dl className="facts">
            {paper.confidence !== null && (
              <>
                <dt>Match</dt>
                <dd>
                  <Confidence value={paper.confidence} />, ranked #{paper.rank} for your question
                </dd>
              </>
            )}
            <dt>Published</dt>
            <dd>{[paper.year, paper.venue, KIND[paper.type ?? ""]].filter(Boolean).join(", ") || "Unknown"}</dd>
            <dt>Citations</dt>
            <dd>
              {paper.citations === null ? "Not counted for this preprint" : `Cited ${paper.citations.toLocaleString()} times`}
              {paper.reference_count > 0 && `, cites ${paper.reference_count.toLocaleString()} works`}
            </dd>
            {keywords.length > 0 && (
              <>
                <dt>Keywords</dt>
                <dd>
                  <ul className="links">
                    {keywords.map((k) => (
                      <li key={k.name}>
                        <a href={searchLink({ q: k.name })}>{k.name}</a>
                      </li>
                    ))}
                  </ul>
                </dd>
              </>
            )}
          </dl>
          <h2>Abstract</h2>
          <p className="abstract">{paper.abstract || "No abstract is available."}</p>
        </article>
      )}
    </main>
  );
}
