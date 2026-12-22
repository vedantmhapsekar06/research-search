import { type FormEvent, useEffect, useRef, useState } from "react";
import { type Answer, api, byline, safeUrl } from "./api";
import { PickedList, Quotes, useLlm, useReadings, useTitle } from "./parts";
import { paperLink } from "./router";
import { useSelection } from "./selection";

const SUGGESTIONS = ["Do these papers agree with each other?", "What are the main findings?", "Who took part in these studies, and how many?"];

// Kept while the site is open, so visiting a cited paper does not lose the conversation.
let thread: Answer[] = [];

export function AssistantPage() {
  useTitle("Research assistant");
  const picked = useSelection();
  const llm = useLlm();
  const [turns, setTurns] = useState(thread);
  const [text, setText] = useState("");
  const [pending, setPending] = useState("");
  const [error, setError] = useState("");
  const { status, problem } = useReadings(picked);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (pending) end.current?.scrollIntoView({ block: "nearest" });
  }, [pending]);

  const keep = (next: Answer[]) => {
    thread = next;
    setTurns(next);
  };
  const ask = async (question: string) => {
    setPending(question);
    setError("");
    setText("");
    try {
      const history = thread.slice(-3).map((t) => ({ question: t.question, answer: t.answer.slice(0, 4000) }));
      const answer = await api.ask(picked.map((p) => p.id), question, history);
      keep([...thread, answer]);
    } catch (e) {
      setError((e as Error).message);
      setText(question); // so it can be sent again
    } finally {
      setPending("");
    }
  };
  const submit = (e: FormEvent) => {
    e.preventDefault();
    ask(text.trim());
  };

  const ready = picked.length > 0 && llm !== false && !pending;
  return (
    <main className="page">
      <h1>Research assistant</h1>
      <p className="quiet">
        Answers come from the papers you select, read in full where a free copy exists, with a quote for every claim.
      </p>
      <PickedList note={status} />
      {problem && <p className="error">{problem}</p>}
      {llm === false && <p className="quiet">The assistant is not set up on this server.</p>}
      <div className="thread" aria-live="polite">
        {turns.map((t, i) => (
          <section key={i} className="turn">
            <h2>{t.question}</h2>
            <Reply answer={t} />
          </section>
        ))}
        {pending && (
          <section className="turn">
            <h2>{pending}</h2>
            <p className="quiet">Finding the relevant passages…</p>
          </section>
        )}
        <div ref={end} />
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {picked.length > 0 && (
        <>
          {turns.length === 0 && !pending && (
            <ul className="links">
              {SUGGESTIONS.map((q) => (
                <li key={q}>
                  <button disabled={!ready} onClick={() => ask(q)}>
                    {q}
                  </button>
                </li>
              ))}
            </ul>
          )}
          <form className="row" onSubmit={submit}>
            <input
              type="search"
              aria-label="Question about the selected papers"
              placeholder="Ask about the selected papers"
              value={text}
              minLength={3}
              maxLength={500}
              onChange={(e) => setText(e.target.value)}
            />
            <button className="primary" type="submit" disabled={!ready || text.trim().length < 3}>
              Ask
            </button>
          </form>
        </>
      )}
      {turns.length > 0 && !pending && <button onClick={() => keep([])}>Clear conversation</button>}
    </main>
  );
}

function Reply({ answer }: { answer: Answer }) {
  const source = (id: string) => answer.sources.find((s) => s.paper_id === id);
  if (!answer.answered) return <p>{answer.answer}</p>;
  return (
    <>
      {answer.claims.map((c) => (
        <div key={c.text} className="claim">
          <p>
            {c.text}{" "}
            {[...new Map(c.citations.map((x) => [x.number, x])).values()].map((x) => (
              <a key={x.number} className="cite" href={paperLink(x.paper_id)} title={source(x.paper_id)?.title}>
                [{x.number}]
              </a>
            ))}
          </p>
          <Quotes citations={c.citations} title={(id) => source(id)?.title ?? "Paper"} pdf={(id) => safeUrl(source(id)?.pdf)} />
        </div>
      ))}
      <ul className="quiet sources">
        {answer.sources
          .filter((s) => s.cited)
          .map((s) => (
            <li key={s.number}>
              [{s.number}] <a href={paperLink(s.paper_id)}>{s.title}</a>, {byline(s)}
              {s.read === "abstract" && " (abstract only)"}
            </li>
          ))}
      </ul>
      <p className="quiet">Written by AI. It can miss a paper or misread a quote, so check before citing.</p>
    </>
  );
}
