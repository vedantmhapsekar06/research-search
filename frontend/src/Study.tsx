import { type FormEvent, useEffect, useState } from "react";
import { api, type StudyDoc, type StudySession } from "./api";

const SUS = [
  "I think that I would like to use this tool frequently.",
  "I found the tool unnecessarily complex.",
  "I thought the tool was easy to use.",
  "I think that I would need the support of a technical person to be able to use this tool.",
  "I found the various functions in this tool were well integrated.",
  "I thought there was too much inconsistency in this tool.",
  "I would imagine that most people would learn to use this tool very quickly.",
  "I found the tool very cumbersome to use.",
  "I felt very confident using the tool.",
  "I needed to learn a lot of things before I could get going with this tool.",
];

type Stage = "intro" | "task" | "survey" | "thanks";

export function Study() {
  const [session, setSession] = useState<StudySession | null>(null);
  const [stage, setStage] = useState<Stage>("intro");
  const [position, setPosition] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    document.title = "Study · Research Search";
    return () => {
      document.title = "Research Search";
    };
  }, []);

  const attempt = async (action: () => Promise<void>) => {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <main className="page study">
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {stage === "intro" && (
        <>
          <h1>Help test two search systems</h1>
          <p className="lede">You will look for six papers on everyday health questions. It takes about 15 minutes.</p>
          <ul className="plain">
            <li>Read the situation, search however you like, and choose one paper that fits.</li>
            <li>Tasks switch between system A and system B. The timer starts when you reveal a task.</li>
            <li>If five minutes pass, choose your best guess or skip.</li>
            <li>
              We store your times, number of searches, chosen papers and survey answers under a participant number. We do
              not ask for your name or keep what you type.
            </li>
            <li>Taking part is voluntary. Close the page at any point and your answers are left out.</li>
          </ul>
          <button
            className="primary"
            disabled={busy}
            onClick={() =>
              attempt(async () => {
                setSession(await api.study.start());
                setStage("task");
              })
            }
          >
            I agree, start
          </button>
        </>
      )}
      {stage === "task" && session && (
        <Task
          key={position}
          session={session}
          position={position}
          busy={busy}
          attempt={attempt}
          onDone={() => (position + 1 < session.tasks.length ? setPosition(position + 1) : setStage("survey"))}
        />
      )}
      {stage === "survey" && session && (
        <Survey
          busy={busy}
          onSubmit={(sus, preferred) =>
            attempt(async () => {
              await api.study.finish(session.session_id, sus, preferred);
              setStage("thanks");
            })
          }
        />
      )}
      {stage === "thanks" && (
        <>
          <h1>Thank you</h1>
          <p className="lede">Your answers are saved as participant {session?.participant}.</p>
          <a href="#/evaluate">See the results so far</a>
        </>
      )}
    </main>
  );
}

function Task(props: {
  session: StudySession;
  position: number;
  busy: boolean;
  attempt: (action: () => Promise<void>) => Promise<void>;
  onDone: () => void;
}) {
  const { session, position, busy, attempt, onDone } = props;
  const task = session.tasks[position];
  const [started, setStarted] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  const [text, setText] = useState("");
  const [docs, setDocs] = useState<StudyDoc[] | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    if (!started) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [started]);

  const seconds = started ? Math.max(0, Math.floor((now - started) / 1000)) : 0;
  const answer = (id: string | null) =>
    attempt(async () => {
      await api.study.answer(session.session_id, position, id);
      onDone();
    });

  if (!started) {
    return (
      <>
        <h1>
          Task {position + 1} of {session.tasks.length}
        </h1>
        <p className="lede">This one uses system {task.system}.</p>
        <button
          className="primary"
          disabled={busy}
          onClick={() =>
            attempt(async () => {
              await api.study.begin(session.session_id, position);
              setStarted(Date.now());
              setNow(Date.now());
            })
          }
        >
          Show the task and start the timer
        </button>
      </>
    );
  }

  return (
    <>
      <p className="quiet task-bar">
        Task {position + 1} of {session.tasks.length}, system {task.system}
        <span className="num">
          {Math.floor(seconds / 60)}:{String(seconds % 60).padStart(2, "0")}
        </span>
      </p>
      <p className="scenario">{task.text}</p>
      {seconds >= session.time_limit && <p className="error">Five minutes are up. Choose your best guess or skip.</p>}
      <form
        className="ask-form"
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          attempt(async () => {
            setDocs(await api.study.search(session.session_id, position, text));
            setOpen(null);
          });
        }}
      >
        <input
          type="search"
          autoFocus
          aria-label="Search"
          value={text}
          maxLength={300}
          onChange={(e) => setText(e.target.value)}
        />
        <button className="primary" disabled={busy || !text.trim()}>
          Search
        </button>
      </form>
      {docs?.length === 0 && <p>Nothing matched. Try other words.</p>}
      <ol className="study-results">
        {docs?.map((d) => (
          <li key={d.id}>
            <button
              className="title"
              aria-expanded={open === d.id}
              onClick={() => {
                if (open !== d.id) api.study.opened(session.session_id, position).catch(() => {});
                setOpen(open === d.id ? null : d.id);
              }}
            >
              {d.title}
            </button>
            {open === d.id && (
              <>
                <p className="abstract">{d.abstract}</p>
                <button className="primary" disabled={busy} onClick={() => answer(d.id)}>
                  Choose this paper
                </button>
              </>
            )}
          </li>
        ))}
      </ol>
      <button disabled={busy} onClick={() => answer(null)}>
        Skip, I can’t find one
      </button>
    </>
  );
}

function Survey({ busy, onSubmit }: { busy: boolean; onSubmit: (sus: number[], preferred: string) => void }) {
  const [answers, setAnswers] = useState<(number | null)[]>(SUS.map(() => null));
  const [preferred, setPreferred] = useState("");
  const complete = answers.every((a) => a !== null) && preferred !== "";
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (complete) onSubmit(answers as number[], preferred);
      }}
    >
      <h1>Last step: your opinion</h1>
      <p className="lede">Rate the search tool as a whole. 1 means strongly disagree, 5 means strongly agree.</p>
      {SUS.map((statement, i) => (
        <fieldset key={statement}>
          <legend>{statement}</legend>
          <div className="scale">
            {[1, 2, 3, 4, 5].map((n) => (
              <label key={n}>
                <input
                  type="radio"
                  name={`sus-${i}`}
                  checked={answers[i] === n}
                  onChange={() => setAnswers(answers.map((a, j) => (j === i ? n : a)))}
                />
                {n}
              </label>
            ))}
          </div>
        </fieldset>
      ))}
      <fieldset>
        <legend>Which system would you rather use?</legend>
        <div className="scale">
          {[
            ["A", "System A"],
            ["B", "System B"],
            ["none", "No preference"],
          ].map(([value, label]) => (
            <label key={value}>
              <input type="radio" name="preferred" checked={preferred === value} onChange={() => setPreferred(value)} />
              {label}
            </label>
          ))}
        </div>
      </fieldset>
      <button className="primary" disabled={!complete || busy}>
        Submit
      </button>
      {!complete && <span className="quiet"> Answer every question to submit.</span>}
    </form>
  );
}
