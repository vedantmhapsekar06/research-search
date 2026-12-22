import { useEffect, useState } from "react";
import { api, type Benchmark, type StudyResults } from "./api";

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function Evaluate() {
  const [benchmark, setBenchmark] = useState<Benchmark | null>(null);
  const [study, setStudy] = useState<StudyResults | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    document.title = "Evaluation · Research Search";
    api.benchmark().then(setBenchmark, (e: Error) => setError(e.message));
    api.study.results().then(setStudy, (e: Error) => setError(e.message));
    return () => {
      document.title = "Research Search";
    };
  }, []);

  return (
    <main className="page">
      <h1>Does it find papers faster?</h1>
      <p className="lede">
        Two tests compare this tool’s ranking with ordinary keyword search: one automatic, one with people.
      </p>
      {error && <p className="error">{error}</p>}
      {benchmark && <BenchmarkSection data={benchmark} />}
      {study && <StudySection data={study} />}
    </main>
  );
}

function BenchmarkSection({ data }: { data: Benchmark }) {
  const { keyword, hybrid } = data.overall;
  const saved = data.difference.scanned;
  const clear = saved.ci95[1] < 0;
  const rows = [
    { label: "First result is relevant", a: keyword.success1, b: hybrid.success1 },
    { label: "Relevant paper in top 5", a: keyword.success5, b: hybrid.success5 },
    { label: "Relevant paper in top 10", a: keyword.success10, b: hybrid.success10 },
  ];
  return (
    <section>
      <h2>Automatic test</h2>
      <p>
        {data.questions} plain-language health questions and topics from a public website, searched against {data.papers.toLocaleString()}{" "}
        PubMed papers where the right answers are already known ({data.dataset}).
      </p>
      <p className="headline">
        Readers would scan <strong>{hybrid.scanned.toFixed(1)}</strong> results on average to reach a relevant paper,
        against <strong>{keyword.scanned.toFixed(1)}</strong> with keyword search.
      </p>
      <p className="quiet">
        Difference {saved.mean.toFixed(1)} results, 95% interval {saved.ci95[0].toFixed(1)} to{" "}
        {saved.ci95[1].toFixed(1)}. {clear ? "The gain is reliable on this set." : "The interval includes zero, so this gain may be chance."}{" "}
        Searches with nothing relevant in {data.scan_limit} results count as {data.scan_limit}.
      </p>

      <figure className="chart">
        <figcaption>
          Share of questions answered
          <span className="legend">
            <i className="key semantic" /> This tool <i className="key keyword" /> Keyword search
          </span>
        </figcaption>
        {rows.map((r) => (
          <div className="bars" key={r.label}>
            <span className="bar-label">{r.label}</span>
            <div>
              <Bar kind="semantic" value={r.b} name={`This tool: ${r.label}`} />
              <Bar kind="keyword" value={r.a} name={`Keyword search: ${r.label}`} />
            </div>
          </div>
        ))}
      </figure>

      <details>
        <summary>All measurements</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Measure</th>
                <th>Keyword</th>
                <th>Meaning only</th>
                <th>This tool (both)</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Relevant first result", "success1"],
                  ["Relevant in top 5", "success5"],
                  ["Relevant in top 10", "success10"],
                  ["Ranking quality (nDCG@10)", "ndcg10"],
                  ["Results scanned", "scanned"],
                ] as const
              ).map(([label, key]) => (
                <tr key={key}>
                  <th>{label}</th>
                  {(["keyword", "meaning", "hybrid"] as const).map((s) => (
                    <td key={s}>
                      {key === "scanned"
                        ? data.overall[s][key].toFixed(2)
                        : key === "ndcg10"
                          ? data.overall[s][key].toFixed(3)
                          : pct(data.overall[s][key])}
                    </td>
                  ))}
                </tr>
              ))}
              <tr>
                <th>Ranking time per search</th>
                <td>{data.median_ms.keyword} ms</td>
                <td>n/a</td>
                <td>{data.median_ms.hybrid} ms</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </section>
  );
}

function Bar({ kind, value, name }: { kind: string; value: number; name: string }) {
  return (
    <div className="bar-row" title={`${name}, ${pct(value)}`}>
      <span className={`bar ${kind}`} style={{ width: `${value * 85}%` }} />
      <span className="bar-value">{pct(value)}</span>
    </div>
  );
}

function StudySection({ data }: { data: StudyResults }) {
  const { keyword, semantic } = data.systems;
  return (
    <section>
      <h2>Study with people</h2>
      <p>
        Each participant finds six papers, three with each search system, without being told which is which. The app
        records time, searches, papers opened and whether the chosen paper is relevant, then asks the ten standard
        usability questions (SUS).
      </p>
      {data.participants === 0 ? (
        <p>
          <strong>No one has taken part yet.</strong> Share the study page with classmates and results will appear here.
        </p>
      ) : (
        <>
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  <th>
                    {data.participants} {data.participants === 1 ? "participant" : "participants"}
                  </th>
                  <th>Keyword</th>
                  <th>This tool</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th>Found a relevant paper</th>
                  <td>{keyword ? pct(keyword.success) : "–"}</td>
                  <td>{semantic ? pct(semantic.success) : "–"}</td>
                </tr>
                <tr>
                  <th>Median time per task</th>
                  <td>{keyword?.median_seconds ?? "–"} s</td>
                  <td>{semantic?.median_seconds ?? "–"} s</td>
                </tr>
                <tr>
                  <th>Searches per task</th>
                  <td>{keyword?.mean_queries ?? "–"}</td>
                  <td>{semantic?.mean_queries ?? "–"}</td>
                </tr>
                <tr>
                  <th>Papers opened per task</th>
                  <td>{keyword?.mean_opened ?? "–"}</td>
                  <td>{semantic?.mean_opened ?? "–"}</td>
                </tr>
                <tr>
                  <th>Preferred by</th>
                  <td>{data.preferred.keyword}</td>
                  <td>{data.preferred.semantic}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p>
            Usability score (SUS): <strong>{data.sus_mean}</strong> out of 100. The usual average is 68.
          </p>
          <p className="quiet">
            Paired permutation test: time p = {data.p_time ?? "n/a"}, success p = {data.p_success ?? "n/a"}.
            {data.participants < 12 && " With fewer than 12 people, treat these as a pilot and not as proof."}
          </p>
        </>
      )}
      <p className="row">
        <a className="primary" href="#/study">
          Take the study
        </a>
        {data.participants > 0 && <a href="/api/study/export.csv">Download the data (CSV)</a>}
      </p>
    </section>
  );
}
