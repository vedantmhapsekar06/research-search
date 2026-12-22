export interface Paper {
  id: string;
  title: string;
  abstract: string;
  year: number | null;
  authors: string[];
  author_count: number;
  venue: string | null;
  citations: number;
  url: string;
  pdf: string | null;
  open: boolean;
  highlight?: string;
  matched_by?: "meaning" | "words";
}

export interface SearchResult {
  question: string;
  interpreted_as: string | null;
  terms: string[];
  considered: number;
  semantic_index: boolean;
  papers: Paper[];
}

export type NodeType = "paper" | "concept" | "variable";
export interface GraphNode {
  id: string;
  type: NodeType;
  label: string;
  tier?: "result" | "foundation" | "expanded";
  paper?: Paper;
  count?: number;
  roles?: string[];
}
export type Direction = "increases" | "decreases" | "associated" | "no effect";
export interface GraphEdge {
  source: string;
  target: string;
  type: "cites" | "about" | "studies" | "affects";
  direction?: Direction;
  evidence?: { paper_id: string; text: string }[];
}
export interface GraphStep {
  stage: "papers" | "concepts" | "citations" | "variables" | "done" | "error";
  message: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
}

export interface Explanation {
  question: string;
  method: string;
  finding: string;
  caution: string;
}

export interface Metrics {
  ndcg10: number;
  success1: number;
  success5: number;
  success10: number;
  scanned: number;
}
export interface Benchmark {
  dataset: string;
  papers: number;
  questions: number;
  scan_limit: number;
  overall: Record<"keyword" | "meaning" | "hybrid", Metrics>;
  difference: Record<keyof Metrics, { mean: number; ci95: [number, number] }>;
  median_ms: Record<"keyword" | "hybrid", number>;
}

export interface StudySystem {
  tasks: number;
  success: number;
  median_seconds: number;
  mean_queries: number;
  mean_opened: number;
}
export interface StudyResults {
  participants: number;
  systems: Partial<Record<"keyword" | "semantic", StudySystem>>;
  p_time: number | null;
  p_success: number | null;
  sus_mean: number | null;
  preferred: Record<"keyword" | "semantic" | "none", number>;
  ready: boolean;
}
export interface StudySession {
  session_id: string;
  participant: number;
  time_limit: number;
  tasks: { position: number; text: string; system: "A" | "B"; done: boolean }[];
}
export interface StudyDoc {
  id: string;
  title: string;
  abstract: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new Error("The server is not responding. Check that it is still running.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "Something went wrong. Try again.");
  }
  return response.json();
}

const post = <T>(path: string, body: unknown = {}) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const api = {
  status: () => request<{ llm: boolean }>("/api/status"),
  search: (q: string, yearFrom: string, openOnly: boolean, signal: AbortSignal) => {
    const params = new URLSearchParams({ q, open_only: String(openOnly) });
    if (yearFrom) params.set("year_from", yearFrom);
    return request<SearchResult>(`/api/search?${params}`, { signal });
  },
  explain: (id: string) => request<Explanation>(`/api/explain/${id}`),
  expand: (id: string) => request<Pick<GraphStep, "nodes" | "edges">>(`/api/graph/expand/${id}`),
  benchmark: () => request<Benchmark>("/api/benchmark"),
  study: {
    start: () => post<StudySession>("/api/study/start"),
    begin: (session_id: string, position: number) => post("/api/study/begin", { session_id, position }),
    search: (session_id: string, position: number, query: string) =>
      post<StudyDoc[]>("/api/study/search", { session_id, position, query }),
    opened: (session_id: string, position: number) => post("/api/study/opened", { session_id, position }),
    answer: (session_id: string, position: number, doc_id: string | null) =>
      post("/api/study/answer", { session_id, position, doc_id }),
    finish: (session_id: string, sus: number[], preferred: string) =>
      post("/api/study/finish", { session_id, sus, preferred }),
    results: () => request<StudyResults>("/api/study/results"),
  },
};

export function byline(paper: Paper): string {
  const surname = (name: string) => name.split(" ").at(-1) ?? name;
  const [first, second] = paper.authors;
  const who = !first
    ? "Unknown author"
    : paper.author_count === 1
      ? surname(first)
      : paper.author_count === 2 && second
        ? `${surname(first)} & ${surname(second)}`
        : `${surname(first)} et al.`;
  return `${who} ${paper.year ?? ""}`.trim();
}

/** Only http(s) links from the paper index are ever made clickable. */
export const safeUrl = (url: string | null | undefined) =>
  url && /^https?:\/\//i.test(url) ? url : undefined;
