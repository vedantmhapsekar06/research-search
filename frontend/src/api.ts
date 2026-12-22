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
  /** Which questions led here: 0 is the reader's own, 1 to 3 the alternatives. */
  found_by?: number[];
  source?: "openalex" | "arxiv";
  rank?: number;
  confidence?: number;
}

export interface SearchResult {
  question: string;
  interpreted_as: string | null;
  alternatives: string[];
  terms: string[];
  considered: number;
  semantic_index: boolean;
  arxiv: boolean;
  notice: string | null;
  papers: Paper[];
}

export type NodeType = "paper" | "concept" | "variable" | "question" | "author";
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
  type: "cites" | "about" | "studies" | "affects" | "found" | "rephrases" | "written_by" | "related";
  /** On a "related" edge: what the two papers have in common. */
  why?: string[];
  direction?: Direction;
  evidence?: { paper_id: string; text: string }[];
}
export interface GraphStep {
  stage: "papers" | "concepts" | "citations" | "authors" | "variables" | "done" | "error";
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

export interface Filters {
  from: string;
  to: string;
  kind: string;
  cites: string;
  open: boolean;
}

export interface Dashboard {
  recent: {
    query: string;
    searched_at: number;
    filters: {
      year_from: number | null;
      year_to: number | null;
      open_only: boolean;
      kind: string | null;
      min_citations: number;
    };
  }[];
}

export interface PaperDetails extends Omit<Paper, "citations" | "rank" | "confidence"> {
  type: string | null;
  citations: number | null;
  keywords: { name: string; score: number }[];
  reference_count: number;
  rank: number | null;
  confidence: number | null;
}

export interface Quoted {
  text: string;
  quote: string;
  /** Page of the full text, or null when the quote is from the abstract. */
  page: number | null;
}
export interface Citation {
  number: number;
  paper_id: string;
  quote: string;
  /** Page of the full text; null for the abstract, absent where only abstracts are read. */
  page?: number | null;
}
export interface Reading {
  paper_id: string;
  read: "full" | "abstract";
  reason: "blocked" | "not free" | null;
  pages: number;
  pdf: string | null;
}
export interface Statement {
  text: string;
  citations: Citation[];
}
export interface Comparison {
  papers: {
    paper_id: string;
    title: string;
    year: number | null;
    read: "full" | "abstract";
    pdf: string | null;
    kind: string;
    methodology: Quoted | null;
    datasets: Quoted | null;
    findings: Quoted | null;
    variables: { name: string; role: string }[];
  }[];
  similarities: Statement[];
  differences: Statement[];
}
export interface Answer {
  question: string;
  answered: boolean;
  answer: string;
  claims: Statement[];
  sources: {
    number: number;
    paper_id: string;
    title: string;
    authors: string[];
    author_count: number;
    year: number | null;
    cited: boolean;
    read: "full" | "abstract";
    pdf: string | null;
  }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "Something went wrong. Try again.");
  }
  return response.json();
}

const post = <T>(path: string, body: unknown) =>
  request<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const api = {
  status: () => request<{ llm: boolean }>("/api/status"),
  search: (q: string, filters: Filters, signal: AbortSignal) => {
    const params = new URLSearchParams({ q, open_only: String(filters.open) });
    if (filters.from) params.set("year_from", filters.from);
    if (filters.to) params.set("year_to", filters.to);
    if (filters.kind) params.set("kind", filters.kind);
    if (filters.cites) params.set("min_citations", filters.cites);
    return request<SearchResult>(`/api/search?${params}`, { signal });
  },
  explain: (id: string) => request<Explanation>(`/api/explain/${id}`),
  variables: (ids: string) =>
    request<Pick<GraphStep, "message" | "nodes" | "edges">>(`/api/graph/variables?ids=${ids}`),
  expand: (id: string) => request<Pick<GraphStep, "nodes" | "edges">>(`/api/graph/expand/${id}`),
  dashboard: () => request<Dashboard>("/api/dashboard"),
  clearRecent: () => request("/api/dashboard/recent", { method: "DELETE" }),
  paper: (id: string, question: string) =>
    request<PaperDetails>(`/api/papers/${encodeURIComponent(id)}${question ? `?${new URLSearchParams({ q: question })}` : ""}`),
  compare: (ids: string[]) => post<Comparison>("/api/compare", { ids }),
  read: (ids: string[]) => post<Reading[]>("/api/papers/read", { ids }),
  ask: (ids: string[], question: string, history: { question: string; answer: string }[]) =>
    post<Answer>("/api/assistant", { ids, question, history }),
};

export function byline(paper: Pick<Paper, "authors" | "author_count" | "year">): string {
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

/** arXiv does not count citations, so a zero there would mislead. */
export const isPreprintOnly = (paper: Paper) => paper.id.startsWith("A");
export const cited = (paper: Paper) =>
  isPreprintOnly(paper) ? "Citations not counted." : `Cited ${paper.citations.toLocaleString()} times.`;

/** Only http(s) links from the paper index are ever made clickable. */
export const safeUrl = (url: string | null | undefined) =>
  url && /^https?:\/\//i.test(url) ? url : undefined;
