import type { GraphEdge, GraphNode } from "./api";

export interface Connection {
  /** 0 for the least connected paper on the map, 1 for the most. */
  level: number;
  /** Other papers it is clearly tied to. */
  close: number;
}
/** Two papers that belong together, and why. */
export interface Tie {
  a: string;
  b: string;
  weight: number;
  why: string[];
}
type Link = Pick<GraphEdge, "type"> & { source: { id: string }; target: { id: string } };

// How much one tie of each kind says about two papers being related. A pair counts at most 1.
const DIRECT = 1;
const SHARED = { cites: 0.5, studies: 0.5, about: 0.25, written_by: 0.5 };

const WHY = {
  cites: "shared references",
  studies: "same variables",
  about: "same concepts",
  written_by: "same author",
};
const CLOSE = 0.5;
/** Lines drawn from each paper: its strongest ties, so the map shows structure and not every faint link. */
const DRAWN = 3;

/** How strongly each paper is tied to the others: citations, works both cite, variables, authors and concepts.
 *  Being found by the same question is left out, because that says nothing about the papers themselves. */
export function connectedness(nodes: Pick<GraphNode, "id" | "type">[], edges: Link[]) {
  const papers = nodes.filter((n) => n.type === "paper").map((n) => n.id);
  const known = new Set(papers);
  const pairs = new Map<string, Tie>();
  const tie = (x: string, y: string, weight: number, why: string) => {
    if (x === y) return;
    const [a, b] = x < y ? [x, y] : [y, x];
    const pair = pairs.get(`${a}|${b}`) ?? { a, b, weight: 0, why: [] };
    pair.weight = Math.min(1, pair.weight + weight);
    if (!pair.why.includes(why)) pair.why.push(why);
    pairs.set(`${a}|${b}`, pair);
  };

  const members = new Map<string, { type: keyof typeof SHARED; ids: Set<string> }>();
  for (const e of edges) {
    if (e.type !== "cites" && e.type !== "studies" && e.type !== "about" && e.type !== "written_by") continue;
    if (!known.has(e.source.id)) continue;
    if (e.type === "cites" && known.has(e.target.id)) tie(e.source.id, e.target.id, DIRECT, "one cites the other");
    const key = `${e.type}|${e.target.id}`;
    const group = members.get(key) ?? { type: e.type, ids: new Set<string>() };
    group.ids.add(e.source.id);
    members.set(key, group);
  }
  for (const { type, ids } of members.values()) {
    const list = [...ids];
    // A concept most of the papers have is just the topic of the search, and sets no two of them apart.
    if (type === "about" && papers.length > 4 && list.length > papers.length / 2) continue;
    list.forEach((a, i) => list.slice(i + 1).forEach((b) => tie(a, b, SHARED[type], WHY[type])));
  }

  const all = [...pairs.values()];
  const mine = (id: string) => all.filter((p) => p.a === id || p.b === id);
  const totals = papers.map((id) => mine(id).reduce((sum, p) => sum + p.weight, 0));
  const low = Math.min(...totals);
  const range = Math.max(...totals) - low;
  const levels = new Map<string, Connection>(
    papers.map((id, i) => [
      id,
      { level: range ? (totals[i] - low) / range : 0, close: mine(id).filter((p) => p.weight >= CLOSE).length },
    ]),
  );
  const ties = new Set<Tie>();
  for (const id of papers) {
    const best = mine(id).sort((x, y) => y.weight - x.weight || y.why.length - x.why.length);
    // A paper with no close tie still shows its best one, so it is seen where it belongs.
    best.filter((p, i) => i === 0 || (i < DRAWN && p.weight >= CLOSE)).forEach((p) => ties.add(p));
  }
  return { levels, ties: [...ties] };
}
