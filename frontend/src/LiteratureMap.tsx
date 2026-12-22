import { forceCollide, forceLink, forceManyBody, forceSimulation, forceX, forceY, type Simulation } from "d3-force";
import { select } from "d3-selection";
import { zoom, zoomIdentity, type ZoomTransform } from "d3-zoom";
import { type CSSProperties, type PointerEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  byline,
  cited,
  type Direction,
  type GraphEdge,
  type GraphNode,
  type GraphStep,
  isPreprintOnly,
  type Paper,
} from "./api";
import { connectedness } from "./connectedness";
import { paperLink } from "./router";

interface SimNode extends GraphNode {
  x: number;
  y: number;
  fx?: number | null;
  fy?: number | null;
}
interface SimEdge extends Omit<GraphEdge, "source" | "target"> {
  key: string;
  source: SimNode;
  target: SimNode;
}
type Layer = "questions" | "citations" | "concepts" | "variables" | "authors";

const SIGN: Record<Direction, string> = { increases: "+", decreases: "−", associated: "~", "no effect": "0" };
const PHRASE: Record<Direction, string> = {
  increases: "increases",
  decreases: "decreases",
  associated: "is linked to",
  "no effect": "has no effect on",
};
/** Layers that add their own nodes. Links between the papers themselves are always drawn. */
const LAYER_OF: Partial<Record<GraphEdge["type"], Layer>> = {
  about: "concepts",
  studies: "variables",
  affects: "variables",
  found: "questions",
  rephrases: "questions",
  written_by: "authors",
};

/** The questions and the papers each one led to. */
function questionLayer(questions: string[], papers: Paper[]): Pick<GraphStep, "nodes" | "edges"> {
  const id = (n: number) => `question:${n}`;
  return {
    nodes: questions.map((label, n) => ({ id: id(n), type: "question", label })),
    edges: [
      ...papers.flatMap((p) =>
        (p.found_by ?? []).map((n): GraphEdge => ({ source: p.id, target: id(n), type: "found" })),
      ),
      ...questions.slice(1).map((_, n): GraphEdge => ({ source: id(n + 1), target: id(0), type: "rephrases" })),
    ],
  };
}

const radius = (n: GraphNode) =>
  n.type === "paper" ? (n.tier === "result" ? 11 : 6) + Math.min(Math.log10((n.paper?.citations ?? 0) + 1) * 2.2, 9) : n.type === "question" ? 9 : 6;
/** Room for a label in screen pixels; close enough to decide which ones would collide. */
const labelWidth = (text: string) => text.length * 6;
const nodeLabel = (n: GraphNode) =>
  n.type === "paper" && n.paper ? byline(n.paper) : n.label.length > 26 ? `${n.label.slice(0, 25)}…` : n.label;

export function LiteratureMap(props: {
  papers: Paper[];
  question: string;
  questions: string[];
  focus: string | null;
  onFocus: (id: string | null) => void;
}) {
  const { papers, question, questions, focus, onFocus } = props;
  const nodes = useRef(new Map<string, SimNode>());
  const edges = useRef(new Map<string, SimEdge>());
  const simulation = useRef<Simulation<SimNode, SimEdge>>(null);
  const svg = useRef<SVGSVGElement>(null);
  const userMoved = useRef(false);
  const run = useRef(0);
  const drawn = useRef<SimNode[]>([]);
  const places = useRef(new Map<string, { x: number; y: number }>());
  const before = useRef("");
  const zoomer = useRef(zoom<SVGSVGElement, unknown>().scaleExtent([0.2, 4]));
  const [, redraw] = useState(0);
  const [version, setVersion] = useState(0);
  const [view, setView] = useState<ZoomTransform>(zoomIdentity);
  const [message, setMessage] = useState("");
  const [building, setBuilding] = useState(true);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const [hasVariables, setHasVariables] = useState(false);
  const [layers, setLayers] = useState<Record<Layer, boolean>>({
    questions: false,
    citations: false,
    concepts: false,
    variables: false,
    authors: false,
  });
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [large, setLarge] = useState(false);

  const fit = useCallback(() => {
    const el = svg.current;
    if (!el || userMoved.current || drawn.current.length === 0) return;
    const all = drawn.current;
    const { width, height } = el.getBoundingClientRect();
    if (!width || !height) return;
    const [x0, x1] = [Math.min(...all.map((n) => n.x)) - 90, Math.max(...all.map((n) => n.x)) + 90];
    const [y0, y1] = [Math.min(...all.map((n) => n.y)) - 30, Math.max(...all.map((n) => n.y)) + 40];
    const k = Math.min(width / (x1 - x0), height / (y1 - y0), 1.4);
    const next = zoomIdentity.translate((width - k * (x0 + x1)) / 2, (height - k * (y0 + y1)) / 2).scale(k);
    select(el).call(zoomer.current.transform, next);
  }, []);

  // One simulation for the life of the map; stages add to it and it re-settles.
  useEffect(() => {
    const sim = forceSimulation<SimNode, SimEdge>()
      .alphaDecay(0.045)
      .force("charge", forceManyBody().strength(-420))
      .force("x", forceX(0).strength(0.05))
      .force("y", forceY(0).strength(0.07))
      .force("collide", forceCollide<SimNode>((n) => radius(n) + 16))
      .on("tick", () => {
        fit();
        redraw((n) => n + 1);
      });
    simulation.current = sim;
    const el = select(svg.current!);
    zoomer.current.on("zoom", (event) => {
      if (event.sourceEvent) userMoved.current = true;
      setView(event.transform);
    });
    el.call(zoomer.current).on("dblclick.zoom", null);
    const observer = new ResizeObserver(fit);
    observer.observe(svg.current!);
    return () => {
      sim.stop();
      observer.disconnect();
    };
  }, [fit]);

  const add = useCallback((step: Pick<GraphStep, "nodes" | "edges">, near?: SimNode) => {
    const known = nodes.current;
    for (const n of step.nodes) {
      if (known.has(n.id)) continue;
      // Start beside something it connects to, so new nodes grow out of the map.
      const link = step.edges.find((e) => e.source === n.id || e.target === n.id);
      const anchor = near ?? (link && known.get(link.source === n.id ? link.target : link.source));
      const angle = known.size * 2.4;
      const distance = anchor ? 40 : 18 * Math.sqrt(known.size + 1);
      known.set(n.id, {
        ...n,
        x: (anchor?.x ?? 0) + Math.cos(angle) * distance,
        y: (anchor?.y ?? 0) + Math.sin(angle) * distance,
        ...places.current.get(n.id), // papers already on the map stay put when more are added
      });
    }
    for (const e of step.edges) {
      const source = known.get(e.source);
      const target = known.get(e.target);
      const key = `${e.type}|${e.source}|${e.target}|${e.direction ?? ""}`;
      if (source && target && !edges.current.has(key)) edges.current.set(key, { ...e, key, source, target });
    }
    setVersion((v) => v + 1);
  }, []);

  const ids = papers.map((p) => p.id).join(",");
  const latest = useRef({ papers, questions });
  latest.current = { papers, questions };
  useEffect(() => {
    run.current += 1;
    const clear = () => {
      nodes.current.clear();
      edges.current.clear();
    };
    // Showing more papers keeps the current map on screen until its larger version arrives.
    const grew = before.current !== "" && ids.startsWith(`${before.current},`);
    places.current = new Map(grew ? [...nodes.current].map(([id, { x, y }]) => [id, { x, y }]) : []);
    before.current = ids;
    let first = true;
    if (!grew) {
      clear();
      setSelected(null);
      setVersion((v) => v + 1);
    }
    userMoved.current = false;
    setHasVariables(false);
    setFailed(false);
    setBuilding(true);
    setMessage(grew ? "Adding papers" : "Placing papers");
    const source = new EventSource(`/api/graph/stream?ids=${ids}&authors=true`);
    source.onmessage = (event) => {
      const step: GraphStep = JSON.parse(event.data);
      if (step.stage === "done") {
        source.close();
        setBuilding(false);
        setMessage((m) => (nodes.current.size && !m.startsWith("The ") ? "" : m));
        return;
      }
      if (step.stage === "error") setFailed(true);
      else if (first) {
        first = false;
        clear();
      }
      setMessage(step.message);
      add(step);
      if (step.stage === "papers") add(questionLayer(latest.current.questions, latest.current.papers));
    };
    source.onerror = () => {
      source.close();
      setBuilding(false);
      setFailed(true);
      setMessage("The map could not finish loading.");
    };
    return () => source.close();
  }, [ids, add, attempt]);

  // Variables cost a call to the language model, so they are found only when someone wants to see them.
  useEffect(() => {
    if (!layers.variables || hasVariables || building || failed) return;
    const current = run.current;
    setBuilding(true);
    setMessage("Reading abstracts for variables");
    api
      .variables(ids)
      .then((step) => {
        if (current !== run.current) return;
        add(step);
        setMessage(step.message);
      })
      .catch((e: Error) => current === run.current && setMessage(e.message))
      .finally(() => {
        if (current !== run.current) return;
        setHasVariables(true);
        setBuilding(false);
      });
  }, [layers.variables, hasVariables, building, failed, ids, add]);

  useEffect(() => {
    if (focus) setSelected(focus);
  }, [focus]);
  useEffect(() => {
    if (!large) return;
    const close = (e: KeyboardEvent) => e.key === "Escape" && setLarge(false);
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [large]);

  const choose = (id: string | null) => {
    setSelected(id);
    onFocus(id && papers.some((p) => p.id === id) ? id : null);
  };

  const shownNodes = useMemo(
    () =>
      [...nodes.current.values()].filter((n) =>
        n.type === "concept"
          ? layers.concepts
          : n.type === "variable"
            ? layers.variables
            : n.type === "author"
              ? layers.authors
            : n.type === "question"
              ? layers.questions
              : n.tier !== "foundation" || layers.citations,
      ),
    // version changes whenever the refs do
    [layers, version],
  );
  const connections = useMemo(() => connectedness(shownNodes, [...edges.current.values()]), [shownNodes]);
  const shownEdges = useMemo(() => {
    const shown = new Set(shownNodes.map((n) => n.id));
    const visible = [...edges.current.values()].filter((e) => {
      const layer = LAYER_OF[e.type];
      return (!layer || layers[layer]) && shown.has(e.source.id) && shown.has(e.target.id);
    });
    const cites = new Set(visible.filter((e) => e.type === "cites").map((e) => `${e.source.id}|${e.target.id}`));
    const related = connections.ties
      .filter(({ a, b }) => !cites.has(`${a}|${b}`) && !cites.has(`${b}|${a}`))
      .map(({ a, b, why }): SimEdge => ({
        key: `related|${a}|${b}`,
        type: "related",
        source: nodes.current.get(a)!,
        target: nodes.current.get(b)!,
        why,
      }));
    return [...related, ...visible];
  }, [shownNodes, connections, layers]);
  useEffect(() => {
    const sim = simulation.current;
    if (!sim) return;
    drawn.current = shownNodes;
    sim.nodes(shownNodes);
    sim.force(
      "link",
      forceLink<SimNode, SimEdge>([...shownEdges])
        .distance((e) => (e.type === "rephrases" ? 180 : e.type === "affects" ? 95 : e.type === "related" ? 150 : 70))
        .strength((e) => (e.type === "about" ? 0.12 : e.type === "found" ? 0.05 : e.type === "related" ? 0.15 : 0.3)),
    );
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      sim.stop().alpha(1).tick(250);
      fit();
      redraw((n) => n + 1);
    } else {
      sim.alpha(0.7).restart();
    }
  }, [shownNodes, shownEdges, fit]);

  const ranks = useMemo(() => new Map(papers.map((p, i) => [p.id, i + 1])), [papers]);

  const active = hovered ?? selected;
  const near = useMemo(() => {
    if (!active) return null;
    const set = new Set([active]);
    for (const e of shownEdges) {
      if (e.source.id === active) set.add(e.target.id);
      if (e.target.id === active) set.add(e.source.id);
    }
    return set;
  }, [active, shownEdges]);

  // Labels keep a readable size when zoomed out, so not all fit: the most connected nodes go first.
  const fontSize = 11 / Math.min(view.k, 1);
  const degree = new Map<string, number>();
  for (const e of shownEdges)
    for (const n of [e.source, e.target]) degree.set(n.id, (degree.get(n.id) ?? 0) + 1);
  const priority = (n: SimNode) => (near?.has(n.id) ? 1000 : 0) + (n.id === active ? 1000 : 0) + (degree.get(n.id) ?? 0);
  const labelled = new Set<string>();
  const placed: [number, number, number, number][] = [];
  for (const n of [...shownNodes].sort((a, b) => priority(b) - priority(a))) {
    const w = (labelWidth(nodeLabel(n)) * fontSize) / 11 / 2;
    const y = n.y + radius(n) + fontSize * 0.2;
    const box: [number, number, number, number] = [n.x - w, y, n.x + w, y + fontSize * 1.2];
    if (placed.some((p) => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1])) continue;
    placed.push(box);
    labelled.add(n.id);
  }

  const drag = (e: PointerEvent<SVGGElement>, node: SimNode) => {
    e.stopPropagation();
    const target = e.currentTarget;
    target.setPointerCapture(e.pointerId);
    const start = { x: e.clientX, y: e.clientY };
    let moved = false;
    const move = (ev: globalThis.PointerEvent) => {
      if (!moved && Math.hypot(ev.clientX - start.x, ev.clientY - start.y) < 4) return;
      if (!moved) {
        moved = true;
        userMoved.current = true;
        simulation.current?.alphaTarget(0.2).restart();
      }
      const box = svg.current!.getBoundingClientRect();
      [node.fx, node.fy] = view.invert([ev.clientX - box.left, ev.clientY - box.top]);
    };
    const up = () => {
      target.removeEventListener("pointermove", move);
      target.removeEventListener("pointerup", up);
      target.removeEventListener("pointercancel", up);
      node.fx = node.fy = null;
      if (moved) simulation.current?.alphaTarget(0);
      else choose(selected === node.id ? null : node.id);
    };
    target.addEventListener("pointermove", move);
    target.addEventListener("pointerup", up);
    target.addEventListener("pointercancel", up);
  };

  const expand = async (node: SimNode) => {
    const current = run.current;
    setBuilding(true);
    setMessage("Following its citations");
    try {
      const found = await api.expand(node.id);
      if (current !== run.current) return;
      const fresh = found.nodes.filter((n) => !nodes.current.has(n.id)).length;
      add(found, node);
      setMessage(fresh ? `Added ${fresh} connected papers` : "No more connected papers found");
    } catch (e) {
      if (current === run.current) setMessage((e as Error).message);
    } finally {
      if (current === run.current) setBuilding(false);
    }
  };

  const chosen = selected ? nodes.current.get(selected) : undefined;
  const toggles: [Layer, string, number | null][] = [
    ...(questions.length ? [["questions", "Questions", questions.length] as [Layer, string, number]] : []),
    ["citations", "Shared references", [...nodes.current.values()].filter((n) => n.tier === "foundation").length],
    ["concepts", "Concepts", [...nodes.current.values()].filter((n) => n.type === "concept").length],
    ["variables", "Variables", hasVariables ? [...nodes.current.values()].filter((n) => n.type === "variable").length : null],
    ["authors", "Authors", [...nodes.current.values()].filter((n) => n.type === "author").length],
  ];

  return (
    <section className={large ? "map large" : "map"} aria-label="Literature map">
      <div className="map-bar">
        <div className="toggles" role="group" aria-label="Add to the map">
          <span className="quiet">Add:</span>
          {toggles.map(([layer, name, n]) => (
            <button
              key={layer}
              className={`toggle ${layer}`}
              aria-pressed={layers[layer]}
              onClick={() => setLayers({ ...layers, [layer]: !layers[layer] })}
            >
              <Glyph layer={layer} /> {name} {n !== null && <span className="num">{n}</span>}
            </button>
          ))}
        </div>
        <div>
          <button
            onClick={() => {
              userMoved.current = false;
              fit();
            }}
          >
            Fit
          </button>
          <button onClick={() => setLarge(!large)}>{large ? "Close" : "Enlarge"}</button>
        </div>
      </div>

      <div className="canvas">
        <svg ref={svg} role="group" aria-label={`Map of ${papers.length} papers and how they connect`} onClick={() => choose(null)}>
          <defs>
            {["cites", "affects"].map((t) => (
              <marker key={t} id={`arrow-${t}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path className={`arrow ${t}`} d="M0 0 8 4 0 8z" />
              </marker>
            ))}
          </defs>
          <g transform={view.toString()}>
            {shownEdges.map((e) => {
              const lit = active !== null && (e.source.id === active || e.target.id === active);
              const dx = e.target.x - e.source.x;
              const dy = e.target.y - e.source.y;
              const length = Math.hypot(dx, dy) || 1;
              const stop = (radius(e.target) + 3) / length;
              const directed = e.type === "cites" || e.type === "affects";
              return (
                <g key={e.key} className={`edge ${e.type} ${active ? (lit ? "lit" : "dim") : ""}`}>
                  <line
                    x1={e.source.x}
                    y1={e.source.y}
                    x2={directed ? e.target.x - dx * stop : e.target.x}
                    y2={directed ? e.target.y - dy * stop : e.target.y}
                    markerEnd={directed ? `url(#arrow-${e.type})` : undefined}
                  />
                  {e.type === "affects" && e.direction && (
                    <text x={(e.source.x + e.target.x) / 2} y={(e.source.y + e.target.y) / 2 + 4}>
                      {SIGN[e.direction]}
                    </text>
                  )}
                </g>
              );
            })}
            {shownNodes.map((n) => {
              const r = radius(n);
              return (
                <g
                  key={n.id}
                  className={`node ${n.type} ${n.tier ?? ""} ${near ? (near.has(n.id) ? "lit" : "dim") : ""} ${selected === n.id ? "selected" : ""}`}
                  transform={`translate(${n.x},${n.y})`}
                  tabIndex={0}
                  role="button"
                  aria-label={`${n.type}: ${n.label}`}
                  onPointerDown={(e) => drag(e, n)}
                  onClick={(e) => e.stopPropagation()}
                  onPointerEnter={() => setHovered(n.id)}
                  onPointerLeave={() => setHovered(null)}
                  onKeyDown={(e) => {
                    if (e.key !== "Enter" && e.key !== " ") return;
                    e.preventDefault();
                    choose(selected === n.id ? null : n.id);
                  }}
                >
                  <title>{n.label}</title>
                  <circle className="hit" r={r + 8} />
                  {n.type === "paper" && (
                    <circle
                      className="mark"
                      r={r}
                      style={{ "--level": `${Math.round((connections.levels.get(n.id)?.level ?? 0) * 100)}%` } as CSSProperties}
                    />
                  )}
                  {ranks.has(n.id) && (
                    <text className={(connections.levels.get(n.id)?.level ?? 0) > 0.55 ? "number on-dark" : "number"} y={4}>
                      {ranks.get(n.id)}
                    </text>
                  )}
                  {n.type === "concept" && <rect className="mark" x={-r} y={-r} width={2 * r} height={2 * r} rx={2} />}
                  {n.type === "variable" && <path className="mark" d={`M0 ${-r - 2}L${r + 2} 0 0 ${r + 2} ${-r - 2} 0z`} />}
                  {n.type === "author" && <path className="mark" d={`M${-r} ${-r / 2}L0 ${-r - 1} ${r} ${-r / 2} ${r} ${r / 2} 0 ${r + 1} ${-r} ${r / 2}z`} />}
                  {n.type === "question" && <path className="mark" d={`M0 ${-r}L${r} ${r * 0.8} ${-r} ${r * 0.8}z`} />}
                  {labelled.has(n.id) && (
                    <text y={r + fontSize * 1.2} fontSize={fontSize}>
                      {nodeLabel(n)}
                    </text>
                  )}
                </g>
              );
            })}
          </g>
        </svg>
        <p className="shade-key">
          Loosely connected <span aria-hidden="true" /> Well connected
        </p>
        <p className="map-status" aria-live="polite">
          {building && <span className="spinner" aria-hidden="true" />}
          {message}
          {failed && (
            <button onClick={() => setAttempt((n) => n + 1)}>Try again</button>
          )}
        </p>
      </div>

      {chosen ? (
        <Detail
          node={chosen}
          question={question}
          close={connections.levels.get(chosen.id)?.close ?? 0}
          ties={shownEdges.filter((e) => e.type === "related")}
          edges={[...edges.current.values()]}
          busy={building}
          onChoose={choose}
          onExpand={() => expand(chosen)}
        />
      ) : (
        <Relations edges={[...edges.current.values()]} />
      )}
    </section>
  );
}

function Glyph({ layer }: { layer: Layer }) {
  return (
    <svg viewBox="-7 -7 14 14" width="12" height="12" aria-hidden="true">
      {layer === "authors" && <path d="M-5-3 0-6 5-3 5 3 0 6-5 3z" />}
      {layer === "questions" && <path d="M0-6 6 5-6 5z" />}
      {layer === "citations" && <circle r="5.5" />}
      {layer === "concepts" && <rect x="-5" y="-5" width="10" height="10" rx="1.5" />}
      {layer === "variables" && <path d="M0-7 7 0 0 7-7 0z" />}
    </svg>
  );
}

function RelationList({ edges }: { edges: SimEdge[] }) {
  return (
    <ul className="relations">
      {edges.map((e) => (
        <li key={e.key}>
          <strong>{e.source.label}</strong> {PHRASE[e.direction ?? "associated"]} <strong>{e.target.label}</strong>
          {e.evidence?.slice(0, 2).map((q) => <blockquote key={q.paper_id + q.text}>{q.text}</blockquote>)}
        </li>
      ))}
    </ul>
  );
}

/** The map's variable links as text, for anyone who cannot or would rather not use the drawing. */
function Relations({ edges }: { edges: SimEdge[] }) {
  const affects = edges.filter((e) => e.type === "affects");
  return (
    <div className="detail">
      <p className="quiet">
        Each circle is a paper, numbered by rank. Lines join papers that share references, authors or concepts; an arrow
        means one cites the other. Darker papers are better connected. Select one to see why it is linked.
      </p>
      {affects.length > 0 && (
        <details>
          <summary>Read the {affects.length} variable links as a list</summary>
          <RelationList edges={affects} />
        </details>
      )}
    </div>
  );
}

function Detail(props: {
  node: SimNode;
  question: string;
  close: number;
  ties: SimEdge[];
  edges: SimEdge[];
  busy: boolean;
  onChoose: (id: string) => void;
  onExpand: () => void;
}) {
  const { node, question, close, ties, edges, busy, onChoose, onExpand } = props;
  const mine = edges.filter((e) => e.source.id === node.id || e.target.id === node.id);
  const affects = mine.filter((e) => e.type === "affects");
  const related = ties
    .filter((e) => e.source.id === node.id || e.target.id === node.id)
    .map((e) => ({ other: e.source.id === node.id ? e.target : e.source, why: e.why }));
  const linkList = (title: string, list: SimNode[]) =>
    list.length > 0 && (
      <>
        <h4>{title}</h4>
        <ul className="links">
          {list.map((n) => (
            <li key={n.id}>
              <button onClick={() => onChoose(n.id)}>{n.type === "paper" ? n.label : nodeLabel(n)}</button>
            </li>
          ))}
        </ul>
      </>
    );

  if (node.type === "paper" && node.paper) {
    return (
      <div className="detail">
        <h3>
          <a href={paperLink(node.id, question)}>{node.label}</a>
        </h3>
        <p className="meta">
          {byline(node.paper)}
          {node.paper.venue && `, ${node.paper.venue}`}. {cited(node.paper)}
        </p>
        <p className="meta">
          Closely connected to {close} other {close === 1 ? "paper" : "papers"} on this map.
        </p>
        {!isPreprintOnly(node.paper) && (
          <button onClick={onExpand} disabled={busy}>
            Add connected papers
          </button>
        )}
        {related.length > 0 && (
          <>
            <h4>Related papers</h4>
            <ul>
              {related.map(({ other, why }) => (
                <li key={other.id}>
                  <button onClick={() => onChoose(other.id)}>{other.label}</button>{" "}
                  <span className="quiet">({why?.join(", ")})</span>
                </li>
              ))}
            </ul>
          </>
        )}
        {linkList("Cites", mine.filter((e) => e.type === "cites" && e.source.id === node.id).map((e) => e.target))}
        {linkList("Cited by", mine.filter((e) => e.type === "cites" && e.target.id === node.id).map((e) => e.source))}
        {linkList("Authors with other papers here", mine.filter((e) => e.type === "written_by").map((e) => e.target))}
        {linkList("Concepts", mine.filter((e) => e.type === "about").map((e) => e.target))}
        {linkList("Found by", mine.filter((e) => e.type === "found").map((e) => e.target))}
        {linkList("Variables", mine.filter((e) => e.type === "studies").map((e) => e.target))}
      </div>
    );
  }
  return (
    <div className="detail">
      <h3>{node.label}</h3>
      <p className="meta">
        {node.type === "question"
          ? node.id === "question:0"
            ? "Your question."
            : "An alternative to your question."
          : node.type === "author"
          ? `Wrote ${node.count} of these papers.`
          : node.type === "concept"
          ? `Concept shared by ${node.count} of these papers.`
          : `Studied as ${node.roles?.map((r) => (r === "independent" ? "a cause (independent)" : "an outcome (dependent)")).join(" and ")} variable.`}
      </p>
      {affects.length > 0 && <RelationList edges={affects} />}
      {linkList("Papers", mine.filter((e) => e.type === "about" || e.type === "studies" || e.type === "found" || e.type === "written_by").map((e) => e.source))}
    </div>
  );
}
