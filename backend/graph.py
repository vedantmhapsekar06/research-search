"""Build the literature map in stages, so the browser can draw each stage as it arrives."""
import asyncio
from collections import Counter, defaultdict

from . import extract, openalex

MAX_PAPERS = 20
LLM_PAPERS = 10  # keeps one extraction call inside Groq's free tokens-per-minute limit


def paper_node(paper, tier):
    return {"id": paper["id"], "type": "paper", "tier": tier, "label": paper["title"],
            "paper": {k: v for k, v in paper.items() if k not in ("references", "keywords")}}


def citation_edges(papers):
    ids = {p["id"] for p in papers}
    return [{"source": p["id"], "target": ref, "type": "cites"}
            for p in papers for ref in dict.fromkeys(p["references"]) if ref in ids and ref != p["id"]]


def shared_references(papers, limit=8):
    """Works outside the results that several results cite: usually the field's foundations."""
    ids = {p["id"] for p in papers}
    counts = Counter(ref for p in papers for ref in set(p["references"]) if ref not in ids)
    return [ref for ref, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if n >= 2][:limit]


def concept_layer(papers, limit=12):
    """Concepts that link at least two papers; a concept on one paper connects nothing."""
    owners, weight = defaultdict(list), Counter()
    for p in papers:
        for k in p["keywords"]:
            name = k["name"].lower()
            if k["score"] >= 0.3 and p["id"] not in owners[name]:
                owners[name].append(p["id"])
                weight[name] += k["score"]
    names = [n for n, _ in weight.most_common() if len(owners[n]) >= 2][:limit]
    nodes = [{"id": f"concept:{n}", "type": "concept", "label": n, "count": len(owners[n])} for n in names]
    edges = [{"source": pid, "target": f"concept:{n}", "type": "about"} for n in names for pid in owners[n]]
    return nodes, edges


def variable_layer(relations):
    papers = defaultdict(set)
    roles = defaultdict(set)
    grouped = {}
    for r in relations:
        for name, role in ((r["cause"], "independent"), (r["effect"], "dependent")):
            papers[name].add(r["paper_id"])
            roles[name].add(role)
        key = (r["cause"], r["effect"], r["direction"])
        edge = grouped.setdefault(key, {
            "source": f"variable:{r['cause']}", "target": f"variable:{r['effect']}", "type": "affects",
            "direction": r["direction"], "evidence": []})
        edge["evidence"].append({"paper_id": r["paper_id"], "text": r["evidence"]})
    nodes = [{"id": f"variable:{n}", "type": "variable", "label": n, "count": len(ids),
              "roles": sorted(roles[n])} for n, ids in papers.items()]
    edges = list(grouped.values())
    edges += [{"source": pid, "target": f"variable:{n}", "type": "studies"}
              for n, ids in papers.items() for pid in sorted(ids)]
    return nodes, edges


async def stream(ids):
    """Yield {stage, message, nodes, edges} dicts. Later stages may fail without losing earlier ones."""
    papers = await openalex.by_ids(ids[:MAX_PAPERS])
    order = {pid: i for i, pid in enumerate(ids)}
    papers.sort(key=lambda p: order.get(p["id"], 999))
    if not papers:
        yield {"stage": "error", "message": "None of these papers could be loaded.", "nodes": [], "edges": []}
        return
    yield {"stage": "papers", "message": "Placing papers", "nodes": [paper_node(p, "result") for p in papers],
           "edges": citation_edges(papers)}

    nodes, edges = concept_layer(papers)
    yield {"stage": "concepts", "message": "Linking shared concepts", "nodes": nodes, "edges": edges}

    try:
        foundations = await openalex.by_ids(shared_references(papers))
        known = {(e["source"], e["target"]) for e in citation_edges(papers)}
        extra = [e for e in citation_edges(papers + foundations) if (e["source"], e["target"]) not in known]
        yield {"stage": "citations", "message": "Tracing works they all cite",
               "nodes": [paper_node(p, "foundation") for p in foundations], "edges": extra}
    except openalex.SourceError as exc:
        yield {"stage": "citations", "message": str(exc), "nodes": [], "edges": []}

    relations, method = await extract.from_llm(papers[:LLM_PAPERS]), "Groq"
    if relations is None:
        relations, method = [r for p in papers for r in extract.from_patterns(p)], "sentence patterns"
    relations = await asyncio.to_thread(extract.merge_names, relations)
    nodes, edges = variable_layer(relations)
    yield {"stage": "variables", "message": f"Variables found with {method}", "nodes": nodes, "edges": edges}


async def expand(paper_id):
    """Neighbours of one paper: what it builds on and what built on it."""
    found = await openalex.by_ids([paper_id])
    if not found:
        return {"nodes": [], "edges": []}
    centre = found[0]
    references, citing = await asyncio.gather(
        openalex.by_ids(centre["references"][:50]), openalex.citing(paper_id))
    references = sorted(references, key=lambda p: -p["citations"])[:6]
    neighbours = {p["id"]: p for p in references + citing if p["id"] != paper_id}
    return {"nodes": [paper_node(p, "expanded") for p in neighbours.values()],
            "edges": citation_edges([centre, *neighbours.values()])}
