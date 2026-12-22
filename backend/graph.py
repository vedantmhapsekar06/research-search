"""Build the literature map in stages, so the browser can draw each stage as it arrives."""
import asyncio
from collections import Counter, defaultdict

from . import extract, openalex, sources
from .ranking import words

MAX_PAPERS = 30
# Papers per extraction call. The page shows 10 papers, then 5 more at a time, so each call is answered from the
# cache when the list grows. Ten also keeps a call inside Groq's free tokens-per-minute limit.
FIRST_BATCH, BATCH = 10, 5


def paper_node(paper, tier):
    return {"id": paper["id"], "type": "paper", "tier": tier, "label": paper["title"],
            "paper": {k: v for k, v in paper.items() if k not in ("references", "keywords", "people")}}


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
    # Preprints arrive without keywords, so they join a concept when their own text names it.
    for p in papers:
        if not p["keywords"]:
            text = f" {' '.join(words(p['title'] + ' ' + p['abstract']))} "
            for name in owners:
                if f" {' '.join(words(name))} " in text:
                    owners[name].append(p["id"])
    names = [n for n, _ in weight.most_common() if len(owners[n]) >= 2][:limit]
    nodes = [{"id": f"concept:{n}", "type": "concept", "label": n, "count": len(owners[n])} for n in names]
    edges = [{"source": pid, "target": f"concept:{n}", "type": "about"} for n in names for pid in owners[n]]
    return nodes, edges


def author_layer(papers, limit=12):
    """People who wrote at least two of these papers."""
    known = {a["name"].lower(): a["id"] for p in papers for a in p.get("people", []) if a["id"]}
    names, owners = {}, defaultdict(list)
    for p in papers:
        for a in p.get("people", []):
            # arXiv gives names without ids, so a preprint author is matched by exact name.
            key = a["id"] or known.get(a["name"].lower()) or a["name"].lower()
            names.setdefault(key, a["name"])
            if p["id"] not in owners[key]:
                owners[key].append(p["id"])
    keys = sorted((k for k in owners if len(owners[k]) >= 2), key=lambda k: (-len(owners[k]), names[k]))[:limit]
    nodes = [{"id": f"author:{k}", "type": "author", "label": names[k], "count": len(owners[k])} for k in keys]
    return nodes, [{"source": pid, "target": f"author:{k}", "type": "written_by"} for k in keys for pid in owners[k]]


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


async def in_order(ids):
    papers = await sources.by_ids(ids[:MAX_PAPERS])
    order = {pid: i for i, pid in enumerate(ids)}
    return sorted(papers, key=lambda p: order.get(p["id"], 999))


async def variables(ids):
    """The variables these papers study and how each affects another. Read only when a reader asks for them."""
    papers = await in_order(ids)
    batches = [papers[:FIRST_BATCH]] + [papers[i:i + BATCH] for i in range(FIRST_BATCH, len(papers), BATCH)]
    relations, method = [], "sentence patterns"
    for batch in filter(None, batches):
        found = await extract.from_llm(batch)
        if found is None:
            found = [r for p in batch for r in extract.from_patterns(p)]
        else:
            method = "Groq"
        relations += found
    nodes, edges = variable_layer(await asyncio.to_thread(extract.merge_names, relations))
    message = f"Variables found with {method}" if nodes else "No variables found in these abstracts"
    return {"message": message, "nodes": nodes, "edges": edges}


async def stream(ids, authors=False):
    """Yield {stage, message, nodes, edges} dicts. Later stages may fail without losing earlier ones."""
    papers = await in_order(ids)
    if not papers:
        yield {"stage": "error", "message": "None of these papers could be loaded.", "nodes": [], "edges": []}
        return
    yield {"stage": "papers", "message": "Placing papers", "nodes": [paper_node(p, "result") for p in papers],
           "edges": citation_edges(papers)}

    nodes, edges = concept_layer(papers)
    yield {"stage": "concepts", "message": "Linking shared concepts", "nodes": nodes, "edges": edges}

    foundations = []
    try:
        foundations = await openalex.by_ids(shared_references(papers))
        known = {(e["source"], e["target"]) for e in citation_edges(papers)}
        extra = [e for e in citation_edges(papers + foundations) if (e["source"], e["target"]) not in known]
        yield {"stage": "citations", "message": "Tracing works they all cite",
               "nodes": [paper_node(p, "foundation") for p in foundations], "edges": extra}
    except openalex.SourceError as exc:
        yield {"stage": "citations", "message": str(exc), "nodes": [], "edges": []}

    if authors:
        nodes, edges = author_layer(papers + foundations)
        yield {"stage": "authors", "message": "Linking shared authors", "nodes": nodes, "edges": edges}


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
