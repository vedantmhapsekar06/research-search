"""Papers by id, whichever index they came from: W… is OpenAlex, A… is arXiv."""
from . import arxiv, openalex


async def by_ids(ids):
    preprints = await arxiv.recall([i for i in ids if i.startswith("A")])
    works = [i for i in ids if i.startswith("W")]
    try:
        return (await openalex.by_ids(works) if works else []) + preprints
    except openalex.SourceError:
        if not preprints:
            raise
        return preprints


async def chosen(ids):
    """The papers a reader picked, in their order; LookupError names any that cannot be found."""
    ids = list(dict.fromkeys(ids))
    found = {p["id"]: p for p in await by_ids(ids)}
    missing = [i for i in ids if i not in found]
    if missing:
        raise LookupError(", ".join(missing))
    return [found[i] for i in ids]


async def link_preprints(papers):
    """Swap arXiv records for their OpenAlex twins, which carry citations and concepts for the map."""
    wanted = {arxiv.doi(p["id"]).lower(): p for p in papers if p["id"].startswith("A")}
    if not wanted:
        return papers
    try:
        twins = {(t["url"] or "").lower(): t for t in await openalex.by_dois(list(wanted))}
    except openalex.SourceError:
        twins = {}
    taken = {p["id"] for p in papers}
    out = []
    for p in papers:
        twin = twins.get(arxiv.doi(p["id"]).lower()) if p["id"].startswith("A") else None
        if twin and twin["abstract"] and twin["id"] not in taken:
            taken.add(twin["id"])
            p = {**p, **{k: twin[k] for k in ("id", "citations", "references", "keywords", "people")}}
        out.append(p)
    arxiv.remember([p for p in out if p["id"].startswith("A")])
    return out
