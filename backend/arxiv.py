"""Client for arXiv, which supplies preprints too recent or too specialised for the main index.

arXiv allows one request every three seconds over one connection, for the whole server.
"""
import asyncio
import hashlib
import re
import time
import xml.etree.ElementTree as ET

import httpx

from .store import store

URL = "https://export.arxiv.org/api/query"
SPACING = 3.0
MAX_WAIT = 6.0  # past this, answering without arXiv beats keeping the reader waiting
PAUSE = 60.0  # after a refusal or timeout
ATOM = {"a": "http://www.w3.org/2005/Atom"}

_lock = asyncio.Lock()
_next_slot = 0.0
_paused_until = 0.0


def expression(groups, year_from=None, alternatives=(), year_to=None):
    """arXiv query syntax: any term of a group, every group; or every word of an alternative.

    One combined query, because separate ones would have to wait three seconds each.
    """
    query = " AND ".join("(" + " OR ".join(f'all:"{t}"' for t in g) + ")" for g in groups)
    if alternatives:
        query = " OR ".join([f"({query})"] + ["(" + " AND ".join(f'all:"{w}"' for w in a.split()) + ")"
                                             for a in alternatives])
    if year_from or year_to:
        query = f"({query}) AND submittedDate:[{int(year_from or 1990)}01010000 TO {int(year_to or 2999)}12312359]"
    return query


def to_paper(entry):
    def text(tag):
        return " ".join((entry.findtext(f"a:{tag}", "", ATOM)).split())

    match = re.search(r"/abs/(.+?)(?:v\d+)?$", text("id"))
    if not match or not text("title"):
        return None
    number = match[1]
    authors = [" ".join(n.text.split()) for n in entry.findall("a:author/a:name", ATOM) if n.text]
    return {
        "id": "A" + number.replace("/", "_"),
        "title": text("title"),
        "abstract": text("summary"),
        "year": int(text("published")[:4]) if text("published") else None,
        "authors": authors[:6],
        "author_count": len(authors),
        "people": [{"id": None, "name": a} for a in authors[:25]],
        "venue": "arXiv",
        "citations": 0,
        "url": f"https://arxiv.org/abs/{number}",
        "pdf": f"https://arxiv.org/pdf/{number}",
        "open": True,
        "type": "preprint",
        "references": [],
        "keywords": [],
    }


async def _get(params):
    global _next_slot, _paused_until
    now = time.monotonic()
    if now < _paused_until:
        return None
    slot = max(now, _next_slot)
    if slot - now > MAX_WAIT:
        return None
    _next_slot = slot + SPACING
    await asyncio.sleep(slot - now)
    async with _lock, httpx.AsyncClient(timeout=8, headers={"User-Agent": "research-search/1.0"}) as http:
        try:
            response = await http.get(URL, params=params)
            response.raise_for_status()
        except httpx.HTTPError:
            # Pressing a struggling service makes it refuse for longer, and readers wait for nothing.
            _paused_until = time.monotonic() + PAUSE
            raise
    return response.text


async def search(groups, year_from=None, alternatives=(), limit=25, year_to=None):
    """Matching preprints, or None when arXiv is busy or down. The search works without it."""
    if not groups:
        return []
    params = {"search_query": expression(groups, year_from, alternatives, year_to), "max_results": limit, "sortBy": "relevance"}
    key = "arxiv2:" + hashlib.sha1(repr(sorted(params.items())).encode()).hexdigest()
    cached = store.get(key)
    if cached is not None:
        return cached
    try:
        body = await _get(params)
        if body is None:
            return None
        papers = [p for p in map(to_paper, ET.fromstring(body).findall("a:entry", ATOM)) if p]
    except (httpx.HTTPError, ET.ParseError, ValueError):
        return None
    store.put(key, papers)
    return papers


def doi(paper_id):
    return f"https://doi.org/10.48550/arxiv.{paper_id[1:].replace('_', '/')}"


def remember(papers):
    """Keep preprints the main index lacks, so the map can load them by id."""
    for p in papers:
        store.put(f"paper2:{p['id']}", p, days=8)


async def recall(ids):
    """Preprints by id, asking arXiv for any this server has not seen: a host may have restarted it since the search."""
    known = {i: store.get(f"paper2:{i}") for i in ids}
    missing = [i for i, p in known.items() if not p]
    if missing:
        try:
            body = await _get({"id_list": ",".join(i[1:].replace("_", "/") for i in missing), "max_results": len(missing)})
            found = [p for p in map(to_paper, ET.fromstring(body).findall("a:entry", ATOM)) if p] if body else []
        except (httpx.HTTPError, ET.ParseError, ValueError):
            found = []
        remember(found)
        known.update({p["id"]: p for p in found if p["id"] in known})
    return [p for p in known.values() if p]
