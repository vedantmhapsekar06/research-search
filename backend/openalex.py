"""Client for OpenAlex, the open index of scholarly works that supplies papers and citations."""
import asyncio
import hashlib
import html
import json
import logging
import re
import time

import httpx

from .config import OPENALEX_API_KEY
from .store import store

log = logging.getLogger(__name__)
BASE = "https://api.openalex.org/works"
KINDS = ("article", "review", "preprint", "book-chapter")
ARXIV = "S4306400194"  # arXiv as a source inside OpenAlex
FIELDS = ("id,doi,title,publication_year,authorships,abstract_inverted_index,cited_by_count,"
          "referenced_works,keywords,primary_location,open_access,type")


class SourceError(Exception):
    """OpenAlex could not answer; the message is safe to show to users."""


class SemanticUnavailable(SourceError):
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


SPACING = 1.1  # seconds between requests of the kinds OpenAlex accepts once a second
LONGEST_QUEUE = 10
_next_turn = {}
_client = None
_semantic_paused_until = 0.0


def client():
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=20, headers={"User-Agent": "research-search/1.0"})
    return _client


async def take_turn(kind):
    """Wait for a free second, so searches made at the same moment are not refused."""
    now = time.monotonic()
    turn = max(now, _next_turn.get(kind, 0))
    if turn - now > LONGEST_QUEUE:
        raise SourceError("Many people are searching right now. Try again in a minute.")
    _next_turn[kind] = turn + SPACING
    await asyncio.sleep(turn - now)


def short_id(url):
    return (url or "").rsplit("/", 1)[-1]


def rebuild_abstract(index):
    if not index:
        return ""
    slots = {pos: word for word, positions in index.items() for pos in positions}
    text = html.unescape(" ".join(slots[i] for i in sorted(slots)))
    text = re.sub(r"<[^>]{1,40}>", " ", text)
    return re.sub(r"^\s*abstract[:.\s]+", "", re.sub(r"\s+", " ", text), flags=re.I).strip()


def to_paper(work):
    authors = [a["author"]["display_name"] for a in work.get("authorships") or []
               if a.get("author", {}).get("display_name")]
    people = [{"id": short_id(a["author"].get("id")) or None, "name": a["author"]["display_name"]}
              for a in work.get("authorships") or [] if a.get("author", {}).get("display_name")]
    source = (work.get("primary_location") or {}).get("source") or {}
    access = work.get("open_access") or {}
    title = re.sub(r"<[^>]{1,40}>", "", html.unescape(work.get("title") or "Untitled")).strip()
    return {
        "id": short_id(work["id"]),
        "title": title,
        "abstract": rebuild_abstract(work.get("abstract_inverted_index")),
        "year": work.get("publication_year"),
        "authors": authors[:6],
        "author_count": len(authors),
        "people": people[:25],
        "venue": source.get("display_name"),
        "citations": work.get("cited_by_count") or 0,
        "url": work.get("doi") or work.get("id"),
        "pdf": access.get("oa_url"),
        "open": bool(access.get("is_oa")),
        "type": work.get("type"),
        "references": [short_id(r) for r in work.get("referenced_works") or []],
        "keywords": [{"name": k["display_name"], "score": k.get("score") or 0}
                     for k in work.get("keywords") or []],
    }


async def fetch(params, convert=to_paper):
    """GET /works with a week-long cache. Raises SourceError with a readable message."""
    params = {"select": FIELDS, **params}
    key = "oa2:" + hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
    cached = store.get(key)
    if cached is not None:
        return cached
    if OPENALEX_API_KEY:
        params = {**params, "api_key": OPENALEX_API_KEY}
    semantic = "search.semantic" in params
    heavy = len(re.findall(r" (?:AND|OR|NOT) ", params.get("search.title_and_abstract", ""))) > 5
    for last in (False, True):
        if semantic or heavy:
            await take_turn("semantic" if semantic else "heavy")
        try:
            response = await client().get(BASE, params=params)
        except httpx.HTTPError as exc:
            if last:
                raise SourceError("The paper index is not answering. Try again in a minute.") from exc
        else:
            # A burst of requests or a brief fault clears within a second; semantic rationing has its own rules.
            rationed = semantic and (response.status_code == 503 or "heavy load" in response.text)
            if rationed or last or response.status_code not in (429, 500, 502, 503, 504):
                break
        await asyncio.sleep(1.2)
    if semantic and (response.status_code == 503 or (
            response.status_code == 429 and "heavy load" in response.text)):
        # Free semantic searches are rationed under load; the header says when the next one is allowed.
        wait = response.headers.get("retry-after", "")
        raise SemanticUnavailable("OpenAlex has paused its semantic index.",
                                  float(wait) if wait.isdigit() else None)
    if response.status_code == 429:
        log.warning("OpenAlex refused with 429%s: %s", "" if OPENALEX_API_KEY else " (no OPENALEX_API_KEY is set)",
                    response.text[:200])
        if "budget is not affected" in response.text:
            raise SourceError("The paper index is busy. Try again in a few seconds.")
        raise SourceError("The paper index has reached its limit, possibly for today. Searches made this week still work; "
                          "try new ones again later.")
    if response.status_code != 200:
        raise SourceError(f"The paper index returned an error ({response.status_code}). Try again in a minute.")
    papers = [convert(w) for w in response.json().get("results", [])]
    store.put(key, papers)
    return papers


def _filter(year_from=None, open_only=False, year_to=None, kind=None, min_citations=0):
    parts = ["has_abstract:true", "language:en", f"type:{kind or '|'.join(KINDS)}"]
    if year_from:
        parts.append(f"publication_year:>{int(year_from) - 1}")
    if year_to:
        parts.append(f"publication_year:<{int(year_to) + 1}")
    if min_citations:
        parts.append(f"cited_by_count:>{int(min_citations) - 1}")
    if open_only:
        parts.append("is_oa:true")
    return ",".join(parts)


async def semantic_search(query, limit=50, **filters):
    global _semantic_paused_until
    if time.time() < _semantic_paused_until:
        raise SemanticUnavailable("OpenAlex has paused its semantic index.")
    params = {"search.semantic": query[:1400], "per-page": limit, "filter": _filter(**filters)}
    try:
        return await fetch(params)
    except SemanticUnavailable as exc:
        if exc.retry_after:
            _semantic_paused_until = time.time() + min(exc.retry_after, 120)
            raise
        await asyncio.sleep(1.5)  # refusals without a stated wait come and go within seconds
    try:
        return await fetch(params)
    except SemanticUnavailable:
        _semantic_paused_until = time.time() + 60
        raise


async def keyword_search(expression, limit=50, **filters):
    return await fetch({"search.title_and_abstract": expression, "per-page": limit,
                        "filter": _filter(**filters)})


async def arxiv_search(expression, limit=15, **filters):
    """OpenAlex's copy of arXiv, for when arXiv itself does not answer."""
    return await fetch({"search.title_and_abstract": expression, "per-page": limit,
                        "filter": _filter(**filters) + f",locations.source.id:{ARXIV}"})


async def by_ids(ids):
    ids = [i for i in dict.fromkeys(ids) if re.fullmatch(r"W\d+", i)][:50]
    if not ids:
        return []
    return await fetch({"filter": "openalex:" + "|".join(sorted(ids)), "per-page": 50})


def to_links(work):
    """Addresses of free copies, best first. arXiv leads because it always lets readers in."""
    places = [work.get("best_oa_location") or {}, *(work.get("locations") or [])]
    links = [p["pdf_url"] for p in places if p.get("pdf_url") and p.get("is_oa")]
    links.append((work.get("open_access") or {}).get("oa_url"))
    links = list(dict.fromkeys(u for u in links if u))
    return {"id": short_id(work["id"]), "links": sorted(links, key=lambda u: "arxiv.org" not in u)[:4]}


async def full_text_links(ids):
    ids = sorted({i for i in ids if re.fullmatch(r"W\d+", i)})[:50]
    if not ids:
        return {}
    found = await fetch({"filter": "openalex:" + "|".join(ids), "per-page": 50,
                         "select": "id,best_oa_location,locations,open_access"}, to_links)
    return {w["id"]: w["links"] for w in found}


async def by_dois(dois):
    return await fetch({"filter": "doi:" + "|".join(sorted(dois)[:50]), "per-page": 50}) if dois else []


async def citing(paper_id, limit=6):
    if not re.fullmatch(r"W\d+", paper_id):
        return []
    return await fetch({"filter": f"cites:{paper_id}", "sort": "cited_by_count:desc", "per-page": limit})
