"""Client for OpenAlex, the open index of scholarly works that supplies papers and citations."""
import asyncio
import hashlib
import html
import json
import re
import time

import httpx

from .config import OPENALEX_API_KEY
from .store import store

BASE = "https://api.openalex.org/works"
FIELDS = ("id,doi,title,publication_year,authorships,abstract_inverted_index,cited_by_count,"
          "referenced_works,keywords,primary_location,open_access,type")


class SourceError(Exception):
    """OpenAlex could not answer; the message is safe to show to users."""


class SemanticUnavailable(SourceError):
    pass


_client = None
_semantic_paused_until = 0.0


def client():
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=20, headers={"User-Agent": "research-search/1.0"})
    return _client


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


async def fetch(params):
    """GET /works with a week-long cache. Raises SourceError with a readable message."""
    params = {"select": FIELDS, **params}
    key = "oa:" + hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
    cached = store.get(key)
    if cached is not None:
        return cached
    if OPENALEX_API_KEY:
        params = {**params, "api_key": OPENALEX_API_KEY}
    try:
        response = await client().get(BASE, params=params)
    except httpx.HTTPError as exc:
        raise SourceError("Could not reach OpenAlex. Check your internet connection and try again.") from exc
    if response.status_code == 429:
        raise SourceError("The free daily OpenAlex budget is used up. Add a free OPENALEX_API_KEY to .env, "
                          "or try again tomorrow.")
    if response.status_code == 503 and "search.semantic" in params:
        raise SemanticUnavailable("OpenAlex has paused its semantic index.")
    if response.status_code != 200:
        raise SourceError(f"OpenAlex returned an error ({response.status_code}). Try again in a minute.")
    papers = [to_paper(w) for w in response.json().get("results", [])]
    store.put(key, papers)
    return papers


def _filter(year_from, open_only):
    parts = ["has_abstract:true", "language:en", "type:article|review|preprint|book-chapter"]
    if year_from:
        parts.append(f"publication_year:>{int(year_from) - 1}")
    if open_only:
        parts.append("is_oa:true")
    return ",".join(parts)


async def semantic_search(query, year_from=None, open_only=False, limit=50):
    global _semantic_paused_until
    if time.time() < _semantic_paused_until:
        raise SemanticUnavailable("OpenAlex has paused its semantic index.")
    params = {"search.semantic": query[:1400], "per-page": limit, "filter": _filter(year_from, open_only)}
    try:
        return await fetch(params)
    except SemanticUnavailable:
        await asyncio.sleep(1.5)  # refusals under load come and go within seconds
    try:
        return await fetch(params)
    except SemanticUnavailable:
        _semantic_paused_until = time.time() + 60
        raise


async def keyword_search(expression, year_from=None, open_only=False, limit=50):
    return await fetch({"search.title_and_abstract": expression, "per-page": limit,
                        "filter": _filter(year_from, open_only)})


async def by_ids(ids):
    ids = [i for i in dict.fromkeys(ids) if re.fullmatch(r"W\d+", i)][:50]
    if not ids:
        return []
    return await fetch({"filter": "openalex:" + "|".join(sorted(ids)), "per-page": 50})


async def citing(paper_id, limit=6):
    if not re.fullmatch(r"W\d+", paper_id):
        return []
    return await fetch({"filter": f"cites:{paper_id}", "sort": "cited_by_count:desc", "per-page": limit})
