"""Read whole papers, where a free copy exists, and pick the passages that bear on a question.

Free language models accept only a few pages at a time, so the full text stays here and only the relevant
passages travel. Publishers that refuse automated downloads are left alone: those papers keep their abstract.
"""
import asyncio
import io
import ipaddress
import logging
import re
import socket
import time
import unicodedata
from html import unescape
from urllib.parse import urljoin, urlsplit

import httpx
import numpy as np
from pypdf import PdfReader

from . import openalex
from .ranking import BM25, embed_passages, embed_query, fuse, tokenize
from .store import store

log = logging.getLogger(__name__)
logging.getLogger("pypdf").setLevel(logging.ERROR)  # it reports every oddity in every file

MAX_BYTES = 25_000_000
MAX_PAGES = 80
PARSE_SECONDS = 25
FETCH_SECONDS = 30  # for one paper, however many copies it has
PASSAGE_WORDS = 130
OVERLAP = 25
SHORTLIST = 30  # passages per paper worth embedding, which is the slow part
TEXT_BUDGET = 12500  # characters sent to the model; keeps a call inside Groq's free tokens-per-minute limit
ABSTRACT_ROOM = 500

_reading = {}  # paper id -> task, so opening the page and asking at once downloads a paper only once
_parsing = asyncio.Semaphore(2)


# Fetching

async def public(url):
    """True for an ordinary web address. Links come from an index, so none may reach this machine's network."""
    parts = urlsplit(url)
    try:
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.port not in (None, 80, 443):
            return False
        found = await asyncio.get_running_loop().getaddrinfo(parts.hostname, None, type=socket.SOCK_STREAM)
        return bool(found) and all(ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in found)
    except (OSError, ValueError):
        return False


async def download(http, url):
    """The body and final address, or None. Every redirect is checked like the first address."""
    for _ in range(6):
        if not await public(url):
            return None
        async with http.stream("GET", url) as response:
            if response.is_redirect:
                url = urljoin(url, response.headers.get("location", ""))
                continue
            if response.status_code != 200:
                return None
            body = bytearray()
            async for part in response.aiter_bytes():
                body += part
                if len(body) > MAX_BYTES:
                    return None
            return bytes(body), url
    return None


async def fetch_pdf(http, url):
    """A PDF from the link itself, or from the one its web page names for search engines."""
    for _ in range(2):
        got = await download(http, url)
        if got is None:
            return None
        body, url = got
        if b"%PDF" in body[:1024]:
            return body, url
        tag = re.search(rb"<meta[^>]*citation_pdf_url[^>]*>", body[:300_000], re.I)
        link = tag and re.search(rb"content=[\"']([^\"']+)", tag[0], re.I)
        if not link:
            return None
        url = urljoin(url, unescape(link[1].decode("utf-8", "ignore")))
    return None


# Text

def tidy(text):
    # Maths symbols can arrive as two half characters, which cannot be stored or hashed until rejoined.
    text = text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = re.sub(r"(\w)-\s*\n\s*([a-z])", r"\1\2", text)  # words split across lines
    return " ".join(text.split())


def pages_of(body):
    """Text of each page, up to the reference list."""
    reader = PdfReader(io.BytesIO(body))
    if reader.is_encrypted and not reader.decrypt(""):
        return []
    deadline, pages = time.monotonic() + PARSE_SECONDS, []
    total = len(reader.pages)
    for number in range(min(total, MAX_PAGES)):
        if time.monotonic() > deadline:
            break
        raw = reader.pages[number].extract_text() or ""
        end = re.search(r"^\W*(?:\d+\.?\s*)?(references|bibliography|literature cited)\W*$", raw, re.I | re.M)
        if end and number >= total * 0.3:
            pages.append(tidy(raw[:end.start()]))
            break
        pages.append(tidy(raw))
    return pages


def is_paper(pages, title):
    """Guards against cover sheets, scans without text, and links that lead to some other document."""
    wanted = set(tokenize(title))
    start = set(tokenize(" ".join(pages[:3])))
    return sum(map(len, pages)) >= 1500 and len(wanted & start) >= 0.6 * len(wanted)


def passages_of(pages):
    out = []
    for number, page in enumerate(pages, 1):
        tokens = page.split()
        for i in range(0, max(len(tokens) - OVERLAP, 1), PASSAGE_WORDS - OVERLAP):
            text = " ".join(tokens[i:i + PASSAGE_WORDS])
            if len(text) > 80:
                out.append({"text": text[:1200], "page": number})
    return out


# Reading

async def _read(paper, links):
    key = f"fulltext2:{paper['id']}"
    timeout = httpx.Timeout(15, connect=8)
    deadline, passing = time.monotonic() + FETCH_SECONDS, False
    async with httpx.AsyncClient(timeout=timeout, headers={"User-Agent": "research-search/1.0"}) as http:
        for link in links:
            try:
                got = await asyncio.wait_for(fetch_pdf(http, link), max(deadline - time.monotonic(), 0.01))
                if got is None:
                    continue
                async with _parsing:
                    pages = await asyncio.to_thread(pages_of, got[0])
            except (httpx.TransportError, TimeoutError):
                passing = True
                continue
            except (httpx.HTTPError, httpx.InvalidURL):
                continue
            except Exception as exc:  # a damaged file can fail in any way, and must not stop the others
                log.info("Could not parse the PDF of %s: %s", paper["id"], type(exc).__name__)
                continue
            if is_paper(pages, paper["title"]):
                reading = {"read": "full", "pages": len(pages), "pdf": got[1], "passages": passages_of(pages)}
                store.put(key, reading, days=30)
                return reading
    reading = {"read": "abstract", "reason": "blocked" if links else "not free", "pages": 0, "pdf": None, "passages": []}
    store.put(key, reading, days=0.007 if passing else 1)  # ten minutes when the site was only slow or down
    return reading


async def read(papers):
    """What could be read of each paper, by id. Slow the first time, then remembered."""
    out = {p["id"]: store.get(f"fulltext2:{p['id']}") for p in papers}
    waiting = [p for p in papers if out[p["id"]] is None]
    fresh = [p for p in waiting if p["id"] not in _reading]
    if fresh:
        async def links():
            try:
                return await openalex.full_text_links([p["id"] for p in fresh])
            except openalex.SourceError:
                return {}
        found = asyncio.create_task(links())

        async def start(paper):
            try:
                if paper["id"].startswith("A"):
                    return await _read(paper, [paper["pdf"]])
                return await _read(paper, (await found).get(paper["id"]) or [u for u in [paper["pdf"]] if u])
            finally:
                _reading.pop(paper["id"], None)
        for p in fresh:
            _reading[p["id"]] = asyncio.create_task(start(p))
    tasks = {p["id"]: _reading[p["id"]] for p in waiting}
    for paper_id, task in tasks.items():
        out[paper_id] = await asyncio.shield(task)  # one reader leaving must not cancel it for another
    return out


# Choosing passages

def choose(papers, readings, queries, budget=TEXT_BUDGET, cover=False):
    """The passages closest to the queries, by paper id. Every readable paper gets at least its best one.

    With cover, each paper's best passage for each query comes first, most important query first."""
    pool = []
    for p in papers:
        passages = readings[p["id"]]["passages"]
        if not passages:
            continue
        lexical = BM25([x["text"] for x in passages]).scores(" ".join(queries))
        best = set(np.argsort(-lexical, kind="stable")[:SHORTLIST].tolist())
        # Openings and conclusions state aims and findings, often without the question's own words.
        best |= {0, 1, len(passages) - 1, len(passages) - 2} & set(range(len(passages)))
        pool += [(p["id"], i, passages[i], float(lexical[i])) for i in sorted(best)]
    if not pool:
        return {}
    vectors = embed_passages([x[2]["text"] for x in pool])
    dense = [vectors @ embed_query(q) for q in queries]
    order = np.argsort(-fuse(np.max(dense, axis=0), [x[3] for x in pool]), kind="stable").tolist()

    def best_of_each(ranking):
        firsts = {}
        for i in ranking:
            firsts.setdefault(pool[i][0], i)
        return list(firsts.values())
    must = best_of_each(np.argsort(-dense[0], kind="stable").tolist() if cover else order)
    wanted = [i for d in dense[1:] for i in best_of_each(np.argsort(-d, kind="stable").tolist())] if cover else []
    room = budget - sum(min(len(p["abstract"]), ABSTRACT_ROOM) + len(p["title"]) + 40 for p in papers)
    room -= sum(len(pool[i][2]["text"]) for i in must)
    chosen = set(must)
    for i in wanted + order:
        size = len(pool[i][2]["text"])
        if i not in chosen and size <= room:
            chosen.add(i)
            room -= size
    out = {}
    for paper_id, _, passage, _ in sorted((pool[i] for i in chosen), key=lambda x: x[1]):
        out.setdefault(paper_id, []).append(passage)
    return out
