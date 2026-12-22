"""Ranking: BM25 for exact words, sentence embeddings for meaning, and their fusion."""
import hashlib
import logging
import math
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
from py_rust_stemmers import SnowballStemmer

from .config import CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, DATA_DIR, DENSE_WEIGHT, EMBED_MODEL
from .store import store

STOPWORDS = set("""a about above after again all also am an and any are as at be because been before being
below between both but by can cannot could did do does doing don down during each few for from further
get gets getting had has have having he her here hers him his how i if in into is it its itself just let
like make makes me more most much my no nor not now of off on once one only or other our out over own
really same she should so some such than that the their them then there these they thing things this those
through to too under until up us very was we were what when where which while who whom whose why will
with would you your yours people someone something anything actually im ive dont doesnt cant isnt s t""".split())
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

REMOTE = bool(CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN)
REMOTE_BATCH = 100
REMOTE_CHARACTERS = 1500  # the model reads 512 tokens
PAUSE = 60

log = logging.getLogger(__name__)
_down_until = 0.0
_http = None
_stemmer = SnowballStemmer("english")
_model = None
_model_lock = threading.Lock()


def words(text):
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower().replace("’", "'").replace("'", ""))


def tokenize(text):
    out = []
    for w in words(text):
        for part in w.split("-"):
            if part not in STOPWORDS and (len(part) > 1 or part.isdigit()):
                out.append(_stemmer.stem_word(part))
    return out


def content_words(text):
    """Unstemmed words worth sending to a keyword search box."""
    return list(dict.fromkeys(w for w in words(text) if w not in STOPWORDS and len(w) > 1))


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.n = len(documents)
        self.postings = defaultdict(list)
        lengths = []
        for i, doc in enumerate(documents):
            tokens = tokenize(doc)
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        lengths = np.array(lengths or [0], dtype=float)
        self.norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1.0))
        self.k1 = k1

    def scores(self, query):
        out = np.zeros(self.n)
        for term in set(tokenize(query)):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = math.log(1 + (self.n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                out[i] += idf * tf * (self.k1 + 1) / (tf + self.norm[i])
        return out


def meaning_is_down():
    """True for a minute after Cloudflare fails. Papers are then ordered by matching words alone."""
    return time.monotonic() < _down_until


def _embed_remote(texts):
    """The same model run by Cloudflare, or None when it does not answer or the day's free use is spent."""
    global _down_until, _http
    if meaning_is_down():
        return None
    if _http is None:
        _http = httpx.Client(timeout=20, headers={"Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"})
    url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/run/@cf/baai/bge-small-en-v1.5"

    def ask(batch):
        for last in (False, True):
            try:
                # "cls" is how the model was trained to be read, and what fastembed does.
                response = _http.post(url, json={"text": [t[:REMOTE_CHARACTERS] or " " for t in batch], "pooling": "cls"})
                response.raise_for_status()
                vectors = np.array(response.json()["result"]["data"], dtype=np.float32)
                if vectors.shape != (len(batch), 384):
                    raise ValueError(f"unexpected shape {vectors.shape}")
                return vectors
            except httpx.HTTPStatusError as exc:
                if last or exc.response.status_code < 500:
                    raise
            except httpx.TransportError:
                if last:
                    raise
    try:
        with ThreadPoolExecutor(4) as pool:
            vectors = np.concatenate(list(pool.map(ask, [texts[i:i + REMOTE_BATCH] for i in range(0, len(texts), REMOTE_BATCH)])))
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        answer = exc.response.text[:300] if isinstance(exc, httpx.HTTPStatusError) else exc
        log.warning("Cloudflare did not return embeddings: %s", answer)
        _down_until = time.monotonic() + PAUSE
        return None
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


def _embed(texts):
    global _model
    with _model_lock:
        if _model is None:
            from fastembed import TextEmbedding
            # More threads than physical cores do not help and starve the rest of the machine.
            _model = TextEmbedding(EMBED_MODEL, cache_dir=str(DATA_DIR / "models"),
                                   threads=max(1, min(8, (os.cpu_count() or 2) // 2)))
        # Similar lengths together, so short texts are not padded up to long ones.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = list(_model.embed([texts[i] for i in order], batch_size=16))
    out = np.zeros((len(texts), len(vectors[0])), dtype=np.float32)
    for i, v in zip(order, vectors):
        out[i] = v / (np.linalg.norm(v) or 1)
    return out


def embed_passages(texts):
    """Unit vectors for texts, cached on disk by content."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    model = EMBED_MODEL + ("@cf" if REMOTE else "")
    keys = [hashlib.sha1((model + t).encode()).hexdigest() for t in texts]
    found = store.get_vectors(list(set(keys)))
    missing = {k: t for k, t in zip(keys, texts) if k not in found}
    if missing:
        vectors = (_embed_remote if REMOTE else _embed)(list(missing.values()))
        if vectors is None:
            return np.zeros((len(texts), 384), dtype=np.float32)
        new = dict(zip(missing, vectors))
        store.put_vectors(new)
        found.update(new)
    return np.stack([found[k] for k in keys])


def embed_query(text):
    return embed_passages([QUERY_PREFIX + text])[0]


def scale(x):
    """Min-max scale to 0..1 so two score types can be mixed."""
    x = np.asarray(x, dtype=float)
    if not len(x) or x.max() - x.min() < 1e-9:
        return np.zeros_like(x)
    return (x - x.min()) / (x.max() - x.min())


def fuse(dense, lexical, weight=DENSE_WEIGHT):
    return weight * scale(dense) + (1 - weight) * scale(lexical)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= 5]
