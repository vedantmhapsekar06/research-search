"""NFCorpus: 3,633 PubMed abstracts with real everyday health questions and human relevance labels.

It gives both evaluations a fixed collection with known right answers. Not redistributed here;
`python -m evaluation.collection` downloads it (2.4 MB) and builds the local index.
"""
import io
import json
import urllib.request
import zipfile

import numpy as np

from backend.config import DATA_DIR
from backend.ranking import BM25, embed_passages, embed_query, fuse

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
ARCHIVE = DATA_DIR / "nfcorpus.zip"
VECTORS = DATA_DIR / "nfcorpus_vectors.npy"


class Collection:
    def __init__(self):
        archive = zipfile.ZipFile(io.BytesIO(ARCHIVE.read_bytes()))

        def lines(name):
            return archive.read(f"nfcorpus/{name}").decode("utf-8", "replace").splitlines()

        self.docs = [json.loads(line) for line in lines("corpus.jsonl")]
        self.ids = [d["_id"] for d in self.docs]
        self.by_id = {d["_id"]: d for d in self.docs}
        self.queries = {q["_id"]: q["text"] for q in map(json.loads, lines("queries.jsonl"))}
        self.qrels = {}
        for split in ("dev", "test"):
            labels = self.qrels[split] = {}
            for line in lines(f"qrels/{split}.tsv")[1:]:
                query, doc, grade = line.split("\t")
                labels.setdefault(query, {})[doc] = int(grade)
        self.texts = [f"{d['title']}. {' '.join(d['text'].split()[:160])}" for d in self.docs]
        self.bm25 = BM25(self.texts)
        self.vectors = np.load(VECTORS) if VECTORS.exists() else None

    def build(self):
        parts = []
        for i in range(0, len(self.texts), 256):
            parts.append(embed_passages(self.texts[i:i + 256]))
            print(f"embedded {min(i + 256, len(self.texts))}/{len(self.texts)}", flush=True)
        self.vectors = np.concatenate(parts)
        np.save(VECTORS, self.vectors)

    def search(self, query, system, limit=20):
        lexical = self.bm25.scores(query)
        score = lexical if system == "keyword" else fuse(self.vectors @ embed_query(query), lexical)
        order = np.argsort(-score, kind="stable")[:limit]
        return [self.docs[i] for i in order if score[i] > 0]


_collection = None


def ready():
    return ARCHIVE.exists() and VECTORS.exists()


def load():
    global _collection
    if _collection is None:
        _collection = Collection()
    return _collection


def main():
    if not ARCHIVE.exists():
        print("Downloading NFCorpus…", flush=True)
        with urllib.request.urlopen(URL, timeout=120) as response:
            ARCHIVE.write_bytes(response.read())
    collection = Collection()
    if collection.vectors is None:
        collection.build()
    print(f"Ready: {len(collection.docs)} papers")


if __name__ == "__main__":
    main()
