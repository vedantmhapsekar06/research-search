"""Measure search efficiency on questions with known answers: `python -m evaluation.benchmark`.

The meaning/words mix is chosen on the dev questions and reported on the untouched test questions.
"""
import json
import math
import time

import numpy as np

from backend.config import BENCHMARK_FILE, DENSE_WEIGHT, EMBED_MODEL
from backend.ranking import QUERY_PREFIX, _embed, embed_passages, scale

from . import collection as nf

SCAN_LIMIT = 20  # a reader is assumed to give up after two pages of results


def query_metrics(order, labels, ids):
    grades = [labels.get(ids[i], 0) for i in order]
    dcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(grades[:10]))
    ideal = sum((2 ** g - 1) / math.log2(r + 2)
                for r, g in enumerate(sorted(labels.values(), reverse=True)[:10]))
    first = next((r + 1 for r, g in enumerate(grades[:SCAN_LIMIT]) if g > 0), None)
    return {"ndcg10": dcg / ideal if ideal else 0.0,
            "success1": float(first == 1),
            "success5": float(first is not None and first <= 5),
            "success10": float(first is not None and first <= 10),
            "scanned": float(first or SCAN_LIMIT)}


def evaluate(score_fn, questions, labels, ids):
    rows = [query_metrics(np.argsort(-score_fn(q), kind="stable")[:SCAN_LIMIT], labels[q], ids)
            for q in questions]
    return {m: np.array([r[m] for r in rows]) for m in rows[0]}


def interval(diff, seed=0):
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def main():
    c = nf.load()
    dense, lexical = {}, {}
    for split in ("dev", "test"):
        questions = list(c.qrels[split])
        vectors = embed_passages([QUERY_PREFIX + c.queries[q] for q in questions])
        for q, v in zip(questions, vectors):
            dense[q], lexical[q] = c.vectors @ v, c.bm25.scores(c.queries[q])

    def mix(weight):
        return lambda q: weight * scale(dense[q]) + (1 - weight) * scale(lexical[q])

    dev = list(c.qrels["dev"])
    sweep = {round(w, 1): float(evaluate(mix(w), dev, c.qrels["dev"], c.ids)["ndcg10"].mean())
             for w in np.arange(0, 1.01, 0.1)}
    best = max(sweep, key=sweep.get)
    print("dev nDCG@10 by weight:", {k: round(v, 4) for k, v in sweep.items()}, "-> best", best)
    if best != DENSE_WEIGHT:
        print(f"NOTE: backend/config.py uses DENSE_WEIGHT={DENSE_WEIGHT}; dev prefers {best}")

    test = list(c.qrels["test"])
    systems = {"keyword": lambda q: lexical[q], "meaning": lambda q: dense[q], "hybrid": mix(DENSE_WEIGHT)}
    per_query = {name: evaluate(fn, test, c.qrels["test"], c.ids) for name, fn in systems.items()}
    full = np.array([len(c.queries[q].split()) >= 4 for q in test])

    def summary(mask):
        return {name: {m: round(float(v[mask].mean()), 4) for m, v in metrics.items()}
                for name, metrics in per_query.items()}

    timing = {"keyword": [], "hybrid": []}
    for q in test[:60]:
        start = time.perf_counter()
        c.bm25.scores(c.queries[q])
        middle = time.perf_counter()
        c.vectors @ _embed([QUERY_PREFIX + c.queries[q]])[0]
        end = time.perf_counter()
        timing["keyword"].append(middle - start)
        timing["hybrid"].append(end - start)

    result = {
        "dataset": "NFCorpus (BEIR)", "papers": len(c.docs), "questions": len(test),
        "model": EMBED_MODEL, "dense_weight": DENSE_WEIGHT, "scan_limit": SCAN_LIMIT,
        "dev_sweep": {str(k): round(v, 4) for k, v in sweep.items()},
        "overall": summary(np.ones(len(test), bool)),
        "phrased": {"questions": int(full.sum()), "systems": summary(full)},
        "short": {"questions": int((~full).sum()), "systems": summary(~full)},
        "difference": {m: {"mean": round(float((per_query["hybrid"][m] - per_query["keyword"][m]).mean()), 4),
                           "ci95": interval(per_query["hybrid"][m] - per_query["keyword"][m])}
                       for m in per_query["hybrid"]},
        "median_ms": {k: round(float(np.median(v)) * 1000, 1) for k, v in timing.items()},
    }
    BENCHMARK_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
