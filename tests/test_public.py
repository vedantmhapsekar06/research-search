"""What matters once strangers can reach the server, and what the page shows first."""
import asyncio
import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import arxiv, extract, graph, guard, main, openalex, ranking, search, sources
from backend.store import Store
from test_core import paper


@pytest.fixture
def client():
    return TestClient(main.app, raise_server_exceptions=False)


# Relevance

def test_variables_are_read_in_batches_that_survive_showing_more(monkeypatch):
    papers = [paper(f"W{i}") for i in range(20)]
    asked = []

    async def by_ids(ids):
        return [p for p in papers if p["id"] in ids]

    async def from_llm(batch):
        asked.append([p["id"] for p in batch])
        return None
    monkeypatch.setattr(sources, "by_ids", by_ids)
    monkeypatch.setattr(extract, "from_llm", from_llm)
    for count in (10, 15, 20):
        asyncio.run(graph.variables([f"W{i}" for i in range(count)]))
    assert [len(b) for b in asked] == [10, 10, 5, 10, 5, 5]
    assert asked[0] == asked[1] == asked[3] and asked[2] == asked[4]


def test_searches_past_the_limit_wait_then_get_a_clear_answer(client, monkeypatch):
    monkeypatch.setattr(main, "searching", asyncio.Semaphore(0))
    monkeypatch.setattr(main, "QUEUE_SECONDS", 0.01)
    response = client.get("/api/search", params={"q": "does sleep matter"})
    assert response.status_code == 503 and "Many people" in response.json()["detail"]


def test_requests_openalex_takes_once_a_second_are_spaced(monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(round(seconds, 1))
    monkeypatch.setattr(openalex, "_next_turn", {})
    monkeypatch.setattr(openalex.time, "monotonic", lambda: 50.0)
    monkeypatch.setattr(openalex.asyncio, "sleep", sleep)

    async def many():
        for _ in range(3):
            await openalex.take_turn("semantic")
        await openalex.take_turn("heavy")
    asyncio.run(many())
    assert slept == [0, 1.1, 2.2, 0]
    monkeypatch.setattr(openalex, "_next_turn", {"semantic": 90.0})
    with pytest.raises(openalex.SourceError, match="Many people"):
        asyncio.run(openalex.take_turn("semantic"))


# Limits and headers

def test_limits_are_per_address_and_kind(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(guard.time, "monotonic", lambda: now[0])
    limiter = guard.Limiter({"search": (2, 3), "ai": (1, 9)})
    assert [limiter.wait("a", "search") for _ in range(3)] == [0, 0, 60]
    assert limiter.wait("b", "search") == 0 and limiter.wait("a", "ai") == 0
    now[0] += 61
    assert limiter.wait("a", "search") == 0
    now[0] += 61
    assert limiter.wait("a", "search") > 3000  # the hour's three are used
    now[0] += 3600
    assert limiter.wait("a", "search") == 0


def test_too_many_requests_get_a_clear_answer(client, monkeypatch):
    monkeypatch.setattr(guard, "limiter", guard.Limiter({"search": (1, 9), "ai": (9, 9), "other": (1, 9)}))
    assert client.get("/api/status").status_code == 200
    refused = client.get("/api/status")
    assert refused.status_code == 429 and "Try again in" in refused.json()["detail"]
    assert int(refused.headers["retry-after"]) > 0
    assert all(client.get("/api/health").status_code == 200 for _ in range(5))  # a host checks this constantly


def test_addresses_holding_the_api_key_are_not_logged(caplog):
    caplog.set_level("INFO")
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as http:
        http.get("https://example.org/", params={"api_key": "secret"})
    assert "secret" not in caplog.text


def test_every_answer_has_safe_headers(client):
    for path in ("/api/status", "/api/nothing", "/"):
        headers = client.get(path).headers
        assert headers["x-content-type-options"] == "nosniff" and "frame-ancestors 'none'" in headers["content-security-policy"]
    assert client.get("/api/status").headers["cache-control"] == "no-store"


def test_large_and_broken_requests_are_refused(client):
    assert client.post("/api/assistant", content=b"x" * (guard.MAX_BODY + 1)).status_code == 413
    assert client.post("/api/assistant", content=b"{broken").status_code == 422
    assert client.post("/api/study/start").status_code == 404  # off unless someone is running the study


def test_an_unexpected_fault_hides_its_details(client, monkeypatch):
    async def broken(*_a, **_k):
        raise RuntimeError("secret path C:/keys")
    monkeypatch.setattr(main, "search", broken)
    response = client.get("/api/search", params={"q": "does sleep matter"})
    assert response.status_code == 500 and "secret" not in response.text and response.json()["detail"]


def test_a_slow_ai_answer_ends_before_a_host_would_cut_it_off(monkeypatch):
    monkeypatch.setattr(main, "AI_SECONDS", 0.01)
    assert asyncio.run(main.in_time(asyncio.sleep(5, "late"))) is None


# Hosted without the model or a lasting disk

@pytest.fixture
def cloud(monkeypatch, tmp_path):
    """Pretend Cloudflare runs the model; `replies` holds the status codes it will give."""
    asked, replies = [], []

    def handle(request):
        texts = json.loads(request.content)["text"]
        asked.append(texts)
        status = replies.pop(0) if replies else 200
        return httpx.Response(status, json={"result": {"data": [[len(t), 1.0] + [0.0] * 382 for t in texts]}, "success": True})
    monkeypatch.setattr(ranking, "REMOTE", True)
    monkeypatch.setattr(ranking, "_down_until", 0.0)
    monkeypatch.setattr(ranking, "_http", httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(ranking, "store", Store(tmp_path / "c.db"))
    return asked, replies


def test_remote_vectors_keep_their_order_and_are_remembered(cloud):
    asked, _ = cloud
    texts = ["x" * n for n in range(1, 251)]
    vectors = ranking.embed_passages(texts)
    assert sorted(len(batch) for batch in asked) == [50, 100, 100]
    assert np.allclose(vectors[:, 0] / vectors[:, 1], range(1, 251), rtol=1e-3) and np.allclose(np.linalg.norm(vectors, axis=1), 1)
    ranking.embed_passages(texts)
    assert len(asked) == 3


def test_ranking_falls_back_to_words_when_the_remote_model_is_out(cloud):
    asked, replies = cloud
    replies += [500]  # a brief fault is retried
    assert ranking.embed_passages(["sleep"]).any() and not ranking.meaning_is_down()
    replies += [429]
    papers = [paper("W1", "Bridges", "Steel in salt air."), paper("W2", "Sleep", "Sleep and exam results.")]
    assert [p["id"] for p in search.rank(papers, "sleep exam")] == ["W2", "W1"]
    assert ranking.meaning_is_down()
    calls = len(asked)
    assert not ranking.embed_passages(["other"]).any() and len(asked) == calls  # left alone for a minute, and not remembered
    assert ranking.store.query("SELECT COUNT(*) AS n FROM vectors")[0]["n"] == 1


def test_preprints_unknown_to_a_restarted_server_are_fetched_again(monkeypatch, tmp_path):
    asked = []

    async def get(params):
        asked.append(params["id_list"])
        return """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2401.00001v2</id>
        <title>Found</title><summary>Text.</summary><published>2024-01-01</published></entry></feed>"""
    monkeypatch.setattr(arxiv, "store", Store(tmp_path / "x.db"))
    monkeypatch.setattr(arxiv, "_get", get)
    for _ in range(2):
        assert [p["title"] for p in asyncio.run(arxiv.recall(["A2401.00001"]))] == ["Found"]
    assert asked == ["2401.00001"]


def test_visitors_are_told_apart_behind_vercel(client, monkeypatch):
    monkeypatch.setattr(guard, "ON_VERCEL", True)
    monkeypatch.setattr(guard, "limiter", guard.Limiter({"search": (9, 9), "ai": (9, 9), "other": (1, 9)}))
    codes = [client.get("/api/status", headers={"x-real-ip": ip}).status_code for ip in ("1.1.1.1", "2.2.2.2", "1.1.1.1")]
    assert codes == [200, 200, 429]


# Sources and storage

@pytest.mark.parametrize("answers, works", [([503, 200], True), ([429, 200], True), ([None, 200], True),
                                            ([429, 429], False), ([None, None], False), ([400], False)])
def test_a_brief_fault_at_openalex_is_retried_once(monkeypatch, tmp_path, answers, works):
    left = list(answers)

    def handle(_request):
        status = left.pop(0)
        if status is None:
            raise httpx.ConnectError("down")
        return httpx.Response(status, json={"results": []})

    async def at_once(_seconds):
        pass
    monkeypatch.setattr(openalex, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(openalex, "store", Store(tmp_path / "o.db"))
    monkeypatch.setattr(openalex.asyncio, "sleep", at_once)
    if works:
        assert asyncio.run(openalex.fetch({"search": "x"})) == []
    else:
        with pytest.raises(openalex.SourceError):
            asyncio.run(openalex.fetch({"search": "x"}))
    assert not left


def test_tidying_removes_only_expired_entries_and_the_oldest_vectors(tmp_path):
    store = Store(tmp_path / "t.db")
    store.put("old", 1, days=-1)
    store.put("new", 2)
    for i in range(5):
        store.put_vectors({f"v{i}": np.zeros(3)})
    store.tidy(vectors=2)
    assert [r["key"] for r in store.query("SELECT key FROM cache")] == ["new"]
    assert sorted(store.get_vectors([f"v{i}" for i in range(5)])) == ["v3", "v4"]
    Store(tmp_path / "empty.db").tidy()
