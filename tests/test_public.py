"""What matters once strangers can reach the server, and what the page shows first."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import extract, graph, guard, main, openalex, search, sources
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
    import numpy as np
    store = Store(tmp_path / "t.db")
    store.put("old", 1, days=-1)
    store.put("new", 2)
    for i in range(5):
        store.put_vectors({f"v{i}": np.zeros(3)})
    store.tidy(vectors=2)
    assert [r["key"] for r in store.query("SELECT key FROM cache")] == ["new"]
    assert sorted(store.get_vectors([f"v{i}" for i in range(5)])) == ["v3", "v4"]
    Store(tmp_path / "empty.db").tidy()
