"""The Groq request and every failure path, against a fake server."""
import asyncio
import json

import httpx
import pytest

from backend import config, llm
from backend.store import Store


@pytest.fixture
def groq(monkeypatch, tmp_path):
    seen = []
    state = {"status": 200, "content": '{"answer": "yes"}'}

    def handle(request):
        seen.append(request)
        return httpx.Response(state["status"], headers=state.get("headers"), json={"choices": [{"message": {"content": state["content"]}}]})

    real = httpx.AsyncClient
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(handle), **k))
    monkeypatch.setattr(llm, "store", Store(tmp_path / "t.db"))
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
    return seen, state


def ask():
    return asyncio.run(llm.ask_json("t", "system", "user", llm.obj(answer=llm.TEXT)))


def test_request_uses_strict_schema_and_caches(groq):
    seen, _ = groq
    assert ask() == ask() == {"answer": "yes"}
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == "https://api.groq.com/openai/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer test-key"
    assert body["response_format"]["json_schema"]["strict"] is True


@pytest.mark.parametrize("change", [{"status": 429}, {"content": "not json"}, {"content": None}])
def test_failures_return_none(groq, change):
    groq[1].update(change)
    assert ask() is None


@pytest.mark.parametrize("wait, calls", [("2", 2), ("60", 1)])
def test_a_short_limit_is_waited_out_once(groq, monkeypatch, wait, calls):
    seen, state = groq
    state.update(status=429, headers={"retry-after": wait})

    async def sleep(_seconds):
        state.update(status=200)
    monkeypatch.setattr(llm.asyncio, "sleep", sleep)
    result = asyncio.run(llm.ask_json("t", "s", "u", llm.obj(answer=llm.TEXT), patience=10))
    assert (result is not None) == (calls == 2) and len(seen) == calls


def test_no_key_makes_no_request(groq, monkeypatch):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    assert ask() is None and groq[0] == []
