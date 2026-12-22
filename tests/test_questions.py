"""Alternative questions, arXiv, and how both reach the results and the map."""
import asyncio
import xml.etree.ElementTree as ET

import httpx
import pytest

from backend import arxiv, graph, llm, openalex, search, sources
from backend.main import app
from backend.store import Store

from test_core import paper

FEED = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/{id}</id><title>Remote
  teams</title><summary>Trust falls in remote teams.</summary><published>2024-05-01T00:00:00Z</published>
<author><name>Ada Lovelace</name></author></entry></feed>"""
INTENT = {
    "academic_query": "Effects of telework on team collaboration",
    "concepts": [["telework", "remote work"], ["teamwork"]],
    "alternatives": [
        {"question": "Is working from home bad for teamwork", "keywords": "telework"},  # the original again
        {"question": "Do remote teams trust each other less?", "keywords": "remote team trust"},
        {"question": "Does video calling tire teams out?", "keywords": "videoconference fatigue"},
        {"question": "No usable keywords?", "keywords": "the of"},
        {"question": "Do hybrid teams share less knowledge?", "keywords": "hybrid work knowledge sharing"},
        {"question": "One too many?", "keywords": "extra"}],
}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    store = Store(tmp_path / "t.db")
    monkeypatch.setattr(arxiv, "store", store)
    monkeypatch.setattr(openalex, "store", store)
    monkeypatch.setattr(arxiv, "_next_slot", 0.0)
    monkeypatch.setattr(arxiv, "_paused_until", 0.0)
    monkeypatch.setattr(openalex, "_semantic_paused_until", 0.0)


@pytest.fixture
def world(monkeypatch):
    """Fake sources; edit the returned dict to change what each one gives."""
    state = {"asked": [], "semantic": [paper("W1", "Telework and teamwork")], "arxiv": [], "copy": [], "twins": [],
             "keyword": lambda expression: []}

    def give(value):
        if isinstance(value, Exception):
            raise value
        return value

    async def ask(*_a, **_k):
        return INTENT

    async def semantic(*_a, **_k):
        return give(state["semantic"])

    async def keyword(expression, **_k):
        state["asked"].append(expression)
        return give(state["keyword"](expression))

    async def preprints(*_a, **_k):
        return state["arxiv"]

    async def twins(_dois):
        return give(state["twins"])
    monkeypatch.setattr(llm, "ask_json", ask)
    monkeypatch.setattr(openalex, "semantic_search", semantic)
    monkeypatch.setattr(openalex, "keyword_search", keyword)
    monkeypatch.setattr(openalex, "by_dois", twins)
    async def copy(*_a, **_k):
        return give(state["copy"])
    monkeypatch.setattr(arxiv, "search", preprints)
    monkeypatch.setattr(openalex, "arxiv_search", copy)
    return state


def run():
    return asyncio.run(search.search("Is working from home bad for teamwork?"))


def test_three_distinct_alternatives_are_searched(world):
    result = run()
    assert result["alternatives"] == ["Do remote teams trust each other less?", "Does video calling tire teams out?",
                                      "Do hybrid teams share less knowledge?"]
    assert {"remote team trust", "videoconference fatigue", "hybrid work knowledge sharing"} <= set(world["asked"])


def test_papers_record_every_question_that_found_them(world):
    def keyword(expression):
        if expression == "remote team trust":
            return [paper("W1", "Telework and teamwork"), paper("W2", "Trust in remote teams")]
        return []
    world["keyword"] = keyword
    found = {p["id"]: p["found_by"] for p in run()["papers"]}
    assert found == {"W1": [0, 1], "W2": [1]}


def test_failed_alternative_does_not_lose_the_search(world):
    def keyword(expression):
        raise openalex.SourceError("down")
    world["keyword"] = keyword
    result = run()
    assert [p["id"] for p in result["papers"]] == ["W1"] and result["notice"] is None


def test_arxiv_carries_the_search_when_openalex_is_out(world):
    world["semantic"] = openalex.SemanticUnavailable("paused")
    world["keyword"] = lambda e: openalex.SourceError("budget used up")
    with pytest.raises(openalex.SourceError, match="budget used up"):
        run()
    world["arxiv"] = [paper("A2401.00001", "Remote teams")]
    result = run()
    assert [p["id"] for p in result["papers"]] == ["A2401.00001"] and "budget used up" in result["notice"]


def test_preprint_takes_citations_from_its_openalex_twin(world):
    world["arxiv"] = [paper("A2401.00001", "Remote teams"), paper("A2401.00002", "Remote trust")]
    world["twins"] = [{**paper("W7", "Remote teams", refs=["W1"], citations=5),
                       "url": "https://doi.org/10.48550/arXiv.2401.00001"}]
    papers = {p["id"]: p for p in run()["papers"]}
    assert set(papers) == {"W1", "W7", "A2401.00002"}
    assert papers["W7"]["citations"] == 5 and papers["W7"]["references"] == ["W1"]
    assert [p["id"] for p in asyncio.run(sources.by_ids(["A2401.00002"]))] == ["A2401.00002"]


@pytest.mark.parametrize("raw, pid, url", [
    ("2504.14531v2", "A2504.14531", "https://arxiv.org/abs/2504.14531"),
    ("hep-th/9901001v1", "Ahep-th_9901001", "https://arxiv.org/abs/hep-th/9901001")])
def test_arxiv_entry(raw, pid, url):
    p = arxiv.to_paper(ET.fromstring(FEED.replace("{id}", raw))[0])
    assert (p["id"], p["url"], p["title"], p["year"]) == (pid, url, "Remote teams", 2024)
    assert arxiv.doi(pid).endswith(url.split("/abs/")[1])


def test_arxiv_query():
    assert arxiv.expression([["remote work", "telework"], ["team"]], 2020) == (
        '((all:"remote work" OR all:"telework") AND (all:"team")) AND submittedDate:[202001010000 TO 299912312359]')
    assert arxiv.expression([["team"]], None, ["remote trust"]) == '((all:"team")) OR (all:"remote" AND all:"trust")'


def test_arxiv_requests_are_spaced_and_a_long_queue_is_skipped(monkeypatch):
    waits = []

    async def sleep(seconds):
        waits.append(round(seconds))
    real = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, text=FEED.replace("{id}", "2401.1v1")))
    monkeypatch.setattr(arxiv.httpx, "AsyncClient", lambda **k: real(transport=transport, **k))
    monkeypatch.setattr(arxiv.asyncio, "sleep", sleep)
    monkeypatch.setattr(arxiv.time, "monotonic", lambda: 100.0)
    results = [asyncio.run(arxiv.search([[w]])) for w in ("a", "b", "c", "d")]
    assert waits == [0, 3, 6] and results[3] is None and results[0][0]["id"] == "A2401.1"


@pytest.mark.parametrize("response", [httpx.Response(503), httpx.Response(200, text="<not xml")])
def test_arxiv_failure_is_not_fatal(monkeypatch, response):
    real = httpx.AsyncClient
    monkeypatch.setattr(arxiv.httpx, "AsyncClient",
                        lambda **k: real(transport=httpx.MockTransport(lambda _r: response), **k))
    assert asyncio.run(arxiv.search([["x"]])) is None


def test_arxiv_is_left_alone_for_a_while_after_refusing(monkeypatch):
    calls = []

    def refuse(request):
        calls.append(request)
        return httpx.Response(429)
    real = httpx.AsyncClient
    monkeypatch.setattr(arxiv.httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(refuse), **k))
    assert [asyncio.run(arxiv.search([[w]])) for w in "ab"] == [None, None] and len(calls) == 1


def test_openalex_copy_of_arxiv_is_used_when_arxiv_is_busy(world):
    world["arxiv"] = None
    world["copy"] = [paper("W8", "Remote teams preprint")]
    result = run()
    assert result["arxiv"] is True and {p["id"]: p["source"] for p in result["papers"]}["W8"] == "arxiv"
    search.store.execute("DELETE FROM cache")  # otherwise the complete first answer is remembered
    world["copy"] = openalex.SourceError("down")
    assert run()["arxiv"] is False


def test_semantic_rationing_is_not_mistaken_for_a_spent_budget(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(429, headers={"retry-after": "33"},
                              json={"message": "Semantic search is under heavy load"})
    monkeypatch.setattr(openalex, "_client", httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    for _ in range(2):  # the second is refused locally until the stated wait is over
        with pytest.raises(openalex.SemanticUnavailable):
            asyncio.run(openalex.semantic_search("q"))
    assert len(calls) == 1


def test_preprint_joins_concepts_named_in_its_text():
    papers = [paper("W1", keywords=["Remote work"]), paper("A1", abstract="We study remote work today.")]
    nodes, edges = graph.concept_layer(papers)
    assert [n["label"] for n in nodes] == ["remote work"] and {e["source"] for e in edges} == {"W1", "A1"}


def test_api_accepts_preprint_ids_and_rejects_others(monkeypatch):
    async def busy(_params):
        return None
    monkeypatch.setattr(arxiv, "_get", busy)

    async def statuses():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as http:
            return [(await http.get(url)).status_code for url in (
                "/api/explain/Ahep-th_9901001", "/api/explain/X1", "/api/graph/expand/A2401.1",
                "/api/graph/stream?ids=W1;A1")]
    assert asyncio.run(statuses()) == [404, 422, 422, 422]


def test_each_alternative_keeps_places_without_changing_the_order():
    ranked = [{**paper(f"W{i}", f"Paper {i}"), "similarity": 0.5} for i in range(10)]
    found = {search.title_key(p): {0} for p in ranked[:7]} | {search.title_key(p): {1} for p in ranked[7:]}
    assert [p["id"] for p in search.shortlist(ranked, found, 1, 5)] == ["W0", "W1", "W2", "W7", "W8"]
    assert [p["id"] for p in search.shortlist(ranked, {}, 0, 3)] == ["W0", "W1", "W2"]


def test_alternative_with_too_few_papers_retries_with_its_core_words(world):
    world["keyword"] = lambda e: [paper("W5", "Hybrid teams")] if e == "hybrid work" else []
    assert {p["id"]: p["found_by"] for p in run()["papers"]} == {"W1": [0], "W5": [3]}


def test_preprints_get_places_only_when_as_close_as_the_rest():
    ranked = [{**paper(pid, pid), "similarity": s, "source": "arxiv" if pid[0] == "A" else "openalex"} for pid, s in
              [("W1", 0.8), ("W2", 0.6), ("W3", 0.7), ("A1", 0.61), ("A2", 0.7)]]
    assert [p["id"] for p in search.shortlist(ranked, {}, 0, 3)] == ["W1", "W2", "A2"]
    # An alternative question does not let a distant preprint in either.
    assert "A1" not in [p["id"] for p in search.shortlist(ranked, {"a1": {1}}, 1, 3)]


def test_preprint_is_credited_to_the_alternative_it_fits():
    alternatives = [{"keywords": "remote team trust"}, {"keywords": "video fatigue"}]
    fits = paper("A1", "Trust", "Remote teams trust less.")
    assert search.matching_questions(fits, alternatives) == {1}
    assert search.matching_questions(paper("A2"), alternatives) == {0}
