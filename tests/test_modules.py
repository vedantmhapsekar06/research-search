"""Dashboard, filters, paper details, authors on the map, comparison and the research assistant."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from backend import arxiv, assistant, dashboard, graph, llm, main, openalex, reader, search, sources
from test_core import paper

ABSTRACT = "We surveyed 200 nurses about sleep. Short sleep reduced recall of patient details by a third."


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def library(monkeypatch):
    papers = {p["id"]: p for p in (paper("W1", "Sleep and recall", ABSTRACT, refs=["W9"], keywords=["Sleep"]),
                                   paper("W2", "Naps", "Daytime naps improved recall in forty students."),
                                   paper("W3", "No text", ""))}

    async def by_ids(ids):
        return [papers[i] for i in reversed(ids) if i in papers]
    monkeypatch.setattr(sources, "by_ids", by_ids)
    return papers


def reply(monkeypatch, value):
    seen = []

    async def ask(name, system, user, schema, **kwargs):
        if name == "statement_check" and not (isinstance(value, dict) and "verdicts" in value):
            return None  # only tests about the second reading supply one
        if name == "passage_search":
            return None  # the question itself is then the only search phrase
        seen.append((name, user, kwargs))
        if name == "paper_facts":
            return value["facts"][0 if "Sleep and recall" in user else 1]
        return value(kwargs) if callable(value) else value
    monkeypatch.setattr(llm, "ask_json", ask)
    return seen


def fake_search(monkeypatch, papers=("W1",)):
    seen = []

    async def run(question, year_from=None, open_only=False, **filters):
        seen.append({"year_from": year_from, "open_only": open_only, **filters})
        return {"question": question, "papers": [paper(i) for i in papers]}
    monkeypatch.setattr(main, "search", run)
    return seen


# Dashboard

def test_recent_searches_belong_to_one_visitor_and_can_be_cleared(client, monkeypatch):
    fake_search(monkeypatch)
    for q in ("first question", "second question", "first question"):
        response = client.get("/api/search", params={"q": q, "year_from": 2020})
    assert response.status_code == 200
    recent = client.get("/api/dashboard").json()["recent"]
    assert [r["query"] for r in recent] == ["first question", "second question"]
    assert recent[0]["filters"]["year_from"] == 2020
    assert TestClient(main.app).get("/api/dashboard").json()["recent"] == []
    assert client.delete("/api/dashboard/recent").json() == {"deleted": 2}
    assert client.get("/api/dashboard").json()["recent"] == []


def test_visitor_cookie_is_private_and_a_damaged_one_is_replaced(client, monkeypatch):
    fake_search(monkeypatch)
    response = client.get("/api/search", params={"q": "sleep"}, headers={"cookie": f"{main.VISITOR}=bad!"})
    cookie = response.headers["set-cookie"].lower()
    assert response.status_code == 200 and "httponly" in cookie and "samesite=lax" in cookie


# Filters and confidence

def test_filters_reach_openalex_and_arxiv():
    text = openalex._filter(year_from=2015, year_to=2020, kind="review", min_citations=10, open_only=True)
    for part in ("type:review", "publication_year:>2014", "publication_year:<2021", "cited_by_count:>9", "is_oa:true"):
        assert part in text.split(",")
    assert "submittedDate:[199001010000 TO 202012312359]" in arxiv.expression([["x"]], year_to=2020)


def test_search_endpoint_passes_and_checks_filters(client, monkeypatch):
    seen = fake_search(monkeypatch)
    ok = client.get("/api/search", params={"q": "sleep", "year_to": 2020, "kind": "review", "min_citations": 5})
    assert ok.status_code == 200
    assert seen == [{"year_from": None, "open_only": False, "year_to": 2020, "kind": "review", "min_citations": 5}]
    for bad in ({"kind": "blog"}, {"min_citations": -1}, {"year_from": 2020, "year_to": 2010}):
        assert client.get("/api/search", params={"q": "sleep", **bad}).status_code == 422


@pytest.mark.parametrize("filters, direct, copy", [
    ({"kind": "review"}, 0, 0), ({"min_citations": 5}, 0, 1), ({"kind": "preprint"}, 1, 0)])
def test_arxiv_is_asked_only_when_it_can_honour_the_filters(monkeypatch, filters, direct, copy):
    calls = {"direct": 0, "copy": 0}

    async def ask_direct(*_a, **_k):
        calls["direct"] += 1
        return []

    async def ask_copy(*_a, **_k):
        calls["copy"] += 1
        return []
    monkeypatch.setattr(arxiv, "search", ask_direct)
    monkeypatch.setattr(openalex, "arxiv_search", ask_copy)
    full = {"year_from": None, "year_to": None, "open_only": False, "kind": None, "min_citations": 0, **filters}
    asyncio.run(search.find_preprints([["x"]], [], "x", full))
    assert calls == {"direct": direct, "copy": copy}


def test_confidence_falls_with_rank_and_is_low_when_nothing_fits():
    def scored(*pairs):
        return search.add_confidence([{"score": s, "similarity": m} for s, m in pairs])
    good = scored((1.0, 0.8), (0.9, 0.85), (0.4, 0.6))
    assert [p["rank"] for p in good] == [1, 2, 3] and [p["confidence"] for p in good] == [99, 90, 40]
    assert scored((1.0, 0.58))[0]["confidence"] == 10
    assert scored((1.0, 0.4))[0]["confidence"] == 0 and search.add_confidence([]) == []


# Paper details

def test_details_include_everything_and_the_match(client, library):
    search.store.put(search._match_key("Poor sleep?"), {"W1": [2, 81]})
    d = client.get("/api/papers/W1", params={"q": "poor  sleep?"}).json()
    assert (d["authors"], d["rank"], d["confidence"], d["reference_count"]) == (["Ada Lovelace"], 2, 81, 1)
    assert d["keywords"][0]["name"] == "Sleep" and d["abstract"] == ABSTRACT and "pdf" in d
    assert client.get("/api/papers/W1").json()["confidence"] is None
    assert client.get("/api/papers/W404").status_code == 404 and client.get("/api/papers/X1").status_code == 422


# Authors on the map

def test_authors_link_papers_and_preprints_by_name():
    a = {**paper("W1"), "people": [{"id": "A1", "name": "Ada Lovelace"}, {"id": "A2", "name": "Solo"}]}
    b = {**paper("A9"), "people": [{"id": None, "name": "ada lovelace"}]}
    nodes, edges = graph.author_layer([b, a])
    assert [(n["id"], n["count"]) for n in nodes] == [("author:A1", 2)]
    assert {e["source"] for e in edges} == {"W1", "A9"}


# Comparison

def fact(text, quote, describes="this paper"):
    return {"text": text, "quote": quote, "describes": describes}


def facts(methodology=None, datasets=None, findings=None, variables=(), kind="original study"):
    empty = fact("", "", "not stated")
    return {"kind": kind, "method": methodology or empty, "sample": datasets or empty,
            "main_finding": findings or empty, "variables": list(variables)}


def test_comparison_keeps_only_what_each_paper_says_of_itself(client, library, monkeypatch):
    one, two = {"paper": 1, "fact": "findings"}, {"paper": 2, "fact": "findings"}
    first = facts(fact("A survey.", "We surveyed 200 nurses about sleep", "earlier work"),
                  fact("5,000 pilots.", "a cohort of 5,000 airline pilots"),
                  fact("Recall fell.", "Short sleep reduced recall of patient details"),
                  [{"name": "recall", "role": "dependent"}, {"name": "blood pressure", "role": "other"}])
    seen = reply(monkeypatch, {
        "facts": [first, facts(findings=fact("Naps help.", "Daytime naps improved recall"), kind="literature review")],
        "similarities": [{"text": "Both test recall.", "facts": [one, two]}],
        "differences": [{"text": "One paper only.", "facts": [one, one]},
                        {"text": "Rests on a missing fact.", "facts": [one, {**two, "fact": "datasets"}]},
                        {"text": "No such paper.", "facts": [one, {**two, "paper": 9}]}]})
    result = client.post("/api/compare", json={"ids": ["W1", "W2"]}).json()
    a, b = result["papers"]
    assert a["methodology"] is None  # a study it only cites
    assert a["datasets"] is None  # a quote that is not there
    assert a["findings"]["text"] == "Recall fell." and a["findings"]["page"] is None
    assert a["variables"] == [{"name": "recall", "role": "dependent"}]
    assert (b["paper_id"], b["kind"], b["datasets"]) == ("W2", "literature review", None)
    assert [c["quote"] for c in result["similarities"][0]["citations"]] == [
        "Short sleep reduced recall of patient details", "Daytime naps improved recall"]
    assert result["differences"] == [] and "Recall fell." in seen[-1][1]


def test_every_part_of_a_joined_quote_must_be_real():
    source = paper("W1", abstract=ABSTRACT)
    pages = [{"page": 4, "text": "Each nurse kept a diary for two weeks."}]
    assert assistant.locate("nurse kept a diary for... Short sleep reduced recall", source, pages) == {"page": 4}
    assert assistant.locate("Short sleep reduced recall \u2026 nurse kept a diary for", source, pages) == {"page": None}
    assert assistant.locate("nurse kept a diary for... and slept badly every night", source, pages) is None
    assert assistant.locate("...", source, pages) is None


def test_a_comparison_missing_one_paper_is_reported_as_busy(client, library, monkeypatch):
    reply(monkeypatch, {"facts": [facts(), None], "similarities": [], "differences": []})
    assert client.post("/api/compare", json={"ids": ["W1", "W2"]}).status_code == 503


def test_comparison_needs_two_readable_papers(client, library):
    for ids in (["W1"], ["W1", "W1"], ["W1", "W3"], [f"W{i}" for i in range(6)]):
        assert client.post("/api/compare", json={"ids": ids}).status_code == 422
    assert client.post("/api/compare", json={"ids": ["W1", "W404"]}).status_code == 404


# Research assistant

def test_answer_cites_papers_and_drops_unsupported_claims(client, library, monkeypatch):
    def claim(text, number, quote):
        return {"text": text, "sources": [{"paper": number, "quote": quote}]}
    seen = reply(monkeypatch, {"claims": [
        claim("Short sleep harms recall.", 1, "Short sleep reduced recall of patient details"),
        claim("Sleep cures colds.", 1, "sleep cures the common cold quickly"),
        claim("Wrong paper.", 2, "Short sleep reduced recall of patient details"),
        claim("No such paper.", 7, "Short sleep reduced recall of patient details")]})
    result = client.post("/api/assistant", json={"ids": ["W1", "W2"], "question": "Does sleep matter?", "history": [
        {"question": "Earlier?", "answer": "Yes."}]}).json()
    assert result["answered"] and result["answer"] == "Short sleep harms recall. [1]"
    assert result["claims"][0]["citations"][0]["paper_id"] == "W1"
    assert [s["cited"] for s in result["sources"]] == [True, False] and "Student: Earlier?" in seen[0][1]


def test_second_reading_removes_a_misread_quote(monkeypatch):
    cited = [{"number": 1, "paper_id": "W1", "quote": "Short sleep reduced recall"}]
    claims = [{"text": "Short sleep harms recall.", "citations": cited}, {"text": "Sleep has no effect.", "citations": cited}]
    seen = reply(monkeypatch, {"verdicts": [{"statement": 1, "reason": "", "holds_for_every_paper": True},
                                            {"statement": 2, "reason": "", "holds_for_every_paper": False}]})
    assert asyncio.run(assistant.verified(claims, "text")) == claims[:1]
    assert "2. (papers 1) Sleep has no effect." in seen[0][1]
    reply(monkeypatch, None)
    assert asyncio.run(assistant.verified(claims, "text")) == claims


def test_a_fully_rejected_answer_says_so(monkeypatch):
    source = {"paper": 1, "quote": "Short sleep reduced recall"}
    reply(monkeypatch, {"claims": [{"text": "Sleep has no effect.", "sources": [source]}],
                        "verdicts": [{"statement": 1, "reason": "", "holds_for_every_paper": False}]})
    result = asyncio.run(assistant.answer([paper("W1", abstract=ABSTRACT)], "Does sleep matter?"))
    assert not result["answered"] and "did not hold up" in result["answer"]


def test_assistant_admits_when_the_papers_do_not_say(client, library, monkeypatch):
    reply(monkeypatch, {"claims": []})
    result = client.post("/api/assistant", json={"ids": ["W1"], "question": "Who won the cup?"}).json()
    assert result["answered"] is False and "could not find an answer" in result["answer"]


def test_smaller_model_covers_and_total_failure_is_reported(client, library, monkeypatch):
    seen = reply(monkeypatch, lambda k: None if k["smart"] else {"claims": []})
    assert client.post("/api/assistant", json={"ids": ["W1"], "question": "Why?"}).status_code == 200
    assert [k["smart"] for _, _, k in seen] == [True, False]
    reply(monkeypatch, None)
    assert client.post("/api/assistant", json={"ids": ["W1"], "question": "Why?"}).status_code == 503


def test_long_selections_stay_inside_the_text_budget():
    papers = [paper(f"W{i}", abstract="word " * 2000) for i in range(8)]
    readings = {p["id"]: {"read": "abstract"} for p in papers}
    assert len(assistant.excerpt(papers, readings, {})) < reader.TEXT_BUDGET + 8 * 100


def test_a_filtered_search_keeps_the_earlier_match(monkeypatch):
    found = [paper("W1", "Sleep and memory")]

    async def give(*_a, **_k):
        return list(found)

    async def none(*_a, **_k):
        return None
    for name in ("semantic_search", "keyword_search", "arxiv_search"):
        monkeypatch.setattr(openalex, name, give)
    monkeypatch.setattr(arxiv, "search", none)
    monkeypatch.setattr(llm, "ask_json", none)
    asyncio.run(search.search("sleep memory"))
    found[:] = [paper("W2", "Sleep and recall")]
    asyncio.run(search.search("sleep memory", min_citations=5))
    assert search.match_for("sleep memory", "W1")["rank"] == search.match_for("sleep memory", "W2")["rank"] == 1
