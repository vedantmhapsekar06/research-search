import asyncio

import numpy as np
import pytest

from backend import arxiv, extract, graph, llm, openalex, search
from backend.ranking import BM25, content_words, fuse, split_sentences


def paper(pid, title="Title", abstract="An abstract about sleep.", refs=(), keywords=(), citations=0):
    return {"id": pid, "title": title, "abstract": abstract, "year": 2020, "authors": ["Ada Lovelace"],
            "author_count": 1, "venue": None, "citations": citations, "url": "https://doi.org/x", "pdf": None,
            "open": False, "type": "article", "references": list(refs),
            "people": [{"id": "A1", "name": "Ada Lovelace"}],
            "keywords": [{"name": k, "score": 0.9} for k in keywords]}


def test_abstract_is_rebuilt_in_order_without_markup():
    index = {"Abstract": [0], "sleep": [2], "<b>Poor</b>": [1], "hurts": [3]}
    assert openalex.rebuild_abstract(index) == "Poor sleep hurts"


def test_everyday_question_keeps_only_content_words():
    assert content_words("Why do I forget what I studied?") == ["forget", "studied"]


def test_bm25_matches_word_forms_and_ignores_unrelated():
    scores = BM25(["students forgetting material", "bridge engineering"]).scores("student forgets")
    assert scores[0] > 0 and scores[1] == 0


def test_fuse_handles_constant_scores():
    assert np.allclose(fuse([0.2, 0.8], [0, 0], weight=0.7), [0, 0.7])


def test_ranking_prefers_meaning_over_shared_words():
    papers = [paper("W1", "Staying at hotels all night", "A review of hotel check-in at night."),
              paper("W2", "Sleep deprivation impairs memory consolidation",
                    "Total sleep loss reduced recall of learned material in undergraduates.")]
    ranked = search.rank(papers, "why do I forget what I learned after staying awake all night")
    assert ranked[0]["id"] == "W2"


def test_highlight_is_a_sentence_from_the_abstract():
    p = paper("W1", abstract="We recruited forty adults for this trial. Lack of sleep reduced their memory for word lists.")
    search.add_highlights([p], "does poor sleep hurt memory")
    assert p["highlight"] == "Lack of sleep reduced their memory for word lists."


def test_merge_drops_repeat_titles_and_missing_abstracts():
    out = search.merge([paper("W1", "Same Title")], [paper("W2", "Same title."), paper("W3", "No text", "")])
    assert [p["id"] for p in out] == ["W1"]


def test_boolean_query_quotes_phrases():
    assert search.boolean([["sleep loss", "insomnia"], ["memory"]]) == '("sleep loss" OR insomnia) AND (memory)'


@pytest.mark.parametrize("sentence, expected", [
    ("Sleep deprivation significantly impaired working memory in students.",
     ("sleep deprivation", "decreases", "working memory")),
    ("We studied the effect of caffeine intake on reaction time.", ("caffeine intake", "associated", "reaction time")),
    ("Screen time was negatively associated with sleep quality.", ("screen time", "decreases", "sleep quality")),
    ("Daily exercise improved academic performance.", ("daily exercise", "increases", "academic performance")),
])
def test_pattern_extraction(sentence, expected):
    r = extract.from_patterns(paper("W1", " ".join(expected[::2]), sentence))[0]
    assert (r["cause"], r["direction"], r["effect"]) == expected
    assert r["evidence"] == sentence


def test_pattern_extraction_ignores_variables_foreign_to_the_paper():
    p = paper("W1", "Sleep and memory", "The new building reduced noise.")
    assert extract.from_patterns(p) == []


def test_pattern_extraction_rejects_empty_subjects():
    assert extract.from_patterns(paper("W1", "A study", "It increased the results. This was associated with males.")) == []


def test_llm_evidence_must_be_quoted_from_the_paper(monkeypatch):
    async def fake(*_args, **_kwargs):
        def relation(evidence):
            return {"cause": "Sleep loss", "effect": "recall", "direction": "decreases", "evidence": evidence}
        return {"papers": [{"index": 0, "relations": [relation("sleep loss reduced recall in adults"),
                                                       relation("sleep loss cures all known diseases")]},
                           {"index": 9, "relations": [relation("sleep loss reduced recall in adults")]}]}
    monkeypatch.setattr(llm, "ask_json", fake)
    found = asyncio.run(extract.from_llm([paper("W1", abstract="We found sleep loss reduced recall in adults.")]))
    assert len(found) == 1 and found[0]["cause"] == "sleep loss"


def test_citations_stay_inside_the_set_and_foundations_need_two_citers():
    papers = [paper("W1", refs=["W2", "W8", "W9"]), paper("W2", refs=["W9", "W2"])]
    assert graph.citation_edges(papers) == [{"source": "W1", "target": "W2", "type": "cites"}]
    assert graph.shared_references(papers) == ["W9"]


def test_concepts_must_connect_two_papers():
    nodes, edges = graph.concept_layer([paper("W1", keywords=["Sleep", "Rats"]), paper("W2", keywords=["sleep"])])
    assert [n["label"] for n in nodes] == ["sleep"] and len(edges) == 2


def test_graph_survives_failure_of_a_later_stage(monkeypatch):
    calls = []

    async def by_ids(ids):
        calls.append(ids)
        if len(calls) > 1:
            raise openalex.SourceError("budget used up")
        return [paper("W1", refs=["W9"]), paper("W2", refs=["W9"])]

    async def no_llm(_papers):
        return None
    monkeypatch.setattr(openalex, "by_ids", by_ids)
    monkeypatch.setattr(extract, "from_llm", no_llm)

    async def collect():
        return [s async for s in graph.stream(["W1", "W2"])]
    steps = asyncio.run(collect())
    assert [s["stage"] for s in steps] == ["papers", "concepts", "citations"]
    assert steps[2]["message"] == "budget used up"


def test_search_falls_back_when_semantic_index_is_paused(monkeypatch):
    async def paused(*_a, **_k):
        raise openalex.SemanticUnavailable("paused")

    async def keyword(expression, **_k):
        return [paper("W1", "Sleep and memory", "Sleep loss harms memory in students.", keywords=["sleep loss"])]

    async def no_llm(*_a, **_k):
        return None
    monkeypatch.setattr(arxiv, "search", no_llm)
    monkeypatch.setattr(openalex, "arxiv_search", keyword)
    monkeypatch.setattr(openalex, "semantic_search", paused)
    monkeypatch.setattr(openalex, "keyword_search", keyword)
    monkeypatch.setattr(llm, "ask_json", no_llm)
    result = asyncio.run(search.search("why do I forget after no sleep"))
    assert result["semantic_index"] is False and result["papers"][0]["matched_by"] == "words"


def test_split_sentences_keeps_decimals_together():
    text = "The mean rose by 2.5 points overall. Later the effect was gone completely."
    assert len(split_sentences(text)) == 2
