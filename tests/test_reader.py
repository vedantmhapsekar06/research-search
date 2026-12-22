"""Reading full papers: fetching safely, extracting text, choosing passages and citing pages."""
import asyncio

import httpx
import numpy as np
import pytest

from backend import assistant, openalex, reader
from test_core import paper
from test_modules import fact, facts, reply

FETCH_PDF = reader.fetch_pdf  # the real one; conftest replaces it for every test
TITLE = "Sleep and recall"
FILLER = "Participants completed the recall task in a quiet room on two separate mornings."


def pdf(pages):
    """A small real PDF. Each page is a list of lines."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Count {len(pages)} /Kids [{' '.join(f'{4 + 2 * i} 0 R' for i in range(len(pages)))}] >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for i, lines in enumerate(pages):
        body = "BT /F1 10 Tf 40 800 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines) + " ET"
        objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 850] /Contents {5 + 2 * i} 0 R "
                    "/Resources << /Font << /F1 3 0 R >> >> >>", f"<< /Length {len(body)} >>\nstream\n{body}\nendstream"]
    out, offsets = "%PDF-1.4\n", []
    for n, o in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{o}\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010} 00000 n \n" for o in offsets)
    return (out + f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF").encode()


PAPER = pdf([[TITLE, *[FILLER] * 12],
             ["We recruited 212 nurses from four hospitals in Leeds.", *[FILLER] * 12],
             ["Our main limitation was self reported sleep.", "References", "Smith 2001 Unrelated cited work"],
             ["Jones 2002 More cited work"]])


def test_pages_stop_at_the_reference_list():
    pages = reader.pages_of(PAPER)
    assert len(pages) == 3 and "212 nurses" in pages[1]
    assert "limitation" in pages[2] and "Smith" not in " ".join(pages)
    assert reader.is_paper(pages, TITLE)
    assert not reader.is_paper(pages, "Quantum gravity in curved spacetime")
    assert not reader.is_paper(["Sleep and recall"], TITLE)  # a cover sheet or scan


def test_words_split_across_lines_are_joined():
    assert reader.tidy("let \ud835\udc65 be \ud835").startswith("let x be ")
    reader.tidy("\ud835").encode()
    assert reader.tidy("a signifi-\ncant  \ufb01nding") == "a significant finding"


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/x", "http://127.0.0.1/x", "http://localhost/x", "http://10.0.0.5/x",
                                 "http://169.254.169.254/latest", "http://[::1]/", "file:///etc/passwd", "ftp://8.8.8.8/x",
                                 "http://8.8.8.8:22/", "not a url"])
def test_private_addresses_are_refused(url):
    assert not asyncio.run(reader.public(url))


def fetch(monkeypatch, handler, url="https://8.8.8.8/start"):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await FETCH_PDF(http, url)
    return asyncio.run(run())


def test_a_redirect_to_a_private_address_is_not_followed(monkeypatch):
    asked = []

    def handler(request):
        asked.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
    assert fetch(monkeypatch, handler) is None
    assert asked == ["https://8.8.8.8/start"]


def test_the_pdf_named_by_a_landing_page_is_found(monkeypatch):
    def handler(request):
        if request.url.path == "/file.pdf":
            return httpx.Response(200, content=PAPER)
        return httpx.Response(200, text='<meta name="citation_pdf_url" content="/file.pdf">')
    assert fetch(monkeypatch, handler) == (PAPER, "https://8.8.8.8/file.pdf")
    assert fetch(monkeypatch, lambda r: httpx.Response(403)) is None
    monkeypatch.setattr(reader, "MAX_BYTES", 100)
    assert fetch(monkeypatch, lambda r: httpx.Response(200, content=PAPER)) is None


@pytest.fixture
def readable(monkeypatch):
    """W1 has a full text; every other paper has a link that is refused. Embeddings are word overlap."""
    downloads = []

    async def links(ids):
        return {i: [f"https://example.org/{i}.pdf"] for i in ids}

    async def get(_http, url):
        downloads.append(url)
        return (PAPER, url) if "W1" in url else None

    def vector(text):
        v = np.zeros(64)
        for w in reader.tokenize(text):
            v[sum(map(ord, w)) % 64] += 1
        return v / (np.linalg.norm(v) or 1)
    monkeypatch.setattr(openalex, "full_text_links", links)
    monkeypatch.setattr(reader, "fetch_pdf", get)
    monkeypatch.setattr(reader, "embed_passages", lambda texts: np.array([vector(t) for t in texts]))
    monkeypatch.setattr(reader, "embed_query", vector)
    return downloads


def test_reading_is_shared_remembered_and_honest(readable):
    papers = [paper("W1", TITLE), paper("W2", "Naps")]

    async def twice():
        return await asyncio.gather(reader.read(papers), reader.read(papers))
    first, second = asyncio.run(twice())
    assert first == second and len(readable) == 2
    assert (first["W1"]["read"], first["W1"]["pages"]) == ("full", 3)
    assert (first["W2"]["read"], first["W2"]["reason"]) == ("abstract", "blocked")
    asyncio.run(reader.read(papers))
    assert len(readable) == 2 and not reader._reading


def test_a_slow_site_is_tried_again_sooner_than_a_refusal(monkeypatch):
    kept = {}

    async def slow(_http, url):
        if "slow" in url:
            raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(reader, "fetch_pdf", slow)
    monkeypatch.setattr(reader.store, "put", lambda key, value, days: kept.update({key[-2:]: days}))
    asyncio.run(reader._read(paper("W1"), ["https://slow.org/a"]))
    asyncio.run(reader._read(paper("W2"), ["https://refuses.org/a"]))
    assert kept["W1"] < 0.01 and kept["W2"] == 1


def test_answers_use_the_full_text_and_give_its_page(readable, monkeypatch):
    papers = [paper("W1", TITLE, "We studied sleep in nurses and their recall."), paper("W2", "Naps", "Naps help students remember.")]
    claim = lambda text, n, quote: {"text": text, "sources": [{"paper": n, "quote": quote}]}
    seen = reply(monkeypatch, {"claims": [
        claim("212 nurses took part.", 1, "We recruited 212 nurses from four hospitals"),
        claim("It was about sleep.", 1, "We studied sleep in nurses"),
        claim("Naps used 212 nurses.", 2, "We recruited 212 nurses from four hospitals"),  # wrong paper
        claim("Invented.", 1, "Ninety doctors were interviewed at home")]})
    result = asyncio.run(assistant.answer(papers, "How many nurses were recruited?"))
    assert [c["text"] for c in result["claims"]] == ["212 nurses took part.", "It was about sleep."]
    assert [c["citations"][0]["page"] for c in result["claims"]] == [2, None]
    assert [s["read"] for s in result["sources"]] == ["full", "abstract"]
    assert "(page 2)" in seen[0][1] and "abstract only" in seen[0][1]


def test_passages_fit_the_budget_and_cover_every_paper(readable):
    papers = [paper(f"W{i}", TITLE, "word " * 500) for i in range(8)]
    pages = [f"page {n} " + FILLER * 30 for n in range(20)]
    readings = {p["id"]: {"read": "full", "passages": reader.passages_of(pages)} for p in papers}
    chosen = reader.choose(papers, readings, ["recall task"])
    assert set(chosen) == set(readings)
    assert len(assistant.excerpt(papers, readings, chosen)) < reader.TEXT_BUDGET + 1500


def test_comparison_uses_the_full_text(readable, monkeypatch):
    papers = [paper("W1", TITLE, "We studied sleep in nurses and their recall."), paper("W2", "Naps", "Naps help students remember more words.")]
    nurses = fact("212 nurses.", "We recruited 212 nurses from four hospitals")
    reply(monkeypatch, {"facts": [facts(datasets=nurses, variables=[{"name": "hospitals", "role": "other"}]), facts(datasets=nurses)],
                        "similarities": [], "differences": []})
    one, two = asyncio.run(assistant.compare(papers))["papers"]
    assert (one["read"], one["datasets"]["page"]) == ("full", 2)
    assert [v["name"] for v in one["variables"]] == ["hospitals"]
    assert (two["read"], two["datasets"]) == ("abstract", None)  # quoted from the other paper


def test_covering_picks_a_passage_for_each_need(readable):
    pages = ["Results showed recall fell sharply. " * 4, "Nurses were recruited from hospitals. " * 4] + [FILLER * 3] * 20
    readings = {"W1": {"read": "full", "passages": reader.passages_of(pages)}}
    chosen = reader.choose([paper("W1", TITLE)], readings, ["results recall fell", "nurses recruited hospitals"], budget=600, cover=True)
    assert [x["page"] for x in chosen["W1"]] == [1, 2]
