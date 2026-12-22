"""HTTP API and static frontend: `uvicorn backend.main:app`."""
import asyncio
import json
import logging
import re
import secrets
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Cookie, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import assistant, dashboard, graph, llm, openalex, reader, sources, study
from .config import BENCHMARK_FILE, FRONTEND_DIST, STUDY_ENABLED
from .guard import Guard
from .ranking import embed_query
from .search import explain, match_for, search
from .store import store

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    def warm():  # load the model early so the first search is not the slow one
        try:
            embed_query("warm up")
        except Exception:
            log.exception("Could not load the embedding model")
        else:
            app.state.ready = True
    threading.Thread(target=warm, daemon=True).start()

    async def tidy():
        while True:
            try:
                await asyncio.to_thread(store.tidy)
            except Exception:
                log.exception("Could not tidy the database")
            await asyncio.sleep(6 * 3600)
    tidying = asyncio.create_task(tidy())
    yield
    tidying.cancel()


app = FastAPI(title="Research Search", lifespan=lifespan)
app.state.ready = False
app.add_middleware(Guard)


@app.exception_handler(Exception)
async def unexpected(_request: Request, _exc: Exception):
    """Details go to the server log; the reader gets a plain sentence."""
    return JSONResponse({"detail": "Something went wrong on the server. Try again."}, status_code=500)


@app.exception_handler(openalex.SourceError)
async def source_error(_request: Request, exc: openalex.SourceError):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(study.StudyError)
async def study_error(_request: Request, exc: study.StudyError):
    return JSONResponse({"detail": str(exc)}, status_code=409)


WorkId = Annotated[str, Field(pattern=r"^W\d+$")]
PaperId = Annotated[str, Field(pattern=r"^(W\d+|A[\w.-]{1,40})$")]


@app.get("/api/health")
def health():
    """For a host's health check: whether the database answers, and whether the search model has loaded."""
    store.query("SELECT 1")
    return {"ok": True, "model_ready": app.state.ready}


@app.get("/api/status")
def status():
    return {"llm": llm.enabled()}


VISITOR = "research_search_visitor"


def known_visitor(cookie: Annotated[str | None, Cookie(alias=VISITOR)] = None):
    """The visitor's random id, or None. A damaged cookie means a new visitor, not an error."""
    return cookie if cookie and re.fullmatch(r"[\w-]{20,60}", cookie) else None


Visitor = Annotated[str | None, Depends(known_visitor)]


# Ranking uses every processor core, so searches past a few at once only slow each other down.
AT_ONCE, QUEUE_SECONDS = 3, 40
searching = asyncio.Semaphore(AT_ONCE)


@app.get("/api/search")
async def search_papers(request: Request, response: Response, visitor: Visitor,
                        q: Annotated[str, Query(min_length=3, max_length=500)],
                        year_from: Annotated[int | None, Query(ge=1800, le=2100)] = None,
                        year_to: Annotated[int | None, Query(ge=1800, le=2100)] = None,
                        open_only: bool = False,
                        kind: Literal["article", "review", "preprint", "book-chapter"] | None = None,
                        min_citations: Annotated[int, Query(ge=0, le=1_000_000)] = 0):
    if year_from and year_to and year_from > year_to:
        raise HTTPException(422, "The start year is after the end year.")
    try:
        await asyncio.wait_for(searching.acquire(), QUEUE_SECONDS)
    except TimeoutError:
        raise HTTPException(503, "Many people are searching right now. Try again in a minute.") from None
    try:
        result = await search(q, year_from, open_only, year_to=year_to, kind=kind, min_citations=min_citations)
    finally:
        searching.release()
    if not visitor:
        visitor = secrets.token_urlsafe(24)
        response.set_cookie(VISITOR, visitor, max_age=dashboard.KEEP_DAYS * 86400, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https")
    dashboard.remember(visitor, result["question"], {
        "year_from": year_from, "year_to": year_to, "open_only": open_only, "kind": kind,
        "min_citations": min_citations}, result["papers"])
    return result


@app.get("/api/dashboard")
def dashboard_page(visitor: Visitor):
    return {"recent": dashboard.recent(visitor) if visitor else []}


@app.delete("/api/dashboard/recent")
def clear_recent(visitor: Visitor):
    return {"deleted": dashboard.forget(visitor) if visitor else 0}


async def chosen(ids):
    try:
        return await sources.chosen(ids)
    except LookupError as exc:
        raise HTTPException(404, f"These papers could not be found: {exc}") from exc


@app.get("/api/papers/{paper_id}")
async def paper_details(paper_id: PaperId, q: Annotated[str | None, Query(max_length=500)] = None):
    """Everything known about one paper. With q, also its rank and confidence in the search for q."""
    paper = (await chosen([paper_id]))[0]
    details = {k: v for k, v in paper.items() if k not in ("references", "people")}
    return {**details, "authors": [a["name"] for a in paper["people"]], "reference_count": len(paper["references"]),
            "citations": None if paper_id.startswith("A") else paper["citations"],
            **(match_for(q, paper_id) if q else {"rank": None, "confidence": None})}


class Compare(BaseModel):
    ids: list[PaperId] = Field(min_length=2, max_length=5)


class Turn(BaseModel):
    question: str = Field(max_length=500)
    answer: str = Field(max_length=4000)


class Ask(BaseModel):
    ids: list[PaperId] = Field(min_length=1, max_length=8)
    question: str = Field(min_length=3, max_length=500)
    history: list[Turn] = Field(default=[], max_length=10)


async def readable(ids):
    papers = [p for p in await chosen(ids) if p["abstract"]]
    if not papers:
        raise HTTPException(404, "None of these papers has an abstract to read.")
    return papers


AI_SECONDS = 85  # hosts commonly cut a request off at 100


async def in_time(work):
    """The result, or None when it takes too long. Finished parts are cached, so a second try carries on."""
    try:
        return await asyncio.wait_for(work, AI_SECONDS)
    except TimeoutError:
        return None


def or_unavailable(result):
    if result is None:
        raise HTTPException(503, "The AI service is busy. Try again in a minute."
                            if llm.enabled() else "AI answers are not set up on this server.")
    return result


@app.post("/api/compare")
async def compare_papers(body: Compare):
    papers = await readable(body.ids)
    if len(papers) < 2:
        raise HTTPException(422, "Choose at least two different papers that have abstracts.")
    return or_unavailable(await in_time(assistant.compare(papers)))


class Read(BaseModel):
    ids: list[PaperId] = Field(min_length=1, max_length=8)


@app.post("/api/papers/read")
async def read_papers(body: Read):
    """Fetch the full text of the chosen papers ahead of the first question, and report what was readable."""
    readings = await reader.read(await chosen(body.ids))
    return [{"paper_id": i, "read": r["read"], "reason": r.get("reason"), "pages": r["pages"], "pdf": r["pdf"]}
            for i, r in readings.items()]


@app.post("/api/assistant")
async def ask_assistant(body: Ask):
    papers = await readable(body.ids)
    history = [t.model_dump() for t in body.history]
    return or_unavailable(await in_time(assistant.answer(papers, body.question, history)))


PaperIds = Annotated[str, Query(pattern=r"^(W\d+|A[\w.-]+)(,(W\d+|A[\w.-]+))*$", max_length=2000)]


@app.get("/api/graph/variables")
async def graph_variables(ids: PaperIds):
    return await graph.variables(ids.split(","))


@app.get("/api/graph/stream")
async def graph_stream(ids: PaperIds, authors: bool = False):
    async def events():
        try:
            async for step in graph.stream(ids.split(","), authors):
                yield f"data: {json.dumps(step)}\n\n"
        except openalex.SourceError as exc:
            yield f"data: {json.dumps({'stage': 'error', 'message': str(exc), 'nodes': [], 'edges': []})}\n\n"
        except Exception:
            log.exception("Graph failed")
            yield f"data: {json.dumps({'stage': 'error', 'message': 'The map could not be built.', 'nodes': [], 'edges': []})}\n\n"
        yield 'data: {"stage": "done", "message": "", "nodes": [], "edges": []}\n\n'
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/graph/expand/{paper_id}")
async def graph_expand(paper_id: WorkId):
    return await graph.expand(paper_id)


@app.get("/api/explain/{paper_id}")
async def explain_paper(paper_id: PaperId):
    papers = await sources.by_ids([paper_id])
    if not papers or not papers[0]["abstract"]:
        raise HTTPException(404, "This paper has no abstract to explain.")
    result = await explain(papers[0])
    if result is None:
        raise HTTPException(503, "The explanation service is busy. Try again in a minute."
                            if llm.enabled() else "AI answers are not set up on this server.")
    return result


@app.get("/api/benchmark")
def benchmark():
    if not BENCHMARK_FILE.exists():
        raise HTTPException(404, "Run: python -m evaluation.benchmark")
    return json.loads(BENCHMARK_FILE.read_text(encoding="utf-8"))


class TaskRef(BaseModel):
    session_id: str = Field(max_length=40)
    position: int = Field(ge=0, lt=len(study.TASKS))


class StudyQuery(TaskRef):
    query: str = Field(min_length=1, max_length=300)


class StudyAnswer(TaskRef):
    doc_id: str | None = Field(default=None, max_length=40)


class StudyFinish(BaseModel):
    session_id: str = Field(max_length=40)
    sus: list[Annotated[int, Field(ge=1, le=5)]] = Field(min_length=study.SUS_ITEMS, max_length=study.SUS_ITEMS)
    preferred: Literal["A", "B", "none"]


def study_running():
    if not STUDY_ENABLED:
        raise HTTPException(404, "Not Found")


study_api = APIRouter(prefix="/api/study", dependencies=[Depends(study_running)])


@study_api.post("/start")
def study_start():
    return study.start()


@study_api.post("/begin")
def study_begin(body: TaskRef):
    study.begin(body.session_id, body.position)
    return {"ok": True}


@study_api.post("/search")
def study_search(body: StudyQuery):
    return study.search(body.session_id, body.position, body.query)


@study_api.post("/opened")
def study_opened(body: TaskRef):
    study.opened(body.session_id, body.position)
    return {"ok": True}


@study_api.post("/answer")
def study_answer(body: StudyAnswer):
    study.answer(body.session_id, body.position, body.doc_id)
    return {"ok": True}


@study_api.post("/finish")
def study_finish(body: StudyFinish):
    study.finish(body.session_id, body.sus, body.preferred)
    return {"ok": True}


@study_api.get("/results")
def study_results():
    return study.results()


@study_api.get("/export.csv", response_class=PlainTextResponse)
def study_export():
    return PlainTextResponse(study.export_csv(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=study-results.csv"})


app.include_router(study_api)

if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
