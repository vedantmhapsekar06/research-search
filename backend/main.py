"""HTTP API and static frontend: `uvicorn backend.main:app`."""
import json
import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import graph, llm, openalex, study
from .config import BENCHMARK_FILE, FRONTEND_DIST
from .ranking import embed_query
from .search import explain, search

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    def warm():  # load the model early so the first search is not the slow one
        try:
            embed_query("warm up")
        except Exception:
            log.exception("Could not load the embedding model")
    threading.Thread(target=warm, daemon=True).start()
    yield


app = FastAPI(title="Research Search", lifespan=lifespan)


@app.exception_handler(openalex.SourceError)
async def source_error(_request: Request, exc: openalex.SourceError):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.exception_handler(study.StudyError)
async def study_error(_request: Request, exc: study.StudyError):
    return JSONResponse({"detail": str(exc)}, status_code=409)


PaperId = Annotated[str, Field(pattern=r"^W\d+$")]


@app.get("/api/status")
def status():
    return {"llm": llm.enabled()}


@app.get("/api/search")
async def search_papers(q: Annotated[str, Query(min_length=3, max_length=500)],
                        year_from: Annotated[int | None, Query(ge=1800, le=2100)] = None,
                        open_only: bool = False):
    return await search(q, year_from, open_only)


@app.get("/api/graph/stream")
async def graph_stream(ids: Annotated[str, Query(pattern=r"^W\d+(,W\d+)*$", max_length=2000)]):
    async def events():
        try:
            async for step in graph.stream(ids.split(",")):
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
async def graph_expand(paper_id: PaperId):
    return await graph.expand(paper_id)


@app.get("/api/explain/{paper_id}")
async def explain_paper(paper_id: PaperId):
    papers = await openalex.by_ids([paper_id])
    if not papers or not papers[0]["abstract"]:
        raise HTTPException(404, "This paper has no abstract to explain.")
    result = await explain(papers[0])
    if result is None:
        raise HTTPException(503, "The explanation service is busy. Try again in a minute."
                            if llm.enabled() else "Add a GROQ_API_KEY to .env to turn on explanations.")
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


@app.post("/api/study/start")
def study_start():
    return study.start()


@app.post("/api/study/begin")
def study_begin(body: TaskRef):
    study.begin(body.session_id, body.position)
    return {"ok": True}


@app.post("/api/study/search")
def study_search(body: StudyQuery):
    return study.search(body.session_id, body.position, body.query)


@app.post("/api/study/opened")
def study_opened(body: TaskRef):
    study.opened(body.session_id, body.position)
    return {"ok": True}


@app.post("/api/study/answer")
def study_answer(body: StudyAnswer):
    study.answer(body.session_id, body.position, body.doc_id)
    return {"ok": True}


@app.post("/api/study/finish")
def study_finish(body: StudyFinish):
    study.finish(body.session_id, body.sus, body.preferred)
    return {"ok": True}


@app.get("/api/study/results")
def study_results():
    return study.results()


@app.get("/api/study/export.csv", response_class=PlainTextResponse)
def study_export():
    return PlainTextResponse(study.export_csv(), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=study-results.csv"})


if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
