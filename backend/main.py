"""Research Agent — FastAPI backend.

Serves the built React frontend (frontend/dist, once built) and the streaming
search API, backed directly by backend/pipeline_core.py's real LanceDB
pipeline — no mock fallback (unlike the reference repo's prototype-phase
main.py): F-02 already proved this pipeline works end-to-end against the real
corpus, so there's nothing to demo a mock in place of.

Run (dev):  uvicorn backend.main:app --reload --port 8000
"""
import asyncio
import json
import pathlib
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline_core as pc
from . import summaries
from .models import SearchRequest, Stage, SummaryOut, SummaryRequest
from .runner import STAGE_NAMES, _make_llm_config, pipeline_events

app = FastAPI(title="Research Agent API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_SENTINEL = object()


def _sse(payload) -> str:
    if hasattr(payload, "model_dump_json"):
        return f"data: {payload.model_dump_json()}\n\n"
    return f"data: {json.dumps(payload)}\n\n"


@app.on_event("startup")
def _warm_corpus() -> None:
    """Sync build_meta.json (freshness tracking) and warm the model caches in the background."""
    import threading
    threading.Thread(target=pc.download_corpus_artifacts, daemon=True).start()


@app.get("/api/health")
def health():
    table = pc.get_lancedb_table()
    meta = pc.read_build_meta()

    # F12: table-is-connected used to be the whole health check, so a corpus
    # that stopped updating 18 days ago still reported "ok" with no way to
    # tell from the outside -- a user searching a recent date range just saw
    # an empty result set that looked like a relevance failure.
    built_at = meta.get("built_at")
    days_stale = None
    if built_at:
        try:
            built_dt = datetime.fromisoformat(built_at.replace("Z", "+00:00"))
            days_stale = (datetime.now(timezone.utc) - built_dt).total_seconds() / 86400
        except ValueError:
            pass

    return {
        "status": "ok",
        "corpus_ready": table is not None,
        "built_at": built_at,
        "corpus_size": meta.get("corpus_size"),
        "embedded_count": meta.get("embedded_count"),
        "days_stale": round(days_stale, 1) if days_stale is not None else None,
    }


@app.get("/api/stages", response_model=list[Stage])
def stages():
    return [Stage(n=str(i + 1), name=name) for i, name in enumerate(STAGE_NAMES)]


@app.post("/api/search")
async def search(req: SearchRequest):
    async def event_stream():
        gen = pipeline_events(req)
        try:
            while True:
                # Advance the synchronous pipeline one event at a time in a worker
                # thread so heavy model inference never blocks the event loop.
                ev = await asyncio.to_thread(next, gen, _SENTINEL)
                if ev is _SENTINEL:
                    break
                yield _sse(ev)
        except Exception as exc:
            yield _sse({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _client_ip(request: Request) -> str:
    """Rightmost X-Forwarded-For entry: the one Google's front end appends.
    The leftmost is whatever the client wrote (launch plan guard "Client IP")."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "unknown")


@app.post("/api/summary", response_model=SummaryOut)
def summary(req: SummaryRequest, request: Request):
    """On-demand summary for one paper (launch plan L4). Plain def, so FastAPI
    runs it in its thread pool and the LLM call never blocks the event loop."""
    if not summaries.allow(_client_ip(request)):
        raise HTTPException(429, f"Summary limit reached ({summaries.PER_IP_PER_HOUR} an hour). Try again later.")
    paper = pc.get_paper(req.arxiv_id)
    if paper is None:
        raise HTTPException(404, "Unknown paper id.")
    user_cfg = _make_llm_config(req) if req.provider != "basic" else None
    text, model, cached = summaries.summarize(paper, user_cfg)
    return SummaryOut(arxiv_id=req.arxiv_id, summary=text, model=model, cached=cached)


# ---- Static frontend (production) ----
_DIST = pathlib.Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def _root_placeholder():
        return JSONResponse({"status": "backend up", "frontend": "not built — run the Vite dev server"})
