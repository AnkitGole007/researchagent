"""Research Agent — FastAPI backend.

Serves the built React frontend (frontend/dist, once built) and the streaming
search API, backed directly by backend/pipeline_core.py's real LanceDB
pipeline — no mock fallback (unlike the reference repo's prototype-phase
main.py): F-02 already proved this pipeline works end-to-end against the real
corpus, so there's nothing to demo a mock in place of.

Run (dev):  uvicorn backend.main:app --reload --port 8000

SERVICE_ROLE=light runs the same image as the small summary service (launch
plan L12): no corpus, no search route, summaries read result papers that the
main service stored in Firestore.
"""
import asyncio
import json
import logging
import os
import pathlib
import threading
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import limits
from . import pipeline_core as pc
from . import summaries
from .keys import key_problem
from .models import PassRequest, SearchRequest, SummaryOut, SummaryRequest
from .runner import _make_llm_config, pipeline_events
from .store import get_store

app = FastAPI(title="Research Agent API", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    # CORS_ORIGINS lets the main service's page call the small summary service.
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"]
    + [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)

_SENTINEL = object()
LIGHT = os.getenv("SERVICE_ROLE") == "light"
RESULT_CACHE_ENABLED = os.getenv("RESULT_CACHE_ENABLED", "true").lower() not in ("0", "false", "no")
# Sits under Cloud Run's 300 s request timeout, so the page gets an error event instead of a dead stream.
SEARCH_DEADLINE_S = float(os.getenv("SEARCH_DEADLINE_S", "270"))


def _sse(payload) -> str:
    if hasattr(payload, "model_dump_json"):
        return f"data: {payload.model_dump_json()}\n\n"
    return f"data: {json.dumps(payload)}\n\n"


@app.on_event("startup")
def _warm_corpus() -> None:
    """Sync build_meta.json (freshness tracking) and warm the model caches in the background."""
    if LIGHT:
        return  # the small service never loads the corpus

    def _run() -> None:
        pc.download_corpus_artifacts()
        pc.warm_models()
    threading.Thread(target=_run, daemon=True).start()


@app.get("/api/warm")
def warm():
    """Return once the models are loaded. The page calls this on open: Cloud Run all but
    stops the CPU between requests, so the background load above stalls without one."""
    return {"ready": LIGHT or pc.warm_models()}


# Every page view asks for health, and each answer reads the storage bucket. One a minute is enough.
HEALTH_TTL_S = 60
_health: dict = {"until": 0.0, "body": None}


@app.get("/api/health")
def health():
    if LIGHT:
        return {"status": "ok", "role": "light"}
    if time.monotonic() < _health["until"]:
        return _health["body"]
    if pc.get_lancedb_table() is None:
        return JSONResponse({"status": "unavailable", "corpus_ready": False}, status_code=503)
    meta = pc.read_build_meta()
    from data_pipeline.schema import use_v2
    if not meta and use_v2():  # the table opened earlier, but cannot be read now
        return JSONResponse({"status": "unavailable", "corpus_ready": False}, status_code=503)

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

    body = {
        "status": "ok",
        "corpus_ready": True,
        "built_at": built_at,
        "corpus_size": meta.get("corpus_size"),
        "embedded_count": meta.get("embedded_count"),
        "days_stale": round(days_stale, 1) if days_stale is not None else None,
    }
    _health.update(body=body, until=time.monotonic() + HEALTH_TTL_S)
    return body


def _client_ip(request: Request) -> str:
    """Rightmost X-Forwarded-For entry: the one Google's front end appends.
    The leftmost is whatever the client wrote (launch plan guard "Client IP")."""
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "unknown")


def _require_pass(request: Request, ip: str) -> None:
    if not limits.pass_ok(request.headers.get("x-human-pass"), ip):
        raise HTTPException(403, "Please complete the human check, then try again.")


@app.get("/api/config")
def config():
    """Runtime settings for the page, so one built frontend serves every deploy."""
    site_key = os.getenv("TURNSTILE_SITE_KEY", "").strip() if limits.turnstile_enabled() else ""
    if limits.turnstile_enabled() and not site_key:
        # Every search would be refused and the page could offer no check.
        logging.error("[turnstile] TURNSTILE_SECRET_KEY is set, TURNSTILE_SITE_KEY is missing")
        raise HTTPException(503, "The human check is not set up on this server.")
    return {
        "turnstile_site_key": site_key,
        "summary_url": os.getenv("SUMMARY_URL", ""),
    }


@app.post("/api/pass")
def human_pass(req: PassRequest, request: Request):
    """Trade a Turnstile token for an hour-long signed pass (backend/limits.py)."""
    if not limits.turnstile_enabled():
        return {"pass": None}
    value = limits.issue_pass(req.token, _client_ip(request))
    if value is None:
        raise HTTPException(403, "Human check failed. Please try again.")
    return {"pass": value}


def _store_result(key, done: dict) -> None:
    summaries.remember_papers(done.get("papers") or [])
    if key:
        try:
            # Rules ranking means the free models were busy, degraded that a search model was
            # missing. Keep both for a short time only.
            ttl = 600 if done.get("ranked_by") == "rules" or done.get("degraded") else limits.RESULT_CACHE_TTL_S
            get_store().put("results", key, done, ttl)
        except Exception as e:  # noqa: BLE001 - a missed cache write only costs a rerun
            logging.error("[cache] result write failed: %s", e)


def _cached_result(key):
    try:
        return get_store().get("results", key)
    except Exception:  # noqa: BLE001 - treat a store error as a miss
        return None


@app.post("/api/search")
async def search(req: SearchRequest, request: Request):
    if LIGHT:
        raise HTTPException(404, "Search runs on the main service.")
    started = time.monotonic()
    ip = _client_ip(request)
    _require_pass(request, ip)
    key = limits.result_key(req) if RESULT_CACHE_ENABLED else None
    cached = await asyncio.to_thread(_cached_result, key) if key else None
    if cached is None:
        # Cached results stay available past every limit: they cost no LLM
        # call and no CrossEncoder run (launch plan guard "Rate and spend limits").
        cfg = _make_llm_config(req)
        refusal = await asyncio.to_thread(limits.search_refusal, ip, lambda: key_problem(cfg.provider, cfg.api_key))
        if refusal:
            raise HTTPException(429, refusal)

    async def event_stream():
        if cached is not None:
            yield _sse({**cached, "from_cache": True})
            return
        gen = pipeline_events(req)
        try:
            while True:
                # Advance the synchronous pipeline one event at a time in a worker
                # thread so heavy model inference never blocks the event loop.
                task = asyncio.create_task(asyncio.to_thread(next, gen, _SENTINEL))
                # Read a late exception so an abandoned step does not log "never retrieved".
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
                remaining = max(0.0, started + SEARCH_DEADLINE_S - time.monotonic())
                # wait, not wait_for: a TimeoutError from inside the pipeline is not the deadline.
                finished, _ = await asyncio.wait({task}, timeout=remaining)
                if not finished:
                    # The worker thread cannot be killed; it runs on until its step returns.
                    yield _sse({"type": "error", "message": "This search took too long and was stopped. Please try again."})
                    return
                ev = task.result()
                if ev is _SENTINEL:
                    break
                if ev.get("type") == "done":
                    await asyncio.to_thread(_store_result, key, ev)
                yield _sse(ev)
        except Exception:  # noqa: BLE001 - details go to the log, never to the page
            logging.exception("[search] pipeline failed")
            yield _sse({"type": "error", "message": "Something went wrong during this search. Please try again."})

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/summary", response_model=SummaryOut)
def summary(req: SummaryRequest, request: Request):
    """On-demand summary for one paper (launch plan L4). Plain def, so FastAPI
    runs it in its thread pool and the LLM call never blocks the event loop."""
    ip = _client_ip(request)
    _require_pass(request, ip)
    if not limits.summary_allowed(ip):
        raise HTTPException(429, f"Summary limit reached ({limits.SUMMARIES_PER_IP_HOUR} an hour). Try again later.")
    paper = summaries.find_paper(req.arxiv_id)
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
