"""
Pipeline orchestrator: runs backend/pipeline_core.py and yields SSE events.

`pipeline_events(req)` is a SYNCHRONOUS generator yielding plain dicts with
type "stage", "done" or "error". backend/main.py drives it one step
at a time inside a worker thread, so each heavy stage runs off the event loop
while progress streams to the browser — same pattern as the reference repo's
runner.py, but the actual pipeline calls and stage shape are re-derived from
*this* repo's app.py (Query Intelligence -> LanceDB hybrid RRF -> SPECTER2 ->
CrossEncoder -> classify -> highlights -> Moneyball), not copied
from the reference's stale SQLite/BM25 version (see docs/PLAN.md's F-01..F-06
"Critical mismatch" note).

select_embedding_candidates (Stage 0-4) runs as ONE call with an internal
`emit(msg, level)` callback rather than separate top-level calls, so getting
live per-stage SSE progress out of it needs a producer-thread + queue bridge
(`_stream_call`) instead of just yielding between calls like the other steps.

Stage mapping (to the frontend's 7-step loader — see frontend/src/App.jsx STEPS):
  0 Fetch & Filter     -> LanceDB date fetch + NOT-term filter
  1 Hybrid Retrieval   -> QIL (Stage 0) + LanceDB FTS+vector RRF (Stage 1)
  2 Semantic Rerank    -> SPECTER2 / MiniLM fallback (Stage 2)
  3 Precision Rerank   -> CrossEncoder (Stage 3)
  4 Classify           -> scibert_classify_papers (CrossEncoder threshold / heuristic fallback)
  5 Impact Score       -> one batched LLM ranking call + Moneyball, or heuristic (launch plan L2)
Summaries are not a search stage: backend/summaries.py makes one when a user
opens a paper (launch plan L4).
"""
import hashlib
import logging
import queue
import threading
import time
from typing import Any, Dict, Generator, List, Optional, Tuple

from . import pipeline_core as pc
from .models import CriterionOut, PaperOut, QueryUnderstanding

# Readings of earlier searches, so the same text with other settings costs no second LLM call:
# {key: (expires, StructuredQuery)}. They hold the search text, so they go after 24 hours like the
# results, and a search with the user's own key leaves none (the page's privacy text says both).
# The daily search limit keeps it small.
_QIL_CACHE: Dict[str, Tuple[float, Any]] = {}
QIL_CACHE_TTL_S = 24 * 3600

_STAGE_MARKERS: Tuple[Tuple[str, int], ...] = (
    ("Cross-Encoder", 3),
    ("Stage 3", 3),
    ("MiniLM Stage 2", 2),
    ("SPECTER2", 2),
    ("Stage 2", 2),
    ("RRF Stage 1", 1),
    ("LanceDB unavailable", 1),
    ("Stage 1", 1),
    ("Stage 0", 1),
)


def _classify_stage_message(msg: str) -> int:
    for marker, idx in _STAGE_MARKERS:
        if marker in msg:
            return idx
    return 1  # default bucket: the generic "Starting hybrid search..." opener


def _stream_call(fn, *args, **kwargs) -> Generator[Tuple[str, Any, Optional[str]], None, None]:
    """
    Run fn(*args, emit=<queue-pushing callback>, **kwargs) in a background
    thread, yielding ("msg", text, level) for each emit() call as it happens,
    then finally ("result", return_value, None). Re-raises fn's exception (if
    any) in the caller's thread after the worker finishes.
    """
    q: "queue.Queue" = queue.Queue()
    outcome: Dict[str, Any] = {}

    def _emit(msg: str, level: str = "write") -> None:
        q.put(("msg", msg, level))

    def _worker() -> None:
        try:
            outcome["value"] = fn(*args, emit=_emit, **kwargs)
        except Exception as exc:  # noqa: BLE001 - re-raised in the caller below
            outcome["error"] = exc
        finally:
            q.put(("__done__", None, None))

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        kind, msg, level = q.get()
        if kind == "__done__":
            break
        yield (kind, msg, level)

    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    yield ("result", outcome.get("value"), None)


def _provider_to_internal(provider: str) -> str:
    return "free_local" if provider == "basic" else provider


# Default base URL per provider. openrouter/ollama_local/ollama_cloud all speak
# the OpenAI-compatible chat-completions API, so call_llm() routes them through
# the same "openai" client branch as openai itself -- only the base_url differs.
_PROVIDER_API_BASE = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "ollama_local": "http://localhost:11434/v1",
    "ollama_cloud": "https://ollama.com/v1",
}


def _make_llm_config(req) -> pc.LLMConfig:
    provider = _provider_to_internal(req.provider)
    api_base = _PROVIDER_API_BASE.get(provider, "")
    # ollama_local needs no real key -- the OpenAI-compatible endpoint doesn't
    # validate it, but call_llm()'s "no key -> skip LLM call" guard would
    # otherwise treat this provider as unconfigured.
    api_key = (req.api_key or "").strip() or ("ollama" if provider == "ollama_local" else "")
    return pc.LLMConfig(
        api_key=api_key,
        model=req.model or "",
        api_base=api_base,
        provider=provider,
    )


def _clean_bullets(bullets) -> List[str]:
    # Moneyball explanations contain **markdown** bold; strip it for the plain
    # React rendering (emojis kept, same as the reference repo's runner).
    return [b.replace("**", "").strip() for b in (bullets or [])]


def _to_paper_out(p: "pc.Paper", rank: int) -> PaperOut:
    pred = p.predicted_citations
    too_new = pred == -1.0
    gated = pred == -2.0
    relevance = p.llm_relevance_score if p.llm_relevance_score is not None else (p.semantic_relevance or 0.0)
    relevance = max(0.0, min(1.0, float(relevance)))
    return PaperOut(
        rank=rank,
        arxiv_id=p.arxiv_id,
        title=p.title,
        authors=p.authors or [],
        venue=p.venue,
        abstract=p.abstract,
        source=p.source,
        arxiv_url=p.arxiv_url,
        pdf_url=p.pdf_url,
        # Whole number for display; ranking already used the unrounded score.
        score=(-1.0 if (too_new or gated) else float(round(pred or 0.0))),
        too_new=too_new,
        gated=gated,
        focus=(p.focus_label if p.focus_label in ("primary", "secondary", "off-topic") else "off-topic"),
        relevance=relevance,
        relevance_basis=(p.relevance_basis if p.relevance_basis == "cross_encoder" else "embedding"),
        evidence=p.matched_sentences or [],
        why=_clean_bullets(p.prediction_explanations),
        llm_utility=p.llm_utility,
    )


def _date_window_label(hf) -> Optional[str]:
    """Human-readable form of QIL's year bounds, or None when unbounded."""
    if hf.year_from and hf.year_to:
        return f"{hf.year_from}–{hf.year_to}"
    if hf.year_from:
        return f"from {hf.year_from}"
    if hf.year_to:
        return f"up to {hf.year_to}"
    return None


def _to_query_understanding(sq) -> Optional[QueryUnderstanding]:
    """Builds the "How your query was read" payload straight from what QIL
    produced — deliberately just the fields that exist (intent, search terms,
    excluded terms, quality modifier, brief-sourced hard filters, criteria),
    not a per-paper rubric. `criteria` is display-only (QIL v3 Stage 2) — papers
    aren't scored per-criterion yet, that's Stage 3. See
    docs/asta-ui-comparison-design.md §3 for why this isn't styled as one."""
    if sq is None:
        return None
    return QueryUnderstanding(
        intent=sq.intent,
        search_terms=list(sq.bm25_keywords),
        excluded_terms=list(sq.hard_filters.not_terms),
        quality_modifier=sq.quality_modifier,
        source=sq.source,
        is_research_query=sq.is_research_query,
        date_window=_date_window_label(sq.hard_filters),
        authors=list(sq.hard_filters.authors),
        venues=list(sq.hard_filters.venues),
        criteria=[
            CriterionOut(name=c.name, definition=c.definition, strength=c.strength)
            for c in sq.criteria
        ],
    )


def _log_retrieval_survival(ranked: List["pc.Paper"]) -> None:
    """
    2.9: how deep into Stage 1's ranking the papers that actually survive to
    the final results came from, and how often each retrieval_source shows up
    among them -- not user-facing, just data to size search_k (currently
    STAGE1_SEARCH_K=2000) and the FTS-only quota (STAGE2_FTS_QUOTA, a quarter of the cut) from
    real usage instead of the debate's estimate. Ops log only.
    """
    if not ranked:
        return
    bm25_ranks = [p.bm25_rank for p in ranked if p.bm25_rank is not None]
    faiss_ranks = [p.faiss_rank for p in ranked if p.faiss_rank is not None]
    sources: Dict[str, int] = {}
    for p in ranked:
        key = p.retrieval_source or "unknown"
        sources[key] = sources.get(key, 0) + 1
    logging.info(
        "[2.9] final-%d survival: max bm25_rank=%s max faiss_rank=%s sources=%s",
        len(ranked),
        max(bm25_ranks) if bm25_ranks else None,
        max(faiss_ranks) if faiss_ranks else None,
        sources,
    )


def _sort_group(group: List["pc.Paper"]) -> List["pc.Paper"]:
    """Scored (high->low citation impact) then unscored ("too new" or "gated", high->low
    relevance) — mirrors app.py's sort_group. Both sentinels (-1.0 too_new, -2.0 gated) land
    in `unscored`; a bare `== -1.0` here would silently drop every gated paper from the
    output entirely (neither list would include it) — caught before this ever shipped."""
    scored = [p for p in group if p.predicted_citations is not None and p.predicted_citations >= 0]
    unscored = [p for p in group if p.predicted_citations is not None and p.predicted_citations < 0]
    scored.sort(key=lambda p: p.predicted_citations, reverse=True)
    unscored.sort(key=lambda p: (p.llm_relevance_score or 0.0, p.semantic_relevance or 0.0), reverse=True)
    return scored + unscored


def _stage(index: int, status: str, name: str, detail: str = "") -> Dict[str, Any]:
    return {"type": "stage", "index": index, "status": status, "name": name, "detail": detail}


# The page says "no strong matches" when even the best paper scores this or less (0-10, ranking LLM).
# Measured 2026-12-27 with gpt-oss-120b only: 15 graded real queries had a best score of 7 to 9,
# 5 of 8 queries the database cannot answer had 0 to 3. Not yet measured with qwen.
WEAK_MATCH_MAX_UTILITY = 3

STAGE_NAMES = [
    "Fetch & Filter",
    "Hybrid Retrieval",
    "Semantic Rerank",
    "Precision Rerank",
    "Classify",
    "Impact Score",
]


def pipeline_events(req):
    """Synchronous generator yielding SSE event dicts. See module docstring for the stage mapping."""
    try:
        yield from _pipeline_events(req)
    except pc.CorpusUnavailable:
        logging.exception("[search] paper database not readable")
        yield {"type": "error", "message": "The paper database is not available right now. Please try again in a minute."}


def _pipeline_events(req):
    t0 = time.perf_counter()
    is_llm = req.provider in ("openai", "gemini", "groq", "anthropic", "openrouter", "ollama_local", "ollama_cloud")
    llm_config = _make_llm_config(req)

    brief = (req.query or "").strip()
    not_text = (req.exclude or "").strip()
    query_brief = pc.build_query_brief(brief, not_text)
    start_date, end_date = pc.get_date_range(req.date_range)

    # ---- Stage 0: date-range existence check (F1/2.2) ----
    # No fetch, no hydration -- a scalar-indexed count. The old version fetched
    # and hydrated up to 20,000 rows just to answer "is there anything here"
    # and to seed a pool Stage 1 no longer needs; excluding terms now happens
    # inside select_embedding_candidates' Stage 1 where-clause (2.5), not here.
    yield _stage(0, "start", STAGE_NAMES[0])
    range_count = pc.count_papers_in_range(start_date, end_date)
    if range_count == 0:
        yield {"type": "error", "message": "No papers found in the corpus for that date range."}
        return
    yield _stage(0, "done", STAGE_NAMES[0], f"{range_count:,} papers in range")

    # ---- Stage 1-3 (UI): select_embedding_candidates' internal Stage 0-4 ----
    qil_key = hashlib.md5(query_brief.strip().lower().encode()).hexdigest()
    now = time.time()
    for k, (expires, _) in list(_QIL_CACHE.items()):
        if expires <= now:
            _QIL_CACHE.pop(k, None)
    known = None if is_llm else _QIL_CACHE.get(qil_key)
    readings: Dict[str, Any] = {qil_key: known[1]} if known else {}
    current_ui_stage = 1
    yield _stage(current_ui_stage, "start", STAGE_NAMES[current_ui_stage])
    candidates: List[pc.Paper] = []
    notices: List[str] = []  # what this search did differently, shown above the results
    degraded = False  # part of the search was down, so this result is worth redoing soon
    for kind, payload, level in _stream_call(
        pc.select_embedding_candidates,
        query_brief,
        start_date,
        end_date,
        not_text=not_text,
        llm_config=llm_config,
        max_candidates=150,
        qil_cache=readings,
        search_anyway=req.search_anyway,
    ):
        if kind == "msg" and level in ("warning", "degraded"):
            degraded = degraded or level == "degraded"
            if payload not in notices:  # each retry of the search can say it again
                notices.append(payload)
        elif kind == "msg":
            target_stage = _classify_stage_message(payload)
            if target_stage != current_ui_stage:
                yield _stage(current_ui_stage, "done", STAGE_NAMES[current_ui_stage])
                current_ui_stage = target_stage
                yield _stage(current_ui_stage, "start", STAGE_NAMES[current_ui_stage])
            else:
                yield _stage(current_ui_stage, "start", STAGE_NAMES[current_ui_stage], payload)
        elif kind == "result":
            candidates = payload or []
    cached_sq = readings.get(qil_key)
    # A reading by rules means the LLMs were down: let the next search try them again.
    if cached_sq is not None and not known and not is_llm and cached_sq.source != "rules":
        _QIL_CACHE[qil_key] = (now + QIL_CACHE_TTL_S, cached_sq)
    if cached_sq is not None and not cached_sq.is_research_query and not req.search_anyway:
        yield {"type": "error", "search_anyway": True,
               "message": "This does not look like a research topic. Describe the papers you want to find, or search anyway."}
        return
    yield _stage(current_ui_stage, "done", STAGE_NAMES[current_ui_stage], f"{len(candidates)} candidates")

    # select_embedding_candidates writes its StructuredQuery into `readings` under
    # this same key (pipeline_core.py's Stage 0) — fetched once here and reused
    # below, regardless of provider (QIL's own Groq/OpenRouter key is independent
    # of the reasoning provider the user picked).
    query_understanding = _to_query_understanding(cached_sq)

    # 2.10: the old fallback here (`candidates = current`) substituted the raw,
    # unranked pool when the pipeline returned nothing -- exactly the recency
    # bias this whole redesign removes, and there's no pool to fall back to
    # anymore anyway. An empty `candidates` list flows through classification
    # below to the existing "No relevant papers found for that brief" error --
    # an honest empty state, not a silently reinstated pool.

    # ---- Stage 4: relevance classification (CrossEncoder threshold, provider-agnostic) ----
    yield _stage(4, "start", STAGE_NAMES[4])
    candidates = pc.scibert_classify_papers(candidates)
    primary_papers = [p for p in candidates if p.focus_label == "primary"]
    secondary_papers = [p for p in candidates if p.focus_label == "secondary"]
    for group in (primary_papers, secondary_papers):
        group.sort(key=lambda p: (p.llm_relevance_score or 0.0, p.semantic_relevance or 0.0), reverse=True)
    yield _stage(4, "done", STAGE_NAMES[4], f"{len(primary_papers)} primary, {len(secondary_papers)} secondary")

    # ---- Build the citation-impact scoring set (mirrors app.py step 5) ----
    if primary_papers:
        used_papers = primary_papers.copy()
        if len(primary_papers) < pc.MIN_FOR_PREDICTION and secondary_papers:
            used_papers.extend(secondary_papers[: pc.MIN_FOR_PREDICTION - len(primary_papers)])
    elif secondary_papers:
        used_papers = secondary_papers[:pc.MIN_FOR_PREDICTION]
    else:
        yield {"type": "error", "message": "No relevant papers found for that brief."}
        return

    # Cap the Stage 5/6 *scoring* pool at MIN_FOR_PREDICTION regardless of the
    # user's requested max_results (1-20) -- classification can hand back well
    # over 100 papers, and scoring all of them just to show <=20 wastes real
    # LLM cost for no benefit. req.max_results itself is applied after
    # scoring (see `ranked = ranked[: req.max_results]` below), so the final N
    # is always the true top-N by real Moneyball score, not a pre-scoring
    # guess -- this pool is already best-first-sorted, so slicing keeps the
    # strongest candidates.
    used_papers = used_papers[: pc.MIN_FOR_PREDICTION]
    # Highlights only for papers that can be shown; the scoring bullets quote them.
    semantic_query = ((cached_sq.semantic_query if cached_sq else None) or "").strip()
    used_papers = pc.extract_abstract_highlights(used_papers, semantic_query or query_brief)

    # ---- Stage 5: batched LLM ranking + Moneyball (launch plan L2) ----
    # One call for the whole pool. BYOK first (scores with bullets); on any
    # failure, or with no user key, the free Groq chain (scores only); when
    # both Groq models fail, rules ranking. ranked_by names whichever ran.
    yield _stage(5, "start", STAGE_NAMES[5])
    quality_modifier = cached_sq.quality_modifier if cached_sq else "any"
    reply = pc.rank_byok(used_papers, query_brief, llm_config) if is_llm else None
    ranked_by = llm_config.model if reply is not None else "rules"
    if reply is None:
        if is_llm:
            notices.append(f"Your model ({llm_config.model or 'none given'}) could not rank these papers, so the free ranking was used.")
        reply, ranked_by = pc.rank_free(used_papers, query_brief, pc._get_secret("GROQ_API_KEY"))
    if reply is not None:
        used_papers = pc.predict_citations_direct(used_papers, reply, quality_modifier)
    else:
        used_papers = pc.assign_heuristic_citations_free(used_papers)

    # Before the cut to max_results, so the notice does not depend on the slider.
    utilities = [p.llm_utility for p in used_papers if p.llm_utility is not None]
    weak_match = bool(utilities) and max(utilities) <= WEAK_MATCH_MAX_UTILITY

    primaries = [p for p in used_papers if p.focus_label == "primary"]
    secondaries = [p for p in used_papers if p.focus_label == "secondary"]
    others = [p for p in used_papers if p.focus_label not in ("primary", "secondary")]
    ranked = _sort_group(primaries) + _sort_group(secondaries) + _sort_group(others)
    yield _stage(5, "done", STAGE_NAMES[5], f"{len(ranked)} papers scored")

    # The real top-N cut: now that every scored paper has a real Moneyball score,
    # keep only the user's requested max_results (1-20) -- recommend the top N,
    # not every paper that happened to classify as primary/secondary.
    ranked = ranked[: req.max_results]
    _log_retrieval_survival(ranked)

    papers_out = [_to_paper_out(p, i + 1) for i, p in enumerate(ranked)]
    yield {
        "type": "done",
        "papers": [po.model_dump() for po in papers_out],
        "primary_count": len(primaries),
        "secondary_count": len(secondaries),
        "total_seconds": round(time.perf_counter() - t0, 1),
        "provider": req.provider,
        # tier = what the user is on; ranked_by = what actually ranked (a BYOK
        # search can fall back to free Groq or rules). premium arrives with L13.
        "tier": "byok" if is_llm else ("basic" if ranked_by == "rules" else "free"),
        "ranked_by": ranked_by,
        "weak_match": weak_match,
        "notices": notices,
        "degraded": degraded,
        "query_understanding": query_understanding.model_dump() if query_understanding else None,
    }
