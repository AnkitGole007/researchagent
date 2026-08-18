"""
eval_harness/judge.py
Shared LLM-judge wrapper for the eval harness (docs/eval-harness-design.md).

Two judge roles (E4/E9 in the design doc): relevance (batched, high volume,
one call rates every candidate paper independently) and ordering (small,
low volume, one call ranks an already-known-relevant set). Both go through
the same repeat+shuffle+vote mechanism (E5) -- single-call LLM judgments are
noisy (pairwise verdicts flip on reruns per the reliability research the
design cites), repeat-and-vote is the field's standard mitigation.

Deliberately NOT reusing predict_citations_direct's prompt/parsing directly --
that function bundles citation-potential scoring with the app's own Moneyball
formula; this module's whole job is to be an *independent* check, not share
plumbing with the thing it's judging.
"""
import contextlib
import json
import logging
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

import backend.pipeline_core as pc
from backend.pipeline_core import LLMConfig, call_llm, get_vertex_llm_config, safe_parse_json_array

logger = logging.getLogger(__name__)

# E8: chosen over gemini-2.5-flash/2.5-pro for cost efficiency at comparable
# judge quality (user-provided pricing), and over every researched free-tier
# alternative (technical/volume/stability reasons -- see decision log E8).
RELEVANCE_JUDGE_MODEL = "gemini-2.5-flash-lite"
ORDERING_JUDGE_MODEL = "gemini-2.5-flash"
ORDERING_JUDGE_FALLBACK_MODEL = "gemini-3.5-flash-lite"  # same price point; swap-in once the 2.5 family retires (~Oct 2026)
JUDGE_REPEATS = 3  # E5

# Found live (2026-08-15 smoke test): call_llm's shared LLM_CALL_TIMEOUT_S (45s,
# calibrated for production's much smaller per-paper Stage 5/6 calls) sits right
# at the edge of a 150-paper batched relevance prompt's real completion time
# (~100K chars in + a multi-thousand-token structured JSON array out observed
# taking 40-46s even on success) -- one query's relevance+utility judging failed
# entirely (0/150 judged) from repeated 504 timeouts that call_llm's own retries
# couldn't fix, because the work itself needed more time, not more attempts.
# Patched per-call, not globally, so production's own timeout budget is untouched.
JUDGE_TIMEOUT_S = 180

# Found live (full 19-query run, 2026-08-15): 17 judge calls came back with a
# response that starts as well-formed JSON but never closes -- truncated
# mid-array, not malformed. Sizes cluster right around plausible default output
# ceilings (~32-52K chars) with a second, larger cluster (~178-227K chars) for
# especially verbose batches. One query (exact-token-lora) lost its entire
# utility judgment this way (0/148, all 3 rounds), corrupting kendalls_tau to
# None for it. call_llm's max_output_tokens (opt-in, see pipeline_core.py) is
# generous headroom, not a guess at the exact ceiling that was being hit.
#
# 65536 itself is INVALID for gemini-2.5-flash-lite -- the Vertex API's own
# error is explicit: "supported range is from 1 (inclusive) to 65536
# (exclusive)". Found live the same day, the hard way: a full re-run silently
# 400'd on every single relevance/utility call from its first request onward
# (round-level try/except swallowed each one as a normal judge failure, so it
# looked like ordinary noise, not a total, run-wide break) -- caught by
# scanning the log for the literal error text, not by any test, since no unit
# test calls the real API. 65535 is the actual valid ceiling.
JUDGE_MAX_OUTPUT_TOKENS = 65535


@contextlib.contextmanager
def _extended_timeout(seconds: int = JUDGE_TIMEOUT_S):
    original = pc.LLM_CALL_TIMEOUT_S
    pc.LLM_CALL_TIMEOUT_S = seconds
    try:
        yield
    finally:
        pc.LLM_CALL_TIMEOUT_S = original


def _judge_llm_config(model: str) -> LLMConfig:
    """Vertex ADC config for a specific judge model. get_vertex_llm_config's own
    model resolution is Stage-5/6-specific (production scoring) -- irrelevant
    here, so it's immediately overridden; only project/location/enablement
    matter from that call."""
    cfg = get_vertex_llm_config("judge")
    if cfg is None:
        raise RuntimeError(
            "Vertex ADC not configured (VERTEX_PROJECT_ID missing, google-genai "
            "not installed, or VERTEX_FREE_TIER_ENABLED=false) -- the eval harness "
            "requires it; run `gcloud auth application-default login` if needed."
        )
    cfg.model = model
    return cfg


def validate_judge_config() -> None:
    """Fail fast, before any expensive retrieval/pipeline work runs. Without this,
    a misconfigured ADC (e.g. `gcloud auth application-default login` never run)
    only surfaces after run_query already paid for a full Stage 1-4 pipeline run
    per query -- for a 19-query run that's paying the expensive part 19 times
    before the first judge call ever has a chance to fail."""
    _judge_llm_config(RELEVANCE_JUDGE_MODEL)


def _normalize_paper_id(pid: Any) -> str:
    """Judge models occasionally echo the prompt's "[id] title" bracket
    formatting into the paper_id field itself (observed live, 2026-08-15 smoke
    test: "paper_id": "[2602.11171]" instead of "2602.11171") -- used only as a
    fallback match, never as the primary key, so a genuinely-different id never
    accidentally collides with one that happens to strip to the same string."""
    return str(pid).strip().strip("[]").strip() if pid is not None else ""


def _strip_fence_and_parse_object(raw: str) -> Optional[dict]:
    """Same ```json fence-stripping pattern already used in predict_citations_direct,
    for an object-shaped response (safe_parse_json_array is for top-level arrays,
    the relevance judge's shape -- this is for the ordering judge's {"ranking": [...]} shape)."""
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if "```" in text:
        parts = text.split("```json")
        text = parts[1].split("```")[0] if len(parts) > 1 else text.split("```")[1].split("```")[0]
    try:
        parsed = json.loads(text.strip())
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def _relevance_prompt(query_brief: str, intent: str, papers: List[Dict[str, Any]]) -> str:
    listing = "\n\n".join(
        f"[{p['paper_id']}] {p['title']}\n{(p.get('abstract') or '')[:600]}"
        for p in papers
    )
    return f"""You are evaluating search results for an academic paper search engine.

Query brief: {query_brief}
Query intent: {intent}

For EACH paper below, rate how relevant it is to the query brief on a 0-10 scale,
based on topical relevance only.

Do NOT let venue prestige, author fame, or citation count influence your score --
rate purely on whether the paper's actual topic and contribution match the brief.
A paper from an unknown venue by unknown authors that is a perfect topical match
must score exactly as high as one from a famous lab on the identical topic.

Papers:
{listing}

Return a JSON array, one object per paper, in this exact form (no other text):
[{{"paper_id": "<id>", "score": <integer 0-10>, "reason": "<one sentence>"}}, ...]"""


def _utility_prompt(query_brief: str, papers: List[Dict[str, Any]]) -> str:
    listing = "\n\n".join(
        f"[{p['paper_id']}] {p['title']}\n{(p.get('abstract') or '')[:600]}"
        for p in papers
    )
    return f"""You are evaluating the intrinsic quality of academic paper abstracts, independent
of topic relevance (assume every paper below is already confirmed on-topic for this brief).

Query brief: {query_brief}

For EACH paper, rate its UTILITY on a 0-10 scale: is the method specific (not vague),
are claims supported by stated evidence, is the contribution concrete, and how well
does it directly answer the brief? A paper can be perfectly on-topic but score low here
for being vague or unevidenced; a narrowly-scoped paper can score high for being precise
and well-supported. Do not consider venue, author fame, or citation count.

Papers:
{listing}

Return a JSON array, one object per paper, in this exact form (no other text):
[{{"paper_id": "<id>", "score": <integer 0-10>, "reason": "<one sentence>"}}, ...]"""


def _ordering_prompt(query_brief: str, papers: List[Dict[str, Any]]) -> str:
    listing = "\n\n".join(
        f"[{p['paper_id']}] {p['title']}\n"
        f"{(p.get('abstract') or '')[:400]}\n"
        f"Age: {p.get('age_days', '?')} days | Venue: {p.get('venue') or 'unknown'} | "
        f"Own citations so far: {p.get('citation_count', 0)} | "
        f"Max co-author lifetime citations: "
        f"{'unavailable (never checked)' if not p.get('enriched_at') else p.get('max_author_citations', 0)}"
        for p in papers
    )
    return f"""You are evaluating a set of academic papers already confirmed relevant to a
search query. Order them by expected NEAR-TERM ATTENTION -- how much traction/interest
each paper is likely getting right now -- NOT long-run citation impact, which is a
different, much slower question this ranking should not try to answer.

Query brief: {query_brief}

Papers (already relevant, listed in arbitrary order):
{listing}

"unavailable (never checked)" for co-author citations means exactly that -- we have
not yet looked it up. Treat it as unknown, never as zero or as a sign the authors are
obscure. Only treat a paper as low-fame if it shows a real, non-"unavailable" low number.

Order every paper_id above from most to least likely to be receiving attention right
now. Return JSON only, in this exact form:
{{"ranking": ["<paper_id>", "<paper_id>", ...], "reasoning": "<2-3 sentences>"}}"""


def _judge_batched_scores(
    papers: List[Dict[str, Any]],
    prompt_builder,  # (shuffled_papers) -> str
    model: str,
    repeats: int,
    label_prefix: str,
) -> Dict[str, dict]:
    """
    Shared batching/repeat+shuffle+vote/parse logic for any judge task shaped
    like "one call rates every paper independently on a 0-10 scale" -- used by
    both judge_relevance and judge_utility (E4/E9: they must stay separate
    calls with separate rubrics, but the plumbing around them is identical).

    Returns {paper_id: {"score": float (median across successful rounds), "reasons": [str, ...]}}.
    A paper missing from every round's response is simply absent from the result --
    callers must treat that as "no judgment obtained", not a score of 0.
    """
    cfg = _judge_llm_config(model)
    scores_by_id: Dict[str, List[float]] = {p["paper_id"]: [] for p in papers}
    reasons_by_id: Dict[str, List[str]] = {p["paper_id"]: [] for p in papers}

    for round_i in range(repeats):
        shuffled = papers[:]
        random.shuffle(shuffled)
        prompt = prompt_builder(shuffled)
        try:
            with _extended_timeout():
                raw = call_llm(prompt, cfg, label=f"{label_prefix}_r{round_i}", max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS)
        except Exception as exc:
            logger.warning("[eval_harness] %s round %d failed: %s", label_prefix, round_i, exc)
            continue

        parsed = safe_parse_json_array(raw)
        if parsed is None:
            # Head alone can't distinguish "truncated mid-stream" (tail cut off)
            # from "malformed JSON syntax somewhere in the middle" -- log both ends.
            logger.warning(
                "[eval_harness] %s round %d: unparseable response (%d chars) head=%r tail=%r",
                label_prefix, round_i, len(raw or ""), (raw or "")[:200], (raw or "")[-300:],
            )
            continue

        for item in parsed:
            pid = item.get("paper_id")
            if pid not in scores_by_id:
                normalized = _normalize_paper_id(pid)
                if normalized not in scores_by_id:
                    continue  # genuinely hallucinated id, not just bracket noise -- ignore
                pid = normalized
            try:
                scores_by_id[pid].append(float(item.get("score")))
            except (TypeError, ValueError):
                continue
            reason = item.get("reason")
            if reason:
                reasons_by_id[pid].append(str(reason))

    return {
        pid: {"score": statistics.median(scores), "reasons": reasons_by_id[pid]}
        for pid, scores in scores_by_id.items()
        if scores
    }


def judge_relevance(
    query_brief: str,
    intent: str,
    papers: List[Dict[str, Any]],
    model: str = RELEVANCE_JUDGE_MODEL,
    repeats: int = JUDGE_REPEATS,
) -> Dict[str, dict]:
    """papers: [{"paper_id": str, "title": str, "abstract": str}, ...]. See _judge_batched_scores."""
    return _judge_batched_scores(
        papers, lambda shuffled: _relevance_prompt(query_brief, intent, shuffled),
        model, repeats, "eval_relevance",
    )


def judge_utility(
    query_brief: str,
    papers: List[Dict[str, Any]],
    model: str = RELEVANCE_JUDGE_MODEL,
    repeats: int = JUDGE_REPEATS,
) -> Dict[str, dict]:
    """
    papers: [{"paper_id": str, "title": str, "abstract": str}, ...]. Same shape and
    cost profile as judge_relevance, deliberately a SEPARATE call (E4: bundling
    distinct judgment criteria in one call measurably degrades quality) with a
    different rubric -- this feeds compute_impact()'s h_utility term in Phase 2,
    so it needs real per-paper variance, not the app's own production utility
    score (that would make the eval circular) and not a fixed placeholder (a
    constant added equally to every paper's score can never change their
    relative order, which would make sweeping weight_utility silently inert).
    """
    return _judge_batched_scores(
        papers, lambda shuffled: _utility_prompt(query_brief, shuffled),
        model, repeats, "eval_utility",
    )


def judge_ordering(
    query_brief: str,
    papers: List[Dict[str, Any]],
    model: str = ORDERING_JUDGE_MODEL,
    fallback_model: str = ORDERING_JUDGE_FALLBACK_MODEL,
    repeats: int = JUDGE_REPEATS,
) -> Optional[Dict[str, Any]]:
    """
    papers: [{"paper_id", "title", "abstract", "age_days", "venue", "citation_count",
              "max_author_citations", "enriched_at"}, ...] -- at least 2 required.
    Returns {"ranking": [paper_id, ...] (best-to-worst), "avg_rank": {paper_id: float},
    "reasoning_samples": [str, ...]} or None if every round failed for both models.
    """
    if len(papers) < 2:
        return None

    def _run(cfg: LLMConfig) -> tuple:
        rank_sums: Dict[str, float] = {p["paper_id"]: 0.0 for p in papers}
        rank_counts: Dict[str, int] = {p["paper_id"]: 0 for p in papers}
        reasoning_samples: List[str] = []
        successes = 0

        for round_i in range(repeats):
            shuffled = papers[:]
            random.shuffle(shuffled)
            prompt = _ordering_prompt(query_brief, shuffled)
            try:
                with _extended_timeout():
                    raw = call_llm(prompt, cfg, label=f"eval_ordering_r{round_i}", max_output_tokens=JUDGE_MAX_OUTPUT_TOKENS)
            except Exception as exc:
                logger.warning("[eval_harness] ordering judge round %d failed: %s", round_i, exc)
                continue

            parsed = _strip_fence_and_parse_object(raw)
            ranking = parsed.get("ranking") if parsed else None
            if not isinstance(ranking, list) or not ranking:
                logger.warning(
                    "[eval_harness] ordering judge round %d: unparseable response (%d chars): %r",
                    round_i, len(raw or ""), (raw or "")[:200],
                )
                continue

            for rank_pos, pid in enumerate(ranking):
                if pid in rank_sums:
                    rank_sums[pid] += rank_pos
                    rank_counts[pid] += 1
            if parsed.get("reasoning"):
                reasoning_samples.append(str(parsed["reasoning"]))
            successes += 1

        return rank_sums, rank_counts, reasoning_samples, successes

    rank_sums, rank_counts, reasoning_samples, successes = _run(_judge_llm_config(model))
    if successes == 0:
        logger.warning("[eval_harness] ordering judge: all %d rounds failed on %s, trying fallback %s", repeats, model, fallback_model)
        rank_sums, rank_counts, reasoning_samples, successes = _run(_judge_llm_config(fallback_model))
    if successes == 0:
        return None

    avg_rank = {
        pid: (rank_sums[pid] / rank_counts[pid]) if rank_counts[pid] else float("inf")
        for pid in rank_sums
    }
    ranking = sorted(avg_rank, key=lambda pid: avg_rank[pid])
    return {"ranking": ranking, "avg_rank": avg_rank, "reasoning_samples": reasoning_samples}
