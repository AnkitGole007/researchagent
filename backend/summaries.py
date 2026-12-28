"""On-demand plain-English summaries (docs/launch-plan-2026-12.md, rows L4 and L12).

A summary is made when a user opens a paper, never during the search. The
server pays only for DeepSeek on a cache miss, inside the daily overflow
budget, and every result it pays for goes into the shared cache (Firestore
`summaries`, no expiry). A user's own key (BYOK) reads the cache first, then
pays for its own model. BYOK output never writes the shared cache, so no
user-chosen model can put text in front of other users.
"""
import logging
import os
from typing import Optional, Tuple

from . import limits
from . import pipeline_core as pc
from .keys import scrub
from .store import get_store

SUMMARY_MODEL = os.getenv("SUMMARY_OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash")
PAPER_TTL_S = 7 * 86400  # result papers kept for the small summary service


def remember_papers(papers) -> None:
    """Called after a search with the done event's paper dicts: store title and
    abstract of each, so the small service (SERVICE_ROLE=light, no corpus) can
    summarize them."""
    if not papers:
        return
    try:
        get_store().put_many("papers", {p["arxiv_id"]: {"title": p["title"], "abstract": p["abstract"]} for p in papers},
                             PAPER_TTL_S)
    except Exception as e:  # noqa: BLE001 - summaries then fall back to the corpus on the main service
        logging.error("[summary] could not store result papers: %s", e)


def find_paper(arxiv_id: str) -> Optional["pc.Paper"]:
    doc = get_store().get("papers", arxiv_id)
    if doc:
        return pc.Paper(arxiv_id=arxiv_id, title=doc["title"], authors=[],
                        abstract=doc["abstract"], submitted_date=None, pdf_url="", arxiv_url="")
    if os.getenv("SERVICE_ROLE") == "light":
        return None  # no corpus on the small service
    return pc.get_paper(arxiv_id)


def _try(paper: "pc.Paper", cfg: "pc.LLMConfig") -> Optional[str]:
    try:
        text = pc.summarize_paper_plain_english(paper, cfg)
    except Exception as e:  # noqa: BLE001 - any provider error means "try the next source"
        logging.warning("[summary] %s failed for %s: %s", cfg.model, paper.arxiv_id, scrub(e, cfg.api_key))
        return None
    text = (text or "").replace("**", "").strip()  # card renders plain text
    return text or None


def summarize(paper: "pc.Paper", user_cfg: Optional["pc.LLMConfig"] = None) -> Tuple[Optional[str], Optional[str], bool]:
    """(summary, model, cached). (None, None, False) when every source failed."""
    store = get_store()
    hit = store.get("summaries", paper.arxiv_id)
    if hit:
        return hit["summary"], hit["model"], True
    if user_cfg is not None:
        text = _try(paper, user_cfg)
        if text:
            return text, user_cfg.model, False
    key = pc._get_secret("OPENROUTER_API_KEY")
    if key and (paper.abstract or "").strip() and limits.spend("overflow", limits.COST_USD["summary"]):
        cfg = pc.LLMConfig(api_key=key, model=SUMMARY_MODEL, api_base="https://openrouter.ai/api/v1", provider="openrouter")
        text = _try(paper, cfg)
        if text:
            store.put("summaries", paper.arxiv_id, {"summary": text, "model": SUMMARY_MODEL})
            return text, SUMMARY_MODEL, False
    return None, None, False
