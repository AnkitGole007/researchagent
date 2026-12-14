"""On-demand plain-English summaries (docs/launch-plan-2026-12.md, row L4).

A summary is made when a user opens a paper, never during the search. The
server pays only for DeepSeek on a cache miss, and every result it pays for
goes into a shared cache keyed by paper id. A user's own key (BYOK) reads the
cache first, then pays for its own model. BYOK output never writes the shared
cache, so no user-chosen model can put text in front of other users.
"""
import logging
import os
import threading
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

from . import pipeline_core as pc

SUMMARY_MODEL = os.getenv("SUMMARY_OPENROUTER_MODEL", "deepseek/deepseek-v4.1-flash")
PER_IP_PER_HOUR = 30

# ponytail: process memory. Each Cloud Run instance keeps its own copy and a
# cold start empties it. L12 moves cache and counter to Firestore so every
# instance shares them, and adds the overflow budget check on paid misses.
_cache: Dict[str, Tuple[str, str]] = {}  # arxiv_id -> (summary, model)
_hits: Dict[str, Deque[float]] = {}  # client ip -> request times in the last hour
_lock = threading.Lock()


def allow(ip: str, now: Optional[float] = None) -> bool:
    """Sliding one-hour window, PER_IP_PER_HOUR requests per address."""
    now = time.time() if now is None else now
    with _lock:
        q = _hits.setdefault(ip, deque())
        while q and now - q[0] >= 3600:
            q.popleft()
        if len(q) >= PER_IP_PER_HOUR:
            return False
        q.append(now)
        return True


def _try(paper: "pc.Paper", cfg: "pc.LLMConfig") -> Optional[str]:
    try:
        text = pc.summarize_paper_plain_english(paper, cfg)
    except Exception as e:  # noqa: BLE001 - any provider error means "try the next source"
        logging.warning("[summary] %s failed for %s: %s", cfg.model, paper.arxiv_id, e)
        return None
    text = (text or "").replace("**", "").strip()  # card renders plain text
    return text or None


def summarize(paper: "pc.Paper", user_cfg: Optional["pc.LLMConfig"] = None) -> Tuple[Optional[str], Optional[str], bool]:
    """(summary, model, cached). (None, None, False) when every source failed."""
    with _lock:
        hit = _cache.get(paper.arxiv_id)
    if hit:
        return hit[0], hit[1], True
    if user_cfg is not None:
        text = _try(paper, user_cfg)
        if text:
            return text, user_cfg.model, False
    key = pc._get_secret("OPENROUTER_API_KEY")
    if key:
        cfg = pc.LLMConfig(api_key=key, model=SUMMARY_MODEL, api_base="https://openrouter.ai/api/v1", provider="openrouter")
        text = _try(paper, cfg)
        if text:
            with _lock:
                _cache[paper.arxiv_id] = (text, SUMMARY_MODEL)
            return text, SUMMARY_MODEL, False
    return None, None, False
