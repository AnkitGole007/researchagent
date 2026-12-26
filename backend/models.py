"""
Pydantic request/response schemas for the Research Agent API.

Wire contract between the React frontend (ported from shanalishah/researchagent)
and this FastAPI backend. Field names mirror that reference repo's models.py so
the frontend can be reused as-is; DateRange/Provider values are adapted to this
repo's actual pipeline_core.py (get_date_range, LLMConfig.provider).
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Provider = Literal[
    "openai", "gemini", "groq", "basic",
    "anthropic", "openrouter", "ollama_local", "ollama_cloud",
]
# Which launch tier served a search (docs/launch-plan-2026-12.md, "Tiers").
# "premium" arrives with L13.
Tier = Literal["free", "premium", "byok", "basic"]
DateRange = Literal["Last 3 Days", "Last Week", "Last Month", "Last 3 Months", "Last 2 Years"]


class SearchRequest(BaseModel):
    """A single search submitted from the home screen."""

    query: str = Field(..., description="The user's research brief / what they're looking for")
    exclude: str = Field("", description="Topics to exclude (the 'NOT looking for' box)")
    date_range: DateRange = Field("Last Month", description="Recency window")
    provider: Provider = Field("basic", description="Reasoning provider. \"basic\" = no user key: free Groq ranking, else rules + CrossEncoder")
    max_results: int = Field(20, ge=1, le=20, description="How many top-ranked papers to recommend (out of however many classify as relevant)")
    api_key: Optional[str] = Field(None, description="Provider API key (in-memory only, never persisted)")
    model: Optional[str] = Field(None, description="Chat model id for the chosen provider")


class PaperOut(BaseModel):
    """One ranked paper as rendered by a result card."""

    rank: int
    arxiv_id: str  # the paper's key in the table: an arXiv or s2: id, or a work_id on papers_v2
    title: str
    authors: List[str]
    venue: Optional[str] = None
    abstract: str
    source: Optional[str] = None  # where the abstract came from, shown next to it
    arxiv_url: str  # best link we have: arXiv, else DOI, else OpenAlex
    pdf_url: Optional[str] = None
    score: float  # -1 for either sentinel below (too_new or gated) -- never a real negative score
    too_new: bool
    gated: bool = False  # Phase 4/M12: cohort uninformative for this field+age -- "ranked by relevance" state, distinct from too_new
    focus: Literal["primary", "secondary", "off-topic"]
    relevance: float  # 0..1
    # "cross_encoder" = focus/relevance came from an absolute threshold on a real
    # reranker score (scibert_classify_papers) — safe to show the number. "embedding"
    # = the CrossEncoder was unavailable and focus came from heuristic_classify_papers_free's
    # rank-percentile fallback instead (top 30% = primary) — same field, different
    # meaning, not calibrated against the same thresholds. See docs/asta-ui-comparison-design.md §4.
    relevance_basis: Literal["cross_encoder", "embedding"] = "embedding"
    evidence: List[str] = Field(default_factory=list)  # top matched abstract sentences (docs/asta-ui-comparison-design.md §5)
    why: List[str] = Field(default_factory=list)
    # Raw 0-10 score the ranking LLM gave this paper; None when no LLM scored it.
    # `score` above is the Moneyball blend, so the weak-match notice needs this one.
    llm_utility: Optional[float] = None


class CriterionOut(BaseModel):
    """One relevance criterion decomposed from the brief (QIL v3 Stage 2)."""

    name: str
    definition: str
    strength: str = "should"  # "must" | "should"


class QueryUnderstanding(BaseModel):
    """What QIL (query_intelligence.py) actually produced for this query, shown to
    the user as "How your query was read". `criteria` is display-only for now
    (QIL v3 Stage 2) — papers are not yet scored per-criterion the way Asta's are
    (that's Stage 3, not built). See docs/asta-ui-comparison-design.md §3."""

    intent: str = "general"
    search_terms: List[str] = Field(default_factory=list)
    excluded_terms: List[str] = Field(default_factory=list)
    quality_modifier: str = "any"
    source: str = "rules"  # "llm_groq" | "llm_openrouter" | "rules"
    # False only when the LLM said the brief is not a research request (research gate).
    is_research_query: bool = True
    # Brief-sourced hard filters (R6/R7). These narrow the LanceDB search, so they
    # must be visible — a filter the user can't see is one they can't correct.
    date_window: Optional[str] = None  # display form, e.g. "2022–2024" / "from 2020"
    authors: List[str] = Field(default_factory=list)
    venues: List[str] = Field(default_factory=list)
    criteria: List[CriterionOut] = Field(default_factory=list)


class Stage(BaseModel):
    """A pipeline stage, used both for the loader and the 'how it works' panel."""

    n: str
    name: str
    detail: str = ""
    seconds: Optional[float] = None


# ---- Server-Sent Event payloads (serialized to JSON in the `data:` line) ----

class StageEvent(BaseModel):
    type: Literal["stage"] = "stage"
    index: int  # 0-based stage index
    status: Literal["start", "done"]
    name: str
    detail: str = ""


class SummaryRequest(BaseModel):
    """POST /api/summary. Only the id names the paper: the server reads title
    and abstract from the corpus, so the endpoint cannot summarize arbitrary
    text (launch plan, "Summaries"). The provider fields are for BYOK only."""

    arxiv_id: str = Field(..., max_length=64, pattern=r"^[A-Za-z0-9.:/_-]+$")
    provider: Provider = "basic"
    api_key: Optional[str] = None
    model: Optional[str] = None


class PassRequest(BaseModel):
    token: str = Field(..., max_length=4096, description="Cloudflare Turnstile token")


class SummaryOut(BaseModel):
    arxiv_id: str
    summary: Optional[str] = None  # None when every source failed
    model: Optional[str] = None
    cached: bool = False


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    papers: List[PaperOut]
    primary_count: int
    secondary_count: int
    total_seconds: float
    provider: Provider
    tier: Tier = "basic"
    from_cache: bool = False  # served from the 24-hour result cache (launch plan L12)
    ranked_by: str = Field("rules", description="Model id that ranked the papers, or \"rules\" for the no-LLM heuristic")
    query_understanding: Optional[QueryUnderstanding] = None


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str
