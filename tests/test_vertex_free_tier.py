"""
tests/test_vertex_free_tier.py

Vertex AI (Gemini 2.5 Flash-Lite) upgrade for the free tier's Stage 5 (Impact
Score) and Stage 6 (summaries) -- ADC-based, no user API key. Covers:
  - get_vertex_llm_config: env-var-only config gate (disabled/unconfigured/override)
  - call_llm's new "vertex_gemini" branch: constructor args, response parsing
  - runner._vertex_canary_ok: the fallback-to-heuristic gate itself
  - predict_citations_direct: a vertex_gemini-flavored LLMConfig flows through unchanged
"""
from datetime import datetime
from types import SimpleNamespace

from backend import pipeline_core as pc


def _make_paper(i: int) -> pc.Paper:
    return pc.Paper(
        arxiv_id=f"3000.{i:05d}",
        title=f"Paper {i}",
        authors=[],
        email_domains=[],
        abstract=f"Abstract for paper {i}.",
        submitted_date=datetime(2020, 1, 1),
        pdf_url="",
        arxiv_url="",
    )


# ─── get_vertex_llm_config ─────────────────────────────────────────────────

class TestGetVertexLlmConfig:
    def test_disabled_flag_returns_none(self, monkeypatch):
        monkeypatch.setenv("VERTEX_PROJECT_ID", "b2-research-agent")
        monkeypatch.setenv("VERTEX_FREE_TIER_ENABLED", "false")
        assert pc.get_vertex_llm_config("stage5") is None

    def test_missing_project_returns_none(self, monkeypatch):
        monkeypatch.delenv("VERTEX_PROJECT_ID", raising=False)
        monkeypatch.delenv("VERTEX_FREE_TIER_ENABLED", raising=False)
        assert pc.get_vertex_llm_config("stage5") is None

    def test_sdk_missing_returns_none(self, monkeypatch):
        monkeypatch.setenv("VERTEX_PROJECT_ID", "b2-research-agent")
        monkeypatch.setattr(pc, "genai", None)
        assert pc.get_vertex_llm_config("stage5") is None

    def test_default_model_and_location(self, monkeypatch):
        monkeypatch.setenv("VERTEX_PROJECT_ID", "b2-research-agent")
        monkeypatch.delenv("VERTEX_LOCATION", raising=False)
        monkeypatch.delenv("VERTEX_STAGE5_MODEL", raising=False)
        cfg = pc.get_vertex_llm_config("stage5")
        assert cfg is not None
        assert cfg.provider == "vertex_gemini"
        assert cfg.vertex_project == "b2-research-agent"
        assert cfg.vertex_location == "us-central1"
        assert cfg.model == "gemini-2.5-flash-lite"
        assert cfg.api_key  # non-empty sentinel, never a real key

    def test_per_stage_model_override(self, monkeypatch):
        monkeypatch.setenv("VERTEX_PROJECT_ID", "b2-research-agent")
        monkeypatch.setenv("VERTEX_STAGE6_MODEL", "gemini-2.5-flash")
        cfg = pc.get_vertex_llm_config("stage6")
        assert cfg.model == "gemini-2.5-flash"
        # stage5 stays on the default -- override is per-stage, not global
        monkeypatch.delenv("VERTEX_STAGE5_MODEL", raising=False)
        assert pc.get_vertex_llm_config("stage5").model == "gemini-2.5-flash-lite"


# ─── call_llm's "vertex_gemini" branch ─────────────────────────────────────

class _FakePart:
    def __init__(self, text):
        self.text = text


class _FakeContent:
    def __init__(self, parts):
        self.parts = parts


class _FakeCandidate:
    def __init__(self, text):
        self.content = _FakeContent([_FakePart(text)])


class _FakeResponse:
    def __init__(self, text):
        self.candidates = [_FakeCandidate(text)]


class _FakeModels:
    def __init__(self, capture, text):
        self._capture = capture
        self._text = text

    def generate_content(self, model, contents, config=None):
        self._capture["model"] = model
        self._capture["contents"] = contents
        self._capture["config"] = config
        return _FakeResponse(self._text)


class _FakeClient:
    def __init__(self, capture, text, **kwargs):
        self._capture = capture
        capture["client_kwargs"] = kwargs
        self.models = _FakeModels(capture, text)


class TestCallLlmVertexBranch:
    def test_passes_vertexai_project_location_no_api_key(self, monkeypatch):
        capture = {}
        fake_genai = SimpleNamespace(Client=lambda **kw: _FakeClient(capture, "hello from vertex", **kw))
        monkeypatch.setattr(pc, "genai", fake_genai)

        cfg = pc.LLMConfig(
            api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None,
            provider="vertex_gemini", vertex_project="b2-research-agent", vertex_location="us-central1",
        )
        result = pc.call_llm("ping", cfg, label="test")

        assert result == "hello from vertex"
        kwargs = capture["client_kwargs"]
        assert kwargs["vertexai"] is True
        assert kwargs["project"] == "b2-research-agent"
        assert kwargs["location"] == "us-central1"
        assert "api_key" not in kwargs
        assert capture["model"] == "gemini-2.5-flash-lite"
        assert capture["contents"] == "ping"
        assert capture["config"] is None  # no max_output_tokens passed -- SDK's own default untouched

    def test_max_output_tokens_passed_through_when_given(self, monkeypatch):
        capture = {}
        fake_genai = SimpleNamespace(Client=lambda **kw: _FakeClient(capture, "hello from vertex", **kw))
        monkeypatch.setattr(pc, "genai", fake_genai)

        cfg = pc.LLMConfig(
            api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None,
            provider="vertex_gemini", vertex_project="b2-research-agent", vertex_location="us-central1",
        )
        pc.call_llm("ping", cfg, label="test", max_output_tokens=4096)

        assert capture["config"].max_output_tokens == 4096

    def test_sdk_missing_raises(self, monkeypatch):
        monkeypatch.setattr(pc, "genai", None)
        cfg = pc.LLMConfig(
            api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None,
            provider="vertex_gemini", vertex_project="b2-research-agent", vertex_location="us-central1",
        )
        try:
            pc.call_llm("ping", cfg, label="test")
            assert False, "expected an exception when genai is unavailable"
        except Exception:
            pass


# ─── runner._vertex_canary_ok ───────────────────────────────────────────────

class TestVertexCanary:
    def test_none_config_is_not_ok(self):
        from backend.runner import _vertex_canary_ok
        assert _vertex_canary_ok(None) is False

    def test_call_llm_failure_falls_back(self, monkeypatch):
        from backend.runner import _vertex_canary_ok

        def raising_call_llm(prompt, cfg, label=""):
            raise RuntimeError("simulated Vertex outage")

        monkeypatch.setattr(pc, "call_llm", raising_call_llm)
        cfg = pc.LLMConfig(api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None, provider="vertex_gemini")
        assert _vertex_canary_ok(cfg) is False

    def test_call_llm_success_is_ok(self, monkeypatch):
        from backend.runner import _vertex_canary_ok

        monkeypatch.setattr(pc, "call_llm", lambda prompt, cfg, label="": "OK")
        cfg = pc.LLMConfig(api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None, provider="vertex_gemini")
        assert _vertex_canary_ok(cfg) is True


# ─── predict_citations_direct with a vertex_gemini-flavored config ─────────

def test_predict_citations_direct_accepts_vertex_config(monkeypatch):
    """Proves the LLMConfig dataclass extension (vertex_project/vertex_location)
    doesn't break the existing Stage 5 scoring path -- same shape as
    test_predict_citations_concurrent.py's flaky_call_llm pattern, provider swapped."""
    papers = [_make_paper(i) for i in range(4)]
    monkeypatch.setattr(pc, "call_llm", lambda prompt, cfg, label="": "")

    llm_config = pc.LLMConfig(
        api_key="vertex-adc", model="gemini-2.5-flash-lite", api_base=None,
        provider="vertex_gemini", vertex_project="b2-research-agent", vertex_location="us-central1",
    )
    result = pc.predict_citations_direct(papers, llm_config, quality_modifier="any")

    assert len(result) == 4
    for p in result:
        assert p.predicted_citations is not None
