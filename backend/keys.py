"""User API keys (launch plan guard "BYOK"): one cheap check before a search, and no key in any log."""
import logging
import re
from typing import Optional

import requests

_KEY_RE = re.compile(
    r"\b(?:sk|rk|pk|gsk)[-_][\w*-]{8,}"        # OpenAI, Anthropic, OpenRouter, Groq
    r"|\bAIza[\w-]{20,}|\bAQ\.[\w-]{20,}"      # Google
    r"|\b[0-9a-f]{32}\.[\w-]{16,}"             # Ollama Cloud
    r"|(?<=api_key=)[^&\s'\"]+|(?<=Bearer )[^\s'\"]+"
)


def scrub(value, *secrets: str) -> str:
    """Text of `value` with these exact secrets and anything shaped like a key removed."""
    text = str(value)
    for s in secrets:
        if s:
            text = text.replace(s, "[key]")
    return _KEY_RE.sub("[key]", text)


def _scrub_logs() -> None:
    """Every logging call in the process passes here, the libraries' own included."""
    make = logging.getLogRecordFactory()

    def factory(*a, **k):
        r = make(*a, **k)
        if isinstance(r.msg, (str, Exception)):
            r.msg = scrub(r.msg)
        if isinstance(r.args, tuple):  # one by one: uvicorn's access log reads the args itself
            r.args = tuple(scrub(x) if isinstance(x, (str, Exception)) else x for x in r.args)
        if r.exc_info and r.exc_info[0]:
            r.exc_text = scrub(logging.Formatter().formatException(r.exc_info))
        return r
    logging.setLogRecordFactory(factory)


_scrub_logs()

# Free calls that need a valid key. Ollama's model list is public, so it needs its account route.
_CHECKS = {
    "openai": ("OpenAI", "GET", "https://api.openai.com/v1/models"),
    "groq": ("Groq", "GET", "https://api.groq.com/openai/v1/models"),
    "openrouter": ("OpenRouter", "GET", "https://openrouter.ai/api/v1/key"),
    "anthropic": ("Anthropic", "GET", "https://api.anthropic.com/v1/models"),
    "gemini": ("Google", "GET", "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1"),
    "ollama_cloud": ("Ollama", "POST", "https://ollama.com/api/me"),
}


def key_problem(provider: str, key: str) -> Optional[str]:
    """Message for the user when the provider refuses this key, else None.
    Only a clear refusal counts: a timeout or a provider outage must not block the search."""
    if provider not in _CHECKS:
        return None
    name, method, url = _CHECKS[provider]
    refused = f"{name} did not accept this API key. Check the key and the provider, or choose Free (no key)."
    if not key:
        return f"Enter your {name} API key, or choose Free (no key)."
    if not re.fullmatch(r"[!-~]+", key):  # a space or a symbol cannot be sent in a header
        return refused
    headers = {"anthropic": {"x-api-key": key, "anthropic-version": "2023-06-01"},
               "gemini": {"x-goog-api-key": key}}.get(provider, {"Authorization": f"Bearer {key}"})
    try:
        r = requests.request(method, url, headers=headers, timeout=5)
    except requests.RequestException as e:
        logging.warning("[keys] %s check did not finish: %s", provider, type(e).__name__)
        return None
    # A limited key can lack the right to list models and still be able to chat.
    if r.status_code == 401 and "scope" not in r.text.lower():
        return refused
    if r.status_code == 400 and "api key not valid" in r.text.lower():  # Google answers 400
        return refused
    return None
