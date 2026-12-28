"""Abuse and spend limits (docs/launch-plan-2026-12.md, row L12 and the Guards table).

Every count lives in backend/store.py, so all Cloud Run instances share it.
Windows are fixed (one UTC hour, one UTC day), which can let a client use up
to twice a limit across a window edge. ponytail: fixed windows, sliding ones
if that edge ever matters.

Failure policy: if the store is down, search and summary limits let the
request through (logged), but a paid call is refused. A store outage should
not take the app down, and it should not open the paid path either.
"""
import hashlib
import hmac
import ipaddress
import logging
import os
import re
import secrets
import time
from datetime import datetime, timezone
from typing import Callable, Optional

import requests

from .store import get_store

SEARCHES_PER_IP_HOUR = int(os.getenv("SEARCHES_PER_IP_HOUR", "10"))
# App-wide daily limits. 100 searches, because free Groq allows 100 requests a day for each
# of our two models, and a search takes one for the query and one for the ranking.
# Without Firestore each instance counts alone, so each
# one gets an equal share, and all of them together stay inside the limit.
_SHARES = 1 if os.getenv("STORE_BACKEND", "memory") == "firestore" else max(1, int(os.getenv("MAX_INSTANCES", "3")))
SEARCHES_PER_DAY = int(os.getenv("SEARCHES_PER_DAY", "100")) // _SHARES
SUMMARIES_PER_IP_HOUR = int(os.getenv("SUMMARIES_PER_IP_HOUR", "30"))
RATE_LIMITS_ENABLED = os.getenv("RATE_LIMITS_ENABLED", "true").lower() not in ("0", "false", "no")
RESULT_CACHE_TTL_S = 24 * 3600

# Daily USD budgets for server-paid calls. overflow: query understanding on
# DeepSeek plus summaries. premium: the re-rank sample (L13). Separate, so the
# overflow cannot eat the premium sample.
BUDGETS_USD = {
    "overflow": float(os.getenv("OVERFLOW_BUDGET_USD", "0.35")) / _SHARES,
    "premium": float(os.getenv("PREMIUM_BUDGET_USD", "0.25")) / _SHARES,
}
# Measured mean cost per call (launch plan, Capacity and router runs). Counted
# before the call, so a failed call still counts: the budget errs low.
COST_USD = {"qil_deepseek": 0.0003, "summary": 0.00013}


def _hour() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H")


def _day() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d")


_RANDOM_SALT = secrets.token_hex(16)


def client_key(ip: str) -> str:
    """Salted hash of the address. IPv6 is keyed by /64, since one home
    connection usually gets a whole /64 and could rotate through it."""
    try:
        addr = ipaddress.ip_address(ip)
        norm = str(ipaddress.ip_network(f"{addr}/64", strict=False)) if addr.version == 6 else str(addr)
    except ValueError:
        norm = ip
    # A public default would let anyone with the hashes work the addresses back out.
    # The servers must agree on it, so with the human check on its secret is the salt.
    salt = os.getenv("IP_HASH_SALT") or os.getenv("TURNSTILE_SECRET_KEY") or _RANDOM_SALT
    return hashlib.sha256(f"{salt}|{norm}".encode()).hexdigest()[:24]


def _take(key: str, amount: float, limit: float, ttl_s: int, fail_open: bool) -> bool:
    try:
        return get_store().take(key, amount, limit, ttl_s)
    except Exception as e:  # noqa: BLE001 - store outage, see module docstring
        logging.error("[limits] store error on %s (%s): %s", key.split(":")[0],
                      "allowing" if fail_open else "refusing", e)
        return fail_open


def search_refusal(ip: str, key_check: Callable[[], Optional[str]] = lambda: None) -> Optional[str]:
    """None if this search may run, else the message to show. BYOK included,
    since a BYOK search still uses compute. `key_check` runs between the two limits: a
    refused key takes none of the day's shared searches, but it does count for the visitor,
    so nobody can use the app to try out many keys."""
    if not RATE_LIMITS_ENABLED:
        return key_check()
    if not _take(f"ip_search:{client_key(ip)}:{_hour()}", 1, SEARCHES_PER_IP_HOUR, 3600, fail_open=True):
        return f"You have run {SEARCHES_PER_IP_HOUR} searches this hour. Please try again later."
    problem = key_check()
    if problem:
        return problem
    if not _take(f"day_searches:{_day()}", 1, SEARCHES_PER_DAY, 86400, fail_open=True):
        return "The app has reached today's search limit. Please come back tomorrow. Recent searches still load from the cache."
    return None


def summary_allowed(ip: str) -> bool:
    if not RATE_LIMITS_ENABLED:
        return True
    return _take(f"ip_summary:{client_key(ip)}:{_hour()}", 1, SUMMARIES_PER_IP_HOUR, 3600, fail_open=True)


def spend(budget: str, usd: float) -> bool:
    """Reserve `usd` from today's budget. False means skip the paid call."""
    return _take(f"spend_{budget}:{_day()}", usd, BUDGETS_USD[budget], 86400, fail_open=False)


def result_key(req) -> Optional[str]:
    """Cache key for a no-key search, None for BYOK (the user's own model
    ranked it, so it is not a result to hand to other users)."""
    if req.provider != "basic":
        return None
    norm = lambda t: re.sub(r"\s+", " ", (t or "").strip().lower())
    raw = "|".join([norm(req.query), norm(req.exclude), req.date_range, str(req.max_results), str(req.search_anyway)])
    return hashlib.sha256(raw.encode()).hexdigest()


# ---- Turnstile ----
# Cloudflare checks the browser once. The server then hands out its own signed
# pass for an hour, since a Turnstile token works only once and each search
# and summary would otherwise need a new challenge. The pass is tied to the
# client key, and both services check it with the same secret.
TURNSTILE_VERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
PASS_TTL_S = 3600


def turnstile_enabled() -> bool:
    return bool(os.getenv("TURNSTILE_SECRET_KEY", "").strip())


def _pass_sig(payload: str) -> str:
    key = hashlib.sha256(os.getenv("TURNSTILE_SECRET_KEY", "").strip().encode()).digest()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()[:32]


def issue_pass(token: str, ip: str) -> Optional[str]:
    """Verify a Turnstile token with Cloudflare, return a signed pass or None."""
    try:
        r = requests.post(TURNSTILE_VERIFY_URL, timeout=10, data={
            "secret": os.getenv("TURNSTILE_SECRET_KEY", "").strip(), "response": token, "remoteip": ip})
        ok = r.json().get("success") is True
    except Exception as e:  # noqa: BLE001 - Cloudflare unreachable: no pass
        logging.warning("[turnstile] verify failed: %s", e)
        return None
    if not ok:
        return None
    payload = f"{int(time.time()) + PASS_TTL_S}.{client_key(ip)}"
    return f"{payload}.{_pass_sig(payload)}"


def pass_ok(value: Optional[str], ip: str) -> bool:
    if not turnstile_enabled():
        return True
    try:
        exp, key, sig = (value or "").split(".")
        return (hmac.compare_digest(sig, _pass_sig(f"{exp}.{key}"))
                and key == client_key(ip) and int(exp) > time.time())
    except (ValueError, TypeError):  # TypeError: a letter outside ASCII in the signature
        return False
