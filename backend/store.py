"""Shared state for every Cloud Run instance (docs/launch-plan-2026-12.md, row L12).

Cloud Run runs several stateless instances, so a count kept in one process
differs per instance and resets on a cold start. With STORE_BACKEND=firestore
every counter, budget and cache lives in Firestore. The default, "memory", is
for local runs and tests only and logs a warning once.

Documents with a time limit carry `expire_at`. Firestore TTL policies on that
field delete them some hours after expiry, so reads check it too.
"""
import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from urllib.parse import quote


def _doc_id(key: str) -> str:
    """Firestore ids cannot contain "/" (old arXiv ids do, e.g. hep-th/9901001)."""
    return quote(key, safe="")


class MemoryStore:
    def __init__(self) -> None:
        self._docs: Dict[tuple, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _live(self, coll: str, key: str) -> Optional[Dict[str, Any]]:
        doc = self._docs.get((coll, key))
        if doc and doc.get("expire_at") is not None and doc["expire_at"] <= time.time():
            del self._docs[(coll, key)]
            return None
        return doc

    def take(self, key: str, amount: float, limit: float, ttl_s: int) -> bool:
        with self._lock:
            # Every search passes here. Without this, a result nobody asks for again stays for good.
            for k in [k for k, d in self._docs.items() if d.get("expire_at") and d["expire_at"] <= time.time()]:
                del self._docs[k]
            doc = self._live("counters", key)
            used = doc["n"] if doc else 0
            if used + amount > limit:
                return False
            self._docs[("counters", key)] = {"n": used + amount,
                                              "expire_at": doc["expire_at"] if doc else time.time() + ttl_s}
            return True

    def get(self, coll: str, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            doc = self._live(coll, key)
            return {k: v for k, v in doc.items() if k != "expire_at"} if doc else None

    def put(self, coll: str, key: str, doc: Dict[str, Any], ttl_s: Optional[int] = None) -> None:
        with self._lock:
            self._docs[(coll, key)] = {**doc, "expire_at": time.time() + ttl_s if ttl_s else None}

    def put_many(self, coll: str, docs: Dict[str, Dict[str, Any]], ttl_s: Optional[int] = None) -> None:
        for key, doc in docs.items():
            self.put(coll, key, doc, ttl_s)


class FirestoreStore:
    def __init__(self) -> None:
        from google.cloud import firestore  # type: ignore
        self._fs = firestore
        self._db = firestore.Client(project=os.getenv("FIRESTORE_PROJECT") or None)

    @staticmethod
    def _expiry(ttl_s: int) -> datetime:
        return datetime.now(timezone.utc) + timedelta(seconds=ttl_s)

    def take(self, key: str, amount: float, limit: float, ttl_s: int) -> bool:
        """Add `amount` to the counter if the total stays within `limit`.
        A transaction, so two instances cannot both take the last unit."""
        ref = self._db.collection("counters").document(_doc_id(key))

        @self._fs.transactional
        def _txn(tx) -> bool:
            snap = ref.get(transaction=tx)
            used = (snap.to_dict() or {}).get("n", 0) if snap.exists else 0
            if used + amount > limit:
                return False
            update: Dict[str, Any] = {"n": used + amount}
            if not snap.exists:
                update["expire_at"] = self._expiry(ttl_s)
            tx.set(ref, update, merge=True)
            return True

        return _txn(self._db.transaction())

    def get(self, coll: str, key: str) -> Optional[Dict[str, Any]]:
        snap = self._db.collection(coll).document(_doc_id(key)).get()
        if not snap.exists:
            return None
        doc = snap.to_dict()
        exp = doc.pop("expire_at", None)
        if exp is not None and exp <= datetime.now(timezone.utc):
            return None  # expired, TTL deletion not run yet
        return doc

    def put(self, coll: str, key: str, doc: Dict[str, Any], ttl_s: Optional[int] = None) -> None:
        data = dict(doc)
        if ttl_s:
            data["expire_at"] = self._expiry(ttl_s)
        self._db.collection(coll).document(_doc_id(key)).set(data)

    def put_many(self, coll: str, docs: Dict[str, Dict[str, Any]], ttl_s: Optional[int] = None) -> None:
        batch = self._db.batch()
        for key, doc in docs.items():
            data = dict(doc)
            if ttl_s:
                data["expire_at"] = self._expiry(ttl_s)
            batch.set(self._db.collection(coll).document(_doc_id(key)), data)
        batch.commit()


_store = None
_store_lock = threading.Lock()


def get_store():
    global _store
    with _store_lock:
        if _store is None:
            if os.getenv("STORE_BACKEND", "memory") == "firestore":
                _store = FirestoreStore()
            else:
                logging.warning("[store] STORE_BACKEND is not firestore: limits, budgets and caches are "
                                "per process. Fine locally, wrong on Cloud Run.")
                _store = MemoryStore()
        return _store
