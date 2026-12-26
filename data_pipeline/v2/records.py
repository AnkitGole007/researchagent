"""What a v2 paper record is (docs/data-layer-v2-design.md, sections 4, 6 and 16):
table schemas, identity resolution, survivorship and the admission rules.

Tables
  work_ids      one row per known identifier, mapped to our stable work_id
  papers_v2     the search table, rewritten only when a paper's text or core metadata changes
  paper_signals fast-changing numbers, kept apart so refreshes never rewrite papers_v2
Vectors are float32 for the pilot. float16 waits for the recall check in section 8.

Identity. A Candidate is one provider's view of one paper. The Resolver decides
which work_id each candidate belongs to:
1. any identifier already known: same paper
2. a DOI of the form 10.48550/arxiv.<id> counts as that arXiv id
3. no identifier match: same normalised title, same first-author family name,
   year within 1. A title match with a different author goes to the review
   list and gets its own work_id.
canonical() then builds one papers_v2 row from a work's candidates. Each field
has a fixed source priority, so a field never flips with the order jobs run.

Admission. OpenAlex sources on BLOCKED_SOURCES stay out of papers_v2, and venue_rule()
decides the rest.
"""
import hashlib
import json
import os
import re
import time
import unicodedata
import uuid
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import pyarrow as pa

# ---- Schemas ----
VECTOR_DIM = 768

WORK_IDS_SCHEMA = pa.schema([
    pa.field("scheme", pa.string()),      # doi, arxiv, openalex, s2, ...
    pa.field("value", pa.string()),       # normalised (norm_id)
    pa.field("work_id", pa.string()),
    pa.field("first_seen", pa.string()),
    pa.field("source", pa.string()),
])

PAPERS_V2_SCHEMA = pa.schema([
    pa.field("work_id", pa.string()),
    pa.field("arxiv_id", pa.string()),
    pa.field("doi", pa.string()),
    pa.field("openalex_id", pa.string()),
    pa.field("s2_paper_id", pa.string()),
    pa.field("dblp_key", pa.string()),
    pa.field("title", pa.string()),
    pa.field("abstract", pa.string()),
    pa.field("abstract_source", pa.string()),
    pa.field("abstract_license", pa.string()),
    pa.field("title_norm", pa.string()),
    pa.field("first_author_norm", pa.string()),
    pa.field("authors", pa.string()),     # JSON list of {name, openalex_author_id, s2_author_id}
    pa.field("author_count", pa.int32()),
    pa.field("venue", pa.string()),
    pa.field("venue_source", pa.string()),
    pa.field("venue_id", pa.string()),     # OpenAlex source id
    pa.field("admitted_by", pa.string()),  # venue_rule(): arxiv, dblp or core
    pa.field("venue_tier", pa.int8()),     # venue_tier(): 1 top venue, 2 every other admitted work
    pa.field("venue_tier_source", pa.string()),  # dblp or arxiv_comment, empty for tier 2
    pa.field("pub_date", pa.date32()),
    pa.field("date_precision", pa.string()),
    pa.field("year", pa.int32()),
    pa.field("arxiv_categories", pa.list_(pa.string())),
    pa.field("field_group", pa.string()),
    pa.field("work_type", pa.string()),
    pa.field("text_hash", pa.string()),
    pa.field("vector", pa.list_(pa.float32(), VECTOR_DIM)),
    pa.field("vector_source", pa.string()),
    pa.field("vector_text_hash", pa.string()),
    pa.field("has_vector", pa.bool_()),
    pa.field("is_landmark", pa.bool_()),
    pa.field("fame_tier", pa.int8()),
    pa.field("citation_tier", pa.int8()),
    pa.field("ingested_at", pa.string()),
    pa.field("content_updated_at", pa.string()),
])

PAPER_SIGNALS_SCHEMA = pa.schema([
    pa.field("work_id", pa.string()),
    pa.field("citation_count", pa.int32()),
    pa.field("citation_source", pa.string()),
    pa.field("max_author_citations", pa.int32()),
    pa.field("fame_source", pa.string()),
    pa.field("github_stars", pa.int32()),
    pa.field("hn_points", pa.int32()),
    pa.field("signals_updated_at", pa.string()),
])


# ---- Identity and survivorship ----
SOURCE_PRIORITY = {"arxiv": 0, "openalex": 1, "s2": 2}  # title, abstract, pub_date
ARXIV_DOI_PREFIX = "10.48550/arxiv."


_last_mint = [0, 0]  # (ms, sequence). ponytail: one writer process, no lock.


def uuid7() -> str:
    """Time-ordered id (RFC 9562 version 7, 12-bit counter in rand_a, method 1).
    The counter keeps ids from one process in mint order within a millisecond,
    which "older work_id wins" relies on. Python 3.13 has no uuid.uuid7."""
    ms = int(time.time() * 1000)
    if ms <= _last_mint[0]:
        ms, seq = _last_mint[0], _last_mint[1] + 1
        if seq > 0xFFF:
            ms, seq = ms + 1, 0
    else:
        seq = 0
    _last_mint[:] = [ms, seq]
    b = bytearray(ms.to_bytes(6, "big") + ((0x7 << 12) | seq).to_bytes(2, "big") + os.urandom(8))
    b[8] = (b[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(b)))


MIN_TITLE_TOKENS = 3  # shorter titles ("Editorial", "AI") are too common to match on


def norm_text(s: Optional[str]) -> str:
    """Accents folded, case folded, punctuation dropped. Letters of every script
    survive: an ASCII-only fold turned 817 non-Latin pilot titles into "" and
    made false title groups such as "ai" and "2026"."""
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s or "") if unicodedata.category(ch) != "Mn")
    return " ".join(re.findall(r"[^\W_]+", s.casefold()))


def norm_id(scheme: str, value: Optional[str]) -> str:
    if scheme == "dblp":
        return (value or "").strip()  # DBLP keys are case-sensitive (conf/aaai/LiuZ26)
    v = (value or "").strip().lower()
    if scheme == "doi":
        v = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", v)
    elif scheme == "arxiv":
        v = re.sub(r"v\d+$", "", re.sub(r"^arxiv:", "", v))
    elif scheme == "openalex":
        v = v.rsplit("/", 1)[-1]
    return v


@dataclass
class Candidate:
    source: str
    ids: Dict[str, str]
    title: str
    abstract: str = ""
    authors: List[dict] = field(default_factory=list)  # [{"name", "family", "openalex_author_id"}]
    pub_date: str = ""           # ISO date
    date_precision: str = "day"
    venue: str = ""
    venue_id: str = ""           # OpenAlex source id of the primary location
    venue_core: bool = False     # OpenAlex source.is_core (CWTS core journal list)
    comments: str = ""           # arXiv comments plus journal-ref ("Accepted at ICLR 2026")
    arxiv_categories: List[str] = field(default_factory=list)
    work_type: str = ""
    abstract_license: str = "unknown"
    field_group: str = ""
    citation_count: Optional[int] = None
    packed: bytes = b""          # abstract and authors, compressed by pack()

    def __post_init__(self):
        ids = {s: norm_id(s, v) for s, v in self.ids.items() if v}
        doi = ids.get("doi", "")
        if doi.startswith(ARXIV_DOI_PREFIX):
            ids.setdefault("arxiv", norm_id("arxiv", doi[len(ARXIV_DOI_PREFIX):]))
        self.ids = ids

    def pack(self) -> None:
        """Compress the two heavy fields. A 24-month build holds over a million candidates in memory."""
        self.packed = zlib.compress(json.dumps([self.abstract, self.authors]).encode(), 1)
        self.abstract, self.authors = "", []

    def unpack(self) -> None:
        if self.packed:
            self.abstract, self.authors = json.loads(zlib.decompress(self.packed))
            self.packed = b""

    @property
    def title_norm(self) -> str:
        return norm_text(self.title)

    @property
    def first_author_norm(self) -> str:
        if not self.authors:
            return ""
        a = self.authors[0]
        family = a.get("family") or (a.get("name") or "").split(" ")[-1]
        return norm_text(family)

    @property
    def year(self) -> int:
        return int(self.pub_date[:4]) if self.pub_date[:4].isdigit() else 0


class Resolver:
    def __init__(self) -> None:
        self.by_id: Dict[Tuple[str, str], str] = {}
        self.by_title: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)
        self.works: Dict[str, List[Candidate]] = {}
        self.review: List[dict] = []
        self.stats: Counter = Counter()
        self.alias: Dict[str, str] = {}  # merged-away work_id -> the work_id it joined

    def final(self, wid: str) -> str:
        while wid in self.alias:
            wid = self.alias[wid]
        return wid

    def resolve(self, cand: Candidate) -> str:
        hits = {self.by_id[(s, v)] for s, v in cand.ids.items() if (s, v) in self.by_id}
        if hits:
            wid = min(hits)  # uuid7 sorts by creation time: the older work_id wins
            for other in hits - {wid}:
                self._merge(other, wid)
            self.stats["match_id"] += 1
        else:
            wid = self._title_match(cand)
            if wid:
                self.stats["match_title_author_year"] += 1
            else:
                wid = uuid7()
                self.works[wid] = []
                self.stats["new_work"] += 1
        self.works[wid].append(cand)
        for key in cand.ids.items():
            self.by_id[key] = wid
        if cand.title_norm:
            self.by_title[cand.title_norm].append((wid, cand.first_author_norm, cand.year))
        return wid

    def _title_match(self, cand: Candidate) -> Optional[str]:
        if len(cand.title_norm.split()) < MIN_TITLE_TOKENS or not cand.first_author_norm:
            return None
        for wid, author, year in self.by_title.get(cand.title_norm, []):
            if author == cand.first_author_norm and abs(year - cand.year) <= 1:
                return wid
            self.review.append({"title": cand.title, "source": cand.source, "ids": cand.ids,
                                "other_work_id": wid, "other_author": author, "author": cand.first_author_norm})
        return None

    def _merge(self, old: str, keep: str) -> None:
        """Two known works turned out to be one paper: fold `old` into `keep`."""
        self.works[keep].extend(self.works.pop(old))
        self.alias[old] = keep
        for key, wid in self.by_id.items():
            if wid == old:
                self.by_id[key] = keep
        for entries in self.by_title.values():
            entries[:] = [(keep if w == old else w, a, y) for w, a, y in entries]
        self.stats["merged_works"] += 1


def _first(cands: List[Candidate], attr: str, order: Dict[str, int]):
    for c in sorted(cands, key=lambda c: order.get(c.source, 9)):
        v = getattr(c, attr)
        if v:
            return v, c
    return None, None


def canonical(work_id: str, cands: List[Candidate], now: str) -> dict:
    """One papers_v2 row (minus the vector fields) from a work's candidates."""
    title, _ = _first(cands, "title", SOURCE_PRIORITY)
    abstract, abs_c = _first(cands, "abstract", SOURCE_PRIORITY)
    pub_date, date_c = _first(cands, "pub_date", SOURCE_PRIORITY)
    venue, venue_c = _first(cands, "venue", {"dblp": 0, "openalex": 1, "s2": 2})
    # Authors: OpenAlex first, since it carries author ids; arXiv names otherwise.
    authors, _ = _first(cands, "authors", {"openalex": 0, "arxiv": 1, "s2": 2})
    cats, _ = _first(cands, "arxiv_categories", {"arxiv": 0})
    wtype, _ = _first(cands, "work_type", {"openalex": 0, "arxiv": 1})
    group, _ = _first(cands, "field_group", {"openalex": 0, "arxiv": 1})
    ids: Dict[str, str] = {}
    for c in sorted(cands, key=lambda c: SOURCE_PRIORITY.get(c.source, 9)):
        for s, v in c.ids.items():
            ids.setdefault(s, v)
    # A publisher DOI beats arXiv's own DataCite DOI 10.48550/arxiv.*
    dois = [c.ids["doi"] for c in cands if c.ids.get("doi")]
    ids["doi"] = next((d for d in dois if not d.startswith(ARXIV_DOI_PREFIX)), dois[0] if dois else "")
    title_norm = norm_text(title)
    authors = authors or []
    return {
        "work_id": work_id,
        "arxiv_id": ids.get("arxiv", ""),
        "doi": ids.get("doi", ""),
        "openalex_id": ids.get("openalex", ""),
        "s2_paper_id": ids.get("s2", ""),
        "dblp_key": ids.get("dblp", ""),
        "title": title or "",
        "abstract": abstract or "",
        "abstract_source": abs_c.source if abs_c else "",
        "abstract_license": abs_c.abstract_license if abs_c else "unknown",
        "title_norm": title_norm,
        "first_author_norm": next((c.first_author_norm for c in cands if c.first_author_norm), ""),
        "authors": json.dumps([{"name": a.get("name", ""), "openalex_author_id": a.get("openalex_author_id", ""),
                                "s2_author_id": a.get("s2_author_id", "")} for a in authors]),
        "author_count": len(authors),
        "venue": venue or "",
        "venue_source": venue_c.source if venue_c else "",
        "venue_id": next((c.venue_id for c in cands if c.venue_id), ""),
        "admitted_by": "",
        "venue_tier": 2,
        "venue_tier_source": "",
        "pub_date": pub_date or None,
        "date_precision": date_c.date_precision if date_c else "",
        "year": int(pub_date[:4]) if pub_date else 0,
        "arxiv_categories": cats or [],
        "field_group": group or "",
        "work_type": wtype or "",
        "text_hash": hashlib.sha256(f"{title_norm}|{norm_text(abstract)}".encode()).hexdigest()[:32],
        "is_landmark": False,
        "ingested_at": now,
        "content_updated_at": now,
    }


# ---- Admission: OpenAlex sources kept out of papers_v2 ----
# Decided by the user 2026-12-16 (design doc section 16). Matched on the work's
# primary location. A blocked paper that is also on arXiv still comes in through
# the arXiv harvest. Counts are March 2026 works in the OpenAlex gate, before blocking.
BLOCKED_SOURCES = {
    # Upload sites with no review
    "S4306400562": "Zenodo",                    # 4,876
    "S4306525896": "Research Square",           # 328
    "S4306401127": "OSF Preprints",             # 219
    # Student-project journals
    "S2764566388": "IJRASET",                   # 284
    "S4387282513": "IRJMETS",                   # 274
    "S4210240841": "IJSREM",                    # 274
    "S4210239397": "JATI (Jurnal Mahasiswa Teknik Informatika)",  # 164
}


def is_blocked(source_id: str) -> bool:
    return source_id in BLOCKED_SOURCES


# ---- Admission: venue rule (user, 2026-12-17, design doc 17.11) ----
VENUE_DBLP_SHARE = 0.2  # a venue counts as DBLP-listed when this share of its papers in the build is in DBLP


def venue_rule(works: Dict[str, List[Candidate]], dblp: Dict[str, Dict[str, str]]) -> Dict[str, str]:
    """Why each work gets in: "arxiv" (any arXiv id), "dblp" (the paper or its venue is in the
    DBLP dump), "core" (OpenAlex core source), else "cut". Cut works stay in the raw pages only.
    ponytail: the venue share is counted inside one build. A daily build sees a few papers per
    venue, so the daily job needs a venue table kept across runs, plus the monthly re-score."""
    def in_dblp(cands: List[Candidate]) -> bool:
        return any(c.ids.get("doi", "") in dblp["doi"] or (c.title_norm and c.title_norm in dblp["title"]) for c in cands)

    def venue_of(cands: List[Candidate]) -> str:
        return next((c.venue_id for c in cands if c.venue_id), "")

    found: Dict[str, bool] = {}
    venue: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for wid, cands in works.items():
        if not any(c.ids.get("arxiv") for c in cands):
            found[wid] = in_dblp(cands)
            v = venue[venue_of(cands)]
            v[0] += 1
            v[1] += found[wid]
    out = {}
    for wid, cands in works.items():
        n, m = venue.get(venue_of(cands), (0, 0)) if venue_of(cands) else (0, 0)
        if wid not in found:
            out[wid] = "arxiv"
        elif found[wid] or (n and m / n >= VENUE_DBLP_SHARE):
            out[wid] = "dblp"
        elif any(c.venue_core for c in cands):
            out[wid] = "core"
        else:
            out[wid] = "cut"
    return out


# ---- Top-venue tier (design doc 17.14). List approved by the user on 2026-12-18 ----
# Our own list of DBLP key prefixes. A list of venue names is a fact, so no ranking's licence
# applies. Seeded from the venues March 2026 papers came from (DBLP keys and arXiv comments),
# then filled out per area with the venues the field usually calls top.
TOP_VENUES = {
    # Machine learning and AI
    "conf/nips": "NeurIPS", "conf/icml": "ICML", "conf/iclr": "ICLR", "conf/aaai": "AAAI",
    "conf/ijcai": "IJCAI", "conf/colt": "COLT", "conf/aistats": "AISTATS", "conf/uai": "UAI",
    "conf/atal": "AAMAS", "journals/jmlr": "JMLR", "journals/tmlr": "TMLR", "journals/ai": "AIJ",
    "journals/pami": "TPAMI",
    # Vision
    "conf/cvpr": "CVPR", "conf/iccv": "ICCV", "conf/eccv": "ECCV", "journals/ijcv": "IJCV",
    # Language
    "conf/acl": "ACL", "conf/emnlp": "EMNLP", "conf/naacl": "NAACL", "journals/tacl": "TACL",
    # Data mining, web, retrieval, databases
    "conf/kdd": "KDD", "conf/www": "WWW", "conf/sigir": "SIGIR", "conf/wsdm": "WSDM", "conf/icdm": "ICDM",
    "conf/recsys": "RecSys", "conf/sigmod": "SIGMOD", "journals/pacmmod": "SIGMOD", "journals/pvldb": "VLDB",
    "conf/icde": "ICDE", "conf/pods": "PODS", "journals/tkde": "TKDE",
    # Systems, architecture, networks
    "conf/osdi": "OSDI", "conf/sosp": "SOSP", "conf/nsdi": "NSDI", "conf/eurosys": "EuroSys",
    "conf/usenix": "USENIX ATC", "conf/fast": "FAST", "conf/asplos": "ASPLOS", "conf/isca": "ISCA",
    "conf/micro": "MICRO", "conf/hpca": "HPCA", "conf/sc": "SC", "conf/sigcomm": "SIGCOMM",
    "conf/mobicom": "MobiCom", "conf/infocom": "INFOCOM",
    # Security
    "conf/ccs": "CCS", "conf/uss": "USENIX Security", "conf/sp": "IEEE S&P", "conf/ndss": "NDSS",
    # Theory
    "conf/stoc": "STOC", "conf/focs": "FOCS", "conf/soda": "SODA", "conf/icalp": "ICALP",
    "conf/compgeom": "SoCG",
    # Programming languages and software engineering
    "journals/pacmpl": "PLDI/POPL/OOPSLA", "conf/pldi": "PLDI", "conf/popl": "POPL", "conf/icse": "ICSE",
    "conf/sigsoft": "FSE", "journals/pacmse": "FSE", "conf/kbse": "ASE", "conf/issta": "ISSTA",
    "journals/tse": "TSE",
    # HCI and graphics
    "conf/chi": "CHI", "conf/uist": "UIST", "journals/tog": "SIGGRAPH/TOG", "journals/tvcg": "TVCG",
    # Robotics and medical imaging
    "conf/icra": "ICRA", "conf/iros": "IROS", "conf/rss": "RSS", "conf/corl": "CoRL",
    "journals/trob": "T-RO", "journals/ijrr": "IJRR", "conf/miccai": "MICCAI",
}
# Names authors write in arXiv comments, mapped to the same prefixes.
_COMMENT_NAMES = {"NeurIPS": "conf/nips", "NIPS": "conf/nips", "IEEE S&P": "conf/sp", "S&P": "conf/sp",
                  "Oakland": "conf/sp", "USENIX Security": "conf/uss", "SIGGRAPH": "journals/tog",
                  "OOPSLA": "journals/pacmpl", "PLDI": "journals/pacmpl", "POPL": "journals/pacmpl",
                  "The Web Conference": "conf/www", "VLDB": "journals/pvldb", "FSE": "conf/sigsoft"}
for _prefix, _name in TOP_VENUES.items():
    if "/" not in _name and " " not in _name:
        _COMMENT_NAMES.setdefault(_name, _prefix)
# A venue name followed by a year ("ICLR 2026", "CVPR'26"), so "RSS feed" or "CHI EA" never count.
_COMMENT_VENUE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(n) for n in sorted(_COMMENT_NAMES, key=len, reverse=True))
                            + r")\s*'?\s*(?:20)?2\d\b")
_COMMENT_ACCEPTED = re.compile(r"accepted|to appear|published|camera[- ]ready|in proceedings", re.I)
# Side tracks share the main venue's DBLP prefix. They stay tier 2.
_LESSER_TRACK = re.compile(r"workshop|findings|companion|demo|poster|adjunct|extended abstract|late[- ]breaking|"
                           r"short paper|student|doctoral|tutorial|\bWS\b|\bEA\b|\w@\s*\w", re.I)  # "AIWILD@NeurIPS'26" is a workshop


def _top_prefix(key: str) -> str:
    prefix = "/".join(key.split("/")[:2])
    return prefix if prefix in TOP_VENUES else ""


# AAAI's OAI sets name the track. These sit in the main AAAI volume but are not main-track papers.
AAAI_SIDE_TRACK = re.compile(r"Student|Undergraduate|Doctoral|Demonstration|EAAI|IAAI|Senior Member|New Faculty|"
                             r"Short Papers|What's Hot|Sister Conference|Errata|Frontmatter", re.I)


def venue_tier(cands: List[Candidate], dblp: Dict[str, Dict[str, str]],
               extra: Optional[Dict[str, object]] = None) -> Tuple[int, str, str, str]:
    """(tier, source, dblp_key, dblp_venue) for one admitted work. Tier 1 when the DBLP dump
    places the paper in a main track of a TOP_VENUES venue, or when its arXiv comments say it
    was accepted at one, or when CVF lists it in a CVPR or ICCV main conference. Otherwise tier 2.
    S2's DBLP key alone carries no track name, so it only counts when the dump has not seen the
    paper. `extra`: "aaai_side" (DOIs in AAAI side tracks), "cvf_arxiv" and "cvf_title" (to venue).
    ponytail: comments are the authors' own claim. The dump confirms them on a later monthly re-score."""
    hit = ""
    for c in cands:
        hit = dblp["doi"].get(c.ids.get("doi", ""), "") or (dblp["title"].get(c.title_norm, "") if c.title_norm else "")
        if hit:
            break
    key, book = hit.split("\t", 1) if hit else ("", "")
    extra = extra or {}
    aaai_side = any(c.ids.get("doi", "") in extra.get("aaai_side", ()) for c in cands)
    if key and _top_prefix(key) and not _LESSER_TRACK.search(book) and not aaai_side:
        return 1, "dblp", key, book
    s2_key = next((c.ids["dblp"] for c in cands if c.ids.get("dblp") and not c.ids["dblp"].startswith("journals/corr")), "")
    if not key and s2_key and _top_prefix(s2_key) and not aaai_side:
        return 1, "dblp", s2_key, ""
    for c in cands:
        cvf = extra.get("cvf_arxiv", {}).get(c.ids.get("arxiv", "")) or \
            (extra.get("cvf_title", {}).get(c.title_norm) if c.title_norm else None)
        if cvf:
            return 1, "cvf", key or s2_key, book or cvf
    for c in cands:
        if c.comments and _COMMENT_ACCEPTED.search(c.comments) and not _LESSER_TRACK.search(c.comments) \
                and _COMMENT_VENUE.search(c.comments):
            return 1, "arxiv_comment", key or s2_key, book
    return 2, "", key or s2_key, book

