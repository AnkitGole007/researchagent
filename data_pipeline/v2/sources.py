"""Provider fetchers for data layer v2 (docs/data-layer-v2-design.md, sections 4.1 and 5).

Every response is saved raw (gzipped) before parsing, so the tables can be
rebuilt or a parser bug replayed without fetching again. S2 vectors are the
one exception: they go straight into papers_v2, and only the S2 ids and counts
are kept raw, since 768 floats per paper would dwarf everything else.
"""
import gzip
import html
import json
import logging
import os
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import requests

from .records import AAAI_SIDE_TRACK, VECTOR_DIM, Candidate, norm_text

log = logging.getLogger(__name__)
UA = {"User-Agent": "ResearchAgent-data-v2/0.1"}

# ---- arXiv OAI-PMH ----
ARXIV_OAI = "https://oaipmh.arxiv.org/oai"
ARXIV_DELAY_S = 3.0  # arXiv asks for at most one request every 3 seconds
_NS = {"oai": "http://www.openarchives.org/OAI/2.0/", "ax": "http://arxiv.org/OAI/arXiv/"}


def _get(url: str, params: dict, tries: int = 6, delay_s: float = 0.0, headers: Optional[dict] = None) -> requests.Response:
    """GET with bounded retries on 429 and every 5xx. Honours Retry-After. AAAI's OAI server
    sometimes returns a one-off 500 partway through a harvest."""
    for attempt in range(tries):
        if delay_s:
            time.sleep(delay_s)
        try:
            r = requests.get(url, params=params, headers={**UA, **(headers or {})}, timeout=120)
        except requests.RequestException as e:
            log.warning("GET %s failed (%s), attempt %d", url, e, attempt + 1)
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            wait = float(r.headers.get("Retry-After") or 10 * (attempt + 1))
            log.info("%s %d, waiting %.0f s", url, r.status_code, wait)
            time.sleep(min(wait, 120))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"GET {url} failed after {tries} tries")


def _text(el, path: str) -> str:
    found = el.find(path, _NS)
    return " ".join((found.text or "").split()) if found is not None else ""


def parse_arxiv_record(rec) -> Optional[Candidate]:
    meta = rec.find("oai:metadata/ax:arXiv", _NS)
    if meta is None:  # deleted record
        return None
    authors = []
    for a in meta.findall("ax:authors/ax:author", _NS):
        family, given = _text(a, "ax:keyname"), _text(a, "ax:forenames")
        authors.append({"name": f"{given} {family}".strip(), "family": family})
    cats = _text(meta, "ax:categories").split()
    return Candidate(
        source="arxiv",
        ids={"arxiv": _text(meta, "ax:id"), "doi": _text(meta, "ax:doi").split(" ")[0]},
        title=_text(meta, "ax:title"),
        abstract=_text(meta, "ax:abstract"),
        authors=authors,
        pub_date=_text(meta, "ax:created"),  # v1 date
        arxiv_categories=cats,
        work_type="preprint",
        abstract_license=_text(meta, "ax:license") or "arxiv-default",
        field_group=cats[0] if cats else "",
        comments=" ".join(x for x in (_text(meta, "ax:comments"), _text(meta, "ax:journal-ref")) if x),
    )


def arxiv_oai(from_date: str, until_date: str, raw_dir: Path) -> Iterator[Candidate]:
    """Every record in set `cs` whose OAI datestamp (last change) is in the window."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    params = {"verb": "ListRecords", "set": "cs", "metadataPrefix": "arXiv", "from": from_date, "until": until_date}
    page = 0
    while True:
        r = _get(ARXIV_OAI, params, delay_s=ARXIV_DELAY_S)
        (raw_dir / f"page-{page:05d}.xml.gz").write_bytes(gzip.compress(r.content))
        root = ET.fromstring(r.content)
        for rec in root.iterfind(".//oai:record", _NS):
            cand = parse_arxiv_record(rec)
            if cand:
                yield cand
        token = root.find(".//oai:resumptionToken", _NS)
        if token is None or not (token.text or "").strip():
            return
        params = {"verb": "ListRecords", "resumptionToken": token.text.strip()}
        page += 1
        if page % 20 == 0:
            log.info("[arxiv] %d pages, cursor %s of %s", page, token.get("cursor"), token.get("completeListSize"))


def arxiv_raw(raw_dir: Path) -> Iterator[Candidate]:
    """Re-parse saved arXiv pages instead of fetching again."""
    for p in sorted(raw_dir.glob("page-*.xml.gz")):
        root = ET.fromstring(gzip.decompress(p.read_bytes()))
        for rec in root.iterfind(".//oai:record", _NS):
            cand = parse_arxiv_record(rec)
            if cand:
                yield cand


# ---- OpenAlex ----
OPENALEX = "https://api.openalex.org/works"
OPENALEX_ARXIV_SOURCE = "S4306400194"
OPENALEX_SELECT = ("id,doi,display_name,publication_date,type,primary_topic,authorships,"
                   "abstract_inverted_index,locations,primary_location,best_oa_location,cited_by_count")


def abstract_from_inverted(inv: Optional[Dict[str, List[int]]]) -> str:
    if not inv:
        return ""
    pos = {p: w for w, ps in inv.items() for p in ps}
    return " ".join(pos[i] for i in sorted(pos))


def openalex_date_precision(d: str) -> str:
    """OpenAlex writes a year-only date as January 1 and a month-only date as the 1st. In the 24-month
    build 69,698 works sat on January 1, and 45,188 on another 1st where about 9,700 were expected.
    A true 1st of the month is marked too coarse, which is the safe side."""
    return "year" if d.endswith("-01-01") else "month" if d.endswith("-01") else "day"


def openalex_to_candidate(w: dict) -> Candidate:
    arxiv_id = ""
    for loc in w.get("locations") or []:
        src = (loc.get("source") or {}).get("id") or ""
        url = loc.get("landing_page_url") or ""
        if src.endswith(OPENALEX_ARXIV_SOURCE) and "arxiv.org/abs/" in url:
            arxiv_id = url.split("arxiv.org/abs/")[-1]
            break
    primary = w.get("primary_location") or {}
    psrc = primary.get("source") or {}
    venue = "" if (psrc.get("id") or "").endswith(OPENALEX_ARXIV_SOURCE) else (psrc.get("display_name") or "")
    topic = w.get("primary_topic") or {}
    return Candidate(
        source="openalex",
        ids={"openalex": w.get("id"), "doi": w.get("doi"), "arxiv": arxiv_id},
        title=" ".join((w.get("display_name") or "").split()),
        abstract=abstract_from_inverted(w.get("abstract_inverted_index")),
        authors=[{"name": (a.get("author") or {}).get("display_name") or "",
                  "openalex_author_id": ((a.get("author") or {}).get("id") or "").rsplit("/", 1)[-1]}
                 for a in w.get("authorships") or []],
        pub_date=w.get("publication_date") or "",
        date_precision=openalex_date_precision(w.get("publication_date") or ""),
        venue=venue,
        venue_id=(psrc.get("id") or "").rsplit("/", 1)[-1],
        # Core alone let in journals no other list carries (blind sample: quality 0.95 vs 1.72 with
        # 2 or more lists, design doc 17.20), so core counts only with one more national list.
        venue_core=bool(psrc.get("is_core")) and len(psrc.get("listed_in") or []) >= 2,
        work_type=w.get("type") or "",
        abstract_license=((w.get("best_oa_location") or {}).get("license") or primary.get("license") or "unknown"),
        field_group=(topic.get("subfield") or {}).get("display_name") or "",
        citation_count=w.get("cited_by_count"),
    )


def openalex_works(filter_: str, api_key: str, raw_dir: Path) -> Iterator[Candidate]:
    """Cursor-paged /works. One list call costs about $0.0001 of the free daily credit."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    params = {"filter": filter_, "per_page": 200, "cursor": "*", "select": OPENALEX_SELECT, "api_key": api_key}
    page = 0
    while params["cursor"]:
        r = _get(OPENALEX, params, delay_s=0.1)
        body = r.json()
        results = body.get("results") or []
        with gzip.open(raw_dir / f"page-{page:05d}.jsonl.gz", "wt", encoding="utf-8") as f:
            for w in results:
                f.write(json.dumps(w) + "\n")
        for w in results:
            yield openalex_to_candidate(w)
        params["cursor"] = (body.get("meta") or {}).get("next_cursor") if results else None
        page += 1
        if page % 25 == 0:
            log.info("[openalex] %d pages, %s total", page, (body.get("meta") or {}).get("count"))


def openalex_raw(raw_dir: Path) -> Iterator[Candidate]:
    """Re-parse saved OpenAlex pages instead of fetching again."""
    for p in sorted(raw_dir.glob("page-*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                yield openalex_to_candidate(json.loads(line))


def openalex_count(filter_: str, api_key: str) -> int:
    r = _get(OPENALEX, {"filter": filter_, "per_page": 1, "select": "id", "api_key": api_key})
    return int(r.json()["meta"]["count"])


# ---- Semantic Scholar ----
S2_BATCH = "https://api.semanticscholar.org/graph/v1/paper/batch"
S2_FIELDS = "paperId,externalIds,citationCount,embedding.specter_v2"


def s2_batch(ids: List[str], api_key: str, raw_dir: Path, tag: str) -> List[Optional[dict]]:
    """Up to 500 ids ("ARXIV:..." or "DOI:...") per call, about one call a second.
    Returns one entry per id, None where S2 has no paper. "has_vector" says whether row i of
    <tag>.npy holds its vector: vectors stay on disk, since a million Python lists need 25 GB.
    A saved batch that asked for the same ids is reused, so a crashed build resumes."""
    import numpy as np  # only here: the OpenReview check on a CI runner installs no numpy
    raw_dir.mkdir(parents=True, exist_ok=True)
    saved, npy = raw_dir / f"{tag}.jsonl.gz", raw_dir / f"{tag}.npy"
    if saved.exists() and npy.exists():
        try:
            with gzip.open(saved, "rt", encoding="utf-8") as f:
                old = [json.loads(line) for line in f]
            if [r["id"] for r in old] == ids:
                return [r["paper"] for r in old]
        except (EOFError, OSError, ValueError):
            pass  # cut off mid-write: ask again
    for attempt in range(6):
        time.sleep(1.1)
        r = requests.post(S2_BATCH, params={"fields": S2_FIELDS}, json={"ids": ids},
                          headers={**UA, "x-api-key": api_key}, timeout=120)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        body = r.json()
        vecs = np.zeros((len(ids), VECTOR_DIM), dtype="float32")
        out: List[Optional[dict]] = []
        for i, p in enumerate(body):
            slim = {k: v for k, v in (p or {}).items() if k != "embedding"}
            vec = ((p or {}).get("embedding") or {}).get("vector")
            if slim:
                slim["has_vector"] = bool(vec) and len(vec) == VECTOR_DIM
                if slim["has_vector"]:
                    vecs[i] = vec
            out.append(slim or None)
        np.save(npy, vecs)
        with gzip.open(saved, "wt", encoding="utf-8") as f:
            for i, p in zip(ids, out):
                f.write(json.dumps({"id": i, "paper": p}) + "\n")
        return out
    raise RuntimeError("S2 batch failed after 6 tries")


# ---- DBLP monthly dump (CC0, https://dblp.org/xml/dblp.xml.gz, about 1.1 GB) ----
DBLP_MAX_AGE_DAYS = 45  # an older dump would push every new conference paper out (design doc 17.5)
_DBLP_TYPES = "article|inproceedings|proceedings|incollection|book|phdthesis|mastersthesis|www|data"
_DBLP_START = re.compile(r'^<(' + _DBLP_TYPES + r')\b[^>]*\bkey="([^"]+)"')
_DBLP_FIELD = re.compile(r"<(year|ee|title|booktitle|journal)\b[^>]*>(.*?)</\1>")
_DBLP_SPLIT = re.compile(r"(</(?:" + _DBLP_TYPES + r")>)<")  # one record often closes on the next one's line
_TAG = re.compile(r"<[^>]+>")


def dblp_index(dump: Path, min_year: int) -> Dict[str, Dict[str, str]]:
    """{"doi": {doi: "key<TAB>venue"}, "title": {title_norm: "key<TAB>venue"}} for papers from min_year on, without
    journals/corr (DBLP's arXiv mirror, which says nothing about the venue). A line scan,
    not an XML parse: about 4.5 minutes for 13M records. Cached beside the dump."""
    age_days = (time.time() - dump.stat().st_mtime) / 86400
    if age_days > DBLP_MAX_AGE_DAYS:
        raise RuntimeError(f"DBLP dump {dump} is {age_days:.0f} days old (limit {DBLP_MAX_AGE_DAYS}): download a new one")
    cache = dump.with_name(f"{dump.name}.index2-{min_year}-{int(dump.stat().st_mtime)}.json.gz")
    if cache.exists():
        with gzip.open(cache, "rt", encoding="utf-8") as f:
            return json.load(f)
    out: Dict[str, Dict[str, str]] = {"doi": {}, "title": {}}
    cur: Optional[dict] = None
    with gzip.open(dump, "rt", encoding="iso-8859-1") as f:  # non-ASCII arrives as HTML entities
        for raw in f:
            for line in _DBLP_SPLIT.sub(r"\1\n<", raw).split("\n"):
                m = _DBLP_START.match(line)
                if m:
                    cur = {"type": m.group(1), "key": m.group(2), "ee": []}
                if cur is None:
                    continue
                for k, v in _DBLP_FIELD.findall(line):
                    if k == "ee":
                        cur["ee"].append(v)
                    else:
                        cur[k] = html.unescape(_TAG.sub("", v))
                if line.rstrip().endswith(f"</{cur['type']}>"):
                    if (cur["type"] in ("inproceedings", "article", "incollection") and cur.get("year", "0") >= str(min_year)
                            and not cur["key"].startswith("journals/corr/")):
                        val = f"{cur['key']}\t{cur.get('booktitle') or cur.get('journal') or ''}"
                        for e in cur["ee"]:
                            if "doi.org/" in e:
                                out["doi"][e.split("doi.org/", 1)[1].lower()] = val
                        t = norm_text(cur.get("title", "").rstrip("."))
                        if t:
                            out["title"].setdefault(t, val)
                    cur = None
    with gzip.open(cache, "wt", encoding="utf-8") as f:
        json.dump(out, f)
    log.info("dblp: %d DOIs, %d titles from %d on", len(out["doi"]), len(out["title"]), min_year)
    return out


# ---- AAAI proceedings, OJS OAI-PMH (design doc 17.16). Gives each paper's track as an OAI set ----
AAAI_OAI = "https://ojs.aaai.org/index.php/AAAI/oai"
_OAI = {"oai": "http://www.openarchives.org/OAI/2.0/", "dc": "http://purl.org/dc/elements/1.1/"}


def _oai_xml(params: dict) -> ET.Element:
    r = _get(AAAI_OAI, params, delay_s=1.0)
    if "xml" not in r.headers.get("content-type", ""):  # a bot-check page comes back as HTML with status 200
        raise RuntimeError(f"AAAI OAI returned {r.headers.get('content-type')} instead of XML: blocked?")
    return ET.fromstring(r.content)


def aaai_side_tracks(raw_dir: Path) -> Iterator[dict]:
    """Every record, all years, in the AAAI sets whose name is a side track (AAAI_SIDE_TRACK),
    harvested set by set and saved raw. Only these are needed: the tier drops them. A full
    ListRecords harvest is not used, because AAAI's server returns 500 on one page of it
    every time (2026-12-18), most likely one broken record."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    sets: Dict[str, str] = {}
    params = {"verb": "ListSets"}
    while True:  # ListSets is paged too, 100 sets a page
        root = _oai_xml(params)
        sets.update({s.findtext("oai:setSpec", "", _OAI): s.findtext("oai:setName", "", _OAI)
                     for s in root.iterfind(".//oai:set", _OAI)})
        token = root.find(".//oai:resumptionToken", _OAI)
        if token is None or not (token.text or "").strip():
            break
        params = {"verb": "ListSets", "resumptionToken": token.text.strip()}
    log.info("aaai: %d sets, %d side tracks", len(sets), sum(bool(AAAI_SIDE_TRACK.search(n)) for n in sets.values()))
    page = 0
    for spec in sorted(s for s, name in sets.items() if AAAI_SIDE_TRACK.search(name)):
        params = {"verb": "ListRecords", "metadataPrefix": "oai_dc", "set": spec}
        while True:
            root = _oai_xml(params)
            if root.find(".//oai:error", _OAI) is not None:  # noRecordsMatch for an empty set
                break
            (raw_dir / f"page-{page:05d}.xml.gz").write_bytes(gzip.compress(ET.tostring(root)))
            page += 1
            yield from _aaai_records(root)
            token = root.find(".//oai:resumptionToken", _OAI)
            if token is None or not (token.text or "").strip():
                break
            params = {"verb": "ListRecords", "resumptionToken": token.text.strip()}


def _aaai_records(root: ET.Element) -> Iterator[dict]:
    for rec in root.iterfind(".//oai:record", _OAI):
        doi = next((i.text.strip().lower() for i in rec.iterfind(".//dc:identifier", _OAI)
                    if i.text and i.text.strip().startswith("10.")), "")
        if doi:
            yield {"doi": doi, "set": rec.findtext("oai:header/oai:setSpec", "", _OAI),
                   "title": rec.findtext(".//dc:title", "", _OAI)}


def aaai_raw(raw_dir: Path) -> Iterator[dict]:
    for p in sorted(raw_dir.glob("page-*.xml.gz")):
        yield from _aaai_records(ET.fromstring(gzip.decompress(p.read_bytes())))


# ---- CVF Open Access (CVPR, ICCV main conference). One page per conference and year ----
CVF = "https://openaccess.thecvf.com"
_CVF_ARXIV = re.compile(r"arxiv\.org/abs/(\d{4}\.\d{4,5})")


_DBLP_CVF = re.compile(r"conf/(cvpr|iccv)/[^\t]*?(\d\d)[a-z]*\t(?:CVPR|ICCV)$")  # main volume only, "CVPR Workshops" fails


def cvf_wanted(years: Iterable[int], dblp: Dict[str, Dict[str, str]], raw_dir: Path) -> List[str]:
    """The conferences to read from CVF: saved pages, and those the DBLP dump does not list yet.
    CVF answers some automated requests with 403 (2026-12-25), so it gets no request DBLP makes needless."""
    listed: Dict[str, int] = {}
    for val in dblp["title"].values():
        m = _DBLP_CVF.match(val)
        if m:
            conf = f"{m.group(1).upper()}20{m.group(2)}"
            listed[conf] = listed.get(conf, 0) + 1
    confs = [f"CVPR{y}" for y in years] + [f"ICCV{y}" for y in years if y % 2]
    return [c for c in confs if (raw_dir / f"{c}.html.gz").exists() or listed.get(c, 0) < 1000]


def cvf_papers(conf_year: str, raw_dir: Path) -> List[dict]:
    """[{"title_norm", "arxiv", "venue"}] for one main-conference page such as "CVPR2025".
    A page that does not exist yet (404) gives []. A page that exists but lists no paper
    raises, since that means a layout change or a bot-check page. Saved pages are final."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{conf_year}.html.gz"
    if path.exists():
        html_text = gzip.decompress(path.read_bytes()).decode("utf-8")
    else:
        time.sleep(2.0)
        r = requests.get(f"{CVF}/{conf_year}", params={"day": "all"}, headers=UA, timeout=120)
        if r.status_code == 404:
            return []
        r.raise_for_status()
        html_text = r.text
    blocks = html_text.split('<dt class="ptitle">')[1:]
    if not blocks:
        raise RuntimeError(f"CVF {conf_year}: no papers on the page, layout change or blocked?")
    if not path.exists():
        path.write_bytes(gzip.compress(html_text.encode("utf-8")))
    venue = re.sub(r"(\D+)(\d+)", r"\1 \2", conf_year)
    out = []
    for b in blocks:
        m = re.search(r"<a [^>]*>(.*?)</a>", b, re.S)
        ax = _CVF_ARXIV.search(b)
        out.append({"title_norm": norm_text(html.unescape(_TAG.sub("", m.group(1))) if m else ""),
                    "arxiv": ax.group(1) if ax else "", "venue": venue})
    return out


# ---- OpenReview, read-only (design doc 17.19 and 17.21) ----
# Tokens carry no scopes: one can do anything its account can. So this module only ever sends
# GET to /notes, never logs or prints a token, and the token is minted by the user in their own
# terminal (openreview_mint_token), lasts at most 1 week, and lives outside the repository.
OPENREVIEW = "https://api2.openreview.net"
OPENREVIEW_TOKEN_FILE = Path.home() / ".openreview" / "token"


def openreview_token() -> str:
    """OPENREVIEW_TOKEN (GitHub Actions secret) first, else the file the user minted."""
    tok = os.environ.get("OPENREVIEW_TOKEN", "").strip()
    if not tok and OPENREVIEW_TOKEN_FILE.exists():
        tok = OPENREVIEW_TOKEN_FILE.read_text(encoding="utf-8").strip()
    if not tok:
        raise RuntimeError("no OpenReview token: run `python -m data_pipeline.v2.pipeline openreview-token` yourself")
    return tok


def openreview_notes(params: dict, token: str) -> dict:
    """GET /notes and nothing else. 403 ChallengeRequired and 401 stop the run with a plain message."""
    r = requests.get(f"{OPENREVIEW}/notes", params=params, timeout=60,
                     headers={**UA, "Authorization": f"Bearer {token}"})
    if r.status_code == 403 and "Challenge" in r.text:
        raise RuntimeError("OpenReview asked for a bot-check challenge even with a token: stop, do not work around it")
    if r.status_code == 401:
        raise RuntimeError("OpenReview token expired or invalid: mint a new one")
    r.raise_for_status()
    return r.json()


def openreview_mint_token() -> None:
    """Run by the user in their own terminal, never by an agent. The password is read with
    getpass, sent once to /login and never stored. Only the 1-week token is saved."""
    import getpass
    user = input("OpenReview email: ").strip()
    body = {"id": user, "password": getpass.getpass("OpenReview password (hidden): "), "expiresIn": 7 * 24 * 3600}
    r = requests.post(f"{OPENREVIEW}/login", json=body, headers=UA, timeout=60)
    body["password"] = ""
    r.raise_for_status()
    j = r.json()
    if j.get("mfaPending"):
        methods = j.get("mfaMethods") or []
        method = "totp" if "totp" in methods else "emailOtp" if "emailOtp" in methods else ""
        if not method:
            raise RuntimeError(f"this account's 2-step methods {methods} need a browser, use an authenticator app or email code")
        if method == "emailOtp":
            requests.post(f"{OPENREVIEW}/mfa/challenge", json={"mfaPendingToken": j["mfaPendingToken"], "method": method},
                          headers=UA, timeout=60).raise_for_status()
        code = getpass.getpass(f"2-step code ({method}, hidden): ").strip()
        r = requests.post(f"{OPENREVIEW}/mfa/verify", json={"mfaPendingToken": j["mfaPendingToken"], "method": method,
                                                            "code": code}, headers=UA, timeout=60)
        r.raise_for_status()
        j = r.json()
    OPENREVIEW_TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    OPENREVIEW_TOKEN_FILE.write_text(j["token"], encoding="utf-8")
    print(f"Token saved to {OPENREVIEW_TOKEN_FILE}. It expires in 7 days. It was not printed.")
    print("For GitHub Actions, run this yourself:  gh secret set OPENREVIEW_TOKEN < \"%s\"" % OPENREVIEW_TOKEN_FILE)


def openreview_check() -> None:
    """One read call (ICLR 2025 accepted papers, 1 note) to prove the token gets past the bot check."""
    j = openreview_notes({"content.venueid": "ICLR.cc/2025/Conference", "limit": 1}, openreview_token())
    note = (j.get("notes") or [{}])[0]
    print(f"OpenReview OK: ICLR 2025 accepted notes = {j.get('count')}, sample venue = "
          f"{((note.get('content') or {}).get('venue') or {}).get('value')}")
