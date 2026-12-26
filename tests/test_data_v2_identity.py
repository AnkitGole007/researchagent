"""Data layer v2 identity rules, survivorship and parsers
(docs/data-layer-v2-design.md, section 6, task D2-04)."""
import xml.etree.ElementTree as ET

from data_pipeline.v2.records import Candidate, Resolver, canonical, norm_id, uuid7
from data_pipeline.v2.sources import abstract_from_inverted, openalex_to_candidate, parse_arxiv_record


def _c(source="openalex", ids=None, title="Speculative Decoding at Scale", family="Liu", year="2026-03-02", **kw):
    return Candidate(source=source, ids=ids or {}, title=title,
                     authors=[{"name": f"X {family}", "family": family}], pub_date=year, **kw)


def test_arxiv_doi_counts_as_arxiv_id_and_versions_drop():
    c = _c(ids={"doi": "https://doi.org/10.48550/arXiv.2603.01234"})
    assert c.ids["arxiv"] == "2603.01234"
    assert norm_id("arxiv", "arXiv:2603.01234v3") == "2603.01234"


def test_shared_identifier_is_the_same_paper():
    r = Resolver()
    a = r.resolve(_c("arxiv", {"arxiv": "2603.01234v1"}, abstract="from arxiv"))
    b = r.resolve(_c("openalex", {"openalex": "https://openalex.org/W1", "doi": "10.48550/arxiv.2603.01234"}))
    assert a == b and r.stats["match_id"] == 1


def test_title_author_year_match_without_ids():
    r = Resolver()
    a = r.resolve(_c("arxiv", {"arxiv": "2603.00001"}, title="Speculative Decoding: at Scale!"))
    b = r.resolve(_c("openalex", {"openalex": "W2"}, title="speculative decoding at scale", year="2027-01-05"))
    assert a == b and r.stats["match_title_author_year"] == 1


def test_same_title_other_author_goes_to_review_not_merge():
    r = Resolver()
    a = r.resolve(_c("arxiv", {"arxiv": "2603.00001"}))
    b = r.resolve(_c("openalex", {"openalex": "W3"}, family="Smith"))
    assert a != b and len(r.review) == 1


def test_same_title_two_years_apart_is_a_new_work():
    r = Resolver()
    assert r.resolve(_c(ids={"openalex": "W4"})) != r.resolve(_c(ids={"openalex": "W5"}, year="2028-01-01"))


def test_identifier_bridging_two_works_merges_into_the_older():
    r = Resolver()
    older = r.resolve(_c("arxiv", {"arxiv": "2603.00002"}, title="A"))
    newer = r.resolve(_c("openalex", {"doi": "10.1/x"}, title="B"))
    assert older < newer
    bridged = r.resolve(_c("s2", {"arxiv": "2603.00002", "doi": "10.1/x"}, title="C"))
    assert bridged == older and newer not in r.works and len(r.works[older]) == 3
    assert r.resolve(_c("s2", {"doi": "10.1/x"}, title="D")) == older and r.final(newer) == older


def test_survivorship_prefers_arxiv_text_publisher_doi_and_openalex_authors():
    arx = _c("arxiv", {"arxiv": "2603.00003", "doi": "10.48550/arxiv.2603.00003"}, title="Arxiv Title",
             abstract="arxiv abstract", year="2026-03-01", arxiv_categories=["cs.CL", "cs.LG"],
             abstract_license="http://creativecommons.org/licenses/by/4.0/")
    oa = Candidate(source="openalex", ids={"openalex": "W9", "doi": "10.1145/123", "arxiv": "2603.00003"},
                   title="OpenAlex Title", abstract="openalex abstract", pub_date="2026-05-20",
                   authors=[{"name": "Ann Liu", "openalex_author_id": "A1"}], venue="ACL", work_type="article")
    row = canonical("w", [oa, arx], "2026-12-16")
    assert row["title"] == "Arxiv Title" and row["abstract"] == "arxiv abstract" and row["abstract_source"] == "arxiv"
    assert row["pub_date"] == "2026-03-01" and row["doi"] == "10.1145/123" and row["arxiv_id"] == "2603.00003"
    assert row["venue"] == "ACL" and row["venue_source"] == "openalex" and row["arxiv_categories"] == ["cs.CL", "cs.LG"]
    assert '"openalex_author_id": "A1"' in row["authors"] and row["author_count"] == 1
    assert row["abstract_license"].startswith("http://creativecommons.org")


def test_uuid7_sorts_by_time():
    import time
    a = uuid7()
    time.sleep(0.002)
    assert a < uuid7() and a[14] == "7"


ARXIV_XML = """<record xmlns="http://www.openarchives.org/OAI/2.0/"><header><identifier>oai:arXiv.org:2603.01234</identifier></header>
<metadata><arXiv xmlns="http://arxiv.org/OAI/arXiv/"><id>2603.01234</id><created>2026-03-04</created>
<authors><author><keyname>Liu</keyname><forenames>Ann</forenames></author><author><keyname>Wu</keyname><forenames>Bo</forenames></author></authors>
<title>Fast   speculative
 decoding</title><categories>cs.CL cs.LG</categories><doi>10.1145/999</doi>
<license>http://creativecommons.org/licenses/by/4.0/</license><abstract>  We make decoding fast.
</abstract></arXiv></metadata></record>"""


def test_parse_arxiv_record():
    c = parse_arxiv_record(ET.fromstring(ARXIV_XML))
    assert c.ids == {"arxiv": "2603.01234", "doi": "10.1145/999"}
    assert c.title == "Fast speculative decoding" and c.abstract == "We make decoding fast."
    assert c.pub_date == "2026-03-04" and c.arxiv_categories == ["cs.CL", "cs.LG"] and c.first_author_norm == "liu"


def test_parse_deleted_arxiv_record_is_skipped():
    xml = '<record xmlns="http://www.openarchives.org/OAI/2.0/"><header status="deleted"/></record>'
    assert parse_arxiv_record(ET.fromstring(xml)) is None


def test_openalex_candidate_takes_arxiv_id_from_location_and_rebuilds_abstract():
    w = {"id": "https://openalex.org/W7", "doi": "https://doi.org/10.1/abc", "display_name": "T",
         "publication_date": "2026-03-09", "type": "article", "cited_by_count": 4,
         "abstract_inverted_index": {"hello": [0, 2], "world": [1]},
         "authorships": [{"author": {"id": "https://openalex.org/A5", "display_name": "Ann Liu"}}],
         "locations": [{"source": {"id": "https://openalex.org/S4306400194"}, "landing_page_url": "https://arxiv.org/abs/2603.07777v2"}],
         "primary_location": {"source": {"id": "https://openalex.org/S1", "display_name": "NeurIPS"}},
         "primary_topic": {"subfield": {"display_name": "Artificial Intelligence"}}}
    c = openalex_to_candidate(w)
    assert c.ids == {"openalex": "w7", "doi": "10.1/abc", "arxiv": "2603.07777"}
    assert c.abstract == "hello world hello" and c.venue == "NeurIPS" and c.authors[0]["openalex_author_id"] == "A5"
    assert abstract_from_inverted(None) == ""


def test_non_latin_titles_keep_their_letters_and_accents_fold():
    from data_pipeline.v2.records import norm_text
    assert norm_text("Gödel's Proof: Revisited!") == "godel s proof revisited"
    assert norm_text("机器人与AI的统一递归学习理论") != "ai" and norm_text("Підхід до AI") == "підхід до ai"


def test_short_titles_and_missing_authors_never_match_on_title():
    r = Resolver()
    a = r.resolve(_c(ids={"openalex": "W10"}, title="Editorial"))
    assert r.resolve(_c(ids={"openalex": "W11"}, title="Editorial")) != a
    b = r.resolve(Candidate(source="openalex", ids={"openalex": "W12"}, title="Robust learning for graph data", pub_date="2026-03-01"))
    assert r.resolve(Candidate(source="openalex", ids={"openalex": "W13"}, title="Robust learning for graph data", pub_date="2026-03-01")) != b


def test_openalex_first_of_month_dates_are_not_exact():
    got = [openalex_to_candidate({"publication_date": d}).date_precision for d in ("2026-01-01", "2026-05-01", "2026-05-02")]
    assert got == ["year", "month", "day"]
    ax = Candidate(source="arxiv", ids={"arxiv": "2601.00001"}, title="T", pub_date="2026-01-01")
    oa = openalex_to_candidate({"publication_date": "2026-01-01", "display_name": "T"})
    assert canonical("w", [oa, ax], "now")["date_precision"] == "day"  # arXiv's own date is exact


def test_openalex_blocked_source_is_flagged_by_primary_location():
    from data_pipeline.v2.records import is_blocked
    w = {"id": "W1", "display_name": "T", "primary_location": {"source": {"id": "https://openalex.org/S4306400562"}}}
    assert is_blocked(openalex_to_candidate(w).venue_id)
    w["primary_location"]["source"]["id"] = "https://openalex.org/S196734849"  # Scientific Reports
    assert not is_blocked(openalex_to_candidate(w).venue_id)
    assert not is_blocked(openalex_to_candidate({"id": "W2", "display_name": "T"}).venue_id)


def test_gate_admits_conference_papers_with_their_venue():
    from data_pipeline.v2.pipeline import OA_FILTER
    assert "type:article|preprint|conference-paper," in OA_FILTER
    w = {"id": "W9", "display_name": "T", "type": "conference-paper",
         "primary_location": {"source": {"id": "https://openalex.org/S4363608774", "display_name": "AAAI", "type": "conference"}}}
    c = openalex_to_candidate(w)
    assert c.work_type == "conference-paper" and c.venue == "AAAI" and c.venue_id == "S4363608774"


def test_venue_rule_admits_arxiv_dblp_and_core_and_cuts_the_rest():
    from data_pipeline.v2.records import venue_rule
    dblp = {"doi": {"10.1/in-dblp": "conf/aaai/X26"}, "title": {"a paper dblp knows by title": "conf/wacv/Y26"}}
    oa = lambda wid, venue, **kw: Candidate(source="openalex", ids={"openalex": wid, **kw.pop("ids", {})},
                                            title=kw.pop("title", f"some paper called {wid}"), venue_id=venue, **kw)
    works = {
        "w1": [oa("W1", "S9", ids={"arxiv": "2603.00001"})],          # on arXiv, venue unknown to DBLP
        "w2": [oa("W2", "S1", ids={"doi": "10.1/in-dblp"})],          # found by DOI
        "w3": [oa("W3", "S2", title="A paper DBLP knows by title")],  # found by title
        "w4": [oa("W4", "S1")],                                       # not found, but its venue is (1 of 2)
        "w5": [oa("W5", "S3", venue_core=True)],                      # core journal
        "w6": [oa("W6", "S4")],                                       # regional meeting: cut
        "w7": [oa("W7", "")],                                         # no venue, nothing known: cut
    }
    assert venue_rule(works, dblp) == {"w1": "arxiv", "w2": "dblp", "w3": "dblp", "w4": "dblp",
                                       "w5": "core", "w6": "cut", "w7": "cut"}


def test_openalex_core_flag_is_parsed():
    w = {"id": "W1", "display_name": "T", "primary_location": {"source": {"id": "https://openalex.org/S1", "is_core": True,
                                                                         "listed_in": ["cwts-core", "jufo-1"]}}}
    assert openalex_to_candidate(w).venue_core
    assert not openalex_to_candidate({"id": "W2", "display_name": "T"}).venue_core


def test_dblp_index_reads_records_sharing_a_line_skips_corr_and_refuses_old_dumps(tmp_path):
    import gzip, os, time
    import pytest
    from data_pipeline.v2.sources import dblp_index
    xml = ('<?xml version="1.0" encoding="ISO-8859-1"?>\n<dblp>\n'
           '<inproceedings key="conf/aaai/Liu26">\n<title>G&ouml;del Meets <i>Transformers</i>.</title>\n<year>2026</year>\n'
           '<ee>https://doi.org/10.1609/AAAI.V40I1.1</ee>\n</inproceedings><article key="journals/corr/abs-2603-1">\n'
           '<title>Mirror of arXiv.</title>\n<year>2026</year>\n<ee>https://doi.org/10.48550/arXiv.2603.1</ee>\n'
           '</article><article key="journals/tpami/Old20">\n<title>Too old paper here.</title>\n<year>2020</year>\n</article>\n</dblp>\n')
    dump = tmp_path / "dblp.xml.gz"
    dump.write_bytes(gzip.compress(xml.encode("iso-8859-1")))
    idx = dblp_index(dump, min_year=2025)
    assert idx["doi"] == {"10.1609/aaai.v40i1.1": "conf/aaai/Liu26\t"}
    assert idx["title"] == {"godel meets transformers": "conf/aaai/Liu26\t"}
    old = time.time() - 60 * 86400
    os.utime(dump, (old, old))
    with pytest.raises(RuntimeError, match="days old"):
        dblp_index(dump, min_year=2025)


def test_venue_tier_from_dblp_main_track_only():
    from data_pipeline.v2.records import venue_tier
    dblp = {"doi": {"10.1/main": "conf/iclr/LiuZ26\tICLR", "10.1/ws": "conf/cvpr/KimW26\tCVPR Workshops",
                    "10.1/regional": "conf/icaace/Wu26\tICAACE"},
            "title": {"a paper found by its title": "conf/acl/Rao26\tACL (Findings)"}}
    c = lambda **kw: [Candidate(source="openalex", ids={"openalex": "W1", **kw.pop("ids", {})}, title=kw.pop("title", "x y z"), **kw)]
    assert venue_tier(c(ids={"doi": "10.1/main"}), dblp) == (1, "dblp", "conf/iclr/LiuZ26", "ICLR")
    assert venue_tier(c(ids={"doi": "10.1/ws"}), dblp)[0] == 2            # workshop track
    assert venue_tier(c(title="A paper found by its title"), dblp)[0] == 2  # Findings
    assert venue_tier(c(ids={"doi": "10.1/regional"}), dblp)[:2] == (2, "")
    assert venue_tier(c(ids={"dblp": "conf/nips/Ng26"}), dblp)[:2] == (1, "dblp")  # S2 key when the dump has nothing


def test_venue_tier_from_arxiv_comments_needs_acceptance_a_year_and_a_main_track():
    from data_pipeline.v2.records import venue_tier
    none = {"doi": {}, "title": {}}
    ax = lambda comments: [Candidate(source="arxiv", ids={"arxiv": "2603.00001"}, title="t", comments=comments)]
    assert venue_tier(ax("Accepted at ICLR 2026, 12 pages"), none)[:2] == (1, "arxiv_comment")
    assert venue_tier(ax("To appear in NeurIPS'25"), none)[0] == 1
    assert venue_tier(ax("Submitted to ICLR 2026"), none)[0] == 2           # not accepted
    assert venue_tier(ax("Accepted at the ICLR 2026 workshop on agents"), none)[0] == 2
    assert venue_tier(ax("Accepted at EACL 2026"), none)[0] == 2            # EACL is not ACL
    assert venue_tier(ax("Accepted to CHI EA 2026"), none)[0] == 2          # extended abstract
    assert venue_tier(ax("Accepted at CVPR"), none)[0] == 2                 # no year
    assert venue_tier(ax("Accepted to AIWILD@NeurIPS'26"), none)[0] == 2   # workshop, seen in the Oct-Dec dry run


def test_dblp_keys_keep_their_case():
    assert norm_id("dblp", " conf/aaai/LiuZ26 ") == "conf/aaai/LiuZ26"


def test_venue_tier_drops_aaai_side_tracks_and_takes_cvf_main_conference():
    from data_pipeline.v2.records import AAAI_SIDE_TRACK, venue_tier
    dblp = {"doi": {"10.1609/aaai.v40i1.1": "conf/aaai/Main26\tAAAI", "10.1609/aaai.v40i9.9": "conf/aaai/Stu26\tAAAI"},
            "title": {}}
    extra = {"aaai_side": {"10.1609/aaai.v40i9.9"}, "cvf_arxiv": {"2503.01234": "CVPR 2025"},
             "cvf_title": {"a cvpr paper with no arxiv id": "CVPR 2025"}}
    oa = lambda doi: [Candidate(source="openalex", ids={"doi": doi}, title="x y z")]
    assert venue_tier(oa("10.1609/aaai.v40i1.1"), dblp, extra)[:2] == (1, "dblp")
    assert venue_tier(oa("10.1609/aaai.v40i9.9"), dblp, extra)[0] == 2
    ax = [Candidate(source="arxiv", ids={"arxiv": "2503.01234"}, title="t")]
    assert venue_tier(ax, dblp, extra) == (1, "cvf", "", "CVPR 2025")
    assert venue_tier([Candidate(source="openalex", ids={}, title="A CVPR paper with no arXiv id")], dblp, extra)[:2] == (1, "cvf")
    assert AAAI_SIDE_TRACK.search("AAAI Student Abstract and Poster Program") and AAAI_SIDE_TRACK.search("IAAI Deployed Papers")
    assert not AAAI_SIDE_TRACK.search("AAAI Technical Track on Computer Vision I")
    assert not AAAI_SIDE_TRACK.search("AAAI Special Track on AI for Social Impact")


def test_aaai_oai_records_and_cvf_page_parse(tmp_path):
    import gzip
    import pytest
    from data_pipeline.v2.sources import aaai_raw, cvf_papers
    oai = ('<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords><record><header>'
           '<identifier>oai:ojs.aaai.org:article/1</identifier><setSpec>AAAI:STU</setSpec></header><metadata>'
           '<oai_dc:dc xmlns:oai_dc="http://www.openarchives.org/OAI/2.0/oai_dc/" xmlns:dc="http://purl.org/dc/elements/1.1/">'
           '<dc:title>A Student Abstract</dc:title><dc:identifier>https://ojs.aaai.org/x/1</dc:identifier>'
           '<dc:identifier>10.1609/AAAI.v40i9.9</dc:identifier></oai_dc:dc></metadata></record></ListRecords></OAI-PMH>')
    (tmp_path / "page-00000.xml.gz").write_bytes(gzip.compress(oai.encode()))
    assert list(aaai_raw(tmp_path)) == [{"doi": "10.1609/aaai.v40i9.9", "set": "AAAI:STU", "title": "A Student Abstract"}]
    page = ('<dl><dt class="ptitle"><br><a href="/content/x.html">Deep &amp; Wide Nets</a></dt><dd>A. B</dd>'
            '<dd><a href="http://arxiv.org/abs/2503.01234">arXiv</a></dd>'
            '<dt class="ptitle"><br><a href="/content/y.html">No Preprint Here</a></dt><dd>C. D</dd></dl>')
    (tmp_path / "CVPR2025.html.gz").write_bytes(gzip.compress(page.encode()))
    assert cvf_papers("CVPR2025", tmp_path) == [
        {"title_norm": "deep wide nets", "arxiv": "2503.01234", "venue": "CVPR 2025"},
        {"title_norm": "no preprint here", "arxiv": "", "venue": "CVPR 2025"}]
    (tmp_path / "ICCV2025.html.gz").write_bytes(gzip.compress(b"<html>Access Denied</html>"))
    with pytest.raises(RuntimeError, match="no papers"):
        cvf_papers("ICCV2025", tmp_path)


def test_cvf_is_only_asked_for_what_dblp_lacks(tmp_path):
    from data_pipeline.v2.sources import cvf_wanted
    titles = {f"a{i}": f"conf/cvpr/Smith{i}X24a\tCVPR" for i in range(1000)}
    titles.update({f"w{i}": f"conf/cvpr/Smith{i}X25\tCVPR Workshops" for i in range(1000)})
    assert cvf_wanted(range(2024, 2026), {"title": titles}, tmp_path) == ["CVPR2025", "ICCV2025"]
    (tmp_path / "CVPR2024.html.gz").write_bytes(b"saved")
    assert "CVPR2024" in cvf_wanted(range(2024, 2026), {"title": titles}, tmp_path)


def test_core_flag_needs_a_second_quality_list():
    src = lambda lists: {"id": "W1", "display_name": "T", "primary_location": {"source": {"id": "S1", "is_core": True, "listed_in": lists}}}
    assert not openalex_to_candidate(src(["cwts-core"])).venue_core
    assert openalex_to_candidate(src(["cwts-core", "norway-1"])).venue_core


def test_window_months_cross_the_year():
    from data_pipeline.v2.pipeline import _months
    assert _months("2024-12", "2025-02") == ["2024-12", "2025-01", "2025-02"]
    assert _months("2026-03", "2026-03") == ["2026-03"]


def test_openreview_client_reads_only_and_stops_on_challenge(monkeypatch):
    import pytest
    from data_pipeline.v2 import sources
    calls = []

    class R:
        def __init__(self, code, text): self.status_code, self.text = code, text
        def raise_for_status(self): pass
        def json(self): return {"count": 1, "notes": []}
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: calls.append((url, kw)) or R(403, '{"name":"ChallengeRequiredError"}'))
    with pytest.raises(RuntimeError, match="do not work around it"):
        sources.openreview_notes({"limit": 1}, "tok")
    assert calls[0][0].endswith("/notes") and calls[0][1]["headers"]["Authorization"] == "Bearer tok"
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: R(401, ""))
    with pytest.raises(RuntimeError, match="expired"):
        sources.openreview_notes({}, "tok")
    monkeypatch.setenv("OPENREVIEW_TOKEN", " from-secret ")
    assert sources.openreview_token() == "from-secret"
    assert "post" not in sources.openreview_notes.__code__.co_names  # the reader can only GET


def test_packed_candidate_comes_back_whole():
    c = Candidate(source="openalex", ids={"doi": "10.1/x"}, title="t", abstract="Größe", authors=[{"name": "A B"}])
    c.pack()
    assert (c.abstract, c.authors) == ("", [])
    c.unpack()
    assert (c.abstract, c.authors) == ("Größe", [{"name": "A B"}])


def test_s2_batch_keeps_vectors_on_disk_and_resumes(tmp_path, monkeypatch):
    import numpy as np
    from data_pipeline.v2 import sources
    calls = []

    class Reply:
        status_code = 200
        raise_for_status = staticmethod(lambda: None)
        json = staticmethod(lambda: [None, {"paperId": "p", "embedding": {"vector": [0.5] * 768}}])

    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources.requests, "post", lambda *a, **k: calls.append(1) or Reply)
    first = sources.s2_batch(["DOI:a", "DOI:b"], "k", tmp_path, "batch-0000")
    assert first == [None, {"paperId": "p", "has_vector": True}]
    assert np.load(tmp_path / "batch-0000.npy")[1].tolist() == [0.5] * 768
    assert sources.s2_batch(["DOI:a", "DOI:b"], "k", tmp_path, "batch-0000") == first and len(calls) == 1
    sources.s2_batch(["DOI:a", "DOI:c"], "k", tmp_path, "batch-0000")  # other ids: ask again
    assert len(calls) == 2
