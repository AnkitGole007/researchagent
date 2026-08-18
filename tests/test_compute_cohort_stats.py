from data_pipeline.compute_cohort_stats import compute_cohorts, write_cohort_stats
from data_pipeline.schema import (
    connect_lancedb, get_or_create_papers_table, get_or_create_cohort_stats_table,
    upsert_papers_batch, query_table, PaperRecord,
)


def _make_paper(arxiv_id, authors, max_author_citations, citation_count, submitted_date):
    return PaperRecord(
        arxiv_id=arxiv_id, s2_id="s2x", title="T", abstract="A",
        authors=authors, submitted_date=submitted_date, venue=None,
        citation_count=citation_count, max_author_citations=max_author_citations,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )


def test_compute_cohorts_buckets_by_author_count_and_age(tmp_path):
    from datetime import datetime, timedelta
    recent = datetime.now().strftime("%Y-%m-%d")

    db = connect_lancedb(str(tmp_path / "db"))
    table = get_or_create_papers_table(db)
    upsert_papers_batch(table, [
        _make_paper("a1", ["Alice"], 100, 0, recent),
        _make_paper("a2", ["Bob"], 200, 0, recent),                     # same author_count_bucket (1) as a1
        _make_paper("a3", ["A", "B", "C", "D"], 5000, 3, recent),       # different bucket (4-6)
    ])

    cohorts = compute_cohorts(table)

    assert cohorts["fame:cs|1"]["n"] == 2
    assert cohorts["fame:cs|1"]["histogram"] == [[100, 1], [200, 1]]
    assert cohorts["fame:cs|4-6"]["n"] == 1
    assert cohorts["fame:cs|4-6"]["histogram"] == [[5000, 1]]
    assert cohorts["fame:cs|any"]["n"] == 3
    assert cohorts["fame:global|any"]["n"] == 3

    # All 3 papers are "0-2" weeks old (just inserted) -- same age cohort.
    assert cohorts["paper:cs|0-2"]["n"] == 3
    assert cohorts["paper:cs|0-2"]["histogram"] == [[0, 2], [3, 1]]


def test_write_cohort_stats_overwrites_stale_keys(tmp_path):
    db = connect_lancedb(str(tmp_path / "db"))
    stats_table = get_or_create_cohort_stats_table(db)

    write_cohort_stats(stats_table, {
        "fame:cs|1": {"n": 5, "histogram": [[10, 5]]},
        "fame:cs|4-6": {"n": 3, "histogram": [[20, 3]]},
    })
    assert stats_table.count_rows() == 2

    # Second run: "fame:cs|4-6" no longer exists (e.g. that bucket emptied out).
    # A stale row from the prior run must not survive.
    write_cohort_stats(stats_table, {
        "fame:cs|1": {"n": 8, "histogram": [[10, 8]]},
    })
    df = query_table(stats_table)
    assert list(df["cohort_key"]) == ["fame:cs|1"]
    assert df.iloc[0]["n"] == 8
