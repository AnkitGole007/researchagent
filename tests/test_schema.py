import sys

sys.path.insert(0, ".")
from data_pipeline.schema import connect_lancedb, get_or_create_papers_table, PaperRecord, VECTOR_DIM


def test_db_creates_table(tmp_path):
    db = connect_lancedb(str(tmp_path / "test_lancedb"))
    table = get_or_create_papers_table(db)
    assert "papers" in db.list_tables().tables
    assert "arxiv_id" in table.schema.names


def test_get_or_create_migrates_missing_columns_on_existing_table(tmp_path):
    import pyarrow as pa
    from data_pipeline.schema import LANCEDB_SCHEMA, TABLE_NAME, query_table

    db = connect_lancedb(str(tmp_path / "test_lancedb"))
    # Simulate a table created before enriched_at/openalex_refreshed_at existed --
    # db.open_table() returns the table's own persisted schema, not LANCEDB_SCHEMA,
    # so a real pre-existing table (like the live R2 corpus) needs this self-heal.
    old_schema = pa.schema([f for f in LANCEDB_SCHEMA if f.name not in ("enriched_at", "openalex_refreshed_at")])
    db.create_table(TABLE_NAME, schema=old_schema, mode="create")
    legacy_row = {
        f.name: ("" if pa.types.is_string(f.type) else (False if pa.types.is_boolean(f.type) else
                 (0 if pa.types.is_integer(f.type) else [0.0] * VECTOR_DIM)))
        for f in old_schema
    }
    legacy_row["arxiv_id"] = "legacy.1"
    db.open_table(TABLE_NAME).add([legacy_row])

    table = get_or_create_papers_table(db)
    assert "enriched_at" in table.schema.names
    assert "openalex_refreshed_at" in table.schema.names
    row = query_table(table, filter="arxiv_id = 'legacy.1'").iloc[0]
    assert row["enriched_at"] == ""
    assert row["openalex_refreshed_at"] == ""


def test_enriched_at_defaults_blank_and_survives_metadata_merge(tmp_path):
    from data_pipeline.schema import upsert_papers_batch, query_table

    db = connect_lancedb(str(tmp_path / "test_lancedb"))
    table = get_or_create_papers_table(db)

    p = PaperRecord(
        arxiv_id="2301.00002", s2_id="abc", title="T", abstract="A",
        authors=["Alice"], submitted_date="2024-01-01", venue="NeurIPS",
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )
    upsert_papers_batch(table, [p])
    row = query_table(table, filter="arxiv_id = '2301.00002'").iloc[0]
    assert row["enriched_at"] == ""

    # Simulate Stage 3 stamping enriched_at directly, the way enrich_author_citations does.
    table.merge_insert("arxiv_id").when_matched_update_all().execute(
        [{**row.to_dict(), "enriched_at": "2026-08-01"}]
    )

    # A later metadata re-fetch (e.g. arXiv re-scan picking up the same paper) must not
    # clobber it back to "" -- enriched_at isn't fetcher-supplied data, and paper_to_row
    # always produces "" for it, so it must NOT be in _COALESCE_FIELDS.
    upsert_papers_batch(table, [p])
    row2 = query_table(table, filter="arxiv_id = '2301.00002'").iloc[0]
    assert row2["enriched_at"] == "2026-08-01"


def test_author_count_populated_at_insert_and_recomputed_on_merge(tmp_path):
    from data_pipeline.schema import upsert_papers_batch, query_table

    db = connect_lancedb(str(tmp_path / "test_lancedb"))
    table = get_or_create_papers_table(db)

    p = PaperRecord(
        arxiv_id="2301.00003", s2_id="abc", title="T", abstract="A",
        authors=["Alice", "Bob", "Carol"], submitted_date="2024-01-01", venue="NeurIPS",
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )
    upsert_papers_batch(table, [p])
    row = query_table(table, filter="arxiv_id = '2301.00003'").iloc[0]
    assert row["author_count"] == 3

    # A later re-fetch with a genuinely different author list (e.g. a co-author
    # added before publication) must update author_count, not freeze it --
    # unlike the coalesce-protected text fields, this is derived, not blank-protected.
    p2 = PaperRecord(
        arxiv_id="2301.00003", s2_id="abc", title="T", abstract="A",
        authors=["Alice", "Bob", "Carol", "Dave"], submitted_date="2024-01-01", venue="NeurIPS",
        citation_count=1, max_author_citations=0,
        pdf_url="u", arxiv_url="u", fields_of_study=["Computer Science"],
    )
    upsert_papers_batch(table, [p2])
    row2 = query_table(table, filter="arxiv_id = '2301.00003'").iloc[0]
    assert row2["author_count"] == 4


def test_paper_record_fields():
    p = PaperRecord(
        arxiv_id="2301.00001",
        s2_id="abc",
        title="T",
        abstract="A",
        authors=["Alice"],
        submitted_date="2024-01-01",
        venue="NeurIPS",
        citation_count=42,
        max_author_citations=1200,
        pdf_url="https://arxiv.org/pdf/2301.00001",
        arxiv_url="https://arxiv.org/abs/2301.00001",
        fields_of_study=["Computer Science"],
    )
    assert p.citation_count == 42
