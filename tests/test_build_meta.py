import json
import time

from data_pipeline.build_index import write_build_meta


def _read(tmp_path):
    with open(tmp_path / "build_meta.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def test_content_changed_true_bumps_built_at(tmp_path):
    write_build_meta(str(tmp_path), False, False, row_count=10, content_changed=True)
    first = _read(tmp_path)["built_at"]

    time.sleep(1.1)  # ISO timestamps here have second resolution
    write_build_meta(str(tmp_path), False, False, row_count=10, content_changed=True)
    second = _read(tmp_path)["built_at"]

    assert second != first


def test_content_changed_false_preserves_built_at(tmp_path):
    write_build_meta(str(tmp_path), False, False, row_count=10, content_changed=True)
    first = _read(tmp_path)["built_at"]

    time.sleep(1.1)
    # This is what --update-refresh/--update-engagement do: a metadata-only stamp
    # with no real ingestion, so built_at must NOT reset -- otherwise the daily
    # refresh/engagement passes alone would make the staleness signal (F12)
    # permanently near-zero even if arXiv/S2 ingestion silently stopped.
    write_build_meta(
        str(tmp_path), False, False, row_count=10,
        update_refresh_ts=True, content_changed=False,
    )
    meta = _read(tmp_path)
    assert meta["built_at"] == first
    assert meta["last_refresh_at"] != first  # the thing that DID happen still gets stamped


def test_content_changed_false_still_sets_built_at_on_first_run(tmp_path):
    write_build_meta(str(tmp_path), False, False, row_count=10, content_changed=False)
    meta = _read(tmp_path)
    assert meta["built_at"]  # no prior file to fall back to -- must not be blank/missing
