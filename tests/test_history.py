"""SQLite history: schema, CRUD, constraints, file handling."""
from __future__ import annotations

import sqlite3

import pytest

from brainmri.core.errors import HistoryError
from brainmri.storage.history import MIGRATIONS, HistoryStore


def _add(store, name="scan.png", cls="glioma", conf=0.9, created="2026-12-10T10:00:00+00:00", **kw):
    args = dict(created_at=created, image_name=name, image_path=f"/data/{name}", image_sha256="a" * 64,
                image_width=512, image_height=512, primary_model="convnextv2_tiny", predicted_class=cls,
                confidence=conf, device="cpu", inference_ms=120.0,
                predictions=[{"model_key": "convnextv2_tiny", "probabilities": [conf, 0, 0, 1 - conf]}],
                warnings=[], files={"input_256.png": b"png"}, input_file="input_256.png")
    args.update(kw)
    return store.add(**args)


def test_create_migrate_and_reopen(tmp_path):
    s = HistoryStore(tmp_path)
    assert s.schema_version == len(MIGRATIONS)
    rid = _add(s)
    assert HistoryStore(tmp_path).get(rid).image_name == "scan.png"   # reopen keeps data


def test_add_get_list_search_filter(tmp_path):
    s = HistoryStore(tmp_path)
    a = _add(s, "alpha_1.png", "glioma", created="2026-12-10T09:00:00+00:00")
    b = _add(s, "beta%.png", "notumor", created="2026-12-10T11:00:00+00:00")
    assert [r.id for r in s.list()] == [b, a]                 # newest first
    assert [r.id for r in s.list(search="alpha")] == [a]
    assert [r.id for r in s.list(search="%")] == [b]          # LIKE wildcards are escaped
    assert [r.id for r in s.list(search="_")] == [a]
    assert [r.id for r in s.list(predicted_class="notumor")] == [b]
    assert s.count() == 2 and len(s.list(limit=1)) == 1
    rec = s.get(a)
    assert rec.predictions[0]["model_key"] == "convnextv2_tiny"
    assert (s.folder(a) / "input_256.png").read_bytes() == b"png"


def test_constraints_reject_invalid_rows(tmp_path):
    s = HistoryStore(tmp_path)
    with pytest.raises(HistoryError):
        _add(s, cls="banana")
    with pytest.raises(HistoryError):
        _add(s, conf=1.5)
    assert s.count() == 0


def test_path_traversal_in_file_names_is_rejected(tmp_path):
    s = HistoryStore(tmp_path)
    with pytest.raises(HistoryError, match="invalid file name"):
        _add(s, files={"../evil.png": b"x"})
    assert s.count() == 0 and not (tmp_path / "evil.png").exists()


def test_update_gradcam_and_delete(tmp_path):
    s = HistoryStore(tmp_path)
    rid = _add(s)
    s.update_gradcam(rid, "meningioma", "gradcam_x.png", b"img")
    assert s.get(rid).gradcam_target == "meningioma"
    assert s.storage_bytes() > 0
    assert s.delete(rid) and s.get(rid) is None and not s.folder(rid).exists()
    assert not s.delete(rid)


def test_delete_all(tmp_path):
    s = HistoryStore(tmp_path)
    for i in range(3):
        _add(s, f"{i}.png")
    assert s.delete_all() == 3 and s.count() == 0 and list(s.files_dir.iterdir()) == []


def test_newer_schema_is_refused(tmp_path):
    HistoryStore(tmp_path)
    with sqlite3.connect(tmp_path / "history.sqlite3") as c:
        c.execute("UPDATE schema_version SET version = 99")
    with pytest.raises(HistoryError, match="newer version"):
        HistoryStore(tmp_path)


def test_deleted_rows_leave_no_readable_traces(tmp_path):
    """Regression: plain SQLite DELETE left file names recoverable in the database's free pages."""
    s = HistoryStore(tmp_path)
    deleted_name = "deleted_scan_4711.png"
    rid = _add(s, name=deleted_name)
    _add(s, name="other.png")
    s.delete(rid)
    assert deleted_name.encode() not in s.db_path.read_bytes()
    s.delete_all()
    assert b"other.png" not in s.db_path.read_bytes() and s.count() == 0


def test_delete_all_only_removes_record_folders(tmp_path):
    s = HistoryStore(tmp_path)
    rid = _add(s)
    unrelated = s.files_dir / "keep-me"
    unrelated.mkdir()
    s.delete_all()
    assert not s.folder(rid).exists() and unrelated.is_dir()


def test_class_counts_and_stored_input_path(tmp_path):
    s = HistoryStore(tmp_path)
    assert s.class_counts() == {}
    a = _add(s, "a.png", "glioma")
    _add(s, "b.png", "glioma")
    _add(s, "c.png", "pituitary")
    assert s.class_counts() == {"glioma": 2, "pituitary": 1}
    rec = s.get(a)
    path = s.input_image_path(rec)
    assert path == s.folder(a) / "input_256.png" and path.read_bytes() == b"png"
    from dataclasses import replace
    assert s.input_image_path(replace(rec, input_file="../escape.png")) is None   # never leaves the folder
    assert s.input_image_path(replace(rec, input_file="")) is None
