"""Local analysis history in SQLite (stdlib ``sqlite3``), with versioned schema migrations.

Only results and small derived images are stored: the 256x256 grayscale model input (lossless PNG,
needed to reopen and re-explain an analysis exactly) and Grad-CAM overlays. The original image is
referenced by path and SHA-256, never copied.
"""
from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from brainmri.core.errors import HistoryError

_RECORD_DIR = re.compile(r"\d{6,}")   # folder(record_id) names

MIGRATIONS: list[str] = [
    # v1
    """
    CREATE TABLE analyses (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at      TEXT    NOT NULL,              -- ISO 8601, UTC
        image_name      TEXT    NOT NULL,
        image_path      TEXT,                          -- reference to the original file (not copied)
        image_sha256    TEXT    NOT NULL CHECK (length(image_sha256) = 64),
        image_width     INTEGER NOT NULL CHECK (image_width > 0),
        image_height    INTEGER NOT NULL CHECK (image_height > 0),
        primary_model   TEXT    NOT NULL,
        predicted_class TEXT    NOT NULL CHECK (predicted_class IN ('glioma','meningioma','notumor','pituitary')),
        confidence      REAL    NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
        device          TEXT    NOT NULL,
        inference_ms    REAL    NOT NULL CHECK (inference_ms >= 0),
        predictions     TEXT    NOT NULL,              -- JSON list of Prediction.to_dict()
        warnings        TEXT    NOT NULL DEFAULT '[]', -- JSON list of strings
        gradcam_target  TEXT,
        gradcam_file    TEXT,                          -- relative to the analysis folder
        input_file      TEXT    NOT NULL,              -- 256x256 model input PNG, relative
        note            TEXT    NOT NULL DEFAULT ''
    );
    CREATE INDEX idx_analyses_created ON analyses(created_at DESC);
    CREATE INDEX idx_analyses_class ON analyses(predicted_class);
    """,
]


@dataclass(frozen=True)
class HistoryRecord:
    id: int
    created_at: str
    image_name: str
    image_path: str | None
    image_sha256: str
    image_width: int
    image_height: int
    primary_model: str
    predicted_class: str
    confidence: float
    device: str
    inference_ms: float
    predictions: list[dict]
    warnings: list[str]
    gradcam_target: str | None
    gradcam_file: str | None
    input_file: str
    note: str


class HistoryStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.files_dir = self.root / "analyses"
        self.db_path = self.root / "history.sqlite3"
        self._lock = threading.Lock()
        try:
            self.files_dir.mkdir(parents=True, exist_ok=True)
            self._migrate()
        except (OSError, sqlite3.Error) as e:
            raise HistoryError(f"Cannot open the analysis history at {self.root}: {e}") from e

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")   # deleted rows are overwritten, not left in free pages
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _migrate(self) -> None:
        with self._lock, self._connect() as c:
            c.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            row = c.execute("SELECT version FROM schema_version").fetchone()
            current = row["version"] if row else 0
            if current > len(MIGRATIONS):
                raise HistoryError("The history database was created by a newer version of the application.")
            for v in range(current, len(MIGRATIONS)):
                c.executescript(MIGRATIONS[v])
            if row is None:
                c.execute("INSERT INTO schema_version (version) VALUES (?)", (len(MIGRATIONS),))
            else:
                c.execute("UPDATE schema_version SET version = ?", (len(MIGRATIONS),))

    @property
    def schema_version(self) -> int:
        with self._connect() as c:
            return int(c.execute("SELECT version FROM schema_version").fetchone()["version"])

    def folder(self, record_id: int) -> Path:
        return self.files_dir / f"{int(record_id):06d}"

    def add(self, *, created_at: str, image_name: str, image_path: str | None, image_sha256: str,
            image_width: int, image_height: int, primary_model: str, predicted_class: str, confidence: float,
            device: str, inference_ms: float, predictions: list[dict], warnings: list[str],
            files: dict[str, bytes], input_file: str, gradcam_target: str | None = None,
            gradcam_file: str | None = None, note: str = "") -> int:
        """Insert a record and write its files atomically (the row is removed again if files fail)."""
        try:
            with self._lock, self._connect() as c:
                cur = c.execute(
                    """INSERT INTO analyses (created_at, image_name, image_path, image_sha256, image_width,
                       image_height, primary_model, predicted_class, confidence, device, inference_ms,
                       predictions, warnings, gradcam_target, gradcam_file, input_file, note)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (created_at, image_name, image_path, image_sha256, image_width, image_height, primary_model,
                     predicted_class, confidence, device, inference_ms, json.dumps(predictions),
                     json.dumps(warnings), gradcam_target, gradcam_file, input_file, note))
                rid = int(cur.lastrowid)
                folder = self.folder(rid)
                try:
                    folder.mkdir(parents=True, exist_ok=False)
                    for name, data in files.items():
                        if Path(name).name != name:
                            raise HistoryError(f"invalid file name {name!r}")
                        (folder / name).write_bytes(data)
                except Exception:
                    shutil.rmtree(folder, ignore_errors=True)
                    raise
            return rid
        except sqlite3.Error as e:
            raise HistoryError(f"Could not save the analysis: {e}") from e
        except OSError as e:
            raise HistoryError(f"Could not write the analysis files: {e}") from e

    def update_gradcam(self, record_id: int, target: str, file_name: str, data: bytes) -> None:
        if Path(file_name).name != file_name:
            raise HistoryError(f"invalid file name {file_name!r}")
        try:
            (self.folder(record_id) / file_name).write_bytes(data)
            with self._lock, self._connect() as c:
                c.execute("UPDATE analyses SET gradcam_target = ?, gradcam_file = ? WHERE id = ?",
                          (target, file_name, record_id))
        except (OSError, sqlite3.Error) as e:
            raise HistoryError(f"Could not update the analysis: {e}") from e

    @staticmethod
    def _record(row: sqlite3.Row) -> HistoryRecord:
        d = dict(row)
        d["predictions"] = json.loads(d["predictions"])
        d["warnings"] = json.loads(d["warnings"])
        return HistoryRecord(**d)

    def get(self, record_id: int) -> HistoryRecord | None:
        with self._connect() as c:
            row = c.execute("SELECT * FROM analyses WHERE id = ?", (record_id,)).fetchone()
        return self._record(row) if row else None

    def list(self, limit: int | None = None, search: str = "",
             predicted_class: str | None = None) -> list[HistoryRecord]:
        sql, args = "SELECT * FROM analyses WHERE 1=1", []
        if search:
            sql += " AND image_name LIKE ? ESCAPE '\\'"
            args.append("%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%")
        if predicted_class:
            sql += " AND predicted_class = ?"
            args.append(predicted_class)
        sql += " ORDER BY created_at DESC, id DESC"
        if limit:
            sql += " LIMIT ?"
            args.append(int(limit))
        with self._connect() as c:
            return [self._record(r) for r in c.execute(sql, args).fetchall()]

    def count(self) -> int:
        with self._connect() as c:
            return int(c.execute("SELECT COUNT(*) AS n FROM analyses").fetchone()["n"])

    def class_counts(self) -> dict[str, int]:
        """Number of saved analyses per predicted class (classes without analyses are absent)."""
        with self._connect() as c:
            rows = c.execute("SELECT predicted_class, COUNT(*) AS n FROM analyses GROUP BY predicted_class")
            return {r["predicted_class"]: int(r["n"]) for r in rows.fetchall()}

    def input_image_path(self, record: HistoryRecord) -> Path | None:
        """Path of the stored 256x256 model-input PNG, or None if the stored name is not a plain file name."""
        if not record.input_file or Path(record.input_file).name != record.input_file:
            return None
        return self.folder(record.id) / record.input_file

    def delete(self, record_id: int) -> bool:
        try:
            with self._lock, self._connect() as c:
                deleted = c.execute("DELETE FROM analyses WHERE id = ?", (record_id,)).rowcount > 0
            shutil.rmtree(self.folder(record_id), ignore_errors=True)
            return deleted
        except sqlite3.Error as e:
            raise HistoryError(f"Could not delete the analysis: {e}") from e

    def delete_all(self) -> int:
        try:
            with self._lock:
                with self._connect() as c:
                    n = c.execute("DELETE FROM analyses").rowcount
                conn = sqlite3.connect(self.db_path, timeout=10)   # VACUUM cannot run inside a transaction
                try:
                    conn.execute("VACUUM")
                finally:
                    conn.close()
            for child in self.files_dir.iterdir():
                if child.is_dir() and _RECORD_DIR.fullmatch(child.name):   # only this store's record folders
                    shutil.rmtree(child, ignore_errors=True)
            return n
        except (OSError, sqlite3.Error) as e:
            raise HistoryError(f"Could not clear the history: {e}") from e

    def storage_bytes(self) -> int:
        total = self.db_path.stat().st_size if self.db_path.exists() else 0
        return total + sum(p.stat().st_size for p in self.files_dir.rglob("*") if p.is_file())
