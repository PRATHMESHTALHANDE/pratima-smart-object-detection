"""SQLite + CSV event store with read-only SQLite QA protection."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from pratima.geometry.zones import GeometryEvent
from pratima.schemas import DrawnShape

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    media_path TEXT NOT NULL,
    backend_name TEXT NOT NULL,
    tier TEXT NOT NULL,
    prompt TEXT NOT NULL,
    fps REAL NOT NULL,
    frame_width INTEGER NOT NULL,
    frame_height INTEGER NOT NULL,
    stride INTEGER NOT NULL DEFAULT 1,
    tracker_type TEXT NOT NULL,
    shapes_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracked_objects (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    tracker_id INTEGER NOT NULL,
    base_class TEXT NOT NULL,
    best_conf REAL NOT NULL,
    crop_path TEXT,
    PRIMARY KEY (run_id, tracker_id)
);

CREATE TABLE IF NOT EXISTS object_attributes (
    run_id TEXT NOT NULL,
    tracker_id INTEGER NOT NULL,
    attribute_query TEXT NOT NULL,
    matched INTEGER NOT NULL,
    rationale TEXT,
    PRIMARY KEY (run_id, tracker_id, attribute_query),
    FOREIGN KEY (run_id, tracker_id) REFERENCES tracked_objects(run_id, tracker_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    frame_idx INTEGER NOT NULL,
    timestamp_s REAL NOT NULL,
    tracker_id INTEGER NOT NULL,
    base_class TEXT NOT NULL,
    shape_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    screen_direction TEXT,
    dwell_s REAL
);
"""


def _readonly_authorizer(
    action: int, _arg1: str | None, _arg2: str | None, _db_name: str | None, _trigger: str | None
) -> int:
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


class EventStore:
    """Manages SQLite persistence, CSV export, and read-only SQL analytics."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.row_factory = sqlite3.Row
        return conn

    def create_run(
        self,
        run_id: str,
        media_path: str,
        backend_name: str,
        tier: str,
        prompt: str,
        fps: float,
        frame_width: int,
        frame_height: int,
        stride: int,
        tracker_type: str,
        shapes: list[DrawnShape],
    ) -> None:
        shapes_json = json.dumps([s.model_dump() for s in shapes])
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, media_path, backend_name, tier, prompt, fps,
                    frame_width, frame_height, stride, tracker_type, shapes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    media_path,
                    backend_name,
                    tier,
                    prompt,
                    fps,
                    frame_width,
                    frame_height,
                    stride,
                    tracker_type,
                    shapes_json,
                    created_at,
                ),
            )

    def upsert_tracked_object(
        self,
        run_id: str,
        tracker_id: int,
        base_class: str,
        best_conf: float,
        crop_path: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tracked_objects (run_id, tracker_id, base_class, best_conf, crop_path)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, tracker_id) DO UPDATE SET
                    best_conf = MAX(tracked_objects.best_conf, excluded.best_conf),
                    crop_path = COALESCE(excluded.crop_path, tracked_objects.crop_path)
                """,
                (run_id, tracker_id, base_class, best_conf, crop_path),
            )

    def save_attribute_result(
        self,
        run_id: str,
        tracker_id: int,
        attribute_query: str,
        matched: bool,
        rationale: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO object_attributes
                    (run_id, tracker_id, attribute_query, matched, rationale)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, tracker_id, attribute_query, 1 if matched else 0, rationale),
            )

    def append_events(self, run_id: str, events: list[GeometryEvent]) -> None:
        if not events:
            return
        rows = [
            (
                run_id,
                ev.frame_idx,
                ev.timestamp_s,
                ev.tracker_id,
                ev.base_class,
                ev.shape_id,
                ev.event_type,
                ev.screen_direction,
                ev.dwell_s,
            )
            for ev in events
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO events (
                    run_id, frame_idx, timestamp_s, tracker_id, base_class,
                    shape_id, event_type, screen_direction, dwell_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def export_events_csv(self, run_id: str, csv_path: Path | str) -> Path:
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT e.frame_idx, e.timestamp_s, e.tracker_id, e.base_class,
                       e.shape_id, e.event_type, e.screen_direction, e.dwell_s
                FROM events e
                WHERE e.run_id = ?
                ORDER BY e.frame_idx ASC, e.id ASC
                """,
                conn,
                params=(run_id,),
            )
        df.to_csv(out_path, index=False)
        return out_path

    def get_run_events(self, run_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent events for a run in chronological order."""
        return self.query_readonly(
            """
            SELECT frame_idx, timestamp_s, tracker_id, base_class,
                   shape_id, event_type, screen_direction, dwell_s
            FROM events
            WHERE run_id = ?
            ORDER BY frame_idx ASC, id ASC
            LIMIT ?
            """,
            (run_id, limit),
        )

    def query_readonly(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Execute a strictly read-only SELECT query with SQLite authorizer protection."""
        uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON;")
            conn.set_authorizer(_readonly_authorizer)
            cur = conn.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()
