"""SQLite repositories for events & known faces, snapshot storage, and CSV/JSON export."""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Sequence
import uuid

from core.interfaces import BaseEventRepository, BaseFaceRepository, BaseSnapshotStore
from models.entities import DetectionEvent, EventFilter, KnownPerson


class SQLiteEventRepository(BaseEventRepository):
    """Thread-safe SQLite repository for persisting and querying detection events."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._shared_conn: Optional[sqlite3.Connection] = None
        if str(self._db_path) == ":memory:":
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_transient(self, conn: sqlite3.Connection) -> None:
        if self._shared_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS detection_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        person_id TEXT,
                        person_name TEXT NOT NULL,
                        track_id INTEGER NOT NULL,
                        items_json TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        snapshot_path TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_timestamp ON detection_events(timestamp DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_events_person_name ON detection_events(person_name)"
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def add_event(self, event: DetectionEvent) -> DetectionEvent:
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO detection_events
                        (timestamp, person_id, person_name, track_id, items_json, confidence, snapshot_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.timestamp,
                        event.person_id,
                        event.person_name,
                        event.track_id,
                        json.dumps(list(event.items)),
                        float(event.confidence),
                        event.snapshot_path,
                    ),
                )
                conn.commit()
                return DetectionEvent(
                    event_id=cursor.lastrowid,
                    timestamp=event.timestamp,
                    person_id=event.person_id,
                    person_name=event.person_name,
                    track_id=event.track_id,
                    items=list(event.items),
                    confidence=event.confidence,
                    snapshot_path=event.snapshot_path,
                )
            finally:
                self._close_if_transient(conn)

    def query_events(self, event_filter: Optional[EventFilter] = None) -> List[DetectionEvent]:
        flt = event_filter or EventFilter()
        clauses: List[str] = []
        params: List[Any] = []

        if flt.only_unknown:
            clauses.append("person_name = ?")
            params.append("Unknown")

        if flt.person_name.strip():
            clauses.append("LOWER(person_name) LIKE ?")
            params.append(f"%{flt.person_name.strip().lower()}%")

        if flt.item_label.strip():
            clauses.append("LOWER(items_json) LIKE ?")
            params.append(f"%{flt.item_label.strip().lower()}%")

        if flt.search_text.strip():
            q = f"%{flt.search_text.strip().lower()}%"
            clauses.append(
                "(LOWER(person_name) LIKE ? OR LOWER(items_json) LIKE ? OR LOWER(timestamp) LIKE ?)"
            )
            params.extend([q, q, q])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT event_id, timestamp, person_id, person_name, track_id,
                   items_json, confidence, snapshot_path
            FROM detection_events
            {where_sql}
            ORDER BY event_id DESC
            LIMIT ?
        """
        params.append(max(1, int(flt.limit)))

        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_event(row) for row in rows]
            finally:
                self._close_if_transient(conn)

    def get_event_by_id(self, event_id: int) -> Optional[DetectionEvent]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT event_id, timestamp, person_id, person_name, track_id,
                           items_json, confidence, snapshot_path
                    FROM detection_events
                    WHERE event_id = ?
                    """,
                    (event_id,),
                ).fetchone()
                return self._row_to_event(row) if row else None
            finally:
                self._close_if_transient(conn)

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> DetectionEvent:
        return DetectionEvent(
            event_id=row["event_id"],
            timestamp=row["timestamp"],
            person_id=row["person_id"],
            person_name=row["person_name"],
            track_id=row["track_id"],
            items=json.loads(row["items_json"]),
            confidence=float(row["confidence"]),
            snapshot_path=row["snapshot_path"],
        )


class SQLiteFaceRepository(BaseFaceRepository):
    """Thread-safe SQLite repository for registered known faces and embeddings."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._shared_conn: Optional[sqlite3.Connection] = None
        if str(self._db_path) == ":memory:":
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.row_factory = sqlite3.Row
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _close_if_transient(self, conn: sqlite3.Connection) -> None:
        if self._shared_conn is None:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS known_faces (
                        person_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        embedding_json TEXT NOT NULL,
                        image_path TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                self._close_if_transient(conn)

    def add_person(self, person: KnownPerson) -> KnownPerson:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO known_faces
                        (person_id, name, embedding_json, image_path, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        person.person_id,
                        person.name,
                        json.dumps([float(v) for v in person.embedding]),
                        person.image_path,
                        person.created_at,
                    ),
                )
                conn.commit()
                return person
            finally:
                self._close_if_transient(conn)

    def list_persons(self) -> List[KnownPerson]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT person_id, name, embedding_json, image_path, created_at
                    FROM known_faces
                    ORDER BY created_at DESC
                    """
                ).fetchall()
                return [
                    KnownPerson(
                        person_id=row["person_id"],
                        name=row["name"],
                        embedding=json.loads(row["embedding_json"]),
                        image_path=row["image_path"],
                        created_at=row["created_at"],
                    )
                    for row in rows
                ]
            finally:
                self._close_if_transient(conn)

    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            conn = self._connect()
            try:
                cursor = conn.execute(
                    "DELETE FROM known_faces WHERE person_id = ?", (person_id,)
                )
                conn.commit()
                return cursor.rowcount > 0
            finally:
                self._close_if_transient(conn)


class DiskSnapshotStore(BaseSnapshotStore):
    """Saves BGR OpenCV frames as JPEG snapshots on disk."""

    def __init__(self, snapshots_dir: Path | str) -> None:
        self._snapshots_dir = Path(snapshots_dir)
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)

    def save_snapshot(self, frame: Any, prefix: str = "event") -> Optional[str]:
        if frame is None:
            return None
        try:
            import cv2  # Lazy import so non-CV unit tests don't require OpenCV
        except ImportError:
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        filename = f"{prefix}_{ts}_{short_id}.jpg"
        out_path = self._snapshots_dir / filename
        ok = cv2.imwrite(str(out_path), frame)
        return str(out_path) if ok else None


class EventExporter:
    """Exports DetectionEvent collections to CSV or JSON files."""

    @staticmethod
    def export_csv(events: Sequence[DetectionEvent], output_path: Path | str) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "event_id",
                    "timestamp",
                    "person_id",
                    "person_name",
                    "track_id",
                    "items",
                    "confidence",
                    "snapshot_path",
                ]
            )
            for ev in events:
                writer.writerow(
                    [
                        ev.event_id if ev.event_id is not None else "",
                        ev.timestamp,
                        ev.person_id or "",
                        ev.person_name,
                        ev.track_id,
                        "; ".join(ev.items),
                        f"{ev.confidence:.4f}",
                        ev.snapshot_path or "",
                    ]
                )
        return path

    @staticmethod
    def export_json(events: Sequence[DetectionEvent], output_path: Path | str) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "event_id": ev.event_id,
                "timestamp": ev.timestamp,
                "person_id": ev.person_id,
                "person_name": ev.person_name,
                "track_id": ev.track_id,
                "items": list(ev.items),
                "confidence": round(float(ev.confidence), 4),
                "snapshot_path": ev.snapshot_path,
            }
            for ev in events
        ]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path
