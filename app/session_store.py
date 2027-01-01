"""SQLite-backed persistent session store for AI Scene Partner rehearsals."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SESSION_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sessions.db"
SessionStatus = Literal["active", "completed"]
_UNSET: Any = object()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TurnHistoryEntry(BaseModel):
    """Single persisted attempt or partner turn recorded for a rehearsal session."""

    model_config = ConfigDict(extra="forbid")

    beat_number: int = Field(ge=1)
    user_line: str | None = None
    passed: bool | None = None
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    missed: list[str] = Field(default_factory=list)
    extra: list[str] = Field(default_factory=list)
    diff: list[str] = Field(default_factory=list)
    partner_reply: dict[str, Any] | None = None
    error: str | None = None
    timestamp: str = Field(default_factory=_utc_now_iso)


class StoredSession(BaseModel):
    """Full rehearsal session record persisted in SQLite."""

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(min_length=1)
    script_id: str = Field(min_length=1)
    scene_title: str = Field(min_length=1)
    user_character: str = Field(min_length=1)
    partner_character: str = Field(min_length=1)
    threshold: float = Field(ge=0.0, le=1.0)
    temperature: float = Field(ge=0.0, le=2.0)
    current_beat_index: int = Field(ge=0)
    status: SessionStatus = "active"
    last_user_line: str | None = None
    turns: list[TurnHistoryEntry] = Field(default_factory=list)
    created_at: str
    updated_at: str


class SessionStore:
    """Thread-safe SQLite store for rehearsal session state and turn history."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = db_path or os.getenv("SESSION_DB_PATH") or DEFAULT_SESSION_DB_PATH
        self.db_path = Path(resolved)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        script_id TEXT NOT NULL,
                        scene_title TEXT NOT NULL,
                        user_character TEXT NOT NULL,
                        partner_character TEXT NOT NULL,
                        threshold REAL NOT NULL,
                        temperature REAL NOT NULL,
                        current_beat_index INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        last_user_line TEXT,
                        turns_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )

    def _row_to_session(self, row: sqlite3.Row) -> StoredSession:
        raw_turns = json.loads(row["turns_json"])
        turns = [TurnHistoryEntry.model_validate(item) for item in raw_turns]
        return StoredSession(
            session_id=row["session_id"],
            script_id=row["script_id"],
            scene_title=row["scene_title"],
            user_character=row["user_character"],
            partner_character=row["partner_character"],
            threshold=row["threshold"],
            temperature=row["temperature"],
            current_beat_index=row["current_beat_index"],
            status=row["status"],
            last_user_line=row["last_user_line"],
            turns=turns,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create_session(
        self,
        *,
        session_id: str,
        script_id: str,
        scene_title: str,
        user_character: str,
        partner_character: str,
        threshold: float,
        temperature: float,
        current_beat_index: int = 0,
        status: SessionStatus = "active",
        last_user_line: str | None = None,
        turns: list[TurnHistoryEntry] | None = None,
    ) -> StoredSession:
        """Insert a new session record into SQLite and return it."""
        now = _utc_now_iso()
        turn_list = list(turns or [])
        turns_json = json.dumps([item.model_dump() for item in turn_list])
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, script_id, scene_title,
                        user_character, partner_character,
                        threshold, temperature, current_beat_index,
                        status, last_user_line, turns_json,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        script_id,
                        scene_title,
                        user_character,
                        partner_character,
                        float(threshold),
                        float(temperature),
                        int(current_beat_index),
                        status,
                        last_user_line,
                        turns_json,
                        now,
                        now,
                    ),
                )
        return StoredSession(
            session_id=session_id,
            script_id=script_id,
            scene_title=scene_title,
            user_character=user_character,
            partner_character=partner_character,
            threshold=threshold,
            temperature=temperature,
            current_beat_index=current_beat_index,
            status=status,
            last_user_line=last_user_line,
            turns=turn_list,
            created_at=now,
            updated_at=now,
        )

    def get_session(self, session_id: str) -> StoredSession | None:
        """Fetch a persisted session by ID, or None if not found."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def update_session(
        self,
        session_id: str,
        *,
        current_beat_index: int | None = None,
        status: SessionStatus | None = None,
        last_user_line: str | None = _UNSET,
        append_turn: TurnHistoryEntry | None = None,
    ) -> StoredSession:
        """Atomically update session fields and optionally append a turn record."""
        with self._lock:
            current = self.get_session(session_id)
            if current is None:
                raise KeyError(f"Session not found: {session_id}")

            new_index = (
                current.current_beat_index
                if current_beat_index is None
                else int(current_beat_index)
            )
            new_status: SessionStatus = current.status if status is None else status
            new_last_line = (
                current.last_user_line
                if last_user_line is _UNSET
                else last_user_line
            )
            new_turns = list(current.turns)
            if append_turn is not None:
                new_turns.append(append_turn)

            updated_at = _utc_now_iso()
            turns_json = json.dumps([item.model_dump() for item in new_turns])
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE sessions
                    SET current_beat_index = ?,
                        status = ?,
                        last_user_line = ?,
                        turns_json = ?,
                        updated_at = ?
                    WHERE session_id = ?
                    """,
                    (
                        new_index,
                        new_status,
                        new_last_line,
                        turns_json,
                        updated_at,
                        session_id,
                    ),
                )
        return current.model_copy(
            update={
                "current_beat_index": new_index,
                "status": new_status,
                "last_user_line": new_last_line,
                "turns": new_turns,
                "updated_at": updated_at,
            }
        )

    def append_turn(
        self, session_id: str, entry: TurnHistoryEntry
    ) -> StoredSession:
        """Append a turn attempt without changing `current_beat_index` or `status`."""
        return self.update_session(session_id, append_turn=entry)

    def list_sessions(self) -> list[StoredSession]:
        """Return all stored sessions ordered by creation time."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_session(row) for row in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SessionStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
