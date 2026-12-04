"""SQLite persistence for YouTube-to-Pine-Script generation history."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "history.db"


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from argument, env var, or default."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("HISTORY_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    resolved = get_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str | Path | None = None) -> None:
    """Create and migrate the generations history table if needed."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                video_url TEXT NOT NULL,
                video_id TEXT NOT NULL,
                video_title TEXT,
                provider TEXT NOT NULL,
                script_type TEXT NOT NULL,
                status TEXT NOT NULL,
                transcript_chars INTEGER,
                transcript_words INTEGER,
                duration_seconds REAL,
                raw_transcript TEXT,
                cleaned_transcript TEXT,
                implementation_steps TEXT,
                pine_script TEXT,
                user_guide TEXT,
                guide_language TEXT,
                translated_guide TEXT,
                error_message TEXT
            )
            """
        )
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(generations)").fetchall()
        }
        if "video_title" not in cols:
            conn.execute("ALTER TABLE generations ADD COLUMN video_title TEXT")
        if "user_guide" not in cols:
            conn.execute("ALTER TABLE generations ADD COLUMN user_guide TEXT")
        if "guide_language" not in cols:
            conn.execute("ALTER TABLE generations ADD COLUMN guide_language TEXT")
        if "translated_guide" not in cols:
            conn.execute("ALTER TABLE generations ADD COLUMN translated_guide TEXT")
        conn.commit()


def save_generation(
    *,
    video_url: str,
    video_id: str,
    provider: str,
    script_type: str,
    status: str,
    video_title: str | None = None,
    transcript_chars: int | None = None,
    transcript_words: int | None = None,
    duration_seconds: float | None = None,
    raw_transcript: str | None = None,
    cleaned_transcript: str | None = None,
    implementation_steps: str | None = None,
    pine_script: str | None = None,
    user_guide: str | None = None,
    guide_language: str | None = None,
    translated_guide: str | None = None,
    error_message: str | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a completed or failed generation record and return its row ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cleaned_title = (video_title or "").strip() or None
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO generations (
                created_at, video_url, video_id, video_title, provider, script_type, status,
                transcript_chars, transcript_words, duration_seconds,
                raw_transcript, cleaned_transcript, implementation_steps,
                pine_script, user_guide, guide_language, translated_guide, error_message
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                video_url,
                video_id,
                cleaned_title,
                provider,
                script_type,
                status,
                transcript_chars,
                transcript_words,
                duration_seconds,
                raw_transcript,
                cleaned_transcript,
                implementation_steps,
                pine_script,
                user_guide,
                guide_language,
                translated_guide,
                error_message,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def list_generations(limit: int = 50, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return recent generation summaries ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id, created_at, video_url, video_id, video_title, provider, script_type, status,
                guide_language, transcript_chars, transcript_words, duration_seconds, error_message
            FROM generations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_generation(record_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """Fetch a single full generation record by ID, or None if missing."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM generations WHERE id = ?",
            (record_id,),
        ).fetchone()
    return dict(row) if row else None


def rename_generation(
    record_id: int,
    video_title: str,
    db_path: str | Path | None = None,
) -> bool:
    """Update the display name (``video_title``) of a saved history record."""
    init_db(db_path)
    cleaned_title = (video_title or "").strip() or None
    with _connect(db_path) as conn:
        cursor = conn.execute(
            "UPDATE generations SET video_title = ? WHERE id = ?",
            (cleaned_title, record_id),
        )
        conn.commit()
        return cursor.rowcount > 0


def delete_generation(record_id: int, db_path: str | Path | None = None) -> bool:
    """Delete a generation record by ID. Returns True if a row was deleted."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM generations WHERE id = ?", (record_id,))
        conn.commit()
        return cursor.rowcount > 0
