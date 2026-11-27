"""SQLite persistence layer for documents, pages, chat history, summaries, and evaluations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DatabaseManager:
    """Manages SQLite storage for metadata, extracted pages, sessions, and evaluation runs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    authors TEXT DEFAULT '',
                    publication_year INTEGER,
                    page_count INTEGER NOT NULL,
                    file_hash TEXT UNIQUE NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    is_scanned INTEGER NOT NULL DEFAULT 0,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT DEFAULT '',
                    keywords_json TEXT DEFAULT '[]',
                    metadata_json TEXT DEFAULT '{}',
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    sections_json TEXT DEFAULT '[]',
                    UNIQUE(doc_id, page_number)
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    selected_doc_ids_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    retrieved_chunks_json TEXT DEFAULT '[]',
                    verification_json TEXT DEFAULT '{}',
                    response_time_sec REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    style TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    citations_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    # ------------------------------------------------------------------
    # Documents & Pages
    # ------------------------------------------------------------------
    def insert_document(
        self,
        *,
        doc_id: str,
        filename: str,
        title: str,
        authors: str,
        publication_year: int | None,
        page_count: int,
        file_hash: str,
        file_size_bytes: int,
        file_path: str,
        status: str,
        is_scanned: bool = False,
        ocr_used: bool = False,
        error_message: str = "",
        keywords: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, filename, title, authors, publication_year, page_count,
                    file_hash, file_size_bytes, file_path, status, is_scanned, ocr_used,
                    error_message, keywords_json, metadata_json, uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    title,
                    authors,
                    publication_year,
                    page_count,
                    file_hash,
                    file_size_bytes,
                    file_path,
                    status,
                    int(is_scanned),
                    int(ocr_used),
                    error_message,
                    json.dumps(keywords or []),
                    json.dumps(metadata or {}),
                    _utc_now_iso(),
                ),
            )

    def update_document_status(
        self,
        doc_id: str,
        status: str,
        *,
        error_message: str = "",
        page_count: int | None = None,
        is_scanned: bool | None = None,
        ocr_used: bool | None = None,
    ) -> None:
        fields = ["status = ?", "error_message = ?"]
        params: list[Any] = [status, error_message]
        if page_count is not None:
            fields.append("page_count = ?")
            params.append(page_count)
        if is_scanned is not None:
            fields.append("is_scanned = ?")
            params.append(int(is_scanned))
        if ocr_used is not None:
            fields.append("ocr_used = ?")
            params.append(int(ocr_used))
        params.append(doc_id)

        with self._connection() as conn:
            conn.execute(
                f"UPDATE documents SET {', '.join(fields)} WHERE doc_id = ?",
                tuple(params),
            )

    def insert_pages(self, doc_id: str, pages: list[dict[str, Any]]) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM pages WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO pages (doc_id, page_number, text, char_count, sections_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        int(p["page_number"]),
                        p["text"],
                        len(p["text"]),
                        json.dumps(p.get("sections", [])),
                    )
                    for p in pages
                ],
            )

    @staticmethod
    def _deserialize_document(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["is_scanned"] = bool(d["is_scanned"])
        d["ocr_used"] = bool(d["ocr_used"])
        d["keywords"] = json.loads(d.pop("keywords_json") or "[]")
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._deserialize_document(row) if row else None

    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
        return self._deserialize_document(row) if row else None

    def list_documents(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connection() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE status = ? ORDER BY uploaded_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
        return [self._deserialize_document(r) for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return cur.rowcount > 0

    def get_document_pages(self, doc_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM pages WHERE doc_id = ? ORDER BY page_number ASC",
                (doc_id,),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["sections"] = json.loads(item.pop("sections_json") or "[]")
            result.append(item)
        return result

    def get_page_text(self, doc_id: str, page_number: int) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT text FROM pages WHERE doc_id = ? AND page_number = ?",
                (doc_id, page_number),
            ).fetchone()
        return row["text"] if row else None

    # ------------------------------------------------------------------
    # Chat Sessions & History
    # ------------------------------------------------------------------
    def create_chat_session(
        self, title: str, selected_doc_ids: list[str] | None = None
    ) -> str:
        session_id = uuid.uuid4().hex[:12]
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, selected_doc_ids_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, title, json.dumps(selected_doc_ids or []), now, now),
            )
        return session_id

    def update_chat_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        selected_doc_ids: list[str] | None = None,
    ) -> None:
        fields = ["updated_at = ?"]
        params: list[Any] = [_utc_now_iso()]
        if title is not None:
            fields.append("title = ?")
            params.append(title)
        if selected_doc_ids is not None:
            fields.append("selected_doc_ids_json = ?")
            params.append(json.dumps(selected_doc_ids))
        params.append(session_id)
        with self._connection() as conn:
            conn.execute(
                f"UPDATE chat_sessions SET {', '.join(fields)} WHERE session_id = ?",
                tuple(params),
            )

    def list_chat_sessions(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_sessions ORDER BY updated_at DESC"
            ).fetchall()
        sessions = []
        for row in rows:
            item = dict(row)
            item["selected_doc_ids"] = json.loads(
                item.pop("selected_doc_ids_json") or "[]"
            )
            sessions.append(item)
        return sessions

    def get_chat_session(self, session_id: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM chat_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["selected_doc_ids"] = json.loads(item.pop("selected_doc_ids_json") or "[]")
        return item

    def delete_chat_session(self, session_id: str) -> bool:
        with self._connection() as conn:
            cur = conn.execute(
                "DELETE FROM chat_sessions WHERE session_id = ?", (session_id,)
            )
        return cur.rowcount > 0

    def add_chat_message(
        self,
        *,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        retrieved_chunks: list[dict[str, Any]] | None = None,
        verification: dict[str, Any] | None = None,
        response_time_sec: float | None = None,
    ) -> None:
        now = _utc_now_iso()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, citations_json,
                    retrieved_chunks_json, verification_json, response_time_sec, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    json.dumps(citations or []),
                    json.dumps(retrieved_chunks or []),
                    json.dumps(verification or {}),
                    response_time_sec,
                    now,
                ),
            )
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )

    def get_chat_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        messages = []
        for row in rows:
            item = dict(row)
            item["citations"] = json.loads(item.pop("citations_json") or "[]")
            item["retrieved_chunks"] = json.loads(
                item.pop("retrieved_chunks_json") or "[]"
            )
            item["verification"] = json.loads(item.pop("verification_json") or "{}")
            messages.append(item)
        return messages

    def clear_chat_messages(self, session_id: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM chat_messages WHERE session_id = ?", (session_id,)
            )

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    def save_summary(
        self,
        *,
        doc_id: str,
        style: str,
        summary: dict[str, Any],
        citations: list[dict[str, Any]] | None = None,
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO summaries (doc_id, style, summary_json, citations_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    style,
                    json.dumps(summary),
                    json.dumps(citations or []),
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_latest_summary(self, doc_id: str, style: str) -> dict[str, Any] | None:
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT * FROM summaries
                WHERE doc_id = ? AND style = ?
                ORDER BY id DESC LIMIT 1
                """,
                (doc_id, style),
            ).fetchone()
        if not row:
            return None
        item = dict(row)
        item["summary"] = json.loads(item.pop("summary_json"))
        item["citations"] = json.loads(item.pop("citations_json") or "[]")
        return item

    # ------------------------------------------------------------------
    # Evaluation Runs
    # ------------------------------------------------------------------
    def save_evaluation_run(
        self,
        *,
        run_name: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        details: list[dict[str, Any]],
    ) -> int:
        with self._connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO evaluation_runs (run_name, config_json, metrics_json, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    run_name,
                    json.dumps(config),
                    json.dumps(metrics),
                    json.dumps(details),
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def list_evaluation_runs(self) -> list[dict[str, Any]]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY id DESC"
            ).fetchall()
        runs = []
        for row in rows:
            item = dict(row)
            item["config"] = json.loads(item.pop("config_json") or "{}")
            item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
            item["details"] = json.loads(item.pop("details_json") or "[]")
            runs.append(item)
        return runs

