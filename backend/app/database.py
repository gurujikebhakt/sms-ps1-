"""
===============================================================================
PARTITION 2: DATABASE SCHEMA, FTS5 SEARCH INDEX & RELATIONSHIP GRAPH
===============================================================================
Professional Description:
    This module manages the SQLite persistence layer with WAL journaling for
    concurrent access. It maintains five normalized tables:
      1. `users`: Role-based accounts with salted password hashes and optional
         student Roll No. bindings for privacy isolation.
      2. `documents`: Master document records storing ML classification output,
         extracted entities, confidence scores, review flags, and archive state.
      3. `document_versions`: Append-only version history (v1, v2, ...) preserving
         original file binaries, SHA-256 content hashes, and OCR text snapshots.
      4. `document_links`: Automatically inferred knowledge-graph edges linking
         grants, projects, publications, faculty, and students via shared IDs.
      5. `blockchain_blocks`: Cryptographically hash-chained immutable audit
         ledger recording every lifecycle event and field-level diff.
    Additionally, an SQLite `FTS5` virtual table (`documents_fts`) indexes
    filenames, titles, extracted entities, and full OCR text for sub-second
    search with highlighted snippets.
===============================================================================
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .config import DB_PATH


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Initialize all relational tables, FTS5 index, and genesis blockchain state."""
    with db_session(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                roll_no TEXT,
                department TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_code TEXT,
                title TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                doc_group TEXT NOT NULL,
                category_id TEXT NOT NULL,
                category_label TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                needs_review INTEGER NOT NULL DEFAULT 0,
                is_confidential INTEGER NOT NULL DEFAULT 0,
                is_archived INTEGER NOT NULL DEFAULT 0,
                doc_date TEXT,
                doc_date_display TEXT,
                faculty_name TEXT,
                faculty_id TEXT,
                student_name TEXT,
                roll_no TEXT,
                project_ref TEXT,
                grant_ref TEXT,
                reference_no TEXT,
                amount_inr TEXT,
                department TEXT,
                ocr_engine TEXT NOT NULL DEFAULT 'tesseract-local',
                ocr_text TEXT NOT NULL DEFAULT '',
                current_version INTEGER NOT NULL DEFAULT 1,
                file_hash TEXT NOT NULL,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS document_versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                version_number INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                mime_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                file_hash TEXT NOT NULL,
                ocr_text TEXT NOT NULL DEFAULT '',
                ocr_engine TEXT NOT NULL DEFAULT 'tesseract-local',
                uploaded_by TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                notes TEXT DEFAULT '',
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS document_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_doc_id INTEGER NOT NULL,
                target_doc_id INTEGER NOT NULL,
                relation_type TEXT NOT NULL,
                shared_key TEXT NOT NULL,
                UNIQUE(source_doc_id, target_doc_id, relation_type, shared_key),
                FOREIGN KEY (source_doc_id) REFERENCES documents(id) ON DELETE CASCADE,
                FOREIGN KEY (target_doc_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS blockchain_blocks (
                block_index INTEGER PRIMARY KEY,
                timestamp TEXT NOT NULL,
                actor_username TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                document_id INTEGER,
                payload_json TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                nonce INTEGER NOT NULL,
                block_hash TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                doc_id UNINDEXED,
                title,
                original_filename,
                category_label,
                doc_date,
                doc_date_display,
                faculty_name,
                student_name,
                roll_no,
                project_ref,
                grant_ref,
                reference_no,
                ocr_text
            );

            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
            CREATE INDEX IF NOT EXISTS idx_documents_group ON documents(doc_group);
            CREATE INDEX IF NOT EXISTS idx_documents_category ON documents(category_id);
            CREATE INDEX IF NOT EXISTS idx_documents_roll ON documents(roll_no);
            CREATE INDEX IF NOT EXISTS idx_documents_project ON documents(project_ref);
            CREATE INDEX IF NOT EXISTS idx_documents_grant ON documents(grant_ref);
            """
        )


def sync_fts_record(conn: sqlite3.Connection, doc_id: int) -> None:
    """Refresh the FTS5 search index entry for a single document."""
    conn.execute("DELETE FROM documents_fts WHERE doc_id = ?", (doc_id,))
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not row:
        return
    conn.execute(
        """
        INSERT INTO documents_fts (
            doc_id, title, original_filename, category_label, doc_date,
            doc_date_display, faculty_name, student_name, roll_no,
            project_ref, grant_ref, reference_no, ocr_text
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["id"],
            row["title"] or "",
            row["original_filename"] or "",
            row["category_label"] or "",
            row["doc_date"] or "",
            row["doc_date_display"] or "",
            row["faculty_name"] or "",
            row["student_name"] or "",
            row["roll_no"] or "",
            row["project_ref"] or "",
            row["grant_ref"] or "",
            row["reference_no"] or "",
            row["ocr_text"] or "",
        ),
    )
