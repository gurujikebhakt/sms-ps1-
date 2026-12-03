"""
===============================================================================
PARTITION 7: SMART SEARCH ENGINE, FLEXIBLE DATE PARSER & CSV EXPORTER
===============================================================================
Professional Description:
    This module delivers millisecond multi-facet search across filenames,
    extracted metadata, and full scanned OCR page text via SQLite FTS5.
    Key capabilities:
      - Flexible Date Query Resolution: Automatically interprets queries such
        as `2025-08-14`, `14/08/2025`, `14-08-2025`, `August 2025`, or
        `Aug 2025` into exact ISO date or month-prefix filters without forcing
        staff to memorize a rigid format.
      - Highlighted Snippets: Wraps matching terms and date tokens in `<mark>`
        tags directly around the relevant OCR context.
      - Privacy-Safe Filtering: Automatically injects Student RBAC SQL clauses
        so restricted records never leak into search results or CSV exports.
===============================================================================
"""

from __future__ import annotations

import csv
import io
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from .config import STUDENT_ALLOWED_CATEGORIES
from .ml_classifier import MONTH_NAMES


def parse_flexible_date_query(q: str) -> Tuple[Optional[str], Optional[str], str]:
    """
    Inspect search query `q` for a flexible date expression.
    Returns: (exact_iso_date, iso_month_prefix, remaining_text_query)
    """
    text = q.strip()
    if not text:
        return None, None, ""

    # 1. Exact ISO: 2025-08-14
    m = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            rem = (text[: m.start()] + " " + text[m.end() :]).strip()
            return iso, None, rem

    # 2. DD/MM/YYYY or DD-MM-YYYY: 14/08/2025
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            rem = (text[: m.start()] + " " + text[m.end() :]).strip()
            return iso, None, rem

    # 3. Month YYYY: August 2025 or Aug 2025
    m = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(20\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if m:
        mo = MONTH_NAMES[m.group(1).lower()]
        y = int(m.group(2))
        prefix = f"{y:04d}-{mo:02d}"
        rem = (text[: m.start()] + " " + text[m.end() :]).strip()
        return None, prefix, rem

    return None, None, text


def build_highlight_snippet(doc: Dict[str, Any], raw_query: str) -> str:
    """Return a concise HTML snippet with matched query terms wrapped in <mark>."""
    haystack = " ".join(
        filter(
            None,
            [
                doc.get("title"),
                doc.get("doc_date_display"),
                doc.get("faculty_name"),
                doc.get("student_name"),
                doc.get("roll_no"),
                doc.get("project_ref"),
                doc.get("grant_ref"),
                doc.get("ocr_text"),
            ],
        )
    )
    haystack = re.sub(r"\s+", " ", haystack).strip()
    if not raw_query.strip():
        return haystack[:220] + ("..." if len(haystack) > 220 else "")

    exact_iso, month_prefix, rem_text = parse_flexible_date_query(raw_query)
    terms: List[str] = []
    if exact_iso:
        terms.append(exact_iso)
        try:
            dt = datetime.strptime(exact_iso, "%Y-%m-%d")
            terms.extend([dt.strftime("%d/%m/%Y"), dt.strftime("%B %Y")])
        except ValueError:
            pass
    elif month_prefix:
        terms.append(month_prefix)
        try:
            dt = datetime.strptime(month_prefix + "-01", "%Y-%m-%d")
            terms.extend([dt.strftime("%B %Y"), dt.strftime("%b %Y")])
        except ValueError:
            pass

    for tok in re.findall(r"[A-Za-z0-9\-/]+", rem_text):
        if len(tok) >= 2:
            terms.append(tok)

    if not terms:
        return haystack[:220] + ("..." if len(haystack) > 220 else "")

    pattern = re.compile("|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True)), re.IGNORECASE)
    match = pattern.search(haystack)
    if match:
        start = max(0, match.start() - 75)
        end = min(len(haystack), match.end() + 145)
        snippet = haystack[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(haystack):
            snippet = snippet + "..."
    else:
        snippet = haystack[:220] + ("..." if len(haystack) > 220 else "")

    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", snippet)


def search_documents(
    conn: sqlite3.Connection,
    user: Dict[str, Any],
    q: str = "",
    doc_group: Optional[str] = None,
    category_id: Optional[str] = None,
    needs_review: Optional[bool] = None,
    include_archived: bool = False,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Run privacy-enforced smart search with flexible date parsing and snippets."""
    where_clauses: List[str] = []
    params: List[Any] = []

    # Strict Student Privacy Filter at the SQL layer
    if user["role"] == "Student":
        placeholders = ",".join("?" for _ in STUDENT_ALLOWED_CATEGORIES)
        where_clauses.append("d.doc_group = 'Students'")
        where_clauses.append("d.is_confidential = 0")
        where_clauses.append(f"d.category_id IN ({placeholders})")
        params.extend(sorted(STUDENT_ALLOWED_CATEGORIES))
        if user.get("roll_no"):
            where_clauses.append("UPPER(COALESCE(d.roll_no, '')) = UPPER(?)")
            params.append(user["roll_no"].strip())

    if not include_archived:
        where_clauses.append("d.is_archived = 0")
    if doc_group:
        where_clauses.append("d.doc_group = ?")
        params.append(doc_group)
    if category_id:
        where_clauses.append("d.category_id = ?")
        params.append(category_id)
    if needs_review is not None:
        where_clauses.append("d.needs_review = ?")
        params.append(1 if needs_review else 0)
    if date_from:
        where_clauses.append("d.doc_date >= ?")
        params.append(date_from)
    if date_to:
        where_clauses.append("d.doc_date <= ?")
        params.append(date_to)

    exact_iso, month_prefix, rem_text = parse_flexible_date_query(q)
    if exact_iso:
        where_clauses.append("d.doc_date = ?")
        params.append(exact_iso)
    elif month_prefix:
        where_clauses.append("d.doc_date LIKE ?")
        params.append(f"{month_prefix}%")

    join_fts = ""
    if rem_text:
        tokens = [t for t in re.findall(r"[A-Za-z0-9\-]+", rem_text) if t]
        if tokens:
            # Quote each token for safe FTS5 prefix matching
            fts_query = " AND ".join(f'"{t}"*' for t in tokens)
            join_fts = "JOIN documents_fts fts ON fts.doc_id = d.id"
            where_clauses.append("documents_fts MATCH ?")
            params.append(fts_query)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
    sql = f"""
        SELECT d.*
        FROM documents d
        {join_fts}
        {where_sql}
        ORDER BY d.updated_at DESC, d.id DESC
        LIMIT ?
    """
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()

    results = []
    for row in rows:
        item = dict(row)
        item["needs_review"] = bool(item["needs_review"])
        item["is_confidential"] = bool(item["is_confidential"])
        item["is_archived"] = bool(item["is_archived"])
        item["snippet"] = build_highlight_snippet(item, q)
        # Keep list payloads snappy by omitting full raw OCR text (available in detail view)
        item["ocr_preview"] = (item.get("ocr_text") or "")[:300]
        results.append(item)
    return results


def export_documents_csv(docs: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    fields = [
        "id", "doc_code", "title", "original_filename", "doc_group", "category_label",
        "confidence", "needs_review", "doc_date", "faculty_name", "faculty_id",
        "student_name", "roll_no", "project_ref", "grant_ref", "reference_no",
        "amount_inr", "department", "current_version", "is_archived", "created_by", "updated_at",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for d in docs:
        writer.writerow(d)
    return buf.getvalue()


def export_audit_csv(blocks: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    fields = [
        "block_index", "timestamp", "actor_username", "actor_role", "action",
        "document_id", "previous_hash", "nonce", "block_hash", "payload",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for b in blocks:
        writer.writerow(b)
    return buf.getvalue()
