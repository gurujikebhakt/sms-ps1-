"""
===============================================================================
PARTITION 8: FASTAPI REST API GATEWAY & LIFECYCLE ORCHESTRATOR
===============================================================================
Professional Description:
    This module wires together OCR ingestion, ML classification, entity
    extraction, relational graph linking, FTS5 search, RBAC enforcement, and
    the SHA-256 blockchain audit ledger into a cohesive REST API. It also
    serves the Single-Page Web Application from `../frontend` so the entire
    portal launches on a single host/port with zero CORS friction.
===============================================================================
"""

from __future__ import annotations

import io
import mimetypes
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pdf2image import convert_from_path
from pydantic import BaseModel

from .auth import (
    can_view_document,
    create_access_token,
    get_current_user,
    require_permission,
    seed_default_users,
    verify_password,
)
from .blockchain import append_block, ensure_genesis_block, list_blocks, verify_chain
from .config import (
    ALLOWED_EXTENSIONS,
    CATEGORY_CATALOG,
    FRONTEND_DIR,
    ROLES,
    ROLE_PERMISSIONS,
    UPLOAD_DIR,
)
from .database import db_session, init_db, sync_fts_record
from .ml_classifier import (
    extract_entities,
    get_classifier,
    rebuild_links_for_document,
)
from .ocr_engine import extract_text_from_bytes
from .search_engine import (
    export_audit_csv,
    export_documents_csv,
    search_documents,
)

app = FastAPI(
    title="SmartDocChain — University Smart Document Management Portal",
    version="2.0.0",
    description="Offline OCR + ML Classification + Blockchain Immutable Audit Trail",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event() -> None:
    init_db()
    with db_session() as conn:
        seed_default_users(conn)
        ensure_genesis_block(conn)
    get_classifier()


# -----------------------------------------------------------------------------
# Request Schemas
# -----------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str
    password: str


class MetadataUpdateRequest(BaseModel):
    title: Optional[str] = None
    category_id: Optional[str] = None
    doc_date: Optional[str] = None
    faculty_name: Optional[str] = None
    faculty_id: Optional[str] = None
    student_name: Optional[str] = None
    roll_no: Optional[str] = None
    project_ref: Optional[str] = None
    grant_ref: Optional[str] = None
    reference_no: Optional[str] = None
    amount_inr: Optional[str] = None
    department: Optional[str] = None
    needs_review: Optional[bool] = None


# -----------------------------------------------------------------------------
# Auth & Metadata Endpoints
# -----------------------------------------------------------------------------
@app.post("/api/auth/login")
def login(body: LoginRequest) -> Dict[str, Any]:
    with db_session() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?", (body.username.strip(),)
        ).fetchone()
        if not user or not verify_password(body.password, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid username or password")
        user_dict = {
            "id": user["id"],
            "username": user["username"],
            "full_name": user["full_name"],
            "role": user["role"],
            "roll_no": user["roll_no"],
            "department": user["department"],
            "permissions": sorted(ROLE_PERMISSIONS.get(user["role"], set())),
        }
        token = create_access_token(user_dict)
        return {"access_token": token, "token_type": "bearer", "user": user_dict}


@app.get("/api/auth/me")
def me(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    return {
        **user,
        "permissions": sorted(ROLE_PERMISSIONS.get(user["role"], set())),
    }


@app.get("/api/meta/taxonomy")
def get_taxonomy(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    categories = [
        {"id": k, **v}
        for k, v in CATEGORY_CATALOG.items()
        if not (user["role"] == "Student" and (v["group"] != "Students" or v["confidential"] == "yes"))
    ]
    return {"groups": ["Faculty", "Department", "Students"], "categories": categories, "roles": ROLES}


@app.get("/api/dashboard/stats")
def dashboard_stats(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
    with db_session() as conn:
        docs = search_documents(conn, user=user, include_archived=True, limit=5000)
        active_docs = [d for d in docs if not d["is_archived"]]
        by_group: Dict[str, int] = {"Faculty": 0, "Department": 0, "Students": 0}
        for d in active_docs:
            by_group[d["doc_group"]] = by_group.get(d["doc_group"], 0) + 1

        chain_status = (
            verify_chain(conn)
            if "verify_chain" in ROLE_PERMISSIONS.get(user["role"], set())
            else {"valid": True, "total_blocks": None, "restricted": True}
        )
        link_count = (
            conn.execute("SELECT COUNT(*) AS c FROM document_links").fetchone()["c"]
            if user["role"] != "Student"
            else 0
        )
        return {
            "total_documents": len(active_docs),
            "archived_documents": len(docs) - len(active_docs),
            "needs_review": sum(1 for d in active_docs if d["needs_review"]),
            "by_group": by_group,
            "connected_links": link_count,
            "blockchain": chain_status,
        }


# -----------------------------------------------------------------------------
# Document Ingestion (Batch Upload + Offline OCR + ML Classification + Dedup)
# -----------------------------------------------------------------------------
@app.post("/api/documents/upload")
async def batch_upload_documents(
    files: List[UploadFile] = File(...),
    ai_vision_key: Optional[str] = Form(default=None),
    ai_provider: str = Form(default="gemini"),
    user: Dict[str, Any] = Depends(require_permission("upload")),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file must be uploaded")

    classifier = get_classifier()
    uploaded_items: List[Dict[str, Any]] = []

    with db_session() as conn:
        for f in files:
            filename = f.filename or "unnamed_scan.pdf"
            ext = Path(filename).suffix.lower()
            if ext not in ALLOWED_EXTENSIONS:
                uploaded_items.append(
                    {"filename": filename, "status": "rejected", "error": f"Unsupported file format '{ext}'"}
                )
                continue

            raw_bytes = await f.read()
            if not raw_bytes:
                uploaded_items.append({"filename": filename, "status": "rejected", "error": "Empty file"})
                continue

            # Step 1: Run OCR (digital PDF / offline Tesseract / optional AI Vision)
            ocr_res = extract_text_from_bytes(
                raw_bytes, filename, ai_vision_key=ai_vision_key, ai_provider=ai_provider
            )

            # Step 2: Check for duplicate file content via SHA-256
            dup = conn.execute(
                "SELECT id, title, original_filename FROM documents WHERE file_hash = ? AND is_archived = 0 LIMIT 1",
                (ocr_res.file_hash,),
            ).fetchone()
            duplicate_warning = (
                {
                    "existing_doc_id": dup["id"],
                    "existing_title": dup["title"],
                    "existing_filename": dup["original_filename"],
                    "message": f"Duplicate content detected (matches existing doc #{dup['id']}: {dup['original_filename']}).",
                }
                if dup
                else None
            )

            # Step 3: ML Classification + Structured Entity Extraction
            pred = classifier.predict(ocr_res.text)
            entities = extract_entities(ocr_res.text, filename)

            # Persist binary file safely
            safe_name = f"{uuid.uuid4().hex}{ext}"
            stored_path = UPLOAD_DIR / safe_name
            stored_path.write_bytes(raw_bytes)
            mime_type = f.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
            now = datetime.now(timezone.utc).isoformat()

            cur = conn.execute(
                """
                INSERT INTO documents (
                    doc_code, title, original_filename, doc_group, category_id, category_label,
                    confidence, needs_review, is_confidential, is_archived,
                    doc_date, doc_date_display, faculty_name, faculty_id,
                    student_name, roll_no, project_ref, grant_ref, reference_no,
                    amount_inr, department, ocr_engine, ocr_text, current_version,
                    file_hash, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                """,
                (
                    entities["doc_code"],
                    entities["title"] or Path(filename).stem,
                    filename,
                    pred["doc_group"],
                    pred["category_id"],
                    pred["category_label"],
                    pred["confidence"],
                    1 if pred["needs_review"] else 0,
                    1 if pred["is_confidential"] else 0,
                    entities["doc_date"],
                    entities["doc_date_display"],
                    entities["faculty_name"],
                    entities["faculty_id"],
                    entities["student_name"],
                    entities["roll_no"],
                    entities["project_ref"],
                    entities["grant_ref"],
                    entities["reference_no"],
                    entities["amount_inr"],
                    entities["department"],
                    ocr_res.engine,
                    ocr_res.text,
                    ocr_res.file_hash,
                    user["username"],
                    now,
                    now,
                ),
            )
            doc_id = int(cur.lastrowid)

            conn.execute(
                """
                INSERT INTO document_versions (
                    document_id, version_number, original_filename, stored_path,
                    mime_type, file_size, file_hash, ocr_text, ocr_engine,
                    uploaded_by, uploaded_at, notes
                ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    filename,
                    str(stored_path),
                    mime_type,
                    len(raw_bytes),
                    ocr_res.file_hash,
                    ocr_res.text,
                    ocr_res.engine,
                    user["username"],
                    now,
                    "Initial upload (v1)",
                ),
            )

            # Sync FTS5 search index & rebuild knowledge graph edges
            sync_fts_record(conn, doc_id)
            links_added = rebuild_links_for_document(conn, doc_id)

            # Seal immutable blockchain audit blocks (Upload + OCR/Classification)
            upload_block = append_block(
                conn,
                actor_username=user["username"],
                actor_role=user["role"],
                action="DOCUMENT_UPLOADED",
                document_id=doc_id,
                payload={
                    "filename": filename,
                    "version": 1,
                    "file_hash": ocr_res.file_hash,
                    "duplicate_warning": bool(duplicate_warning),
                },
            )
            ocr_block = append_block(
                conn,
                actor_username=user["username"],
                actor_role=user["role"],
                action="OCR_AND_CLASSIFICATION",
                document_id=doc_id,
                payload={
                    "ocr_engine": ocr_res.engine,
                    "pages": ocr_res.page_count,
                    "predicted_group": pred["doc_group"],
                    "predicted_category": pred["category_label"],
                    "confidence": pred["confidence"],
                    "needs_review": pred["needs_review"],
                    "extracted_date": entities["doc_date"],
                    "links_discovered": links_added,
                },
            )

            doc_row = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone())
            doc_row["needs_review"] = bool(doc_row["needs_review"])
            doc_row["is_confidential"] = bool(doc_row["is_confidential"])
            doc_row["is_archived"] = bool(doc_row["is_archived"])
            uploaded_items.append(
                {
                    "status": "uploaded",
                    "document": doc_row,
                    "duplicate_warning": duplicate_warning,
                    "top_predictions": pred["top_predictions"],
                    "links_discovered": links_added,
                    "blockchain_blocks": [upload_block["block_index"], ocr_block["block_index"]],
                }
            )

    return {"count": len(uploaded_items), "items": uploaded_items}


# -----------------------------------------------------------------------------
# Smart Search, Detail Inspection & CSV Export
# -----------------------------------------------------------------------------
@app.get("/api/documents")
def list_and_search_documents(
    q: str = Query(default=""),
    doc_group: Optional[str] = Query(default=None),
    category_id: Optional[str] = Query(default=None),
    needs_review: Optional[bool] = Query(default=None),
    include_archived: bool = Query(default=False),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    limit: int = Query(default=100, le=500),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with db_session() as conn:
        items = search_documents(
            conn,
            user=user,
            q=q,
            doc_group=doc_group,
            category_id=category_id,
            needs_review=needs_review,
            include_archived=include_archived,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
        )
        return {"count": len(items), "query": q, "items": items}


@app.get("/api/documents/export/csv")
def export_search_csv(
    q: str = Query(default=""),
    doc_group: Optional[str] = Query(default=None),
    category_id: Optional[str] = Query(default=None),
    include_archived: bool = Query(default=False),
    user: Dict[str, Any] = Depends(require_permission("export_csv")),
) -> Response:
    with db_session() as conn:
        docs = search_documents(
            conn,
            user=user,
            q=q,
            doc_group=doc_group,
            category_id=category_id,
            include_archived=include_archived,
            limit=5000,
        )
    csv_data = export_documents_csv(docs)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="smartdoc_export.csv"'},
    )


@app.get("/api/documents/{doc_id}")
def get_document_detail(
    doc_id: int,
    user: Dict[str, Any] = Depends(get_current_user),
) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        doc = dict(row)
        if not can_view_document(user, doc):
            raise HTTPException(
                status_code=403,
                detail="Access denied: You do not have permission to view this document.",
            )

        doc["needs_review"] = bool(doc["needs_review"])
        doc["is_confidential"] = bool(doc["is_confidential"])
        doc["is_archived"] = bool(doc["is_archived"])

        versions = [
            dict(v)
            for v in conn.execute(
                "SELECT id, version_number, original_filename, mime_type, file_size, file_hash, ocr_engine, uploaded_by, uploaded_at, notes FROM document_versions WHERE document_id = ? ORDER BY version_number DESC",
                (doc_id,),
            ).fetchall()
        ]

        # Connected records (filtered for student privacy)
        link_rows = conn.execute(
            """
            SELECT dl.relation_type, dl.shared_key,
                   CASE WHEN dl.source_doc_id = ? THEN dl.target_doc_id ELSE dl.source_doc_id END AS peer_id
            FROM document_links dl
            WHERE dl.source_doc_id = ? OR dl.target_doc_id = ?
            """,
            (doc_id, doc_id, doc_id),
        ).fetchall()
        related_docs = []
        for lr in link_rows:
            peer = conn.execute("SELECT * FROM documents WHERE id = ?", (lr["peer_id"],)).fetchone()
            if peer:
                pdict = dict(peer)
                if can_view_document(user, pdict):
                    related_docs.append(
                        {
                            "id": pdict["id"],
                            "title": pdict["title"],
                            "category_label": pdict["category_label"],
                            "doc_group": pdict["doc_group"],
                            "doc_date": pdict["doc_date"],
                            "relation_type": lr["relation_type"],
                            "shared_key": lr["shared_key"],
                        }
                    )

        # Audit timeline (hidden for Students)
        timeline = (
            list_blocks(conn, document_id=doc_id, limit=100)
            if "view_audit" in ROLE_PERMISSIONS.get(user["role"], set())
            else []
        )

        return {
            "document": doc,
            "versions": versions,
            "related_documents": related_docs,
            "blockchain_timeline": timeline,
        }


@app.get("/api/documents/{doc_id}/versions/{version_number}/file")
def download_or_preview_version(
    doc_id: int,
    version_number: int,
    render_image: bool = Query(default=False),
    user: Dict[str, Any] = Depends(get_current_user),
) -> Response:
    with db_session() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        if not can_view_document(user, dict(doc)):
            raise HTTPException(status_code=403, detail="Access denied")

        ver = conn.execute(
            "SELECT * FROM document_versions WHERE document_id = ? AND version_number = ?",
            (doc_id, version_number),
        ).fetchone()
        if not ver:
            raise HTTPException(status_code=404, detail="Version not found")

        file_path = Path(ver["stored_path"])
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Stored scan file missing on disk")

        # Optional PNG rasterization of page 1 for smooth zoom/rotate in split-screen viewer
        if render_image and file_path.suffix.lower() == ".pdf":
            imgs = convert_from_path(str(file_path), dpi=150, first_page=1, last_page=1)
            buf = io.BytesIO()
            imgs[0].save(buf, format="PNG")
            return Response(content=buf.getvalue(), media_type="image/png")

        return FileResponse(
            path=str(file_path),
            media_type=ver["mime_type"],
            filename=ver["original_filename"],
        )


# -----------------------------------------------------------------------------
# Inline Metadata Editing, Versioning, Archive/Restore & Admin-Only Delete
# -----------------------------------------------------------------------------
@app.patch("/api/documents/{doc_id}")
def update_document_metadata(
    doc_id: int,
    body: MetadataUpdateRequest,
    user: Dict[str, Any] = Depends(require_permission("edit_metadata")),
) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        current = dict(row)

        updates: Dict[str, Any] = {}
        diffs: Dict[str, Dict[str, Any]] = {}

        incoming = body.model_dump(exclude_unset=True) if hasattr(body, 'model_dump') else body.dict(exclude_unset=True)
        if "category_id" in incoming and incoming["category_id"]:
            cat_id = incoming["category_id"]
            if cat_id not in CATEGORY_CATALOG:
                raise HTTPException(status_code=400, detail=f"Unknown category_id '{cat_id}'")
            cat_meta = CATEGORY_CATALOG[cat_id]
            incoming["category_label"] = cat_meta["label"]
            incoming["doc_group"] = cat_meta["group"]
            incoming["is_confidential"] = 1 if cat_meta["confidential"] == "yes" else 0

        if "doc_date" in incoming and incoming["doc_date"]:
            try:
                dt = datetime.strptime(incoming["doc_date"], "%Y-%m-%d")
                incoming["doc_date_display"] = (
                    f"{dt.strftime('%Y-%m-%d')} | {dt.strftime('%d/%m/%Y')} | "
                    f"{dt.strftime('%B %Y')} | {dt.strftime('%b %Y')}"
                )
            except ValueError:
                pass

        for field, new_val in incoming.items():
            if field == "needs_review":
                new_db_val = 1 if new_val else 0
                old_db_val = int(current["needs_review"])
                if new_db_val != old_db_val:
                    updates[field] = new_db_val
                    diffs[field] = {"old": bool(old_db_val), "new": bool(new_db_val)}
            else:
                old_val = current.get(field)
                if new_val != old_val:
                    updates[field] = new_val
                    diffs[field] = {"old": old_val, "new": new_val}

        if not updates:
            return {"updated": False, "diffs": {}, "document": current}

        now = datetime.now(timezone.utc).isoformat()
        updates["updated_at"] = now
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        conn.execute(
            f"UPDATE documents SET {set_clause} WHERE id = ?",
            [*updates.values(), doc_id],
        )

        sync_fts_record(conn, doc_id)
        rebuild_links_for_document(conn, doc_id)

        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="METADATA_UPDATED",
            document_id=doc_id,
            payload={"diffs": diffs},
        )
        refreshed = dict(conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone())
        return {"updated": True, "diffs": diffs, "blockchain_block": block, "document": refreshed}


@app.post("/api/documents/{doc_id}/versions")
async def upload_new_version(
    doc_id: int,
    file: UploadFile = File(...),
    notes: str = Form(default="Updated scan"),
    ai_vision_key: Optional[str] = Form(default=None),
    user: Dict[str, Any] = Depends(require_permission("upload_version")),
) -> Dict[str, Any]:
    filename = file.filename or "revised_scan.pdf"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file format '{ext}'")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    ocr_res = extract_text_from_bytes(raw_bytes, filename, ai_vision_key=ai_vision_key)

    with db_session() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")

        old_version = int(row["current_version"])
        new_version = old_version + 1
        old_hash = row["file_hash"]

        safe_name = f"{uuid.uuid4().hex}{ext}"
        stored_path = UPLOAD_DIR / safe_name
        stored_path.write_bytes(raw_bytes)
        mime_type = file.content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        now = datetime.now(timezone.utc).isoformat()

        conn.execute(
            """
            INSERT INTO document_versions (
                document_id, version_number, original_filename, stored_path,
                mime_type, file_size, file_hash, ocr_text, ocr_engine,
                uploaded_by, uploaded_at, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id, new_version, filename, str(stored_path), mime_type,
                len(raw_bytes), ocr_res.file_hash, ocr_res.text, ocr_res.engine,
                user["username"], now, notes,
            ),
        )
        conn.execute(
            """
            UPDATE documents
            SET current_version = ?, file_hash = ?, ocr_text = ?, ocr_engine = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_version, ocr_res.file_hash, ocr_res.text, ocr_res.engine, now, doc_id),
        )
        sync_fts_record(conn, doc_id)

        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="VERSION_UPLOADED",
            document_id=doc_id,
            payload={
                "version_change": {"old": f"v{old_version}", "new": f"v{new_version}"},
                "filename": filename,
                "old_file_hash": old_hash,
                "new_file_hash": ocr_res.file_hash,
                "notes": notes,
            },
        )
        return {"document_id": doc_id, "new_version": new_version, "blockchain_block": block}


@app.post("/api/documents/{doc_id}/archive")
def archive_document(
    doc_id: int,
    user: Dict[str, Any] = Depends(require_permission("archive")),
) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT id, title, is_archived FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("UPDATE documents SET is_archived = 1, updated_at = ? WHERE id = ?", (now, doc_id))
        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="DOCUMENT_ARCHIVED",
            document_id=doc_id,
            payload={"title": row["title"], "diffs": {"is_archived": {"old": False, "new": True}}},
        )
        return {"document_id": doc_id, "is_archived": True, "blockchain_block": block}


@app.post("/api/documents/{doc_id}/restore")
def restore_document(
    doc_id: int,
    user: Dict[str, Any] = Depends(require_permission("archive")),
) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT id, title, is_archived FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        now = datetime.now(timezone.utc).isoformat()
        conn.execute("UPDATE documents SET is_archived = 0, updated_at = ? WHERE id = ?", (now, doc_id))
        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="DOCUMENT_RESTORED",
            document_id=doc_id,
            payload={"title": row["title"], "diffs": {"is_archived": {"old": True, "new": False}}},
        )
        return {"document_id": doc_id, "is_archived": False, "blockchain_block": block}


@app.delete("/api/documents/{doc_id}/versions/{version_number}")
def delete_document_version(
    doc_id: int,
    version_number: int,
    user: Dict[str, Any] = Depends(require_permission("delete_permanent")),
) -> Dict[str, Any]:
    """Admin-only permanent deletion of a specific file version."""
    with db_session() as conn:
        ver = conn.execute(
            "SELECT * FROM document_versions WHERE document_id = ? AND version_number = ?",
            (doc_id, version_number),
        ).fetchone()
        if not ver:
            raise HTTPException(status_code=404, detail="Version not found")
        count = conn.execute(
            "SELECT COUNT(*) AS c FROM document_versions WHERE document_id = ?", (doc_id,)
        ).fetchone()["c"]
        if count <= 1:
            raise HTTPException(
                status_code=400,
                detail="Cannot delete the only version. Delete the entire document instead.",
            )

        p = Path(ver["stored_path"])
        if p.exists():
            p.unlink(missing_ok=True)
        conn.execute("DELETE FROM document_versions WHERE id = ?", (ver["id"],))

        latest = conn.execute(
            "SELECT * FROM document_versions WHERE document_id = ? ORDER BY version_number DESC LIMIT 1",
            (doc_id,),
        ).fetchone()
        if latest:
            conn.execute(
                "UPDATE documents SET current_version = ?, file_hash = ?, ocr_text = ?, updated_at = ? WHERE id = ?",
                (
                    latest["version_number"],
                    latest["file_hash"],
                    latest["ocr_text"],
                    datetime.now(timezone.utc).isoformat(),
                    doc_id,
                ),
            )
            sync_fts_record(conn, doc_id)

        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="VERSION_DELETED",
            document_id=doc_id,
            payload={
                "deleted_version": f"v{version_number}",
                "deleted_filename": ver["original_filename"],
                "deleted_file_hash": ver["file_hash"],
            },
        )
        return {"deleted": True, "version_number": version_number, "blockchain_block": block}


@app.delete("/api/documents/{doc_id}")
def permanently_delete_document(
    doc_id: int,
    user: Dict[str, Any] = Depends(require_permission("delete_permanent")),
) -> Dict[str, Any]:
    """Admin-only permanent deletion leaving an immutable DOCUMENT_DELETED block."""
    with db_session() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        versions = conn.execute(
            "SELECT stored_path FROM document_versions WHERE document_id = ?", (doc_id,)
        ).fetchall()
        for v in versions:
            Path(v["stored_path"]).unlink(missing_ok=True)

        conn.execute("DELETE FROM documents_fts WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

        block = append_block(
            conn,
            actor_username=user["username"],
            actor_role=user["role"],
            action="DOCUMENT_DELETED",
            document_id=doc_id,
            payload={
                "deleted_title": doc["title"],
                "deleted_filename": doc["original_filename"],
                "deleted_category": doc["category_label"],
                "last_file_hash": doc["file_hash"],
            },
        )
        return {"deleted": True, "document_id": doc_id, "blockchain_block": block}


# -----------------------------------------------------------------------------
# Blockchain Audit Ledger & Integrity Verification Endpoints
# -----------------------------------------------------------------------------
@app.get("/api/audit/blocks")
def get_blockchain_audit(
    document_id: Optional[int] = Query(default=None),
    limit: int = Query(default=200, le=1000),
    user: Dict[str, Any] = Depends(require_permission("view_audit")),
) -> Dict[str, Any]:
    with db_session() as conn:
        blocks = list_blocks(conn, document_id=document_id, limit=limit)
        verification = verify_chain(conn)
        return {"verification": verification, "count": len(blocks), "blocks": blocks}


@app.get("/api/audit/verify")
def verify_blockchain_integrity(
    user: Dict[str, Any] = Depends(require_permission("verify_chain")),
) -> Dict[str, Any]:
    with db_session() as conn:
        return verify_chain(conn)


@app.get("/api/audit/export/csv")
def export_blockchain_csv(
    user: Dict[str, Any] = Depends(require_permission("view_audit")),
) -> Response:
    with db_session() as conn:
        blocks = list_blocks(conn, limit=5000)
    csv_data = export_audit_csv(blocks)
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="smartdoc_blockchain_audit.csv"'},
    )


# -----------------------------------------------------------------------------
# Serve Frontend Single-Page Application
# -----------------------------------------------------------------------------
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return HTMLResponse(content=index_file.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>SmartDocChain API Running</h1>")
