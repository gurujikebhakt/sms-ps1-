"""
===============================================================================
PARTITION 4: AUTHENTICATION, RBAC GUARDRAILS & STUDENT PRIVACY ISOLATION
===============================================================================
Professional Description:
    This module provides stateless HMAC-SHA256 bearer token authentication,
    PBKDF2-SHA256 salted password hashing, default institutional demo account
    provisioning, and fine-grained authorization checks across all 5 roles
    (Admin, Faculty, Staff, Viewer, Student).

    Student Privacy Enforcement:
      When the authenticated actor holds the `Student` role, `can_view_document`
      enforces a strict allowlist:
        1. Document must belong to the `Students` group.
        2. Document must NOT be confidential (blocks UFM / Disciplinary cases).
        3. Document category must be in `STUDENT_ALLOWED_CATEGORIES`
           (Internship, Scholarship, BTech Project, MBA Record).
        4. If the Student account is bound to a `roll_no`, the document's
           `roll_no` must match (case-insensitively).
      All Faculty, Department, UFM, and Blockchain Audit endpoints are denied
      with HTTP 403 Forbidden for Student accounts.
===============================================================================
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, Header, Query

from .config import ROLE_PERMISSIONS, SECRET_KEY, STUDENT_ALLOWED_CATEGORIES, TOKEN_TTL_SECONDS
from .database import db_session


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt_bytes = salt or os.urandom(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 120_000)
    return f"{salt_bytes.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, hash_hex = stored_hash.split("$", 1)
        recomputed = hash_password(password, bytes.fromhex(salt_hex))
        return hmac.compare_digest(recomputed, stored_hash)
    except Exception:
        return False


def create_access_token(user: Dict[str, Any]) -> str:
    payload = {
        "sub": user["username"],
        "role": user["role"],
        "full_name": user["full_name"],
        "roll_no": user.get("roll_no"),
        "exp": int(time.time()) + TOKEN_TTL_SECONDS,
    }
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("ascii")
    sig = hmac.new(SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def decode_access_token(token: str) -> Dict[str, Any]:
    try:
        payload_b64, sig = token.split(".", 1)
        expected_sig = hmac.new(
            SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Invalid token signature")
        payload = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))
        if payload.get("exp", 0) < int(time.time()):
            raise ValueError("Token expired")
        return payload
    except Exception as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}")


def seed_default_users(conn: sqlite3.Connection) -> None:
    """Provision the 5 role accounts for immediate demo and testing."""
    defaults = [
        ("admin", "Dr. Aarav Sharma (Admin)", "admin123", "Admin", None, "Administration"),
        ("faculty", "Prof. Nidra Vaidya", "faculty123", "Faculty", None, "Mechanical Engineering"),
        ("staff", "Rohan Verma (Dept. Staff)", "staff123", "Staff", None, "Mechanical Engineering"),
        ("viewer", "Audit Reviewer", "viewer123", "Viewer", None, "Quality Assurance"),
        ("student", "Mekhala Samra", "student123", "Student", "SYN-BT-001", "Mechanical Engineering"),
    ]
    now = datetime.now(timezone.utc).isoformat()
    for username, full_name, pwd, role, roll_no, dept in defaults:
        exists = conn.execute("SELECT id FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, roll_no, department, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (username, full_name, hash_password(pwd), role, roll_no, dept, now),
            )


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    token: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    raw_token = None
    if authorization and authorization.lower().startswith("bearer "):
        raw_token = authorization.split(" ", 1)[1].strip()
    elif token:
        raw_token = token.strip()
    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication required")

    claims = decode_access_token(raw_token)
    with db_session() as conn:
        row = conn.execute(
            "SELECT id, username, full_name, role, roll_no, department FROM users WHERE username = ?",
            (claims["sub"],),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=401, detail="User account no longer exists")
        return dict(row)


def require_permission(permission: str):
    def _checker(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        allowed = ROLE_PERMISSIONS.get(user["role"], set())
        if permission not in allowed:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user['role']}' does not have permission '{permission}'.",
            )
        return user

    return _checker


def can_view_document(user: Dict[str, Any], doc: Dict[str, Any]) -> bool:
    """Enforce strict Student privacy isolation on individual document access."""
    role = user["role"]
    if role != "Student":
        return True

    # Student strict allowlist:
    if doc.get("is_confidential"):
        return False
    if doc.get("doc_group") != "Students":
        return False
    if doc.get("category_id") not in STUDENT_ALLOWED_CATEGORIES:
        return False

    user_roll = (user.get("roll_no") or "").strip().upper()
    doc_roll = (doc.get("roll_no") or "").strip().upper()
    if user_roll:
        return doc_roll == user_roll
    return True
