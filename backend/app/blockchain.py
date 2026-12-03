"""
===============================================================================
PARTITION 3: IMMUTABLE BLOCKCHAIN AUDIT LEDGER (SHA-256 HASH CHAIN)
===============================================================================
Professional Description:
    This module implements a lightweight, tamper-evident permissioned
    blockchain inside the document management system to guarantee an immutable
    audit trail. Every state transition—upload, OCR run, metadata edit (with
    exact `old -> new` field diffs), version upload, archive/restore, and
    permanent deletion—is sealed into a new block linked to the previous
    block's SHA-256 digest with a deterministic Proof-of-Integrity nonce.

    Security Guarantees:
      - Tamper Evidence: Modifying any historical row, timestamp, actor, or
        field diff invalidates that block's hash and breaks the cryptographic
        link to every subsequent block.
      - Deletion Accountability: Even when an Admin permanently deletes a
        document, the `DOCUMENT_DELETED` block persists forever on the chain
        with the deleted file's SHA-256 hash and metadata snapshot.
      - Independent Verification: `verify_chain()` recomputes every block from
        Genesis (Block #0) to tip and pinpoints the exact compromised block.
===============================================================================
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

POW_PREFIX = "00"  # Lightweight 2-hex-zero integrity seal (fast for web requests)


def _canonical_block_string(
    block_index: int,
    timestamp: str,
    actor_username: str,
    actor_role: str,
    action: str,
    document_id: Optional[int],
    payload_json: str,
    previous_hash: str,
    nonce: int,
) -> str:
    return json.dumps(
        {
            "block_index": block_index,
            "timestamp": timestamp,
            "actor_username": actor_username,
            "actor_role": actor_role,
            "action": action,
            "document_id": document_id,
            "payload_json": payload_json,
            "previous_hash": previous_hash,
            "nonce": nonce,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def compute_block_hash(
    block_index: int,
    timestamp: str,
    actor_username: str,
    actor_role: str,
    action: str,
    document_id: Optional[int],
    payload_json: str,
    previous_hash: str,
    nonce: int,
) -> str:
    raw = _canonical_block_string(
        block_index,
        timestamp,
        actor_username,
        actor_role,
        action,
        document_id,
        payload_json,
        previous_hash,
        nonce,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _mine_nonce(
    block_index: int,
    timestamp: str,
    actor_username: str,
    actor_role: str,
    action: str,
    document_id: Optional[int],
    payload_json: str,
    previous_hash: str,
) -> tuple[int, str]:
    nonce = 0
    while True:
        digest = compute_block_hash(
            block_index,
            timestamp,
            actor_username,
            actor_role,
            action,
            document_id,
            payload_json,
            previous_hash,
            nonce,
        )
        if digest.startswith(POW_PREFIX):
            return nonce, digest
        nonce += 1


def ensure_genesis_block(conn: sqlite3.Connection) -> None:
    """Create Block #0 (Genesis) if the blockchain ledger is empty."""
    existing = conn.execute("SELECT COUNT(*) AS c FROM blockchain_blocks").fetchone()["c"]
    if existing > 0:
        return
    timestamp = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(
        {"message": "SmartDocChain Genesis Block - University Archive Ledger Initialized"},
        sort_keys=True,
    )
    previous_hash = "0" * 64
    nonce, block_hash = _mine_nonce(
        0, timestamp, "system", "System", "GENESIS", None, payload_json, previous_hash
    )
    conn.execute(
        """
        INSERT INTO blockchain_blocks (
            block_index, timestamp, actor_username, actor_role, action,
            document_id, payload_json, previous_hash, nonce, block_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (0, timestamp, "system", "System", "GENESIS", None, payload_json, previous_hash, nonce, block_hash),
    )


def append_block(
    conn: sqlite3.Connection,
    actor_username: str,
    actor_role: str,
    action: str,
    document_id: Optional[int],
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Seal and append a new immutable audit block onto the chain."""
    ensure_genesis_block(conn)
    last = conn.execute(
        "SELECT block_index, block_hash FROM blockchain_blocks ORDER BY block_index DESC LIMIT 1"
    ).fetchone()
    next_index = int(last["block_index"]) + 1
    previous_hash = str(last["block_hash"])
    timestamp = datetime.now(timezone.utc).isoformat()
    payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)

    nonce, block_hash = _mine_nonce(
        next_index,
        timestamp,
        actor_username,
        actor_role,
        action,
        document_id,
        payload_json,
        previous_hash,
    )
    conn.execute(
        """
        INSERT INTO blockchain_blocks (
            block_index, timestamp, actor_username, actor_role, action,
            document_id, payload_json, previous_hash, nonce, block_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            next_index,
            timestamp,
            actor_username,
            actor_role,
            action,
            document_id,
            payload_json,
            previous_hash,
            nonce,
            block_hash,
        ),
    )
    return {
        "block_index": next_index,
        "timestamp": timestamp,
        "actor_username": actor_username,
        "actor_role": actor_role,
        "action": action,
        "document_id": document_id,
        "payload": payload,
        "previous_hash": previous_hash,
        "nonce": nonce,
        "block_hash": block_hash,
    }


def verify_chain(conn: sqlite3.Connection) -> Dict[str, Any]:
    """
    Recompute every block hash from Genesis to tip and verify linkage.
    Returns a detailed audit verification report.
    """
    rows = conn.execute(
        "SELECT * FROM blockchain_blocks ORDER BY block_index ASC"
    ).fetchall()
    if not rows:
        return {"valid": True, "total_blocks": 0, "errors": []}

    errors: List[Dict[str, Any]] = []
    expected_prev = "0" * 64

    for idx, row in enumerate(rows):
        if row["block_index"] != idx:
            errors.append(
                {"block_index": row["block_index"], "reason": f"Non-sequential index (expected {idx})"}
            )
        if row["previous_hash"] != expected_prev:
            errors.append(
                {
                    "block_index": row["block_index"],
                    "reason": "Previous hash mismatch (broken chain link)",
                }
            )
        recomputed = compute_block_hash(
            row["block_index"],
            row["timestamp"],
            row["actor_username"],
            row["actor_role"],
            row["action"],
            row["document_id"],
            row["payload_json"],
            row["previous_hash"],
            row["nonce"],
        )
        if recomputed != row["block_hash"]:
            errors.append(
                {
                    "block_index": row["block_index"],
                    "reason": "Block hash mismatch (payload or metadata tampered)",
                }
            )
        elif not recomputed.startswith(POW_PREFIX):
            errors.append(
                {"block_index": row["block_index"], "reason": "Invalid Proof-of-Integrity prefix"}
            )
        expected_prev = row["block_hash"]

    return {
        "valid": len(errors) == 0,
        "total_blocks": len(rows),
        "latest_hash": rows[-1]["block_hash"],
        "errors": errors,
    }


def list_blocks(
    conn: sqlite3.Connection,
    document_id: Optional[int] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    if document_id is not None:
        rows = conn.execute(
            """
            SELECT * FROM blockchain_blocks
            WHERE document_id = ?
            ORDER BY block_index DESC
            LIMIT ?
            """,
            (document_id, limit),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM blockchain_blocks ORDER BY block_index DESC LIMIT ?",
            (limit,),
        ).fetchall()

    result = []
    for r in rows:
        item = dict(r)
        try:
            item["payload"] = json.loads(item.pop("payload_json"))
        except json.JSONDecodeError:
            item["payload"] = {}
        result.append(item)
    return result
