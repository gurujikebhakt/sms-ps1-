"""
===============================================================================
PARTITION 1: APPLICATION CONFIGURATION, TAXONOMY & RBAC POLICY MATRIX
===============================================================================
Professional Description:
    This module centralizes all system-wide constants, storage paths, document
    classification taxonomy, and Role-Based Access Control (RBAC) policies.
    It defines the 3 institutional groups (Faculty, Department, Students) and
    15 granular academic document categories aligned with the university archive
    dataset, explicitly marking confidential categories (e.g., Examination
    Disciplinary / UFM) so privacy guardrails are enforced consistently across
    API routes, search indexing, and UI rendering.
===============================================================================
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Set

# -----------------------------------------------------------------------------
# Directory & Storage Paths
# -----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
STORAGE_DIR = Path(os.environ.get("SDMS_STORAGE_DIR", BASE_DIR / "storage"))
UPLOAD_DIR = STORAGE_DIR / "uploads"
DB_PATH = Path(os.environ.get("SDMS_DB_PATH", STORAGE_DIR / "smartdoc.db"))
MODEL_PATH = Path(os.environ.get("SDMS_MODEL_PATH", BASE_DIR / "models" / "classifier.json"))
FRONTEND_DIR = BASE_DIR.parent / "frontend"

STORAGE_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Security & Authentication Settings
# -----------------------------------------------------------------------------
SECRET_KEY = os.environ.get("SDMS_SECRET_KEY", "smartdoc-chain-dev-secret-change-in-prod-2026")
TOKEN_TTL_SECONDS = 60 * 60 * 12  # 12 hours

# -----------------------------------------------------------------------------
# Supported File Formats & OCR Confidence Threshold
# -----------------------------------------------------------------------------
ALLOWED_EXTENSIONS: Set[str] = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp"}
LOW_CONFIDENCE_THRESHOLD: float = 0.65

# -----------------------------------------------------------------------------
# Institutional Document Taxonomy (3 Groups, 15 Categories)
# -----------------------------------------------------------------------------
CATEGORY_CATALOG: Dict[str, Dict[str, str]] = {
    # Faculty Group
    "journal_publication": {
        "label": "Journal Publication",
        "group": "Faculty",
        "dataset_suffix": "01",
        "confidential": "no",
    },
    "conference_publication": {
        "label": "Conference Publication",
        "group": "Faculty",
        "dataset_suffix": "02",
        "confidential": "no",
    },
    "patent_disclosure": {
        "label": "Patent Disclosure",
        "group": "Faculty",
        "dataset_suffix": "03",
        "confidential": "no",
    },
    "research_proposal": {
        "label": "Research Project Proposal",
        "group": "Faculty",
        "dataset_suffix": "04",
        "confidential": "no",
    },
    "grant_utilization": {
        "label": "Faculty Grant Utilization",
        "group": "Faculty",
        "dataset_suffix": "05",
        "confidential": "no",
    },
    "supervision_register": {
        "label": "Professor Supervision Register",
        "group": "Faculty",
        "dataset_suffix": "06",
        "confidential": "no",
    },
    "phd_progress": {
        "label": "PhD Research Progress",
        "group": "Faculty",
        "dataset_suffix": "07",
        "confidential": "no",
    },
    # Department Group
    "recurring_grant": {
        "label": "Recurring Grant Allocation",
        "group": "Department",
        "dataset_suffix": "09",
        "confidential": "no",
    },
    "capital_grant": {
        "label": "Non-Recurring Capital Grant",
        "group": "Department",
        "dataset_suffix": "10",
        "confidential": "no",
    },
    "official_correspondence": {
        "label": "Official Correspondence & Circulars",
        "group": "Department",
        "dataset_suffix": "11",
        "confidential": "no",
    },
    # Students Group
    "mba_academic_record": {
        "label": "MBA Semester & Work Record",
        "group": "Students",
        "dataset_suffix": "08",
        "confidential": "no",
    },
    "industrial_internship": {
        "label": "Industrial Internship Certificate",
        "group": "Students",
        "dataset_suffix": "12",
        "confidential": "no",
    },
    "scholarship_award": {
        "label": "Scholarship Award Record",
        "group": "Students",
        "dataset_suffix": "13",
        "confidential": "no",
    },
    "btech_project": {
        "label": "BTech Final Project Report",
        "group": "Students",
        "dataset_suffix": "14",
        "confidential": "no",
    },
    "ufm_disciplinary": {
        "label": "Examination Disciplinary (UFM) Case",
        "group": "Students",
        "dataset_suffix": "15",
        "confidential": "yes",
    },
}

SUFFIX_TO_CATEGORY: Dict[str, str] = {
    meta["dataset_suffix"]: cat_id for cat_id, meta in CATEGORY_CATALOG.items()
}

# Categories a Student user is permitted to inspect (strictly for their own Roll No.)
STUDENT_ALLOWED_CATEGORIES: Set[str] = {
    "industrial_internship",
    "scholarship_award",
    "btech_project",
    "mba_academic_record",
}

# -----------------------------------------------------------------------------
# Role-Based Access Control (5 Roles)
# -----------------------------------------------------------------------------
ROLES: List[str] = ["Admin", "Faculty", "Staff", "Viewer", "Student"]

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "Admin": {
        "upload", "view_all", "edit_metadata", "upload_version",
        "archive", "delete_permanent", "view_audit", "export_csv", "verify_chain",
    },
    "Faculty": {
        "upload", "view_all", "edit_metadata", "upload_version",
        "archive", "view_audit", "export_csv", "verify_chain",
    },
    "Staff": {
        "upload", "view_all", "edit_metadata", "upload_version",
        "archive", "view_audit", "export_csv", "verify_chain",
    },
    "Viewer": {
        "view_all", "export_csv",
    },
    "Student": {
        "view_student_own",
    },
}
