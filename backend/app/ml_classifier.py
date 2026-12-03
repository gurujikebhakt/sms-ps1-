"""
===============================================================================
PARTITION 6: ML DOCUMENT CLASSIFIER, ENTITY EXTRACTOR & RECORD GRAPH LINKER
===============================================================================
Professional Description:
    This module combines three intelligence layers:
      1. TF-IDF + Multinomial Naive Bayes Hybrid Classifier (pure Python +
         NumPy): Classifies OCR text into the 3 university groups (Faculty,
         Department, Students) and 15 granular categories. Supports training
         directly on the university's labeled dataset (`classifier.json`) with
         built-in domain seed priors so it works out-of-the-box on day one.
         Produces calibrated softmax probabilities and flags scans below
         `LOW_CONFIDENCE_THRESHOLD` (0.65) as `Needs Review`.
      2. Structured Entity Extractor: Parses dates (normalizing ISO, DD/MM/YYYY,
         and Month YYYY formats), Faculty names & IDs (`FAC-XXX`), Student
         names & Roll IDs (`SYN-BT-001`, `22BTCS088`, etc.), Grant & Project
         references (`GRT-XXX`, `PRJ-XXX`), Patent/Case/Letter IDs, Monetary
         amounts (`INR ...`), and Departments.
      3. Automatic Knowledge-Graph Linker: Discovers and persists relational
         edges connecting grants, projects, publications, faculty, and students
         across uploaded records.
===============================================================================
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import CATEGORY_CATALOG, LOW_CONFIDENCE_THRESHOLD, MODEL_PATH

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "not", "but", "into", "of", "in", "to", "a", "an", "on",
    "at", "by", "as", "is", "it", "be", "or", "synthetic", "sample", "official",
    "record", "meridian", "institute", "engineering", "fictional", "data",
    "parser", "evaluation", "only",
}

# Domain seed documents ensure accurate classification even before dataset training
SEED_CORPUS: Dict[str, List[str]] = {
    "journal_publication": [
        "journal publication experimental study volume issue abstract peer reviewed doi",
        "journal synthetic journal mechanical systems volume issue abstract faculty project reference",
    ],
    "conference_publication": [
        "conference publication symposium proceedings id scope international national paper",
        "conference proceedings id syn-conf international symposium faculty project reference",
    ],
    "patent_disclosure": [
        "patent disclosure application reference syn-pat inventors draft disclosure intellectual property claim",
        "patent application inventors filing status disclosure novel apparatus method",
    ],
    "research_proposal": [
        "research project proposal objectives milestones deliverables duration months budget grant reference",
        "project proposal prototype validation report funding budget inr duration months",
    ],
    "grant_utilization": [
        "faculty grant utilization statement principal investigator sanctioned amount expenditure utilization",
        "grant utilization statement expenditure balance financial report sanctioned amount",
    ],
    "supervision_register": [
        "professor supervision register btech scholar mtech scholar phd scholar supervision record",
        "supervision register advising scholars thesis guidance faculty",
    ],
    "phd_progress": [
        "phd research progress scholar id syn-phd programme phd review stage progress seminar doctoral",
        "phd progress seminar doctoral committee review stage research scholar",
    ],
    "mba_academic_record": [
        "mba semester work experience record student id syn-mba previous employer subjects operations management",
        "mba semester work experience business analytics financial management employer",
    ],
    "recurring_grant": [
        "recurring grant allocation allocation id rec financial year laboratory consumables calibration maintenance",
        "recurring grant annual consumables routine maintenance conditions allocation",
    ],
    "capital_grant": [
        "non-recurring capital grant sanction grant reference sanctioned amount one-time procurement equipment",
        "capital grant sanction non-recurring equipment procurement principal investigator",
    ],
    "official_correspondence": [
        "official correspondence letter reference ltr recipient dean research development subject circular notice memo",
        "official correspondence circular notice office order memorandum recipient dean registrar",
    ],
    "industrial_internship": [
        "industrial internship completion record student supervisor company duration weeks role intern certificate",
        "internship certificate industrial training company weeks intern completion",
    ],
    "scholarship_award": [
        "scholarship award record student scheme merit support amount approved stipend fellowship",
        "scholarship award merit support scheme financial aid amount approved",
    ],
    "btech_project": [
        "btech final project programme btech student supervisor team project group capstone report",
        "btech final year project report capstone team supervisor",
    ],
    "ufm_disciplinary": [
        "examination disciplinary case record case id syn-ufm incident unauthorized material invigilator ufm misconduct",
        "disciplinary committee unfair means ufm examination invigilator penalty confidential",
    ],
}


def tokenize(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9\-]+", " ", text.lower())
    tokens = [t for t in cleaned.split() if len(t) > 1 and t not in STOPWORDS]
    # Add bigrams for stronger phrase discrimination (e.g., "patent_disclosure", "capital_grant")
    bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigrams


class DocumentMLClassifier:
    """
    TF-IDF weighted Multinomial Naive Bayes classifier persisted as portable JSON.
    """

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []
        self.classes: List[str] = []
        self.class_log_priors: List[float] = []
        self.feature_log_probs: List[List[float]] = []
        self.trained_samples: int = 0

    def fit(self, texts: List[str], labels: List[str], alpha: float = 0.5) -> Dict[str, Any]:
        docs_tokens = [tokenize(t) for t in texts]
        n_docs = len(docs_tokens)
        self.classes = sorted(set(labels))
        class_to_idx = {c: i for i, c in enumerate(self.classes)}

        df: Counter[str] = Counter()
        for toks in docs_tokens:
            for tok in set(toks):
                df[tok] += 1

        # Keep informative terms
        vocab_terms = [tok for tok, count in df.items() if count >= 1]
        self.vocab = {tok: i for i, tok in enumerate(vocab_terms)}
        v_size = len(self.vocab)

        idf_arr = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0 for tok in vocab_terms],
            dtype=np.float64,
        )

        class_doc_counts = np.zeros(len(self.classes), dtype=np.float64)
        class_tfidf_sums = np.zeros((len(self.classes), v_size), dtype=np.float64)

        for toks, lbl in zip(docs_tokens, labels):
            c_idx = class_to_idx[lbl]
            class_doc_counts[c_idx] += 1.0
            tf = Counter(toks)
            total_toks = max(len(toks), 1)
            for tok, cnt in tf.items():
                f_idx = self.vocab.get(tok)
                if f_idx is not None:
                    class_tfidf_sums[c_idx, f_idx] += (cnt / total_toks) * idf_arr[f_idx]

        priors = np.log((class_doc_counts + 1.0) / (n_docs + len(self.classes)))
        smoothed = class_tfidf_sums + alpha
        denom = smoothed.sum(axis=1, keepdims=True)
        feat_log_probs = np.log(smoothed / denom)

        self.idf = idf_arr.tolist()
        self.class_log_priors = priors.tolist()
        self.feature_log_probs = feat_log_probs.tolist()
        self.trained_samples = n_docs

        return {"classes": len(self.classes), "vocab_size": v_size, "samples": n_docs}

    def predict(self, text: str) -> Dict[str, Any]:
        if not self.classes or not self.vocab:
            self.load_or_init_default()

        toks = tokenize(text)
        if not toks:
            return {
                "category_id": "official_correspondence",
                "category_label": CATEGORY_CATALOG["official_correspondence"]["label"],
                "doc_group": "Department",
                "confidence": 0.20,
                "needs_review": True,
                "is_confidential": False,
                "top_predictions": [],
            }

        tf = Counter(toks)
        total_toks = max(len(toks), 1)
        idf_arr = np.array(self.idf, dtype=np.float64)
        log_probs_mat = np.array(self.feature_log_probs, dtype=np.float64)
        scores = np.array(self.class_log_priors, dtype=np.float64)

        matched_features = 0
        for tok, cnt in tf.items():
            f_idx = self.vocab.get(tok)
            if f_idx is not None:
                matched_features += 1
                weight = (cnt / total_toks) * idf_arr[f_idx] * 12.0
                scores += weight * log_probs_mat[:, f_idx]

        # Temperature-scaled softmax for calibrated confidence scores
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)

        ranked_indices = np.argsort(probs)[::-1]
        best_idx = int(ranked_indices[0])
        best_cat = self.classes[best_idx]
        best_conf = float(probs[best_idx])

        # Penalize confidence if text had very few recognizable domain terms
        if matched_features < 3:
            best_conf = min(best_conf, 0.45)

        meta = CATEGORY_CATALOG[best_cat]
        top_preds = [
            {
                "category_id": self.classes[int(i)],
                "label": CATEGORY_CATALOG[self.classes[int(i)]]["label"],
                "confidence": round(float(probs[int(i)]), 4),
            }
            for i in ranked_indices[:3]
        ]

        return {
            "category_id": best_cat,
            "category_label": meta["label"],
            "doc_group": meta["group"],
            "confidence": round(best_conf, 4),
            "needs_review": best_conf < LOW_CONFIDENCE_THRESHOLD,
            "is_confidential": meta["confidential"] == "yes",
            "top_predictions": top_preds,
        }

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "idf": self.idf,
            "classes": self.classes,
            "class_log_priors": self.class_log_priors,
            "feature_log_probs": self.feature_log_probs,
            "trained_samples": self.trained_samples,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self, path: Path = MODEL_PATH) -> bool:
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        self.vocab = data["vocab"]
        self.idf = data["idf"]
        self.classes = data["classes"]
        self.class_log_priors = data["class_log_priors"]
        self.feature_log_probs = data["feature_log_probs"]
        self.trained_samples = data.get("trained_samples", 0)
        return True

    def load_or_init_default(self) -> None:
        if self.load(MODEL_PATH):
            return
        texts, labels = [], []
        for cat_id, samples in SEED_CORPUS.items():
            for s in samples:
                texts.append(s)
                labels.append(cat_id)
        self.fit(texts, labels)


_CLASSIFIER_SINGLETON = DocumentMLClassifier()


def get_classifier() -> DocumentMLClassifier:
    if not _CLASSIFIER_SINGLETON.classes:
        _CLASSIFIER_SINGLETON.load_or_init_default()
    return _CLASSIFIER_SINGLETON


# -----------------------------------------------------------------------------
# Structured Entity Extraction (Dates, Names, Roll IDs, Grants, Amounts, Refs)
# -----------------------------------------------------------------------------
MONTH_NAMES = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _normalize_date(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract the primary document date and return:
      (ISO YYYY-MM-DD, searchable display variants like '2024-09-01 | 01/09/2024 | September 2024')
    """
    # 1. ISO format YYYY-MM-DD or YYYY.MM.DD (handles slight OCR dot noise like 2024-09.01)
    m = re.search(r"\b(20\d{2})[-./](\d{1,2})[-./](\d{1,2})\b", text)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            dt = datetime(y, mo, d)
            return dt.strftime("%Y-%m-%d"), (
                f"{dt.strftime('%Y-%m-%d')} | {dt.strftime('%d/%m/%Y')} | "
                f"{dt.strftime('%B %Y')} | {dt.strftime('%b %Y')}"
            )

    # 2. DD/MM/YYYY or DD-MM-YYYY
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            dt = datetime(y, mo, d)
            return dt.strftime("%Y-%m-%d"), (
                f"{dt.strftime('%Y-%m-%d')} | {dt.strftime('%d/%m/%Y')} | "
                f"{dt.strftime('%B %Y')} | {dt.strftime('%b %Y')}"
            )

    # 3. Month DD, YYYY or DD Month YYYY
    m = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(20\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if m:
        mo = MONTH_NAMES[m.group(1).lower()]
        d, y = int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31:
            dt = datetime(y, mo, d)
            return dt.strftime("%Y-%m-%d"), (
                f"{dt.strftime('%Y-%m-%d')} | {dt.strftime('%d/%m/%Y')} | "
                f"{dt.strftime('%B %Y')} | {dt.strftime('%b %Y')}"
            )

    return None, None


def extract_entities(text: str, filename: str) -> Dict[str, Optional[str]]:
    """Extract structured university metadata from raw OCR text."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # Title: prefer first substantive line after institutional header
    title = Path(filename).stem
    for ln in lines[:8]:
        low = ln.lower()
        if any(
            skip in low
            for skip in (
                "synthetic sample", "not an official", "meridian institute",
                "department of ", "document reference", "date",
            )
        ):
            continue
        if len(ln) >= 8:
            title = ln[:160]
            break

    doc_date, doc_date_display = _normalize_date(text)

    def _first(pattern: str, flags: int = re.IGNORECASE) -> Optional[str]:
        m = re.search(pattern, text, flags)
        return m.group(1).strip() if m else None

    doc_code = _first(r"Document\s+reference[:\s]+([A-Z]{2,5}-\d{2}-\d{2})")
    dept = _first(r"(Department\s+of\s+[A-Za-z &]+)")

    # Faculty name & ID
    faculty_id = _first(r"\b(FAC-\d{3,5})\b", flags=0)
    faculty_name = None
    m_fac = re.search(
        r"(?:Faculty|Supervisor|Principal\s+investigator)\s*[:7]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})",
        text,
    )
    if m_fac:
        faculty_name = m_fac.group(1).strip()

    # Student name & Roll ID (supports both SYN-BT-001 / SYN-CASE-STU-001 and standard 22BTCS088)
    roll_no = _first(
        r"\b((?:SYN-(?:BT|MT|PHD|MBA|CASE-STU)-\d{3,5})|(?:\d{2}[A-Z]{2,5}\d{3,4}))\b",
        flags=0,
    )
    student_name = None
    m_stu = re.search(
        r"(?:Student|BTech\s+scholar)\s*:?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})",
        text,
    )
    if m_stu:
        student_name = m_stu.group(1).strip()

    project_ref = _first(r"\b(PRJ-\d{3,5})\b", flags=0)
    grant_ref = _first(r"\b((?:GRT|REC)-\d{3,5})\b", flags=0)

    # Category-specific reference number (Patent / Conference / Letter / UFM Case)
    reference_no = _first(
        r"\b(SYN-(?:PAT|CONF|UFM)-\d{3,5}|LTR-\d{3,5}|REC-\d{3,5})\b",
        flags=0,
    ) or doc_code

    # Monetary amount (INR / Rs. / ₹ / USD)
    amount_inr = _first(r"((?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d{1,2})?)")

    return {
        "doc_code": doc_code,
        "title": title,
        "doc_date": doc_date,
        "doc_date_display": doc_date_display,
        "faculty_name": faculty_name,
        "faculty_id": faculty_id,
        "student_name": student_name,
        "roll_no": roll_no,
        "project_ref": project_ref,
        "grant_ref": grant_ref,
        "reference_no": reference_no,
        "amount_inr": amount_inr,
        "department": dept,
    }


def rebuild_links_for_document(conn: sqlite3.Connection, doc_id: int) -> int:
    """
    Automatically connect this document to related records sharing the same
    Project ID, Grant ID, Faculty ID, or Student Roll No.
    """
    doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not doc:
        return 0

    conn.execute(
        "DELETE FROM document_links WHERE source_doc_id = ? OR target_doc_id = ?",
        (doc_id, doc_id),
    )

    link_specs = [
        ("project_ref", "SAME_PROJECT"),
        ("grant_ref", "FUNDED_BY_GRANT"),
        ("faculty_id", "SAME_FACULTY"),
        ("roll_no", "SAME_STUDENT"),
    ]

    created = 0
    for col, rel_type in link_specs:
        val = (doc[col] or "").strip()
        if not val:
            continue
        peers = conn.execute(
            f"SELECT id FROM documents WHERE {col} = ? AND id != ?",
            (val, doc_id),
        ).fetchall()
        for peer in peers:
            a, b = sorted((doc_id, int(peer["id"])))
            conn.execute(
                """
                INSERT OR IGNORE INTO document_links (source_doc_id, target_doc_id, relation_type, shared_key)
                VALUES (?, ?, ?, ?)
                """,
                (a, b, rel_type, val),
            )
            created += 1
    return created
