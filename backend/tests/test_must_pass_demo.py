"""
===============================================================================
PARTITION 13: END-TO-END MUST-PASS DEMO & BLOCKCHAIN INTEGRITY TEST SUITE
===============================================================================
Professional Description:
    Automated integration test suite verifying all 4 Must-Pass Demo Scenarios
    plus cryptographic tamper detection against live FastAPI endpoints using
    real scanned PDFs from the university dataset:
      1. Batch Scan Upload (Patent, Capital Grant, Student Internship, UFM)
         + Auto-Sorting + Entity Extraction + Duplicate Detection Warning.
      2. Flexible Date (`01/09/2024`, `September 2024`, `2024-09-01`) & Text
         Search with `<mark>` highlighted snippets + CSV Export.
      3. Student Privacy Isolation (`student` bound to `SYN-BT-001` sees
         allowed Internship while UFM, Faculty, Department, and Blockchain
         Audit endpoints are strictly hidden / return HTTP 403).
      4. Version Upload (`v2`), Inline Metadata Edit with `old -> new` field
         diffs on the Blockchain, Admin-Only Permanent Delete (leaving
         `DOCUMENT_DELETED` block), and Blockchain Tamper Detection.
===============================================================================
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

# Point storage to an isolated temp directory before importing app
TMP_DIR = Path(tempfile.mkdtemp(prefix="smartdoc_test_"))
os.environ["SDMS_STORAGE_DIR"] = str(TMP_DIR / "storage")
os.environ["SDMS_DB_PATH"] = str(TMP_DIR / "storage" / "test_smartdoc.db")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.blockchain import verify_chain
from app.database import db_session, init_db
from app.main import app


DATASET_ZIP = Path(
    os.environ.get(
        "SDMS_DATASET_ZIP",
        "/working_dir/c_b0fe92f3d9e4e7f0/user_uploaded_files/ttl=63d/user_uploaded/dataset-20261203T070331Z-1-001.zip",
    )
)


def _read_sample(member: str) -> bytes:
    with zipfile.ZipFile(DATASET_ZIP) as zf:
        return zf.read(member)


class MustPassDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()
        cls.admin_token = cls._login("admin", "admin123")
        cls.staff_token = cls._login("staff", "staff123")
        cls.student_token = cls._login("student", "student123")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    @classmethod
    def _login(cls, username: str, password: str) -> str:
        r = cls.client.post("/api/auth/login", json={"username": username, "password": password})
        assert r.status_code == 200, r.text
        return r.json()["access_token"]

    def _headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_full_must_pass_checklist(self) -> None:
        # ---------------------------------------------------------------------
        # SCENARIO 1: Batch Scan Upload (Patent, Grant, Internship, UFM)
        # ---------------------------------------------------------------------
        samples = [
            ("DOC-01-03.pdf", _read_sample("dataset/DOC-01-03.pdf")),  # Faculty Patent
            ("DOC-01-10.pdf", _read_sample("dataset/DOC-01-10.pdf")),  # Dept Capital Grant
            ("DOC-01-12.pdf", _read_sample("dataset/DOC-01-12.pdf")),  # Student Internship
            ("DOC-01-15.pdf", _read_sample("dataset/DOC-01-15.pdf")),  # Confidential UFM
        ]
        files_payload = [("files", (name, data, "application/pdf")) for name, data in samples]
        resp = self.client.post(
            "/api/documents/upload",
            files=files_payload,
            headers=self._headers(self.staff_token),
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        items = resp.json()["items"]
        self.assertEqual(len(items), 4)

        by_name = {it["document"]["original_filename"]: it["document"] for it in items}
        self.assertEqual(by_name["DOC-01-03.pdf"]["category_id"], "patent_disclosure")
        self.assertEqual(by_name["DOC-01-03.pdf"]["doc_group"], "Faculty")
        self.assertEqual(by_name["DOC-01-10.pdf"]["category_id"], "capital_grant")
        self.assertEqual(by_name["DOC-01-10.pdf"]["doc_group"], "Department")
        self.assertEqual(by_name["DOC-01-12.pdf"]["category_id"], "industrial_internship")
        self.assertEqual(by_name["DOC-01-12.pdf"]["doc_group"], "Students")
        self.assertEqual(by_name["DOC-01-12.pdf"]["roll_no"], "SYN-BT-001")
        self.assertEqual(by_name["DOC-01-15.pdf"]["category_id"], "ufm_disciplinary")
        self.assertTrue(by_name["DOC-01-15.pdf"]["is_confidential"])

        # Duplicate detection check
        dup_resp = self.client.post(
            "/api/documents/upload",
            files=[("files", ("DOC-01-03-copy.pdf", samples[0][1], "application/pdf"))],
            headers=self._headers(self.staff_token),
        )
        self.assertEqual(dup_resp.status_code, 200)
        self.assertIsNotNone(dup_resp.json()["items"][0]["duplicate_warning"])

        # ---------------------------------------------------------------------
        # SCENARIO 2: Flexible Date & Text Search + Highlighted Snippets + CSV
        # ---------------------------------------------------------------------
        for date_q in ["01/09/2024", "September 2024", "2024-09-01"]:
            sr = self.client.get(
                f"/api/documents?q={date_q}",
                headers=self._headers(self.staff_token),
            )
            self.assertEqual(sr.status_code, 200)
            self.assertGreaterEqual(sr.json()["count"], 4, f"Failed date query: {date_q}")
            self.assertIn("<mark>", sr.json()["items"][0]["snippet"])

        csv_r = self.client.get("/api/documents/export/csv", headers=self._headers(self.staff_token))
        self.assertEqual(csv_r.status_code, 200)
        self.assertIn("patent_disclosure" if False else "Patent Disclosure", csv_r.text)

        # ---------------------------------------------------------------------
        # SCENARIO 3: Student Privacy Test (Allowed Internship vs Blocked UFM/Faculty/Audit)
        # ---------------------------------------------------------------------
        stu_list = self.client.get("/api/documents", headers=self._headers(self.student_token))
        self.assertEqual(stu_list.status_code, 200)
        stu_docs = stu_list.json()["items"]
        self.assertEqual(len(stu_docs), 1)
        self.assertEqual(stu_docs[0]["category_id"], "industrial_internship")

        # Direct access to UFM, Faculty Patent, Department Grant, and Audit Logs MUST be 403
        for blocked_id in [
            by_name["DOC-01-15.pdf"]["id"],
            by_name["DOC-01-03.pdf"]["id"],
            by_name["DOC-01-10.pdf"]["id"],
        ]:
            r_block = self.client.get(
                f"/api/documents/{blocked_id}",
                headers=self._headers(self.student_token),
            )
            self.assertEqual(r_block.status_code, 403)

        r_audit_block = self.client.get("/api/audit/blocks", headers=self._headers(self.student_token))
        self.assertEqual(r_audit_block.status_code, 403)

        # ---------------------------------------------------------------------
        # SCENARIO 4: Version v2, Metadata Field Diffs, Admin-Only Delete & Tamper Check
        # ---------------------------------------------------------------------
        target_id = by_name["DOC-01-10.pdf"]["id"]

        # Upload v2
        v2_resp = self.client.post(
            f"/api/documents/{target_id}/versions",
            files={"file": ("DOC-01-10-v2.pdf", samples[1][1], "application/pdf")},
            data={"notes": "Rescanned at higher clarity"},
            headers=self._headers(self.staff_token),
        )
        self.assertEqual(v2_resp.status_code, 200)
        self.assertEqual(v2_resp.json()["new_version"], 2)

        # Inline edit metadata -> produces old -> new diffs on Blockchain
        edit_resp = self.client.patch(
            f"/api/documents/{target_id}",
            json={"amount_inr": "INR 180,000", "needs_review": False},
            headers=self._headers(self.staff_token),
        )
        self.assertEqual(edit_resp.status_code, 200)
        self.assertEqual(edit_resp.json()["diffs"]["amount_inr"]["new"], "INR 180,000")

        # Verify Staff CANNOT permanently delete (must be 403)
        del_staff = self.client.delete(
            f"/api/documents/{target_id}",
            headers=self._headers(self.staff_token),
        )
        self.assertEqual(del_staff.status_code, 403)

        # Verify Admin CAN permanently delete and leaves DOCUMENT_DELETED block
        del_admin = self.client.delete(
            f"/api/documents/{target_id}",
            headers=self._headers(self.admin_token),
        )
        self.assertEqual(del_admin.status_code, 200)
        self.assertEqual(del_admin.json()["blockchain_block"]["action"], "DOCUMENT_DELETED")

        # Verify intact blockchain
        verify_ok = self.client.get("/api/audit/verify", headers=self._headers(self.admin_token))
        self.assertEqual(verify_ok.status_code, 200)
        self.assertTrue(verify_ok.json()["valid"])

        # Simulate malicious DB tampering -> verify_chain MUST catch it
        with db_session() as conn:
            conn.execute(
                "UPDATE blockchain_blocks SET actor_username = 'hacker' WHERE block_index = 1"
            )
            tamper_report = verify_chain(conn)
            self.assertFalse(tamper_report["valid"])
            self.assertGreaterEqual(len(tamper_report["errors"]), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
