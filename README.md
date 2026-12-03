# SmartDocChain — University Smart Document Management Portal

An intelligent full-stack web portal that transforms raw scanned college papers into an organized, searchable, knowledge-graph-connected, privacy-safe digital archive backed by **Offline OCR**, **ML Auto-Classification**, and a **SHA-256 Hash-Chained Blockchain Audit Ledger**.

## Quickstart (One Command)

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

### Default Demo Accounts (5 RBAC Roles)
| Role | Username | Password | Access Scope |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin` | `admin123` | Full access + permanent delete + blockchain verification |
| **Faculty** | `faculty` | `faculty123` | Upload, edit, versions, archive, audit view |
| **Staff** | `staff` | `staff123` | Upload, edit, versions, archive, audit view |
| **Viewer** | `viewer` | `viewer123` | Read-only archive + CSV export |
| **Student** | `student` | `student123` | Roll `SYN-BT-001` — only own Internship/Scholarship/Project/MBA docs; UFM, Faculty, Dept, & Audit strictly blocked |

## Train ML Classifier on Your Dataset

```bash
python3 backend/scripts/train_classifier.py --zip /path/to/dataset.zip --per-class 4
```

## Run Automated Must-Pass Demo Tests

```bash
python3 -m unittest backend/tests/test_must_pass_demo.py
```
