# SmartDocChain

SmartDocChain helps university staff find scanned records without opening each file. It extracts text offline with OCR, classifies documents by type and records changes in a hash-linked audit log.

## Run locally

Start at the repository root with a Python virtual environment active.

```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

## Try the demo

Sign in as staff to upload a sample document. Search for a phrase from the scan, then switch to the viewer account to compare permissions. Use synthetic records and keep the default accounts local.

| Role | Username | Password | Access Scope |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin` | `admin123` | Full access + permanent delete + blockchain verification |
| **Faculty** | `faculty` | `faculty123` | Upload, edit, versions, archive, audit view |
| **Staff** | `staff` | `staff123` | Upload, edit, versions, archive, audit view |
| **Viewer** | `viewer` | `viewer123` | Read-only archive + CSV export |
| **Student** | `student` | `student123` | Roll `SYN-BT-001` — only own Internship/Scholarship/Project/MBA docs; UFM, Faculty, Dept, & Audit strictly blocked |

## Train the classifier (optional)

Run the following commands from the repository root in a second terminal with the same environment active. Replace the ZIP path with your dataset path.

```bash
python3 backend/scripts/train_classifier.py --zip /path/to/dataset.zip --per-class 4
```

## Run the demo tests

```bash
python3 -m unittest backend/tests/test_must_pass_demo.py
```

