"""
===============================================================================
PARTITION 12: DATASET OCR TRAINING & EVALUATION PIPELINE (ML CLASSIFIER)
===============================================================================
Professional Description:
    This standalone training utility extracts a stratified sample across all
    15 university document subtypes (`DOC-XX-01` .. `DOC-XX-15`) from the
    provided dataset archive, runs the offline OCR pipeline, trains the
    TF-IDF + Multinomial Naive Bayes classifier, evaluates held-out accuracy,
    and serializes the trained weights to `backend/models/classifier.json`.
===============================================================================
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import MODEL_PATH, SUFFIX_TO_CATEGORY
from app.ml_classifier import DocumentMLClassifier
from app.ocr_engine import extract_text_from_bytes


def train_from_zip(zip_path: Path, samples_per_class: int = 4) -> None:
    grouped: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            m = re.search(r"DOC-\d+-(\d{2})\.pdf$", name)
            if m and m.group(1) in SUFFIX_TO_CATEGORY:
                grouped[SUFFIX_TO_CATEGORY[m.group(1)]].append(name)

        train_texts, train_labels = [], []
        test_texts, test_labels = [], []

        for cat_id, files in sorted(grouped.items()):
            chosen = files[:samples_per_class]
            for idx, fname in enumerate(chosen):
                ocr = extract_text_from_bytes(zf.read(fname), Path(fname).name)
                if idx == len(chosen) - 1 and len(chosen) >= 2:
                    test_texts.append(ocr.text)
                    test_labels.append(cat_id)
                else:
                    train_texts.append(ocr.text)
                    train_labels.append(cat_id)

    clf = DocumentMLClassifier()
    stats = clf.fit(train_texts, train_labels)
    clf.save(MODEL_PATH)

    correct = 0
    for txt, truth in zip(test_texts, test_labels):
        pred = clf.predict(txt)
        if pred["category_id"] == truth:
            correct += 1
        else:
            print(f"  [MISS] truth={truth}, pred={pred['category_id']} ({pred['confidence']})")

    acc = (correct / len(test_labels) * 100.0) if test_labels else 100.0
    print(f"Trained classifier saved to {MODEL_PATH}")
    print(f"Stats: {stats}")
    print(f"Held-out evaluation: {correct}/{len(test_labels)} ({acc:.1f}% accuracy)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SmartDocChain ML classifier from dataset zip.")
    parser.add_argument("--zip", required=True, type=Path, help="Path to dataset zip file")
    parser.add_argument("--per-class", type=int, default=4, help="Documents per category to OCR (train+test)")
    args = parser.parse_args()
    train_from_zip(args.zip, samples_per_class=args.per_class)
