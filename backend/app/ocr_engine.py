"""
===============================================================================
PARTITION 5: MULTI-FORMAT OCR ENGINE & IMAGE PREPROCESSING PIPELINE
===============================================================================
Professional Description:
    This module handles offline text extraction for both multi-page PDFs
    (digital text layer + scanned raster fallback) and standalone image formats
    (PNG, JPG, TIFF, WEBP). Before invoking Tesseract OCR, scanned pages pass
    through an OpenCV preprocessing pipeline (grayscale conversion, adaptive
    denoising, and Otsu binarization) to improve character recognition on
    skewed or low-contrast college scans.

    Optional AI Vision OCR:
      If an administrator supplies an optional Gemini or OpenAI Vision API key
      at upload time (or via environment variable), the engine routes page
      images to the configured Vision API and gracefully falls back to offline
      Tesseract if the network or key is unavailable.
===============================================================================
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pdf2image import convert_from_bytes
from pypdf import PdfReader


@dataclass
class OCRResult:
    text: str
    page_count: int
    engine: str
    avg_ocr_confidence: float
    file_hash: str


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def preprocess_image_for_ocr(pil_img: Image.Image) -> Image.Image:
    """Apply grayscale conversion, light denoise, and Otsu thresholding."""
    rgb = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Upscale small scans for crisper OCR recognition
    h, w = gray.shape[:2]
    if w < 1200:
        scale = 1200.0 / max(w, 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.medianBlur(gray, 3)
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(thresh)


def _tesseract_page(pil_img: Image.Image) -> tuple[str, float]:
    """Run Tesseract OCR on a preprocessed PIL image and return text + confidence."""
    processed = preprocess_image_for_ocr(pil_img)
    config = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(processed, config=config)
    data = pytesseract.image_to_data(processed, config=config, output_type=pytesseract.Output.DICT)
    confs = [float(c) for c in data.get("conf", []) if str(c).strip() not in ("", "-1")]
    avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
    return text.strip(), round(avg_conf, 4)


def _try_ai_vision_ocr(images: List[Image.Image], api_key: str, provider: str = "gemini") -> Optional[str]:
    """
    Optional AI Vision OCR hook (supports Gemini Vision REST API).
    Returns extracted text if successful, or None to fall back to offline Tesseract.
    """
    if not api_key:
        return None
    try:
        import httpx

        pages_text: List[str] = []
        for idx, img in enumerate(images[:5]):  # Cap at 5 pages per vision call
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            if provider.lower() == "gemini":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={api_key}"
                )
                body = {
                    "contents": [
                        {
                            "parts": [
                                {"text": "Transcribe all text from this scanned university document verbatim."},
                                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                            ]
                        }
                    ]
                }
                resp = httpx.post(url, json=body, timeout=20.0)
                if resp.status_code == 200:
                    candidates = resp.json().get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        pages_text.append("".join(p.get("text", "") for p in parts))
        combined = "\n\n".join(t.strip() for t in pages_text if t.strip())
        return combined or None
    except Exception:
        return None


def extract_text_from_bytes(
    file_bytes: bytes,
    filename: str,
    ai_vision_key: Optional[str] = None,
    ai_provider: str = "gemini",
) -> OCRResult:
    """
    Extract text from a PDF or image file.
    1. For digital PDFs with embedded text (>60 chars), extracts directly via pypdf.
    2. For scanned PDFs or images, rasterizes and runs optional AI Vision OCR
       or offline Tesseract 5 with OpenCV preprocessing.
    """
    file_hash = compute_sha256(file_bytes)
    ext = Path(filename).suffix.lower()
    vision_key = ai_vision_key or os.environ.get("AI_VISION_API_KEY")

    if ext == ".pdf":
        # Step 1: Attempt native digital text extraction first
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            digital_pages = [(page.extract_text() or "").strip() for page in reader.pages]
            digital_text = "\n\n".join(p for p in digital_pages if p)
            if len(digital_text) >= 60:
                return OCRResult(
                    text=digital_text,
                    page_count=len(reader.pages),
                    engine="pypdf-digital",
                    avg_ocr_confidence=0.99,
                    file_hash=file_hash,
                )
        except Exception:
            pass

        # Step 2: Scanned PDF -> render pages and OCR
        images = convert_from_bytes(file_bytes, dpi=180)
        if vision_key:
            ai_text = _try_ai_vision_ocr(images, vision_key, provider=ai_provider)
            if ai_text:
                return OCRResult(
                    text=ai_text,
                    page_count=len(images),
                    engine=f"ai-vision-{ai_provider}",
                    avg_ocr_confidence=0.95,
                    file_hash=file_hash,
                )

        texts, confs = [], []
        for img in images:
            t, c = _tesseract_page(img)
            texts.append(t)
            confs.append(c)
        avg_conf = round(sum(confs) / max(len(confs), 1), 4)
        return OCRResult(
            text="\n\n".join(texts).strip(),
            page_count=len(images),
            engine="tesseract-local",
            avg_ocr_confidence=avg_conf,
            file_hash=file_hash,
        )

    # Image formats (PNG, JPG, TIFF, WEBP)
    img = Image.open(io.BytesIO(file_bytes))
    frames: List[Image.Image] = []
    try:
        n_frames = getattr(img, "n_frames", 1)
        for i in range(n_frames):
            img.seek(i)
            frames.append(img.copy())
    except Exception:
        frames = [img]

    if vision_key:
        ai_text = _try_ai_vision_ocr(frames, vision_key, provider=ai_provider)
        if ai_text:
            return OCRResult(
                text=ai_text,
                page_count=len(frames),
                engine=f"ai-vision-{ai_provider}",
                avg_ocr_confidence=0.95,
                file_hash=file_hash,
            )

    texts, confs = [], []
    for frame in frames:
        t, c = _tesseract_page(frame)
        texts.append(t)
        confs.append(c)
    avg_conf = round(sum(confs) / max(len(confs), 1), 4)
    return OCRResult(
        text="\n\n".join(texts).strip(),
        page_count=len(frames),
        engine="tesseract-local",
        avg_ocr_confidence=avg_conf,
        file_hash=file_hash,
    )
