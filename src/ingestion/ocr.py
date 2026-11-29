"""Moteurs OCR locaux (RapidOCR ONNX et EasyOCR) pour les documents scannés."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
import numpy as np
from PIL import Image


@dataclass
class OCRResult:
    """Résultat d'une exécution OCR sur une image ou page."""

    engine: str
    text: str
    duration_s: float
    line_count: int
    mean_confidence: float


_RAPID_INSTANCE: Any = None
_EASYOCR_INSTANCE: Any = None


def get_rapidocr():
    """Initialise (en singleton) le moteur RapidOCR ONNX."""
    global _RAPID_INSTANCE
    if _RAPID_INSTANCE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_INSTANCE = RapidOCR()
    return _RAPID_INSTANCE


def get_easyocr():
    """Initialise (en singleton) le moteur EasyOCR (français + anglais, CPU)."""
    global _EASYOCR_INSTANCE
    if _EASYOCR_INSTANCE is None:
        import easyocr

        _EASYOCR_INSTANCE = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
    return _EASYOCR_INSTANCE


def render_pdf_page_to_pil(pdf_path: Path | str, page_index: int, dpi: int = 200) -> Image.Image:
    """Rastérise une page PDF en image PIL RGB à la résolution spécifiée."""
    doc = fitz.open(str(pdf_path))
    try:
        page = doc[page_index]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    finally:
        doc.close()


def run_ocr_on_image(image: Image.Image | Path | str, engine: str = "rapidocr") -> OCRResult:
    """Exécute l'OCR local choisi ('rapidocr' ou 'easyocr') sur une image."""
    if isinstance(image, (Path, str)):
        pil_img = Image.open(image).convert("RGB")
    else:
        pil_img = image.convert("RGB")

    img_array = np.array(pil_img)
    engine_norm = engine.strip().lower()
    t0 = time.perf_counter()

    if engine_norm == "rapidocr":
        ocr = get_rapidocr()
        result, _ = ocr(img_array)
        lines: list[str] = []
        confs: list[float] = []
        if result:
            for item in result:
                # item = [box, text, score]
                if len(item) >= 3 and str(item[1]).strip():
                    lines.append(str(item[1]).strip())
                    confs.append(float(item[2]))
        duration = time.perf_counter() - t0
        return OCRResult(
            engine="rapidocr",
            text="\n".join(lines),
            duration_s=duration,
            line_count=len(lines),
            mean_confidence=float(np.mean(confs)) if confs else 0.0,
        )

    if engine_norm == "easyocr":
        reader = get_easyocr()
        result = reader.readtext(img_array, detail=1, paragraph=False)
        lines = []
        confs = []
        if result:
            for item in result:
                if len(item) >= 3 and str(item[1]).strip():
                    lines.append(str(item[1]).strip())
                    confs.append(float(item[2]))
        duration = time.perf_counter() - t0
        return OCRResult(
            engine="easyocr",
            text="\n".join(lines),
            duration_s=duration,
            line_count=len(lines),
            mean_confidence=float(np.mean(confs)) if confs else 0.0,
        )

    raise ValueError(f"Moteur OCR non supporté : '{engine}'. Choix : rapidocr, easyocr.")
