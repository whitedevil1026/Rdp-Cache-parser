"""
OCR backend factory.

``build_backend()`` always returns a usable backend.  If the requested engine
is unavailable it logs a warning and returns a NullBackend, so callers never
crash on a missing optional dependency.

Default engine is ``"auto"``: prefer Tesseract, fall back to easyocr, then to
the null backend.
"""
from __future__ import annotations

import logging

from ocr.backend import OCRBackend, NullBackend
from ocr.tesseract_backend import TesseractBackend
from ocr.easyocr_backend import EasyOCRBackend

logger = logging.getLogger(__name__)

# Engine names accepted by build_backend(). "none"/"null" disable OCR.
KNOWN_ENGINES = ("none", "auto", "tesseract", "easyocr")

# Preference order for "auto" — Tesseract first (fast, light), easyocr second.
_AUTO_ORDER = (TesseractBackend, EasyOCRBackend)


def build_backend(engine_name: str = "auto", **kwargs) -> OCRBackend:
    """Return an OCR backend for *engine_name*.

    Falls back to NullBackend (with a logged warning) when the engine is
    unknown or its dependency is not installed.
    """
    name = (engine_name or "").strip().lower()

    if name in ("", "none", "null"):
        return NullBackend()

    if name == "auto":
        for cls in _AUTO_ORDER:
            backend = cls(**kwargs)
            if backend.is_available():
                logger.info("OCR engine 'auto' selected: %s", backend.name)
                return backend
        logger.warning("No OCR engine available — OCR disabled (null backend).")
        return NullBackend()

    if name == "tesseract":
        backend = TesseractBackend(**kwargs)
        if backend.is_available():
            return backend
        logger.warning(
            "OCR engine 'tesseract' is not available (pip install pytesseract "
            "and install the Tesseract binary) — OCR disabled (null backend)."
        )
        return NullBackend()

    if name == "easyocr":
        backend = EasyOCRBackend(**kwargs)
        if backend.is_available():
            return backend
        logger.warning(
            "OCR engine 'easyocr' is not installed (pip install easyocr) — "
            "OCR disabled (null backend)."
        )
        return NullBackend()

    logger.warning("Unknown OCR engine '%s' — OCR disabled (null backend).",
                   engine_name)
    return NullBackend()
