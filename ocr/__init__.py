"""
OCR layer — pluggable text-recognition backends and forensic indicator scanning.

The tool runs fully without any OCR engine installed; `build_backend` returns a
NullBackend that recognises nothing rather than raising.
"""
from ocr.types import TextFragment, ForensicIndicator
from ocr.backend import OCRBackend, NullBackend
from ocr.tesseract_backend import TesseractBackend
from ocr.easyocr_backend import EasyOCRBackend
from ocr.factory import build_backend, KNOWN_ENGINES
from ocr.forensic_scan import scan_text, scan_fragments

__all__ = [
    "TextFragment",
    "ForensicIndicator",
    "OCRBackend",
    "NullBackend",
    "TesseractBackend",
    "EasyOCRBackend",
    "build_backend",
    "KNOWN_ENGINES",
    "scan_text",
    "scan_fragments",
]
