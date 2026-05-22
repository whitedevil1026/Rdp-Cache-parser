"""
Tesseract-backed OCR engine (the default OCR engine).

pytesseract is a small (~50 KB) pip wrapper; the actual Tesseract binary is a
system dependency.  Both are lazy-checked — importing this module never fails,
and ``is_available()`` reports whether OCR can actually run.

Install:
    pip install pytesseract
    + the Tesseract binary (https://github.com/UB-Mannheim/tesseract/wiki on
      Windows); ensure ``tesseract`` is on PATH.
"""
from __future__ import annotations

from typing import List

from PIL import Image

from ocr.backend import OCRBackend
from ocr.types import TextFragment


class TesseractBackend(OCRBackend):
    """OCR using Tesseract via pytesseract."""

    name = "tesseract"
    # 64x64 tiles are tiny; a 3x upscale lifts a ~12 px glyph to ~36 px, which
    # Tesseract reads far more reliably than the plan's nominal 2x.
    default_upscale = 3

    # PSM 6 — assume a single uniform block of text. Full-page layout analysis
    # is meaningless on a 64x64 tile.
    _PSM = 6

    def is_available(self) -> bool:
        try:
            import pytesseract
            pytesseract.get_tesseract_version()  # raises if the binary is absent
            return True
        except Exception:
            return False

    def _recognize(self, image: Image.Image) -> List[TextFragment]:
        import pytesseract

        data = pytesseract.image_to_data(
            image,
            config=f"--psm {self._PSM}",
            output_type=pytesseract.Output.DICT,
        )
        fragments: List[TextFragment] = []
        for i in range(len(data.get("text", []))):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:  # Tesseract reports -1 for non-text boxes
                continue
            rect = (int(data["left"][i]), int(data["top"][i]),
                    int(data["width"][i]), int(data["height"][i]))
            fragments.append(TextFragment(
                text=text,
                confidence=conf / 100.0,  # Tesseract conf is 0-100
                bounding_rect=rect,
                backend_name=self.name,
            ))
        return fragments
