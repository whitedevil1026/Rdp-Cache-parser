"""
easyocr-backed OCR engine.

easyocr is an OPTIONAL dependency — the package is lazy-imported so importing
this module never fails.  ``is_available()`` reports whether it can run; the
factory falls back to NullBackend when it cannot.
"""
from __future__ import annotations

from typing import List

import numpy as np
from PIL import Image

from ocr.backend import OCRBackend
from ocr.types import TextFragment


class EasyOCRBackend(OCRBackend):
    """OCR using the easyocr library."""

    name = "easyocr"
    default_upscale = 2  # base preprocess upscales; easyocr handles the rest

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._reader = None  # lazy — model load is expensive (~500 MB)

    def is_available(self) -> bool:
        try:
            import easyocr  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_reader(self):
        if self._reader is None:
            import easyocr
            # gpu=False keeps it working without CUDA; verbose=False keeps the
            # model-download chatter out of the GUI log.
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        return self._reader

    def _recognize(self, image: Image.Image) -> List[TextFragment]:
        reader = self._get_reader()
        fragments: List[TextFragment] = []
        # easyocr accepts a numpy array, not a PIL Image.
        for bbox, text, conf in reader.readtext(np.asarray(image), detail=1):
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            rect = (int(min(xs)), int(min(ys)),
                    int(max(xs) - min(xs)), int(max(ys) - min(ys)))
            fragments.append(TextFragment(
                text=text,
                confidence=float(conf),
                bounding_rect=rect,
                backend_name=self.name,
            ))
        return fragments
