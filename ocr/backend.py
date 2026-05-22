"""
Abstract OCR backend.

A backend takes RGBA pixel data + dimensions and returns a list of
TextFragment objects.  The abstract base owns the preprocessing pipeline and
the detail-gating check so every concrete backend benefits without duplicating
image code.
"""
from __future__ import annotations

import abc
from typing import List

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from ocr.types import TextFragment


class OCRBackend(abc.ABC):
    """Base class for OCR engines.

    Subclasses implement ``_recognize(image)``.  Callers use ``recognize()``,
    which runs detail gating + preprocessing first.
    """

    name: str = "abstract"
    # Default upscale — 64x64 tiles are far below the ~20 px glyph height OCR
    # engines need.  Subclasses override (e.g. PaddleOCR prefers 3x).
    default_upscale: int = 2
    # Luminance std-dev below which a tile is treated as featureless and
    # skipped — solid fills and uniform backgrounds produce only OCR noise.
    default_detail_threshold: float = 6.0

    def __init__(self, upscale_factor: int | None = None,
                 detail_threshold: float | None = None):
        self.upscale_factor = max(1, int(upscale_factor if upscale_factor
                                          is not None else self.default_upscale))
        self.detail_threshold = float(detail_threshold if detail_threshold
                                      is not None else self.default_detail_threshold)

    # -- subclass hook -------------------------------------------------------

    @abc.abstractmethod
    def _recognize(self, image: Image.Image) -> List[TextFragment]:
        """Run the engine on a preprocessed RGB image."""

    def is_available(self) -> bool:
        """Whether this backend can actually run (dependencies installed)."""
        return True

    # -- shared pipeline -----------------------------------------------------

    def has_detail(self, rgba_bytes: bytes, width: int, height: int) -> bool:
        """Detail gate — True if the tile has enough luminance variation to
        be worth OCRing.  Solid/near-uniform tiles are skipped."""
        if not rgba_bytes:
            return False
        arr = np.frombuffer(rgba_bytes, dtype=np.uint8)
        if arr.size < width * height * 4:
            return False
        rgb = arr[:width * height * 4].reshape(height, width, 4)[:, :, :3].astype(np.float32)
        luminance = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        return float(luminance.std()) >= self.detail_threshold

    def preprocess(self, rgba_bytes: bytes, width: int, height: int) -> Image.Image:
        """RGBA → RGB → LANCZOS upscale → sharpen → contrast boost."""
        img = Image.frombytes("RGBA", (width, height), rgba_bytes).convert("RGB")
        img = img.resize(
            (width * self.upscale_factor, height * self.upscale_factor),
            Image.LANCZOS,
        )
        img = img.filter(ImageFilter.SHARPEN)
        img = ImageEnhance.Contrast(img).enhance(1.5)
        return img

    def recognize(self, rgba_bytes: bytes, width: int, height: int,
                  tile_index: int = -1, source_file: str = "") -> List[TextFragment]:
        """Full path: detail gate → preprocess → engine → stamp provenance."""
        if not self.has_detail(rgba_bytes, width, height):
            return []
        image = self.preprocess(rgba_bytes, width, height)
        fragments = self._recognize(image)
        for frag in fragments:
            frag.tile_index = tile_index
            frag.source_file = source_file
            if not frag.backend_name:
                frag.backend_name = self.name
        return fragments


class NullBackend(OCRBackend):
    """A backend that recognises nothing.

    Returned by the factory when no OCR engine is available, so callers never
    need to handle a missing backend — they just get empty results.
    """

    name = "null"

    def _recognize(self, image: Image.Image) -> List[TextFragment]:
        return []

    def is_available(self) -> bool:
        return False

    def recognize(self, *args, **kwargs) -> List[TextFragment]:
        return []
