"""
Tests for OCR-driven ordered slide reconstruction (analysis/ocr_reconstruct).
"""
import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.ocr_reconstruct import ocr_driven_slides
from analysis.smart_reconstruct import _add_slide_banner, _BANNER_HEIGHT
from PIL import Image


def test_ocr_driven_slides_no_engine_does_not_crash():
    """With engine='none' (NullBackend) the pipeline runs and reports skipped
    rather than raising — the tool works without any OCR engine installed."""
    with tempfile.TemporaryDirectory() as tmp:
        result = ocr_driven_slides([], tmp, engine="none")
        assert result["engine"] == "null"
        assert result["ocr_tiles"] == 0
        assert result.get("skipped") is True


def test_ocr_driven_slides_empty_tiles():
    with tempfile.TemporaryDirectory() as tmp:
        result = ocr_driven_slides([], tmp, engine="auto")
        # no tiles → nothing to OCR, nothing to reconstruct
        assert result["ocr_tiles"] == 0
        assert result.get("slide_count", 0) == 0


def test_slide_banner_labels_sequence():
    base = Image.new("RGB", (200, 120), (5, 5, 5))
    out = _add_slide_banner(base, slide_no=2, total_slides=5,
                            total_tiles=88, level="medium", score=0.5)
    assert out.size == (200, 120 + _BANNER_HEIGHT)
    # content preserved below the banner
    assert out.getpixel((0, _BANNER_HEIGHT + 1)) == (5, 5, 5)
