"""
Tests for the ocr/ backend abstraction and factory.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from ocr.backend import OCRBackend, NullBackend
from ocr.tesseract_backend import TesseractBackend
from ocr.factory import build_backend, KNOWN_ENGINES
from ocr.types import TextFragment


class _FakeBackend(OCRBackend):
    """Concrete backend that returns one fixed fragment — for pipeline tests."""
    name = "fake"

    def _recognize(self, image):
        self.last_image_size = image.size
        return [TextFragment(text="hello", confidence=0.9)]


def _uniform_tile(w=8, h=8, v=120):
    return bytes([v, v, v, 255]) * (w * h)


def _varied_tile(w=8, h=8):
    px = bytearray()
    for i in range(w * h):
        c = 0 if i % 2 == 0 else 255
        px += bytes([c, c, c, 255])
    return bytes(px)


# --- NullBackend ------------------------------------------------------------

def test_null_backend_recognizes_nothing():
    nb = NullBackend()
    assert nb.recognize(_varied_tile(), 8, 8) == []
    assert nb.is_available() is False


# --- factory ----------------------------------------------------------------

def test_factory_none_returns_null():
    assert isinstance(build_backend("none"), NullBackend)
    assert isinstance(build_backend(""), NullBackend)


def test_factory_unknown_returns_null():
    assert isinstance(build_backend("does-not-exist"), NullBackend)


def test_factory_easyocr_falls_back_when_missing():
    """build_backend('easyocr') always returns a usable backend — the real
    EasyOCRBackend if installed, else NullBackend. Never raises."""
    be = build_backend("easyocr")
    assert isinstance(be, OCRBackend)
    # whichever it is, recognize() must be callable without crashing
    be.recognize(_uniform_tile(), 8, 8)


# --- detail gating ----------------------------------------------------------

def test_detail_gate_skips_uniform_tile():
    be = _FakeBackend()
    assert be.has_detail(_uniform_tile(), 8, 8) is False
    # recognize() short-circuits — no fragments from a featureless tile
    assert be.recognize(_uniform_tile(), 8, 8) == []


def test_detail_gate_passes_varied_tile():
    be = _FakeBackend()
    assert be.has_detail(_varied_tile(), 8, 8) is True


# --- preprocessing + provenance --------------------------------------------

def test_preprocess_upscales_by_factor():
    be = _FakeBackend(upscale_factor=3)
    img = be.preprocess(_varied_tile(8, 8), 8, 8)
    assert img.size == (24, 24)
    assert img.mode == "RGB"


def test_recognize_stamps_provenance():
    be = _FakeBackend()
    frags = be.recognize(_varied_tile(), 8, 8,
                          tile_index=17, source_file="Cache0001.bin")
    assert len(frags) == 1
    assert frags[0].tile_index == 17
    assert frags[0].source_file == "Cache0001.bin"
    assert frags[0].backend_name == "fake"


def test_upscale_factor_clamped_to_minimum():
    assert _FakeBackend(upscale_factor=0).upscale_factor == 1
    assert _FakeBackend(upscale_factor=-5).upscale_factor == 1


# --- Tesseract backend ------------------------------------------------------

def test_tesseract_backend_basic():
    be = TesseractBackend()
    assert be.name == "tesseract"
    assert be.default_upscale == 3
    # is_available() must answer without raising, regardless of install state
    assert isinstance(be.is_available(), bool)


def test_factory_tesseract_returns_usable_backend():
    """build_backend('tesseract') returns the real backend if Tesseract is
    installed, else NullBackend — recognize() never crashes either way."""
    be = build_backend("tesseract")
    assert isinstance(be, OCRBackend)
    be.recognize(_uniform_tile(), 8, 8)


def test_factory_auto_prefers_available_engine():
    """'auto' returns a usable backend (Tesseract preferred, then easyocr,
    then null). recognize() on a featureless tile is detail-gated → no engine
    call, so this is fast and safe regardless of what is installed."""
    be = build_backend("auto")
    assert isinstance(be, OCRBackend)
    assert be.recognize(_uniform_tile(), 8, 8) == []


def test_known_engines_listed():
    for engine in ("none", "auto", "tesseract", "easyocr"):
        assert engine in KNOWN_ENGINES
