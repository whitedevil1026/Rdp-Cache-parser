"""
Tests for analysis/ocr_engine.py
Does NOT require easyocr to be installed.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from analysis.ocr_engine import (
    _is_available,
    TileOCR,
    FORENSIC_KEYWORDS,
)


def test_is_available_returns_bool():
    """_is_available() returns a bool."""
    result = _is_available()
    assert isinstance(result, bool)


def test_instantiation_without_easyocr():
    """If easyocr is not available, TileOCR() raises ImportError."""
    if not _is_available():
        with pytest.raises(ImportError):
            TileOCR()
    else:
        pytest.skip("easyocr is installed; skipping no-easyocr test")


def test_search_keywords_basic():
    """
    TileOCR.search_keywords({'id1': {'text': 'whoami /all', ...}})
    → 1 hit, matched keywords contains 'whoami'.
    """
    ocr_results = {
        "id1": {
            "text": "whoami /all",
            "source_file": "Cache0000.bin",
            "tile_index": 0,
            "file_offset": 0,
        }
    }
    hits = TileOCR.search_keywords(ocr_results)
    assert len(hits) == 1
    assert "whoami" in hits[0]["keywords"]


def test_search_keywords_no_hits():
    """
    TileOCR.search_keywords({'id1': {'text': 'hello world', ...}})
    → empty list (no forensic keywords matched).
    """
    ocr_results = {
        "id1": {
            "text": "hello world",
            "source_file": "Cache0000.bin",
            "tile_index": 0,
            "file_offset": 0,
        }
    }
    hits = TileOCR.search_keywords(ocr_results)
    assert hits == []


def test_search_keywords_multi_source():
    """
    Two entries from different source files, both matching →
    2 hits with correct source_file values.
    """
    ocr_results = {
        "id1": {
            "text": "mimikatz was found",
            "source_file": "Cache0000.bin",
            "tile_index": 0,
            "file_offset": 0,
        },
        "id2": {
            "text": "net user administrator",
            "source_file": "Cache0001.bin",
            "tile_index": 5,
            "file_offset": 1024,
        },
    }
    hits = TileOCR.search_keywords(ocr_results)
    assert len(hits) == 2

    source_files = {h["source_file"] for h in hits}
    assert "Cache0000.bin" in source_files
    assert "Cache0001.bin" in source_files


def test_forensic_keywords_list_populated():
    """FORENSIC_KEYWORDS has more than 10 entries."""
    assert len(FORENSIC_KEYWORDS) > 10


def test_keywords_are_decoded():
    """All elements of FORENSIC_KEYWORDS are str (not bytes)."""
    for kw in FORENSIC_KEYWORDS:
        assert isinstance(kw, str), f"Expected str, got {type(kw)}: {kw!r}"
