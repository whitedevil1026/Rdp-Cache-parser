"""
Tests for OCR confidence scores in search_keywords and batch_extract (Item 7).
"""
import pytest
from analysis.ocr_engine import TileOCR, FORENSIC_KEYWORDS


class TestSearchKeywordsWithConfidence:
    """Tests that search_keywords handles confidence fields correctly."""

    def _make_result(self, text: str, conf: float = 0.0,
                     source_file: str = "Cache0000.bin",
                     tile_index: int = 0, file_offset: int = 0) -> dict:
        return {
            "text": text,
            "confidence": conf,
            "max_confidence": conf,
            "detections": [],
            "source_file": source_file,
            "source_path": f"/data/{source_file}",
            "tile_index": tile_index,
            "file_offset": file_offset,
        }

    def test_returns_hit_with_matching_keyword(self):
        results = {
            "sid1": self._make_result("run mimikatz /all", conf=0.92),
        }
        hits = TileOCR.search_keywords(results)
        assert len(hits) == 1
        assert "mimikatz" in hits[0]["keywords"]

    def test_hit_carries_confidence(self):
        results = {
            "sid1": self._make_result("powershell -enc abc", conf=0.75),
        }
        hits = TileOCR.search_keywords(results)
        assert hits[0]["confidence"] == pytest.approx(0.75)

    def test_hit_carries_max_confidence(self):
        results = {
            "sid1": self._make_result("whoami /all", conf=0.80),
        }
        results["sid1"]["max_confidence"] = 0.95
        hits = TileOCR.search_keywords(results)
        assert hits[0]["max_confidence"] == pytest.approx(0.95)

    def test_no_hit_for_benign_text(self):
        results = {
            "sid1": self._make_result("hello world", conf=0.99),
        }
        hits = TileOCR.search_keywords(results)
        assert len(hits) == 0

    def test_empty_results_gives_no_hits(self):
        hits = TileOCR.search_keywords({})
        assert hits == []

    def test_custom_keywords_respected(self):
        results = {
            "sid1": self._make_result("supersecretmalware detected"),
        }
        hits = TileOCR.search_keywords(results, keywords=["supersecretmalware"])
        assert len(hits) == 1
        assert "supersecretmalware" in hits[0]["keywords"]

    def test_case_insensitive_matching(self):
        results = {
            "sid1": self._make_result("MIMIKATZ IS RUNNING"),
        }
        hits = TileOCR.search_keywords(results)
        assert len(hits) == 1

    def test_hit_contains_source_metadata(self):
        results = {
            "sid1": self._make_result(
                "net user /all", conf=0.88,
                source_file="Cache0002.bin", tile_index=7, file_offset=0xABC
            ),
        }
        hits = TileOCR.search_keywords(results)
        assert hits[0]["source_file"] == "Cache0002.bin"
        assert hits[0]["tile_index"] == 7
        assert hits[0]["file_offset"] == 0xABC

    def test_entry_without_confidence_defaults_to_zero(self):
        """Older entries without confidence field should default to 0."""
        results = {
            "sid1": {
                "text": "psexec \\\\target cmd",
                "source_file": "Cache0000.bin",
                "tile_index": 0,
                "file_offset": 0,
            }
        }
        hits = TileOCR.search_keywords(results)
        assert len(hits) == 1
        assert hits[0]["confidence"] == 0.0

    def test_multiple_keywords_in_one_tile(self):
        results = {
            "sid1": self._make_result("mimikatz sekurlsa::logonpasswords"),
        }
        hits = TileOCR.search_keywords(results)
        assert len(hits[0]["keywords"]) >= 2


class TestSearchKeywordsMinConfidence:
    """Tests for the min_confidence filter parameter on search_keywords."""

    def _make_result(self, text: str, conf: float = 0.0,
                     max_conf: float | None = None) -> dict:
        return {
            "text": text,
            "confidence": conf,
            "max_confidence": max_conf if max_conf is not None else conf,
            "source_file": "Cache0000.bin",
            "source_path": "/data/Cache0000.bin",
            "tile_index": 0,
            "file_offset": 0,
        }

    def test_min_conf_zero_keeps_all_hits(self):
        results = {
            "a": self._make_result("mimikatz", conf=0.10),
            "b": self._make_result("powershell", conf=0.95),
        }
        hits = TileOCR.search_keywords(results, min_confidence=0.0)
        assert len(hits) == 2

    def test_min_conf_drops_low_confidence_hits(self):
        results = {
            "a": self._make_result("mimikatz", conf=0.10),
            "b": self._make_result("powershell", conf=0.95),
        }
        hits = TileOCR.search_keywords(results, min_confidence=0.5)
        assert len(hits) == 1
        assert hits[0]["confidence"] == pytest.approx(0.95)

    def test_min_conf_uses_max_confidence_when_higher(self):
        """If max_confidence > confidence, the gate uses the max."""
        results = {
            "a": self._make_result("mimikatz", conf=0.30, max_conf=0.80),
        }
        hits = TileOCR.search_keywords(results, min_confidence=0.5)
        assert len(hits) == 1  # passes via max_confidence

    def test_min_conf_one_drops_everything(self):
        results = {
            "a": self._make_result("mimikatz", conf=0.99),
        }
        hits = TileOCR.search_keywords(results, min_confidence=1.0)
        assert hits == []

    def test_min_conf_threshold_inclusive(self):
        """Tile at exact threshold should pass."""
        results = {
            "a": self._make_result("mimikatz", conf=0.50),
        }
        hits = TileOCR.search_keywords(results, min_confidence=0.50)
        assert len(hits) == 1
