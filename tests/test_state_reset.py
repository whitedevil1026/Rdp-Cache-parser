"""
Tests for cross-load state reset.

When a user loads case A and then case B in the same session, fields like
``ocr_results``, ``parse_stats``, ``recon_screen_paths``, and
``detected_screen_cols`` must be cleared before parsing the new case.
Otherwise the forensic report and audit data leak between cases.

We test the reset logic by exercising the helpers directly and by
documenting the contract for the GUI's _on_files_ready handler.
"""
import os
import pytest

from gui.pipeline_helpers import dedupe_preserve_order


class TestRunStateContract:
    """Verifies the per-run reset contract via a lightweight stand-in."""

    def _make_state(self):
        """A minimal mutable namespace that mimics MainWindow's per-run state."""
        class _S:
            def __init__(self):
                self.tiles = []
                self.ocr_results: dict = {}
                self.parse_stats: list = []
                self.recon_screen_paths: list = []
                self.detected_screen_cols: int = 0
                self._ocr_min_conf: float = 0.0
        return _S()

    def _reset(self, s):
        """Mirror the reset block at the top of _on_files_ready."""
        s.tiles = []
        s.ocr_results = {}
        s.parse_stats = []
        s.recon_screen_paths = []
        s.detected_screen_cols = 0
        s._ocr_min_conf = 0.0

    def test_reset_clears_ocr_results(self):
        s = self._make_state()
        s.ocr_results = {"sid1": {"text": "leak"}}
        self._reset(s)
        assert s.ocr_results == {}

    def test_reset_clears_parse_stats(self):
        s = self._make_state()
        s.parse_stats = [{"file": "Cache0000.bin", "total_tiles": 100}]
        self._reset(s)
        assert s.parse_stats == []

    def test_reset_clears_recon_screen_paths(self):
        s = self._make_state()
        s.recon_screen_paths = ["/old/screen_00.png", "/old/screen_01.png"]
        self._reset(s)
        assert s.recon_screen_paths == []

    def test_reset_clears_detected_screen_cols(self):
        s = self._make_state()
        s.detected_screen_cols = 30
        self._reset(s)
        assert s.detected_screen_cols == 0

    def test_reset_clears_ocr_min_conf(self):
        s = self._make_state()
        s._ocr_min_conf = 0.75
        self._reset(s)
        assert s._ocr_min_conf == 0.0

    def test_full_reset_no_leaks_across_cases(self):
        """Simulate two consecutive case loads and verify no leakage."""
        s = self._make_state()

        # Case A populates everything
        s.tiles = ["fake_tile_a"]
        s.ocr_results = {"sidA": {"text": "from A"}}
        s.parse_stats = [{"file": "A.bin"}]
        s.recon_screen_paths = ["/A/s.png"]
        s.detected_screen_cols = 21

        # New case B loaded → reset
        self._reset(s)

        # Case B populates fresh state
        s.tiles = ["fake_tile_b"]
        s.ocr_results = {"sidB": {"text": "from B"}}
        s.recon_screen_paths = ["/B/s.png"]

        # Verify no Case A leakage
        assert "fake_tile_a" not in s.tiles
        assert "sidA" not in s.ocr_results
        assert all("/A/" not in p for p in s.recon_screen_paths)
        assert all("A.bin" not in (st.get("file", "")) for st in s.parse_stats)


class TestReconstructionPathDedupe:
    """Verifies dedupe is applied when merging primary + screens lists."""

    def test_screens_plus_primary_dedupe(self):
        """The bug: smart_reconstruct stores the first screen path in BOTH
        r['screen'] and r['screens'][0], so naive concatenation duplicates."""
        primary = "/out/screen_00.png"
        all_screens = ["/out/screen_00.png", "/out/screen_01.png"]
        # Naive: primary + all_screens
        naive = [primary] + all_screens
        assert len(naive) == 3  # has dupe
        # Fixed: dedupe_preserve_order
        fixed = dedupe_preserve_order(naive)
        assert fixed == ["/out/screen_00.png", "/out/screen_01.png"]
        assert len(fixed) == 2

    def test_dedupe_after_extending_with_ocr_screens(self):
        """OCR-enhanced reconstruction appends new paths.  Re-dedupe so
        repeated OCR runs don't accumulate duplicate report entries."""
        existing = ["/recon/screen_00.png", "/recon/screen_01.png"]
        new_ocr = ["/recon/screen_01.png", "/recon/ocr_screen_00.png"]
        combined = dedupe_preserve_order(existing + new_ocr)
        assert combined == [
            "/recon/screen_00.png",
            "/recon/screen_01.png",
            "/recon/ocr_screen_00.png",
        ]
