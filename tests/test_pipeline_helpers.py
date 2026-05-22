"""
Tests for the pure GUI pipeline helpers.

These cover:
  - should_show_no_tiles_dialog
  - dedupe_preserve_order
  - sort_cache_files (deterministic GUI ingest order)
  - collect_screen_paths / collect_composite_paths (dedupe primary screen)
"""
import pytest

from gui.pipeline_helpers import (
    should_show_no_tiles_dialog,
    dedupe_preserve_order,
    sort_cache_files,
    collect_screen_paths,
    collect_composite_paths,
)


class TestShouldShowNoTilesDialog:
    """The dialog must show iff parsing produced zero tiles, regardless of
    whether the user enabled auto-reconstruct."""

    def test_no_tiles_with_auto_recon_on(self):
        # No tiles → show dialog (the only correct trigger)
        assert should_show_no_tiles_dialog(False, True) is True

    def test_no_tiles_with_auto_recon_off(self):
        # No tiles → show dialog regardless of auto-recon setting
        assert should_show_no_tiles_dialog(False, False) is True

    def test_tiles_with_auto_recon_on(self):
        # Has tiles → silent, kick off reconstruction
        assert should_show_no_tiles_dialog(True, True) is False

    def test_tiles_with_auto_recon_off(self):
        """Disabling auto-recon must NOT show the dialog when tiles were
        extracted successfully."""
        assert should_show_no_tiles_dialog(True, False) is False


class TestDedupePreserveOrder:

    def test_empty_input(self):
        assert dedupe_preserve_order([]) == []

    def test_no_duplicates_unchanged(self):
        paths = ["/a/screen_00.png", "/a/screen_01.png", "/a/screen_02.png"]
        assert dedupe_preserve_order(paths) == paths

    def test_duplicate_first_appearance_kept(self):
        paths = ["/a/x.png", "/a/y.png", "/a/x.png"]
        assert dedupe_preserve_order(paths) == ["/a/x.png", "/a/y.png"]

    def test_consecutive_dupes(self):
        paths = ["/a.png", "/a.png", "/a.png", "/b.png"]
        assert dedupe_preserve_order(paths) == ["/a.png", "/b.png"]

    def test_empty_strings_dropped(self):
        paths = ["", "/a.png", "", "/b.png"]
        assert dedupe_preserve_order(paths) == ["/a.png", "/b.png"]


class TestSortCacheFiles:

    def test_basenames_sorted_ascending(self):
        # Insertion order chosen to be obviously wrong without sort
        files = [
            "C:/cache/Cache0002.bin",
            "C:/cache/Cache0000.bin",
            "C:/cache/Cache0001.bin",
        ]
        out = sort_cache_files(files)
        assert [f.split("/")[-1] for f in out] == [
            "Cache0000.bin", "Cache0001.bin", "Cache0002.bin"
        ]

    def test_case_insensitive(self):
        files = ["X/CACHE0001.bin", "X/cache0000.bin"]
        out = sort_cache_files(files)
        assert out[0].endswith("cache0000.bin")

    def test_does_not_mutate_input(self):
        files = ["X/Cache0002.bin", "X/Cache0000.bin"]
        original = list(files)
        sort_cache_files(files)
        assert files == original


class TestCollectScreenPaths:

    def test_dedupes_primary_against_screens(self):
        """Smart reconstruct sets r['screen'] = first entry of r['screens'],
        so without dedupe we get a duplicate of the first screen path."""
        results = {
            "Cache0000.bin": {
                "screen": "/out/screen_00.png",
                "screens": [
                    "/out/screen_00.png",  # primary appears here too
                    "/out/screen_01.png",
                ],
            }
        }
        out = collect_screen_paths(results)
        assert out == ["/out/screen_00.png", "/out/screen_01.png"]

    def test_skips_internal_keys(self):
        results = {
            "Cache0000.bin": {"screens": ["/a.png"]},
            "__screen_counts__": {"Cache0000.bin": 1},
            "__total_screens__": 1,
        }
        out = collect_screen_paths(results)
        assert out == ["/a.png"]

    def test_handles_missing_fields(self):
        results = {"Cache0000.bin": {}}
        assert collect_screen_paths(results) == []

    def test_multi_source_unique(self):
        results = {
            "Cache0000.bin": {"screen": "/a.png", "screens": ["/a.png", "/b.png"]},
            "Cache0001.bin": {"screen": "/c.png", "screens": ["/c.png"]},
        }
        out = collect_screen_paths(results)
        assert sorted(out) == ["/a.png", "/b.png", "/c.png"]


class TestCollectCompositePaths:

    def test_collects_composites(self):
        results = {
            "Cache0000.bin": {"composite": "/out/comp_a.png"},
            "Cache0001.bin": {"composite": "/out/comp_b.png"},
            "__internal__": {"composite": "should be ignored"},
        }
        out = collect_composite_paths(results)
        assert out == ["/out/comp_a.png", "/out/comp_b.png"]

    def test_skips_empty_composite(self):
        results = {
            "Cache0000.bin": {"composite": ""},
            "Cache0001.bin": {"composite": "/out/x.png"},
        }
        assert collect_composite_paths(results) == ["/out/x.png"]
