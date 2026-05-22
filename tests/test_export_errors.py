"""
Tests for export_all_tiles() and create_collage_by_source() error handling (Item 4).

Verifies that a bad tile does not prevent good tiles from being exported,
and that failures are returned rather than silently swallowed.
"""
import os
import pytest
from unittest.mock import patch, MagicMock
from models.tile import Tile
from exporters.image_export import ImageExporter


def _make_tile(index: int = 0, source: str = "test.bin") -> Tile:
    """Make a minimal valid 64×64 RGBA tile."""
    return Tile(
        width=64,
        height=64,
        key1=index,
        key2=0,
        pixel_data=bytes(64 * 64 * 4),
        source_file=source,
        source_path=f"/fake/{source}",
        tile_index=index,
    )


class TestExportAllTiles:
    def test_returns_tuple(self, tmp_path):
        exporter = ImageExporter(str(tmp_path))
        tiles = [_make_tile(0), _make_tile(1)]
        result = exporter.export_all_tiles(tiles, fmt="png")
        assert isinstance(result, tuple)
        paths, failures = result
        assert isinstance(paths, list)
        assert isinstance(failures, list)

    def test_good_tiles_exported(self, tmp_path):
        exporter = ImageExporter(str(tmp_path))
        tiles = [_make_tile(0), _make_tile(1)]
        paths, failures = exporter.export_all_tiles(tiles, fmt="png")
        assert len(paths) == 2
        assert len(failures) == 0
        for p in paths:
            assert os.path.exists(p)

    def test_bad_tile_yields_failure_not_crash(self, tmp_path):
        """A tile whose pixel_data can't be turned into an image should be
        recorded as a failure, not crash the whole export."""
        exporter = ImageExporter(str(tmp_path))
        good = _make_tile(0)
        bad = _make_tile(1)

        # Monkey-patch export_tile to raise on the bad tile
        original_export = exporter.export_tile

        def patched_export(tile, fmt="png"):
            if tile.tile_index == 1:
                raise RuntimeError("simulated save failure")
            return original_export(tile, fmt)

        exporter.export_tile = patched_export

        paths, failures = exporter.export_all_tiles([good, bad], fmt="png")
        assert len(paths) == 1
        assert len(failures) == 1
        assert failures[0]["tile_index"] == 1
        assert "simulated save failure" in failures[0]["error"]
        assert "stable_id" in failures[0]

    def test_skip_blank_does_not_count_as_failure(self, tmp_path):
        """Skipped blank tiles should not appear in failures."""
        exporter = ImageExporter(str(tmp_path))
        blank = _make_tile(0)
        # Make it actually blank (all-zero pixel data already is blank)
        paths, failures = exporter.export_all_tiles([blank], skip_blank=True)
        # blank tile is skipped — no paths, no failures
        assert len(failures) == 0


class TestCreateCollageBySource:
    def test_returns_tuple(self, tmp_path):
        exporter = ImageExporter(str(tmp_path))
        tiles = [_make_tile(0), _make_tile(1)]
        result = exporter.create_collage_by_source(tiles)
        assert isinstance(result, tuple)
        paths, failures = result
        assert isinstance(paths, list)
        assert isinstance(failures, list)

    def test_creates_collage_per_source(self, tmp_path):
        exporter = ImageExporter(str(tmp_path))
        tiles = [
            _make_tile(0, "file_a.bin"),
            _make_tile(1, "file_a.bin"),
            _make_tile(2, "file_b.bin"),
        ]
        paths, failures = exporter.create_collage_by_source(tiles)
        assert len(paths) == 2
        assert len(failures) == 0
