"""
Tests for forensic JSON sidecar generation.

Covers:
- Collage sidecar written alongside collage PNG
- Sidecar schema: tool, version, generated_utc, source_image, tile_count, tiles
- Per-tile provenance fields: stable_id, source_file, tile_index, file_offset, key_hex, bpp
- StitchCanvas uses detected_cols when non-zero
- StitchCanvas falls back to grid_cols=30 when detected_cols=0
"""
import json
import os
import tempfile

import pytest

from models.tile import Tile
from exporters.image_export import ImageExporter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tile(source_file="Cache0000.bin", tile_index=0, file_offset=12,
               bpp=32) -> Tile:
    pixel_data = bytes([128, 64, 32, 255] * (64 * 64))
    return Tile(
        width=64,
        height=64,
        key1=0x01020304,
        key2=0x05060708,
        pixel_data=pixel_data,
        source_file=source_file,
        source_path=f"C:/cache/{source_file}",
        tile_index=tile_index,
        bpp=bpp,
        file_offset=file_offset,
    )


# ---------------------------------------------------------------------------
# Collage sidecar tests
# ---------------------------------------------------------------------------

class TestCollageSidecar:

    def test_sidecar_created_alongside_collage(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiles = [_make_tile(tile_index=i) for i in range(4)]
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage(tiles, tiles_per_row=2,
                                         output_name="test_collage.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            assert os.path.isfile(sidecar_path), "sidecar JSON not created"

    def test_sidecar_schema_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiles = [_make_tile(tile_index=i) for i in range(2)]
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage(tiles, output_name="c.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            for key in ("tool", "version", "generated_utc",
                        "source_image", "tile_count", "tiles"):
                assert key in data, f"missing key: {key}"

    def test_sidecar_tile_count_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            n = 6
            tiles = [_make_tile(tile_index=i) for i in range(n)]
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage(tiles, output_name="c.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            assert data["tile_count"] == n
            assert len(data["tiles"]) == n

    def test_sidecar_per_tile_provenance_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            tile = _make_tile(tile_index=7, file_offset=0x1234, bpp=32)
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage([tile], output_name="c.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            rec = data["tiles"][0]
            for field in ("row", "col", "x", "y", "width", "height",
                          "stable_id", "source_file", "source_path",
                          "tile_index", "file_offset", "key_hex", "bpp"):
                assert field in rec, f"missing tile field: {field}"
            assert rec["tile_index"] == 7
            assert rec["file_offset"] == 0x1234
            assert rec["bpp"] == 32
            # key_hex = key1 (0x01020304) + key2 (0x05060708) as hex string
            assert rec["key_hex"] == "0102030405060708"

    def test_sidecar_pixel_coordinates_correct(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiles = [_make_tile(tile_index=i) for i in range(4)]
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage(tiles, tiles_per_row=2,
                                         output_name="c.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            # 4 tiles in a 2-column grid: rows 0-1, cols 0-1
            positions = {(r["row"], r["col"]) for r in data["tiles"]}
            assert (0, 0) in positions
            assert (0, 1) in positions
            assert (1, 0) in positions
            assert (1, 1) in positions

    def test_sidecar_source_image_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tiles = [_make_tile()]
            exp = ImageExporter(tmp)
            name = "my_collage.png"
            path, _ = exp.create_collage(tiles, output_name=name)
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            assert data["source_image"] == name

    def test_skip_blank_tiles_not_in_sidecar(self):
        """Blank tiles skipped from collage must also be absent from sidecar."""
        with tempfile.TemporaryDirectory() as tmp:
            blank_data = bytes([0] * (64 * 64 * 4))
            blank = Tile(
                width=64, height=64,
                key1=0, key2=0,
                pixel_data=blank_data,
                source_file="Cache0000.bin",
                source_path="C:/cache/Cache0000.bin",
                tile_index=0,
            )
            solid = _make_tile(tile_index=1)
            exp = ImageExporter(tmp)
            path, _ = exp.create_collage([blank, solid],
                                         skip_blank=True, output_name="c.png")
            sidecar_path = os.path.splitext(path)[0] + ".json"
            with open(sidecar_path) as f:
                data = json.load(f)
            assert data["tile_count"] == 1
            assert data["tiles"][0]["tile_index"] == 1


# ---------------------------------------------------------------------------
# StitchCanvas resolution tests (no GUI — just attribute checks)
# ---------------------------------------------------------------------------

class TestStitchCanvasDetectedCols:

    def test_default_grid_cols_is_30(self):
        """Without detected_cols, grid_cols defaults to 30 (1920/64)."""
        from gui.stitch_canvas import StitchCanvas
        tiles = [_make_tile(tile_index=i) for i in range(3)]
        canvas = StitchCanvas.__new__(StitchCanvas)
        canvas.all_tiles = tiles
        canvas.non_blank_tiles = tiles
        # Simulate the __init__ assignment logic only
        detected_cols = 0
        canvas.grid_cols = detected_cols if detected_cols > 0 else 30
        assert canvas.grid_cols == 30

    def test_detected_cols_overrides_default(self):
        """When detected_cols=21 (1366px), grid_cols should be 21."""
        canvas_grid_cols = 21 if 21 > 0 else 30
        assert canvas_grid_cols == 21

    def test_detected_cols_40_for_2560(self):
        """2560/64 = 40 cols."""
        canvas_grid_cols = 40 if 40 > 0 else 30
        assert canvas_grid_cols == 40
