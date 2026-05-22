"""
Tests for parsers/bmc_parser.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import struct
import pytest
from parsers.bmc_parser import BmcParser


def _make_bmc_bytes(tiles_specs, filename="bcache24.bmc"):
    """
    Build raw bytes for a .bmc file from a list of tile specs.

    Each spec is a dict:
      key1, key2, width, height, pixel_data, params (default 0)
    """
    buf = bytearray()
    for spec in tiles_specs:
        key1 = spec.get("key1", 1)
        key2 = spec.get("key2", 2)
        w = spec["width"]
        h = spec["height"]
        data = spec["pixel_data"]
        params = spec.get("params", 0)
        data_len = len(data)
        buf += struct.pack("<IIHHII", key1, key2, w, h, data_len, params)
        buf += data
    return bytes(buf)


def test_validate_valid(tmp_path):
    """File >= 20 bytes → validate() returns True."""
    path = tmp_path / "bcache24.bmc"
    # 20-byte minimal tile header
    data = struct.pack("<IIHHII", 1, 2, 8, 8, 0, 0)
    path.write_bytes(data)
    parser = BmcParser(str(path))
    assert parser.validate() is True


def test_parse_32bpp(tmp_path):
    """bcache24.bmc with one 8x8 32bpp uncompressed tile → 1 tile, bpp==32."""
    w, h = 8, 8
    # 32bpp BGRA pixel data stored bottom-up
    pixel_data = bytes([100, 150, 200, 255]) * (w * h)
    raw = _make_bmc_bytes([{"key1": 1, "key2": 2, "width": w, "height": h,
                            "pixel_data": pixel_data}])
    path = tmp_path / "bcache24.bmc"
    path.write_bytes(raw)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].bpp == 32


def test_parse_24bpp_detected(tmp_path):
    """bcache24.bmc with data_len == 8*8*3 → bpp==24, bytes_per_pixel detected."""
    w, h = 8, 8
    # 24bpp BGR pixel data
    pixel_data = bytes([50, 100, 150]) * (w * h)
    raw = _make_bmc_bytes([{"key1": 1, "key2": 2, "width": w, "height": h,
                            "pixel_data": pixel_data}])
    path = tmp_path / "bcache24.bmc"
    path.write_bytes(raw)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].bpp == 24


def test_parse_16bpp(tmp_path):
    """bcache22.bmc with 8x8 16bpp tile → 1 tile, bpp==16."""
    w, h = 8, 8
    # 16bpp RGB565 pixel data (2 bytes per pixel)
    pixel_data = bytes([0x00, 0xF8]) * (w * h)   # pure red in RGB565 LE
    raw = _make_bmc_bytes([{"key1": 1, "key2": 2, "width": w, "height": h,
                            "pixel_data": pixel_data}])
    path = tmp_path / "bcache22.bmc"
    path.write_bytes(raw)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].bpp == 16


def test_parse_zero_dimension_seeks_correctly(tmp_path):
    """
    File with a zero-width tile entry followed by a valid tile →
    1 valid tile parsed (zero-dim entry skipped without desync).
    """
    w, h = 8, 8
    # Zero-width entry: data_len = 0 (so parser can seek past it correctly)
    zero_entry = struct.pack("<IIHHII", 99, 99, 0, 0, 0, 0)
    # Valid 32bpp tile after the zero entry
    pixel_data = bytes([200, 100, 50, 255]) * (w * h)
    valid_entry = struct.pack("<IIHHII", 1, 2, w, h, len(pixel_data), 0) + pixel_data

    path = tmp_path / "bcache24.bmc"
    path.write_bytes(zero_entry + valid_entry)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    # The zero-dim entry was skipped; 1 valid tile should be parsed
    assert len(tiles) == 1
    assert tiles[0].width == w
    assert tiles[0].height == h


def test_source_path_populated(tmp_path):
    """Parsed tile has source_path populated."""
    w, h = 8, 8
    pixel_data = bytes([80, 120, 200, 255]) * (w * h)
    raw = _make_bmc_bytes([{"key1": 1, "key2": 2, "width": w, "height": h,
                            "pixel_data": pixel_data}])
    path = tmp_path / "bcache24.bmc"
    path.write_bytes(raw)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].source_path != ""
    assert os.path.isabs(tiles[0].source_path)


def test_file_offset_populated(tmp_path):
    """Parsed tile has file_offset > 0 for the second tile (first is at 0)."""
    w, h = 8, 8
    pixel_data_a = bytes([80, 120, 200, 255]) * (w * h)
    pixel_data_b = bytes([10, 20, 30, 255]) * (w * h)
    raw = _make_bmc_bytes([
        {"key1": 1, "key2": 1, "width": w, "height": h, "pixel_data": pixel_data_a},
        {"key1": 2, "key2": 2, "width": w, "height": h, "pixel_data": pixel_data_b},
    ])
    path = tmp_path / "bcache24.bmc"
    path.write_bytes(raw)

    parser = BmcParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 2
    # Second tile must be at a non-zero offset (after header + first tile data)
    assert tiles[1].file_offset > 0
