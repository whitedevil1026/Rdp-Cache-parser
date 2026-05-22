"""
Tests for parsers/bin_parser.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import struct
import pytest
from models.tile import Tile
from parsers.bin_parser import BinParser


def _make_tile_for_bin(key1=1, key2=2, width=64, height=64, color_rgba=(80, 120, 200, 255)):
    """Create a Tile with RGBA pixel_data for use with make_bin_file fixture."""
    pixel_data = bytes(color_rgba) * width * height
    return Tile(
        width=width,
        height=height,
        key1=key1,
        key2=key2,
        pixel_data=pixel_data,
        source_file="Cache0000.bin",
        source_path="C:/test/Cache0000.bin",
        tile_index=0,
        bpp=32,
        file_offset=12,
    )


def test_validate_valid(tmp_path):
    """Valid magic header → validate() returns True."""
    path = tmp_path / "Cache0000.bin"
    with open(path, "wb") as f:
        f.write(b"RDP8bmp\x00")
        f.write(struct.pack("<I", 6))
    parser = BinParser(str(path))
    assert parser.validate() is True


def test_validate_invalid(tmp_path):
    """Wrong magic → validate() returns False."""
    path = tmp_path / "Cache0000.bin"
    with open(path, "wb") as f:
        f.write(b"WRONGMAG")
        f.write(struct.pack("<I", 6))
    parser = BinParser(str(path))
    assert parser.validate() is False


def test_parse_single_tile(tmp_path, make_bin_file):
    """File with one 64x64 tile → 1 tile returned, width==64, height==64."""
    tile = _make_tile_for_bin()
    path = make_bin_file([tile])
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].width == 64
    assert tiles[0].height == 64
    assert tiles[0].source_file == "Cache0000.bin"


def test_parse_source_path_populated(tmp_path, make_bin_file):
    """Parsed tile has source_path == abspath of the file."""
    tile = _make_tile_for_bin()
    path = make_bin_file([tile])
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].source_path == os.path.abspath(str(path))


def test_parse_multiple_tiles(tmp_path, make_bin_file):
    """File with 3 tiles → 3 tiles returned."""
    tiles_in = [
        _make_tile_for_bin(key1=1, key2=1, color_rgba=(10, 20, 30, 255)),
        _make_tile_for_bin(key1=2, key2=2, color_rgba=(40, 50, 60, 255)),
        _make_tile_for_bin(key1=3, key2=3, color_rgba=(70, 80, 90, 255)),
    ]
    path = make_bin_file(tiles_in)
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 3


def test_parse_truncated_header(tmp_path):
    """Valid magic + version + only 6 bytes of tile header → 0 tiles, no crash."""
    path = tmp_path / "Cache0000.bin"
    with open(path, "wb") as f:
        f.write(b"RDP8bmp\x00")
        f.write(struct.pack("<I", 6))
        f.write(b"\x01\x00\x00\x00\x02\x00")   # only 6 bytes, need 12
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 0


def test_parse_truncated_pixel_data(tmp_path):
    """Valid tile header but pixel_data shorter than width*height*4 → 0 tiles, errors non-empty."""
    path = tmp_path / "Cache0000.bin"
    with open(path, "wb") as f:
        f.write(b"RDP8bmp\x00")
        f.write(struct.pack("<I", 6))
        # Tile header: key1=1, key2=2, width=8, height=8
        f.write(struct.pack("<IIHH", 1, 2, 8, 8))
        # Only 10 bytes of pixel data, need 8*8*4=256
        f.write(bytes(10))
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 0
    assert len(parser.errors) > 0


def test_file_offset_first_tile(tmp_path, make_bin_file):
    """First tile's file_offset == 12 (after 8-byte magic + 4-byte version)."""
    tile = _make_tile_for_bin()
    path = make_bin_file([tile])
    parser = BinParser(str(path))
    tiles = parser.parse()
    assert len(tiles) == 1
    assert tiles[0].file_offset == 12


def test_bgra_to_rgba_conversion(tmp_path):
    """
    Tile pixel_data written as BGRA (200,100,50,255) →
    after parser's B<->R swap, RGBA should be (50,100,200,255).
    """
    # Write raw BGRA bytes (what the .bin format stores)
    bgra_pixel = bytes([200, 100, 50, 255])
    pixel_data_bgra = bgra_pixel * (8 * 8)

    path = tmp_path / "Cache0000.bin"
    with open(path, "wb") as f:
        f.write(b"RDP8bmp\x00")
        f.write(struct.pack("<I", 6))
        f.write(struct.pack("<IIHH", 1, 2, 8, 8))
        f.write(pixel_data_bgra)

    parser = BinParser(str(path))
    parser.allow_nonstandard_dims = True  # 8x8 is non-standard; accept for test
    tiles = parser.parse()
    assert len(tiles) == 1

    # After BGRA→RGBA: R=50, G=100, B=200, A=255
    result = tiles[0].pixel_data
    assert result[0] == 50    # R
    assert result[1] == 100   # G
    assert result[2] == 200   # B
    assert result[3] == 255   # A
