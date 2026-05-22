"""
Tests for models/tile.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from models.tile import Tile


def _make_tile(**kwargs):
    """Helper to create a Tile with sensible defaults."""
    defaults = dict(
        width=64,
        height=64,
        key1=1,
        key2=2,
        pixel_data=bytes(4) * 64 * 64,
        source_file="Cache0000.bin",
        source_path="C:/test/Cache0000.bin",
        tile_index=0,
        bpp=32,
        file_offset=12,
    )
    defaults.update(kwargs)
    return Tile(**defaults)


def test_stable_id_unique_across_sources():
    """Two tiles with same tile_index but different source_path have different stable_ids."""
    t1 = _make_tile(source_path="C:/test/Cache0000.bin", tile_index=0, file_offset=12)
    t2 = _make_tile(source_path="C:/test/Cache0001.bin", tile_index=0, file_offset=12)
    assert t1.stable_id != t2.stable_id


def test_stable_id_unique_across_offsets():
    """Two tiles with same source and tile_index but different file_offset have different stable_ids."""
    t1 = _make_tile(source_path="C:/test/Cache0000.bin", tile_index=0, file_offset=12)
    t2 = _make_tile(source_path="C:/test/Cache0000.bin", tile_index=0, file_offset=500)
    assert t1.stable_id != t2.stable_id


def test_is_blank_solid_black():
    """Tile with all-zero pixel data is blank."""
    pixel_data = bytes(4 * 64 * 64)  # all zeros
    t = _make_tile(pixel_data=pixel_data)
    assert t.is_blank is True


def test_is_blank_solid_color():
    """Tile with uniform color (50,50,50,255) is blank."""
    color = (50, 50, 50, 255)
    pixel_data = bytes(color) * 64 * 64
    t = _make_tile(pixel_data=pixel_data)
    assert t.is_blank is True


def test_is_blank_noisy():
    """Tile where R,G,B vary across 0-255 is NOT blank."""
    import numpy as np
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    # R varies 0-63 across columns, G varies 0-63 across rows, B = 128, A = 255
    for y in range(64):
        for x in range(64):
            arr[y, x, 0] = x * 4     # R: 0..252
            arr[y, x, 1] = y * 4     # G: 0..252
            arr[y, x, 2] = 128
            arr[y, x, 3] = 255
    pixel_data = arr.tobytes()
    t = _make_tile(pixel_data=pixel_data)
    assert t.is_blank is False


def test_is_blank_partial_uniform():
    """First 1024 bytes all zeros but rest is noisy — should NOT be blank (old bug)."""
    import numpy as np
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    # First 4 rows (256 pixels = 1024 bytes) are all zeros
    # Remaining 60 rows have varying colors
    for y in range(4, 64):
        for x in range(64):
            arr[y, x, 0] = (x * 4) % 256
            arr[y, x, 1] = (y * 4) % 256
            arr[y, x, 2] = 128
            arr[y, x, 3] = 255
    pixel_data = arr.tobytes()
    t = _make_tile(pixel_data=pixel_data)
    assert t.is_blank is False


def test_key_hex():
    """key1=0xDEAD, key2=0xBEEF → key_hex == '0000DEAD0000BEEF'."""
    t = _make_tile(key1=0xDEAD, key2=0xBEEF)
    assert t.key_hex == "0000DEAD0000BEEF"


def test_data_size():
    """pixel_data of 100 bytes → data_size == 100."""
    t = _make_tile(width=5, height=5, pixel_data=bytes(100))
    assert t.data_size == 100
