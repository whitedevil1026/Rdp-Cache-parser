"""
Shared pytest fixtures for the RDP Cache Parser test suite.
"""
import sys
import os
import struct

# Add project root to sys.path so all test files can import from project packages
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import numpy as np
from models.tile import Tile


@pytest.fixture
def solid_rgba_tile():
    """Return a solid RGBA 64x64 tile with default color (80,120,200,255)."""
    color = (80, 120, 200, 255)
    pixel_data = bytes(color) * 64 * 64
    return Tile(
        width=64,
        height=64,
        key1=1,
        key2=2,
        pixel_data=pixel_data,
        source_file="Cache0000.bin",
        source_path="C:/test/Cache0000.bin",
        tile_index=0,
        bpp=32,
        file_offset=12,
    )


@pytest.fixture
def solid_rgba_tile_src2():
    """Same tile but from a different source file — used for key-collision tests."""
    color = (80, 120, 200, 255)
    pixel_data = bytes(color) * 64 * 64
    return Tile(
        width=64,
        height=64,
        key1=1,
        key2=2,
        pixel_data=pixel_data,
        source_file="Cache0001.bin",
        source_path="C:/test/Cache0001.bin",
        tile_index=0,
        bpp=32,
        file_offset=12,
    )


@pytest.fixture
def noisy_rgba_tile():
    """Return a noisy 64x64 RGBA tile where R,G vary per pixel, B=200, A=255."""
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    r_vals = np.arange(64, dtype=np.uint8)
    g_vals = np.arange(64, dtype=np.uint8)
    arr[:, :, 0] = r_vals[np.newaxis, :]   # R varies across columns
    arr[:, :, 1] = g_vals[:, np.newaxis]   # G varies across rows
    arr[:, :, 2] = 200                      # B constant
    arr[:, :, 3] = 255                      # A constant
    pixel_data = arr.tobytes()
    return Tile(
        width=64,
        height=64,
        key1=3,
        key2=4,
        pixel_data=pixel_data,
        source_file="Cache0000.bin",
        source_path="C:/test/Cache0000.bin",
        tile_index=1,
        bpp=32,
        file_offset=12 + 12 + 64 * 64 * 4,
    )


@pytest.fixture
def make_bin_file(tmp_path):
    """
    Factory fixture: creates a valid Cache0000.bin in tmp_path with given tiles.

    Usage: path = make_bin_file(tiles)

    Format:
      - 8-byte magic b"RDP8bmp\\x00"
      - 4-byte version struct.pack("<I", 6)
      - For each tile: struct.pack("<IIHH", key1, key2, width, height) + pixel_data
        (pixel_data stored as BGRA so parser's B<->R swap produces original RGBA)
    """
    def _make(tiles):
        path = tmp_path / "Cache0000.bin"
        with open(path, "wb") as f:
            # File header
            f.write(b"RDP8bmp\x00")
            f.write(struct.pack("<I", 6))
            # Tiles
            for tile in tiles:
                # Tile header: key1 key2 width height
                f.write(struct.pack("<IIHH", tile.key1, tile.key2, tile.width, tile.height))
                # Pixel data stored BGRA (the parser will swap B<->R to get RGBA)
                # For test tiles whose pixel_data is already RGBA, store reversed (BGRA)
                arr = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(-1, 4).copy()
                arr[:, [0, 2]] = arr[:, [2, 0]]   # swap R<->B to make BGRA
                f.write(arr.tobytes())
        return path
    return _make


@pytest.fixture
def make_bmc_file_24(tmp_path):
    """
    Factory fixture: creates a bcache24.bmc file in tmp_path with given tiles.

    Each tile entry: 20-byte header struct.pack("<IIHHII", key1, key2, width, height, data_len, 0)
    followed by raw pixel_data (no palette for 24/32 bpp).
    """
    def _make(tiles, filename="bcache24.bmc"):
        path = tmp_path / filename
        with open(path, "wb") as f:
            for tile in tiles:
                data_len = len(tile.pixel_data)
                # Header: key1 key2 width height data_len params(0=uncompressed)
                f.write(struct.pack("<IIHHII", tile.key1, tile.key2,
                                    tile.width, tile.height, data_len, 0))
                f.write(tile.pixel_data)
        return path
    return _make
