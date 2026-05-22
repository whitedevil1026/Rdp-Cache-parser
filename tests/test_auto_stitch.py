"""
Tests for analysis/auto_stitch.py — the edge-match screen stitcher.
"""
import sys
import os
import tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from models.tile import Tile
from analysis.auto_stitch import (
    EdgeStitcher, render_stitch, _add_match_banner, _match_level,
    stitch_reconstruct, _BANNER_H,
)


def _screen_tiles(rows, cols):
    """Build a synthetic screen sliced into 64x64 tiles in row-major order.

    A smooth, non-wrapping 2D sine/cosine pattern makes every tile's borders
    continuous with its neighbours (so edge matching has a real, correct answer
    to find) while keeping enough local variation that tiles are not blank.
    """
    H, W = rows * 64, cols * 64
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    g = 128.0 + 90.0 * np.sin(xx / 40.0) + 60.0 * np.cos(yy / 35.0)
    g = np.clip(g, 0, 255)
    big = np.zeros((H, W, 4), np.uint8)
    big[:, :, 0] = g.astype(np.uint8)
    big[:, :, 1] = (255.0 - g).astype(np.uint8)
    big[:, :, 2] = np.clip(60.0 + g / 2.0, 0, 255).astype(np.uint8)
    big[:, :, 3] = 255
    tiles, idx = [], 0
    for r in range(rows):
        for c in range(cols):
            sub = big[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64, :].copy()
            tiles.append(Tile(
                width=64, height=64, key1=idx, key2=idx,
                pixel_data=sub.tobytes(), source_file="S.bin",
                source_path="S.bin", tile_index=idx, file_offset=idx,
            ))
            idx += 1
    return tiles


def test_match_level_thresholds():
    assert _match_level(90.0) == "high"
    assert _match_level(70.0) == "medium"
    assert _match_level(40.0) == "low"


def test_stitcher_fills_grid_and_reports_match():
    tiles = _screen_tiles(4, 5)  # 20 tiles, continuous edges
    stitcher = EdgeStitcher(tiles, grid_cols=5, grid_rows=4)
    res = stitcher.stitch()
    # most tiles should be placed
    assert res["placed"] >= 10
    # continuous gradient edges => high mean match percentage
    assert res["mean_match"] > 60.0
    assert 0.0 <= res["coverage"] <= 100.0
    # every placed cell records a match percentage (or None if isolated)
    for v in res["match_pct"].values():
        assert v is None or 0.0 <= v <= 100.0


def test_render_stitch_size():
    tiles = _screen_tiles(2, 3)
    grid = {(0, 0): 0, (0, 1): 1, (1, 0): 3}
    img = render_stitch(tiles, grid, grid_cols=3, grid_rows=2)
    assert img.size == (3 * 64, 2 * 64)


def test_match_banner_adds_strip():
    tiles = _screen_tiles(2, 2)
    img = render_stitch(tiles, {(0, 0): 0}, 2, 2)
    out = _add_match_banner(img, slide_no=1, total_slides=3,
                            mean_match=88.0, coverage=70.0, placed=12)
    assert out.size == (img.width, img.height + _BANNER_H)


def test_stitch_reconstruct_empty_tiles():
    with tempfile.TemporaryDirectory() as tmp:
        res = stitch_reconstruct([], tmp)
        assert res == {"slides": [], "paths": []}


def test_stitch_reconstruct_writes_slides():
    """A synthetic screen large enough to form blocks produces a stitched
    slide PNG with a match percentage."""
    tiles = _screen_tiles(6, 30)  # 180 tiles — enough for block detection
    with tempfile.TemporaryDirectory() as tmp:
        res = stitch_reconstruct(tiles, tmp)
        # at least one slide rendered
        assert len(res["paths"]) >= 1
        for p in res["paths"]:
            assert os.path.isfile(p)
        for s in res["slides"]:
            assert 0.0 <= s["mean_match"] <= 100.0
