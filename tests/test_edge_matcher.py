"""
Tests for analysis/edge_matcher.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from models.tile import Tile
from analysis.edge_matcher import EdgeMatcher


def _make_solid_tile(r, g, b, index=0):
    """Create a 64x64 solid-color RGBA tile."""
    pixel_data = bytes([r, g, b, 255]) * 64 * 64
    return Tile(
        width=64,
        height=64,
        key1=index,
        key2=index,
        pixel_data=pixel_data,
        source_file="Cache0000.bin",
        source_path="C:/test/Cache0000.bin",
        tile_index=index,
        bpp=32,
        file_offset=12 + index * (12 + 64 * 64 * 4),
    )


def _make_n_tiles(n):
    """Create n tiles with varying colors."""
    tiles = []
    for i in range(n):
        r = (i * 37) % 256
        g = (i * 71) % 256
        b = (i * 113) % 256
        tiles.append(_make_solid_tile(r, g, b, index=i))
    return tiles


def test_precompute_n0():
    """EdgeMatcher([]) → precompute() does not crash."""
    matcher = EdgeMatcher([])
    matcher.precompute()  # should not raise
    assert matcher.n == 0


def test_precompute_n1():
    """One tile → precompute() OK, find_right_neighbor returns []."""
    tile = _make_solid_tile(100, 150, 200, index=0)
    matcher = EdgeMatcher([tile])
    matcher.precompute()
    results = matcher.find_right_neighbor(0)
    assert results == []


def test_precompute_n2():
    """Two tiles → precompute() OK, find_right_neighbor returns at most 1 result."""
    tiles = _make_n_tiles(2)
    matcher = EdgeMatcher(tiles)
    matcher.precompute()
    results = matcher.find_right_neighbor(0)
    assert isinstance(results, list)
    assert len(results) <= 1


def test_precompute_n30():
    """30 tiles → precompute() completes without error."""
    tiles = _make_n_tiles(30)
    matcher = EdgeMatcher(tiles)
    matcher.precompute()
    assert matcher.tops is not None
    assert matcher.tops.shape[0] == 30


def test_precompute_n31():
    """31 tiles → precompute() OK (was crashing before fix due to argpartition)."""
    tiles = _make_n_tiles(31)
    matcher = EdgeMatcher(tiles)
    matcher.precompute()  # must not raise
    assert matcher.n == 31


def test_mark_unmark_used():
    """Mark tile 0 as used → find_right_neighbor(1, exclude_used=True) may exclude 0."""
    tiles = _make_n_tiles(5)
    matcher = EdgeMatcher(tiles)
    matcher.precompute()

    # Mark tile 0 as used
    matcher.mark_used(0)
    assert matcher.is_used(0) is True

    # Find neighbors of tile 1, excluding used — tile 0 should not appear
    results = matcher.find_right_neighbor(1, exclude_used=True)
    found_indices = [idx for idx, score in results]
    assert 0 not in found_indices

    # Unmark and verify it could now appear
    matcher.unmark_used(0)
    assert matcher.is_used(0) is False


def test_lookup_cache_skips_sentinels():
    """
    For n=2 tiles, unused cache slots (sentinel -1) do not appear in results.
    The cache has size NEIGHBOR_CACHE_SIZE=30 but only n-1=1 valid slot.
    """
    tiles = _make_n_tiles(2)
    matcher = EdgeMatcher(tiles)
    matcher.precompute()

    results = matcher.find_right_neighbor(0)
    # No result should have a negative index
    for idx, score in results:
        assert idx >= 0


def test_strip_width_default_is_one():
    """EdgeMatcher defaults to a 1px edge strip."""
    matcher = EdgeMatcher(_make_n_tiles(3))
    assert matcher.strip_width == 1


def test_strip_width_configurable():
    """A wider strip width is accepted and stored."""
    matcher = EdgeMatcher(_make_n_tiles(3), strip_width=5)
    assert matcher.strip_width == 5
    assert matcher.precompute() is True
    # edge arrays still have the common per-tile length (64), strip is averaged
    assert matcher.tops.shape == (3, 64, 3)


def test_strip_width_clamped_to_minimum():
    """strip_width below 1 is clamped to 1, never zero/negative."""
    assert EdgeMatcher(_make_n_tiles(2), strip_width=0).strip_width == 1
    assert EdgeMatcher(_make_n_tiles(2), strip_width=-3).strip_width == 1
