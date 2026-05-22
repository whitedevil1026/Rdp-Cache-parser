"""
Tests for analysis/cluster.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from models.tile import Tile
from analysis.cluster import cluster_tiles_by_color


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


def test_cluster_empty():
    """cluster_tiles_by_color([]) == {}."""
    result = cluster_tiles_by_color([])
    assert result == {}


def test_cluster_identical_tiles():
    """5 tiles all with same pixel data → no crash, returns dict."""
    tiles = [_make_solid_tile(100, 100, 100, index=i) for i in range(5)]
    result = cluster_tiles_by_color(tiles, n_clusters=3)
    assert isinstance(result, dict)
    # All tiles should appear exactly once across all clusters
    all_indices = []
    for cluster_tiles in result.values():
        all_indices.extend(cluster_tiles)
    assert sorted(all_indices) == list(range(5))


def test_cluster_distinct_tiles():
    """
    3 tiles with clearly different colors (all-red, all-blue, all-green)
    → 3 clusters, each tile in a different cluster.
    """
    tiles = [
        _make_solid_tile(255, 0, 0, index=0),    # red
        _make_solid_tile(0, 255, 0, index=1),    # green
        _make_solid_tile(0, 0, 255, index=2),    # blue
    ]
    result = cluster_tiles_by_color(tiles, n_clusters=3)
    # Each tile should end up in its own cluster
    assert isinstance(result, dict)
    # Collect all clusters that have exactly 1 tile
    single_clusters = [cl for cl in result.values() if len(cl) == 1]
    assert len(single_clusters) == 3


def test_cluster_less_tiles_than_clusters():
    """2 tiles, n_clusters=5 → no crash, n_clusters clamped to 2."""
    tiles = [
        _make_solid_tile(200, 50, 50, index=0),
        _make_solid_tile(50, 50, 200, index=1),
    ]
    # n_clusters=5 but only 2 tiles → should clamp internally and not crash
    result = cluster_tiles_by_color(tiles, n_clusters=5)
    assert isinstance(result, dict)
    # Total tiles across all clusters == 2
    total = sum(len(v) for v in result.values())
    assert total == 2
