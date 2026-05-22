"""
Tests for edge-matched block placement (analysis/smart_reconstruct).

_position_group_edge_aware glues blocks together by matching their border
pixels instead of guessing positions from file order.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.tile import Tile
from analysis.types import Block
from analysis.smart_reconstruct import _position_group_edge_aware


def _solid_tile(idx, c):
    return Tile(
        width=64, height=64, key1=idx, key2=idx,
        pixel_data=bytes([c, c, c, 255]) * 64 * 64,
        source_file="Cache0000.bin", source_path="Cache0000.bin",
        tile_index=idx, file_offset=idx,
    )


def _grid_block(tile_ids, n_cols):
    rows = [tile_ids[i:i + n_cols] for i in range(0, len(tile_ids), n_cols)]
    return Block(rows=rows, first_idx=min(tile_ids), last_idx=max(tile_ids),
                 n_rows=len(rows), n_cols=n_cols)


def test_single_block_at_origin():
    tiles = [_solid_tile(i, 128) for i in range(8)]
    block = _grid_block(list(range(8)), n_cols=4)
    placed = _position_group_edge_aware(tiles, [block], [0])
    assert len(placed) == 1
    assert (placed[0].screen_row, placed[0].screen_col) == (0, 0)


def test_matching_edges_stack_vertically():
    """Two same-colour blocks have matching borders → B placed directly below A
    (verified edge match), not spread by file-index arithmetic."""
    tiles = [_solid_tile(i, 128) for i in range(16)]
    block_a = _grid_block(list(range(0, 8)), n_cols=4)    # 2 rows x 4 cols
    block_b = _grid_block(list(range(8, 16)), n_cols=4)   # 2 rows x 4 cols
    placed = _position_group_edge_aware(tiles, [block_a, block_b], [0, 1])
    assert len(placed) == 2
    positions = {(pb.screen_row, pb.screen_col) for pb in placed}
    # one block at the top, the other exactly n_rows (2) below it, same column
    assert positions == {(0, 0), (2, 0)}


def test_unmatched_blocks_fall_back_without_crash():
    """Blocks with very different colours share no edge → file-order fallback
    still returns a position for every block."""
    tiles = [_solid_tile(i, 30) for i in range(8)] + \
            [_solid_tile(i, 220) for i in range(8, 16)]
    block_a = _grid_block(list(range(0, 8)), n_cols=4)
    block_b = _grid_block(list(range(8, 16)), n_cols=4)
    placed = _position_group_edge_aware(tiles, [block_a, block_b], [0, 1])
    assert len(placed) == 2


def test_empty_group_returns_empty():
    assert _position_group_edge_aware([], [], []) == []
