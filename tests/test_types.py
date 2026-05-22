"""
Tests for analysis/types.py — the typed reconstruction data containers.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analysis.types import Block, PositionedBlock, PlacementScore, ScreenHypothesis


def _block(rows, first=0, last=0):
    return Block(rows=rows, first_idx=first, last_idx=last,
                 n_rows=len(rows), n_cols=max((len(r) for r in rows), default=0))


def test_block_tile_indices_flattens_row_major():
    b = _block([[1, 2, 3], [4, 5]])
    assert b.tile_indices == [1, 2, 3, 4, 5]


def test_block_total_tiles():
    b = _block([[1, 2, 3], [4, 5], [6]])
    assert b.total_tiles == 6


def test_block_empty_rows():
    b = _block([[]])
    assert b.tile_indices == []
    assert b.total_tiles == 0


def test_block_defaults():
    b = _block([[1]])
    assert b.source_file == ""
    assert b.confidence == 0.0


def test_positioned_block_holds_offsets():
    b = _block([[1, 2]])
    pb = PositionedBlock(block=b, screen_row=3, screen_col=7)
    assert pb.screen_row == 3
    assert pb.screen_col == 7
    assert pb.block is b


def test_placement_score_defaults():
    ps = PlacementScore()
    assert ps.reasons == []
    assert ps.confidence == 0.0
    # reasons list is per-instance, not shared
    ps.reasons.append("x")
    assert PlacementScore().reasons == []


def test_screen_hypothesis_total_tiles():
    b1 = _block([[1, 2], [3, 4]])
    b2 = _block([[5, 6, 7]])
    h = ScreenHypothesis(
        group_id=0,
        positioned_blocks=[
            PositionedBlock(b1, 0, 0),
            PositionedBlock(b2, 2, 0),
        ],
        screen_cols=30,
        screen_rows=17,
    )
    assert h.total_tiles == 7
    assert h.notes == ""
