"""
Tests for analysis/smart_reconstruct._estimate_screen_cols
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from analysis.smart_reconstruct import _estimate_screen_cols
from analysis.types import Block


def _make_blocks(n_cols_list):
    """Create a list of minimal Block objects with specified n_cols values."""
    return [Block(rows=[[]], first_idx=i, last_idx=i, n_rows=1, n_cols=nc)
            for i, nc in enumerate(n_cols_list)]


def test_estimate_1920():
    """blocks with n_cols=[30,30,30,29] → returns 30 (1920px screen)."""
    blocks = _make_blocks([30, 30, 30, 29])
    result = _estimate_screen_cols(blocks)
    assert result == 30


def test_estimate_2560():
    """blocks=[40,40,39] → returns 40 (2560px screen)."""
    blocks = _make_blocks([40, 40, 39])
    result = _estimate_screen_cols(blocks)
    assert result == 40


def test_estimate_1280():
    """blocks=[20,20,20] → returns 20 (was broken with old >=25 threshold)."""
    blocks = _make_blocks([20, 20, 20])
    result = _estimate_screen_cols(blocks)
    assert result == 20


def test_estimate_1366():
    """blocks=[21,21,21] → snaps to nearest standard 21 (1366px)."""
    blocks = _make_blocks([21, 21, 21])
    result = _estimate_screen_cols(blocks)
    assert result == 21


def test_estimate_fallback():
    """blocks=[] → returns 30 (the default)."""
    result = _estimate_screen_cols([])
    assert result == 30


def test_estimate_small_blocks_ignored():
    """blocks=[5,5,30,30] → picks 30, ignores blocks with n_cols < 15."""
    blocks = _make_blocks([5, 5, 30, 30])
    result = _estimate_screen_cols(blocks)
    assert result == 30


# ---------------------------------------------------------------------------
# Confidence model + caveat banner
# ---------------------------------------------------------------------------
from PIL import Image
from analysis.types import PositionedBlock
from analysis.smart_reconstruct import (
    _classify_screen_confidence, _add_caveat_banner, _BANNER_HEIGHT,
)


def _grid_block(n_rows, n_cols, first=0):
    rows = [list(range(n_cols)) for _ in range(n_rows)]
    return Block(rows=rows, first_idx=first, last_idx=first,
                 n_rows=n_rows, n_cols=n_cols)


def test_confidence_high_full_width_and_coverage():
    """Full-width anchor + >55% grid coverage → high confidence."""
    pb = PositionedBlock(_grid_block(10, 30), 0, 0)  # 300 tiles / 510 = 58%
    level, score, reasons = _classify_screen_confidence([pb], 30, 17)
    assert level == "high"
    assert 0.0 < score <= 0.95
    assert any("full-width anchor" in r for r in reasons)


def test_confidence_medium_partial_blocks():
    """No full-width anchor, ~33% coverage → medium confidence."""
    pb = PositionedBlock(_grid_block(10, 17), 0, 0)  # 170 tiles / 510 = 33%
    level, score, reasons = _classify_screen_confidence([pb], 30, 17)
    assert level == "medium"


def test_confidence_low_sparse():
    """Tiny coverage → low confidence."""
    pb = PositionedBlock(_grid_block(2, 5), 0, 0)  # 10 tiles / 510 = 2%
    level, score, reasons = _classify_screen_confidence([pb], 30, 17)
    assert level == "low"


def test_caveat_banner_adds_strip_above():
    """The banner is added above the content — width unchanged, height grows."""
    base = Image.new("RGB", (320, 240), (10, 20, 30))
    out = _add_caveat_banner(base, group_id=0, total_tiles=42,
                             level="high", score=0.9)
    assert out.size == (320, 240 + _BANNER_HEIGHT)
    # original content preserved below the banner
    assert out.getpixel((0, _BANNER_HEIGHT + 1)) == (10, 20, 30)
