"""
Tests for parsers/rle_decoder.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from parsers.rle_decoder import decode_rle, RleDecodeError


def test_rle_decode_error_exists():
    """RleDecodeError can be imported and is a subclass of ValueError."""
    assert issubclass(RleDecodeError, ValueError)


def test_bg_run_basic():
    """
    REGULAR_BG_RUN opcode 0x0, low nibble=4 → run of length 4.
    For bpp=1, width=4, height=1, the output should be 4 bytes.
    """
    # Command byte: high nibble=0 (REGULAR_BG_RUN), low nibble=4 (length=4)
    data = bytes([0x04])
    result = decode_rle(data, width=4, height=1, bpp=1)
    assert len(result) == 4


def test_color_run_truncated_raises():
    """
    COLOR_RUN opcode 0x4, low nibble=1 (length=1) but no color bytes follow
    → should raise RleDecodeError.
    """
    # Command byte: high nibble=4 (REGULAR_COLOR_RUN), low nibble=1 (length=1)
    # No color bytes follow → truncated
    data = bytes([0x41])
    with pytest.raises(RleDecodeError):
        decode_rle(data, width=4, height=4, bpp=4)


def test_dithered_run_truncated_raises():
    """
    DITHERED_RUN opcode 0x9, low nibble=1 (length=1) with only one byte of
    the expected two color bytes → should raise RleDecodeError.
    """
    # Command byte: high nibble=9 (LITE_DITHERED_RUN), low nibble=1 (length=1)
    # bpp=4, so need 8 bytes for two colors, but only 1 byte provided
    data = bytes([0x91, 0x00])
    with pytest.raises(RleDecodeError):
        decode_rle(data, width=4, height=4, bpp=4)


def test_output_length():
    """
    Valid complete RLE stream for a 4x4 1bpp tile using REGULAR_BG_RUN.
    A single REGULAR_BG_RUN with length=16 covers the entire 4*4=16 pixels.
    Output length should == 16.
    """
    # REGULAR_BG_RUN: opcode=0, length from low nibble: 0x00 means use next byte
    # Next byte value V means length = V + 16
    # We want length=16, so V = 0 → b'\x00\x00\x00'
    # Command: 0x00 (BG_RUN, low nibble=0 → read next byte: 0x00 → length=0+16=16)
    data = bytes([0x00, 0x00])
    result = decode_rle(data, width=4, height=4, bpp=1)
    assert len(result) == 16
