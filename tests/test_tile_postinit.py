"""
Tests for Tile.__post_init__ validation (Item 1).
"""
import pytest
from models.tile import Tile


def _make_pixel_data(w: int = 64, h: int = 64) -> bytes:
    """Return valid RGBA pixel data for a w×h tile."""
    return bytes(w * h * 4)


class TestTilePostInit:
    def test_valid_tile_constructs(self):
        """A well-formed tile should construct without error."""
        t = Tile(
            width=64,
            height=64,
            key1=1,
            key2=2,
            pixel_data=_make_pixel_data(64, 64),
            source_file="Cache0000.bin",
            tile_index=0,
        )
        assert t.width == 64
        assert t.height == 64

    def test_zero_width_raises(self):
        """Width == 0 should raise ValueError."""
        with pytest.raises(ValueError, match="invalid tile dimensions"):
            Tile(
                width=0,
                height=64,
                key1=0,
                key2=0,
                pixel_data=b"",
            )

    def test_zero_height_raises(self):
        """Height == 0 should raise ValueError."""
        with pytest.raises(ValueError, match="invalid tile dimensions"):
            Tile(
                width=64,
                height=0,
                key1=0,
                key2=0,
                pixel_data=b"",
            )

    def test_negative_width_raises(self):
        """Negative width should raise ValueError."""
        with pytest.raises(ValueError, match="invalid tile dimensions"):
            Tile(
                width=-1,
                height=64,
                key1=0,
                key2=0,
                pixel_data=_make_pixel_data(64, 64),
            )

    def test_pixel_data_too_short_raises(self):
        """pixel_data shorter than w*h*4 should raise ValueError."""
        with pytest.raises(ValueError, match="pixel_data size mismatch"):
            Tile(
                width=64,
                height=64,
                key1=0,
                key2=0,
                pixel_data=bytes(64 * 64 * 4 - 1),  # one byte short
            )

    def test_pixel_data_too_long_raises(self):
        """pixel_data longer than w*h*4 should raise ValueError."""
        with pytest.raises(ValueError, match="pixel_data size mismatch"):
            Tile(
                width=64,
                height=64,
                key1=0,
                key2=0,
                pixel_data=bytes(64 * 64 * 4 + 1),  # one byte too many
            )

    def test_nonstandard_size_valid(self):
        """Non-64×64 tiles are allowed if pixel_data matches."""
        t = Tile(
            width=32,
            height=32,
            key1=0,
            key2=0,
            pixel_data=bytes(32 * 32 * 4),
        )
        assert t.width == 32
        assert t.height == 32

    def test_error_message_includes_context(self):
        """Error message should include source_file and tile_index."""
        with pytest.raises(ValueError) as exc_info:
            Tile(
                width=64,
                height=64,
                key1=0,
                key2=0,
                pixel_data=b"short",
                source_file="Cache0001.bin",
                tile_index=42,
                file_offset=0x1000,
            )
        msg = str(exc_info.value)
        assert "Cache0001.bin" in msg
        assert "42" in msg
