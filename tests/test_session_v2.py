"""
Tests for session v2 save/load with stable_id (Item 6).

These tests exercise the save_session() and load_session() logic by importing
the functions directly from stitch_canvas and calling them with a minimal
stub object that provides the required attributes.
"""
import json
import os
import pytest
from models.tile import Tile
from gui import stitch_canvas as sc_module


def _make_tile(index: int, source_file: str = "Cache0000.bin",
               source_path: str = "/data/Cache0000.bin",
               offset: int = 0) -> Tile:
    """Create a non-blank 64×64 RGBA tile (varied pixel data so is_blank=False)."""
    import numpy as np
    arr = np.zeros((64, 64, 4), dtype=np.uint8)
    # Unique R channel per tile so tiles are visually distinct and non-blank
    arr[:, :, 0] = (index * 37 + 50) % 256
    arr[:, :, 1] = 120
    arr[:, :, 2] = 200
    arr[:, :, 3] = 255
    return Tile(
        width=64, height=64,
        key1=index, key2=0,
        pixel_data=arr.tobytes(),
        source_file=source_file,
        source_path=source_path,
        tile_index=index,
        file_offset=offset,
    )


class _CanvasStub:
    """Minimal stub that satisfies save_session/load_session attribute access."""

    def __init__(self, tiles):
        self.all_tiles = tiles
        self.non_blank_tiles = [t for t in tiles if not t.is_blank]
        self.grid_cols = 30
        self.grid_rows = 17
        self.grid: dict = {}
        self._status_msgs: list[str] = []

    # Minimal stubs for methods called by load_session
    def _draw_empty_grid(self):
        pass

    def _refresh_palette(self):
        pass

    # canvas_status.setText stub
    class _CanvasStatus:
        def __init__(self):
            self.last = ""
        def setText(self, msg):
            self.last = msg

    def __init_subclass__(cls, **kwargs):
        pass

    def _ensure_canvas_status(self):
        if not hasattr(self, 'canvas_status'):
            self.canvas_status = self._CanvasStatus()

    # Edge matcher stub needed by load_session
    class _MatcherStub:
        def mark_used(self, idx):
            pass
        def unmark_used(self, idx):
            pass

    @property
    def matcher(self):
        return self._MatcherStub()


def _make_stub(tiles) -> _CanvasStub:
    s = _CanvasStub(tiles)
    s.canvas_status = _CanvasStub._CanvasStatus()
    return s


# Grab the actual functions from the module (not bound to any class)
_save_session = sc_module.StitchCanvas.save_session
_load_session = sc_module.StitchCanvas.load_session


class TestSessionV2:
    def test_save_writes_version_2(self, tmp_path):
        tiles = [_make_tile(i, offset=i * 1000) for i in range(3)]
        stub = _make_stub(tiles)
        # Place tiles 0 and 2 on the grid
        stub.grid = {(0, 0): 0, (0, 1): 2}

        path = str(tmp_path / "session.json")
        _save_session(stub, path)

        with open(path) as f:
            data = json.load(f)

        assert data["version"] == 2
        assert "grid" in data
        assert isinstance(data["grid"], list)
        assert len(data["grid"]) == 2

    def test_save_v2_contains_stable_id(self, tmp_path):
        tiles = [_make_tile(0, offset=0x1000), _make_tile(1, offset=0x2000)]
        stub = _make_stub(tiles)
        stub.grid = {(0, 0): 0, (0, 1): 1}

        path = str(tmp_path / "session.json")
        _save_session(stub, path)

        with open(path) as f:
            data = json.load(f)

        sids = {e["stable_id"] for e in data["grid"]}
        expected = {tiles[0].stable_id, tiles[1].stable_id}
        assert sids == expected

    def test_load_v2_restores_by_stable_id(self, tmp_path):
        tiles = [_make_tile(i, offset=i * 0x1000) for i in range(5)]
        stub = _make_stub(tiles)

        # Save with tiles 1 and 3
        stub.grid = {(0, 0): 1, (1, 2): 3}
        path = str(tmp_path / "session.json")
        _save_session(stub, path)

        # Load into fresh stub with same tiles
        stub2 = _make_stub(tiles)
        _load_session(stub2, path)

        assert (0, 0) in stub2.grid
        assert (1, 2) in stub2.grid
        assert stub2.grid[(0, 0)] == 1
        assert stub2.grid[(1, 2)] == 3

    def test_load_v1_legacy_backward_compat(self, tmp_path):
        """Version 1 sessions (int-keyed grid) should still load."""
        tiles = [_make_tile(i) for i in range(4)]
        stub = _make_stub(tiles)

        # Manually write a v1-style session
        v1_data = {
            "version": 1,
            "grid_cols": 30,
            "grid_rows": 17,
            "source_files": ["Cache0000.bin"],
            "grid": {"0,0": 0, "0,1": 2},
        }
        path = str(tmp_path / "v1.json")
        with open(path, "w") as f:
            json.dump(v1_data, f)

        _load_session(stub, path)
        assert (0, 0) in stub.grid
        assert (0, 1) in stub.grid
        assert stub.grid[(0, 0)] == 0
        assert stub.grid[(0, 1)] == 2

    def test_load_v2_skips_missing_stable_id(self, tmp_path):
        """Entries whose stable_id is not in current tiles should be skipped."""
        tiles = [_make_tile(0, offset=0)]
        stub = _make_stub(tiles)

        # Manually write v2 session with a bogus stable_id
        v2_data = {
            "version": 2,
            "grid_cols": 30,
            "grid_rows": 17,
            "source_files": ["Cache0000.bin"],
            "grid": [
                {"row": 0, "col": 0, "stable_id": "nonexistent::0::0x00000000"},
            ],
        }
        path = str(tmp_path / "bad_sid.json")
        with open(path, "w") as f:
            json.dump(v2_data, f)

        _load_session(stub, path)
        # Nothing should have been placed
        assert len(stub.grid) == 0

    def test_save_v2_source_files_list(self, tmp_path):
        """saved source_files should list all unique source files."""
        tiles = [
            _make_tile(0, source_file="a.bin"),
            _make_tile(1, source_file="b.bin"),
            _make_tile(2, source_file="a.bin"),
        ]
        stub = _make_stub(tiles)
        stub.grid = {(0, 0): 0}

        path = str(tmp_path / "session.json")
        _save_session(stub, path)

        with open(path) as f:
            data = json.load(f)

        assert set(data["source_files"]) == {"a.bin", "b.bin"}
