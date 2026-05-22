"""
Typed data containers shared across the analysis layer.

These replace the loose dictionaries previously used in smart_reconstruct.py.
They are pure data — no logic — so every downstream consumer (reconstruction,
OCR, reporting, confidence display) can rely on typed fields instead of
guessing dict keys.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class Block:
    """The smallest atomic reconstructed unit — a contiguous grid of tiles.

    ``rows`` is the authoritative structure: a list of rows, each row a list
    of tile indices (left-to-right) into the tile list the block was built
    from.  ``first_idx`` / ``last_idx`` are file-order indices used for
    temporal grouping.
    """
    rows: List[List[int]]
    first_idx: int
    last_idx: int
    n_rows: int
    n_cols: int
    source_file: str = ""
    confidence: float = 0.0

    @property
    def tile_indices(self) -> List[int]:
        """Flat list of every tile index in the block, row-major order."""
        return [idx for row in self.rows for idx in row]

    @property
    def total_tiles(self) -> int:
        return sum(len(r) for r in self.rows)


@dataclass
class PositionedBlock:
    """A Block placed at a (row, col) offset on a screen grid."""
    block: Block
    screen_row: int
    screen_col: int


@dataclass
class PlacementScore:
    """Explains why a tile/block was suggested for a position.

    Carried by every stitch-canvas suggestion so an analyst can see the
    reasoning behind a placement rather than trusting an opaque number.
    """
    file_order_score: float = 0.0
    edge_score: float = 0.0
    color_score: float = 0.0
    confidence: float = 0.0
    reasons: List[str] = field(default_factory=list)


@dataclass
class ScreenHypothesis:
    """A positioned collection of blocks representing one inferred screen state.

    The word "hypothesis" is deliberate — this is an inference from file order
    and visual matching, not a timestamped fact.
    """
    group_id: int
    positioned_blocks: List[PositionedBlock]
    screen_cols: int
    screen_rows: int
    confidence: float = 0.0
    notes: str = ""

    @property
    def total_tiles(self) -> int:
        return sum(pb.block.total_tiles for pb in self.positioned_blocks)
