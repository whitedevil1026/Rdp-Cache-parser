"""
Tile data model for RDP cache bitmap tiles.
"""
from dataclasses import dataclass, field


@dataclass
class Tile:
    """Represents a single bitmap tile extracted from an RDP cache file."""
    width: int
    height: int
    key1: int
    key2: int
    pixel_data: bytes  # Raw RGBA pixel data (after conversion)
    source_file: str = ""        # basename of the source cache file
    source_path: str = ""        # absolute path — used for chain-of-custody / stable identity
    tile_index: int = 0
    bpp: int = 32                # Original bits per pixel
    file_offset: int = 0         # Byte offset within source file (forensic traceability)
    ocr_text: str = ""           # recognised text (populated by the OCR pass)
    ocr_indicators: list = field(default_factory=list)  # ForensicIndicator list

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"invalid tile dimensions: {self.width}x{self.height}")
        expected = self.width * self.height * 4
        actual = len(self.pixel_data or b"")
        if actual != expected:
            raise ValueError(
                f"pixel_data size mismatch for {self.source_file} tile "
                f"{self.tile_index} @ {self.file_offset:#010x}: "
                f"got {actual}, expected {expected}"
            )

    @property
    def key_hex(self) -> str:
        return f"{self.key1:08X}{self.key2:08X}"

    @property
    def data_size(self) -> int:
        return len(self.pixel_data)

    @property
    def stable_id(self) -> str:
        """Stable forensic identity string.

        Combines the absolute source path (or basename as fallback), tile index,
        and file offset so that tiles from different source files never share a key,
        even if their tile_index values collide (which they will when multiple
        cache files are loaded — every file starts tile_index at 0).
        """
        src = self.source_path or self.source_file or "unknown"
        return f"{src}::{self.tile_index}::{self.file_offset:#010x}"

    @property
    def is_blank(self) -> bool:
        """Check if tile is solid/near-uniform colour across the full tile.

        Uses numpy RGB standard deviation and unique-colour count over the
        entire pixel_data.  This avoids false-blanks from:
          - tiles with constant red but varying green/blue (old single-channel check)
          - tiles whose first 1024 bytes are uniform but lower rows contain content
        """
        if not self.pixel_data:
            return True
        import numpy as np
        arr = np.frombuffer(self.pixel_data, dtype=np.uint8).reshape(
            self.height, self.width, 4
        )
        rgb = arr[:, :, :3]
        # Blank when *both* variance is tiny AND very few distinct colours.
        # Using 'or' would flag gradient tiles; 'and' is stricter but safer.
        std = float(rgb.std())
        if std >= 4.0:
            return False
        unique_colours = len(np.unique(rgb.reshape(-1, 3), axis=0))
        return unique_colours <= 4
