"""
Parser for RDP Cache .bin files (Cache0000.bin through Cache0005.bin).
These files are used by Windows 7+ RDP clients.

File format:
- 12-byte file header: 8-byte magic "RDP8bmp\0" + 4-byte version (uint32 LE)
- Repeating tile entries:
  - 12-byte tile header: key1(u32) + key2(u32) + width(u16) + height(u16)
  - Pixel data: width * height * 4 bytes (32-bit BGRA, top-down row order)

Note: .bin tiles are stored top-down (unlike .bmc files, which use the
classic Windows DIB bottom-up row order and require row-flipping).  Real
sample inspection confirms .bin needs only a B<->R channel swap.
"""
import struct
import os
from models.tile import Tile

MAGIC = b"RDP8bmp\x00"
FILE_HEADER_SIZE = 12
TILE_HEADER_SIZE = 12
BYTES_PER_PIXEL = 4


class BinParser:
    """Parses Cache####.bin files from the RDP bitmap cache."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.tiles: list[Tile] = []
        self.errors: list[str] = []
        self.version = 0
        self.allow_nonstandard_dims: bool = False
        self._size_warning: str = ""

    def validate(self) -> bool:
        """Check if file has valid RDP8bmp header."""
        try:
            size = os.path.getsize(self.filepath)
            if size > 500 * 1024 * 1024:  # 500 MB
                self._size_warning = (
                    f"Large file ({size / 1024 / 1024:.0f} MB): "
                    "parsing may use significant RAM"
                )
            else:
                self._size_warning = ""
            with open(self.filepath, "rb") as f:
                magic = f.read(8)
                return magic == MAGIC
        except (IOError, OSError) as e:
            self.errors.append(f"Cannot read file: {e}")
            return False

    def parse(self) -> list[Tile]:
        """Parse the .bin file and extract all tiles."""
        self.tiles = []
        self.errors = []

        if not os.path.exists(self.filepath):
            self.errors.append(f"File not found: {self.filepath}")
            return self.tiles

        filesize = os.path.getsize(self.filepath)
        if filesize < FILE_HEADER_SIZE:
            self.errors.append(f"File too small ({filesize} bytes)")
            return self.tiles

        try:
            with open(self.filepath, "rb") as f:
                # Read and validate file header
                magic = f.read(8)
                if magic != MAGIC:
                    self.errors.append(
                        f"Invalid magic: {magic!r} (expected {MAGIC!r})"
                    )
                    return self.tiles

                self.version = struct.unpack("<I", f.read(4))[0]
                # Known versions: 0x03 (original), 0x04 (Server 2008 R2 SP1), 0x06 (Win10/11)

                tile_index = 0
                while True:
                    # Record offset before reading header
                    tile_offset = f.tell()
                    header_data = f.read(TILE_HEADER_SIZE)
                    if len(header_data) < TILE_HEADER_SIZE:
                        break  # End of file

                    key1, key2, width, height = struct.unpack(
                        "<IIHH", header_data
                    )

                    # Sanity checks
                    if width == 0 or height == 0:
                        # Skip zero-dimension tiles but continue parsing
                        self.errors.append(
                            f"Tile {tile_index}: zero dimension ({width}x{height}), skipping"
                        )
                        tile_index += 1
                        continue

                    if width > 512 or height > 512:
                        self.errors.append(
                            f"Tile {tile_index}: unreasonable size ({width}x{height}), stopping"
                        )
                        break

                    # Non-standard dimension policy
                    if width != 64 or height != 64:
                        if not self.allow_nonstandard_dims:
                            self.errors.append(
                                f"non-standard tile size {width}x{height} at offset "
                                f"{tile_offset:#010x}, skipping"
                            )
                            # Seek past the pixel data to stay in sync
                            f.seek(tile_offset + TILE_HEADER_SIZE + width * height * BYTES_PER_PIXEL)
                            tile_index += 1
                            continue
                        else:
                            self.errors.append(
                                f"non-standard tile size {width}x{height} (accepted)"
                            )

                    # Read pixel data (BGRA, 4 bytes per pixel)
                    data_size = width * height * BYTES_PER_PIXEL
                    pixel_data = f.read(data_size)

                    if len(pixel_data) < data_size:
                        self.errors.append(
                            f"Tile {tile_index}: truncated data "
                            f"(got {len(pixel_data)}, expected {data_size})"
                        )
                        break

                    # Convert BGRA to RGBA (with horizontal flip)
                    rgba_data = self._bgra_to_rgba(
                        pixel_data, width, height
                    )

                    try:
                        tile = Tile(
                            width=width,
                            height=height,
                            key1=key1,
                            key2=key2,
                            pixel_data=rgba_data,
                            source_file=self.filename,
                            source_path=os.path.abspath(self.filepath),
                            tile_index=tile_index,
                            bpp=32,
                            file_offset=tile_offset,
                        )
                    except ValueError as e:
                        self.errors.append(f"Tile {tile_index}: construction error: {e}")
                        tile_index += 1
                        continue
                    self.tiles.append(tile)
                    tile_index += 1

        except (IOError, OSError) as e:
            self.errors.append(f"Read error: {e}")
        except struct.error as e:
            self.errors.append(f"Parse error: {e}")

        return self.tiles

    @staticmethod
    def _bgra_to_rgba(data: bytes, width: int, height: int) -> bytes:
        """Convert BGRA pixel data to RGBA.

        .bin tiles are stored top-down, left-to-right (unlike .bmc which
        is bottom-up). We only need to swap B and R channels.
        """
        import numpy as np
        arr = np.frombuffer(data, dtype=np.uint8).reshape(-1, 4).copy()
        arr[:, [0, 2]] = arr[:, [2, 0]]  # Swap B↔R in one vectorized op
        return arr.tobytes()

    def get_stats(self) -> dict:
        """Return parsing statistics."""
        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        return {
            "file": self.filename,
            "version": self.version,
            "total_tiles": len(self.tiles),
            "non_blank_tiles": non_blank,
            "blank_tiles": len(self.tiles) - non_blank,
            "errors": len(self.errors),
            "size_warning": self._size_warning,
        }
