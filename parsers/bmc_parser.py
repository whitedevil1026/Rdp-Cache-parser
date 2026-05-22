"""
Parser for RDP Cache .bmc files (bcache2.bmc, bcache22.bmc, bcache24.bmc).
These files are used by older Windows RDP clients (Vista, Server 2008).

File format:
- No file-level header.
- Repeating tile entries:
  - 20-byte tile header:
    key1(u32) + key2(u32) + width(u16) + height(u16) + data_len(u32) + params(u32)
  - For 8bpp: 1024-byte color palette before pixel data
  - Pixel data: data_len bytes (may be RLE compressed)

Color depth is encoded in the filename:
  bcache2.bmc  -> 8 bpp  (1 byte/pixel)
  bcache22.bmc -> 16 bpp (2 bytes/pixel, RGB565)
  bcache24.bmc -> 24 bpp (3 bytes/pixel, BGR) or 32 bpp (4 bytes/pixel, BGRA)
"""
import struct
import os
from models.tile import Tile
from parsers.rle_decoder import decode_rle

TILE_HEADER_SIZE = 20
COMPRESSION_FLAG = 0x08


def _bpp_from_filename(filename: str) -> tuple[int, int]:
    """Determine the *default* bits-per-pixel from the .bmc filename.

    Returns (bpp_bits, bytes_per_pixel).

    For bcache24.bmc this is only a fallback — the actual depth must be
    confirmed per-tile from the payload size (see _detect_tile_bpp()).
    """
    name = filename.lower()
    if "bcache24" in name:
        return 32, 4   # May actually be 24 bpp — confirmed per-tile
    elif "bcache22" in name:
        return 16, 2
    elif "bcache2" in name:
        return 8, 1
    else:
        return 32, 4


def _detect_tile_bpp(data_len: int, width: int, height: int,
                     is_compressed: bool,
                     default_bpp_bits: int,
                     default_bytes_per_pixel: int) -> tuple[int, int]:
    """Infer the actual bits-per-pixel for an uncompressed tile from data_len.

    For uncompressed tiles the byte count is deterministic:
      data_len == width * height * bytes_per_pixel

    Compressed tiles cannot be inferred this way; the filename-based default
    is used instead.

    Returns (bpp_bits, bytes_per_pixel).
    """
    if is_compressed or width == 0 or height == 0:
        return default_bpp_bits, default_bytes_per_pixel

    pixels = width * height
    if data_len == pixels * 4:
        return 32, 4
    elif data_len == pixels * 3:
        return 24, 3
    elif data_len == pixels * 2:
        return 16, 2
    elif data_len == pixels:
        return 8, 1
    # Ambiguous length — fall back to filename default
    return default_bpp_bits, default_bytes_per_pixel


class BmcParser:
    """Parses bcache##.bmc files from the RDP bitmap cache."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.tiles: list[Tile] = []
        self.errors: list[str] = []
        self.bpp_bits, self.bytes_per_pixel = _bpp_from_filename(self.filename)
        self.allow_nonstandard_dims: bool = False
        self._size_warning: str = ""

    def validate(self) -> bool:
        """Check if file looks like a valid .bmc file."""
        try:
            size = os.path.getsize(self.filepath)
            if size > 500 * 1024 * 1024:  # 500 MB
                self._size_warning = (
                    f"Large file ({size / 1024 / 1024:.0f} MB): "
                    "parsing may use significant RAM"
                )
            else:
                self._size_warning = ""
            return size >= TILE_HEADER_SIZE
        except (IOError, OSError):
            return False

    def parse(self) -> list[Tile]:
        """Parse the .bmc file and extract all tiles."""
        self.tiles = []
        self.errors = []

        if not os.path.exists(self.filepath):
            self.errors.append(f"File not found: {self.filepath}")
            return self.tiles

        filesize = os.path.getsize(self.filepath)
        if filesize < TILE_HEADER_SIZE:
            self.errors.append(f"File too small ({filesize} bytes)")
            return self.tiles

        try:
            with open(self.filepath, "rb") as f:
                tile_index = 0

                while f.tell() + TILE_HEADER_SIZE <= filesize:
                    tile_offset = f.tell()
                    header_data = f.read(TILE_HEADER_SIZE)
                    if len(header_data) < TILE_HEADER_SIZE:
                        break

                    key1, key2, width, height, data_len, tile_params = struct.unpack(
                        "<IIHHII", header_data
                    )

                    is_compressed = bool(tile_params & COMPRESSION_FLAG)

                    # Determine actual bpp per-tile (critical for bcache24.bmc which
                    # can be either 24 or 32 bpp depending on the session).
                    tile_bpp_bits, tile_bytes_per_pixel = _detect_tile_bpp(
                        data_len, width, height, is_compressed,
                        self.bpp_bits, self.bytes_per_pixel
                    )

                    # Calculate the full payload extent BEFORE any bounds or
                    # dimension checks so we can seek past bad entries safely.
                    palette_len = 1024 if tile_bytes_per_pixel == 1 else 0
                    payload_end = f.tell() + palette_len + data_len

                    if payload_end > filesize:
                        self.errors.append(
                            f"Tile {tile_index} @ {tile_offset:#x}: "
                            f"payload extends beyond EOF "
                            f"(needs {payload_end}, file is {filesize})"
                        )
                        break

                    if width > 512 or height > 512:
                        self.errors.append(
                            f"Tile {tile_index} @ {tile_offset:#x}: "
                            f"unreasonable size ({width}x{height})"
                        )
                        f.seek(payload_end)
                        tile_index += 1
                        continue

                    # Zero-dimension entries: seek past payload to stay in sync.
                    if width == 0 or height == 0:
                        self.errors.append(
                            f"Tile {tile_index} @ {tile_offset:#x}: "
                            f"zero dimension ({width}x{height}), skipping"
                        )
                        f.seek(payload_end)
                        tile_index += 1
                        continue

                    # Non-standard dimension policy
                    if width != 64 or height != 64:
                        if not self.allow_nonstandard_dims:
                            self.errors.append(
                                f"non-standard tile size {width}x{height} at offset "
                                f"{tile_offset:#010x}, skipping"
                            )
                            f.seek(payload_end)
                            tile_index += 1
                            continue
                        else:
                            self.errors.append(
                                f"non-standard tile size {width}x{height} (accepted)"
                            )

                    # For 8bpp, read palette
                    palette = None
                    if tile_bytes_per_pixel == 1:
                        palette = f.read(1024)
                        if len(palette) < 1024:
                            self.errors.append(
                                f"Tile {tile_index}: truncated palette"
                            )
                            break

                    # Read pixel data
                    raw_data = f.read(data_len)
                    if len(raw_data) < data_len:
                        self.errors.append(
                            f"Tile {tile_index}: truncated data "
                            f"(got {len(raw_data)}, expected {data_len})"
                        )
                        break

                    # Decompress if needed
                    if is_compressed:
                        try:
                            pixel_data = decode_rle(
                                raw_data, width, height, tile_bytes_per_pixel
                            )
                        except Exception as e:
                            self.errors.append(
                                f"Tile {tile_index}: RLE decode error: {e}"
                            )
                            tile_index += 1
                            continue
                    else:
                        pixel_data = raw_data

                    # Convert to RGBA using the per-tile bpp
                    rgba_data = self._convert_to_rgba(
                        pixel_data, width, height, palette, tile_bytes_per_pixel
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
                            bpp=tile_bpp_bits,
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

    def _convert_to_rgba(
        self, data: bytes, width: int, height: int,
        palette: bytes | None, bytes_per_pixel: int | None = None
    ) -> bytes:
        """Convert pixel data from native format to RGBA.

        bytes_per_pixel overrides self.bytes_per_pixel when supplied (used for
        per-tile bpp detection on bcache24.bmc files).
        """
        bpp = bytes_per_pixel if bytes_per_pixel is not None else self.bytes_per_pixel

        if bpp == 4:
            # BGRA -> RGBA (bottom-up to top-down)
            return self._bgra_to_rgba(data, width, height)

        elif bpp == 3:
            return self._bgr_to_rgba(data, width, height)

        elif bpp == 2:
            return self._rgb565_to_rgba(data, width, height)

        elif bpp == 1 and palette:
            # Indexed -> RGBA using palette
            return self._indexed_to_rgba(data, width, height, palette)

        else:
            # Fallback: treat as grayscale
            rgba = bytearray(width * height * 4)
            for i in range(min(len(data), width * height)):
                rgba[i * 4] = data[i]
                rgba[i * 4 + 1] = data[i]
                rgba[i * 4 + 2] = data[i]
                rgba[i * 4 + 3] = 255
            return bytes(rgba)

    @staticmethod
    def _bgra_to_rgba(data: bytes, width: int, height: int) -> bytes:
        """Convert BGRA bottom-up to RGBA top-down."""
        row_size = width * 4
        rows = []
        for y in range(height - 1, -1, -1):
            offset = y * row_size
            row = bytearray(data[offset : offset + row_size])
            for x in range(0, row_size, 4):
                row[x], row[x + 2] = row[x + 2], row[x]  # swap B and R
            rows.append(bytes(row))
        return b"".join(rows)

    @staticmethod
    def _bgr_to_rgba(data: bytes, width: int, height: int) -> bytes:
        """Convert BGR bottom-up to RGBA top-down."""
        row_size_src = width * 3
        rgba = bytearray(width * height * 4)
        for y_dst in range(height):
            y_src = height - 1 - y_dst
            for x in range(width):
                src_off = y_src * row_size_src + x * 3
                dst_off = (y_dst * width + x) * 4
                if src_off + 2 < len(data):
                    rgba[dst_off] = data[src_off + 2]      # R
                    rgba[dst_off + 1] = data[src_off + 1]  # G
                    rgba[dst_off + 2] = data[src_off]      # B
                    rgba[dst_off + 3] = 255                 # A
        return bytes(rgba)

    @staticmethod
    def _rgb565_to_rgba(data: bytes, width: int, height: int) -> bytes:
        """Convert RGB565 bottom-up to RGBA top-down."""
        row_size_src = width * 2
        rgba = bytearray(width * height * 4)
        for y_dst in range(height):
            y_src = height - 1 - y_dst
            for x in range(width):
                src_off = y_src * row_size_src + x * 2
                dst_off = (y_dst * width + x) * 4
                if src_off + 1 < len(data):
                    pixel = data[src_off] | (data[src_off + 1] << 8)
                    r = ((pixel >> 11) & 0x1F) << 3
                    g = ((pixel >> 5) & 0x3F) << 2
                    b = (pixel & 0x1F) << 3
                    rgba[dst_off] = r
                    rgba[dst_off + 1] = g
                    rgba[dst_off + 2] = b
                    rgba[dst_off + 3] = 255
        return bytes(rgba)

    @staticmethod
    def _indexed_to_rgba(
        data: bytes, width: int, height: int, palette: bytes
    ) -> bytes:
        """Convert 8bpp indexed color to RGBA using palette."""
        row_size_src = width
        rgba = bytearray(width * height * 4)
        for y_dst in range(height):
            y_src = height - 1 - y_dst
            for x in range(width):
                src_off = y_src * row_size_src + x
                dst_off = (y_dst * width + x) * 4
                if src_off < len(data):
                    idx = data[src_off]
                    pal_off = idx * 4
                    if pal_off + 3 < len(palette):
                        rgba[dst_off] = palette[pal_off + 2]      # R
                        rgba[dst_off + 1] = palette[pal_off + 1]  # G
                        rgba[dst_off + 2] = palette[pal_off]      # B
                        rgba[dst_off + 3] = 255
        return bytes(rgba)

    def get_stats(self) -> dict:
        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        return {
            "file": self.filename,
            "bpp": self.bpp_bits,
            "total_tiles": len(self.tiles),
            "non_blank_tiles": non_blank,
            "blank_tiles": len(self.tiles) - non_blank,
            "errors": len(self.errors),
            "size_warning": self._size_warning,
        }
