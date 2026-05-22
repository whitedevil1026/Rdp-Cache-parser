"""
Image exporter for RDP cache tiles.
Supports exporting individual tiles as BMP/PNG and generating collage images.
A forensic JSON sidecar (<image>.json) is written alongside every collage,
mapping each tile's pixel position back to its full source provenance.
"""
import json
import os
import math
from datetime import datetime, timezone
from PIL import Image
from models.tile import Tile

_TOOL_VERSION = "0.17.0"


class ImageExporter:
    """Export parsed tiles as images and collages."""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def tile_to_image(self, tile: Tile) -> Image.Image:
        """Convert a Tile object to a PIL Image."""
        img = Image.frombytes("RGBA", (tile.width, tile.height), tile.pixel_data)
        return img

    def export_tile(self, tile: Tile, fmt: str = "png") -> str:
        """Export a single tile as an image file.

        Returns the output file path.
        """
        filename = f"tile_{tile.source_file}_{tile.tile_index:05d}.{fmt}"
        filepath = os.path.join(self.output_dir, filename)
        img = self.tile_to_image(tile)
        img.save(filepath)
        return filepath

    def export_all_tiles(
        self, tiles: list[Tile], fmt: str = "png",
        skip_blank: bool = False, callback=None
    ) -> tuple[list[str], list[dict]]:
        """Export all tiles as individual image files.

        Args:
            tiles: List of Tile objects.
            fmt: Image format (png, bmp).
            skip_blank: If True, skip blank (all-black/all-white) tiles.
            callback: Optional callable(current, total) for progress updates.

        Returns (saved_paths, failures) where failures is a list of dicts with
        {source_file, source_path, tile_index, file_offset, stable_id, error}.
        """
        paths = []
        failures = []
        total = len(tiles)
        for i, tile in enumerate(tiles):
            if skip_blank and tile.is_blank:
                if callback:
                    callback(i + 1, total)
                continue
            try:
                path = self.export_tile(tile, fmt)
                paths.append(path)
            except Exception as exc:
                failures.append({
                    "source_file": tile.source_file,
                    "source_path": tile.source_path,
                    "tile_index": tile.tile_index,
                    "file_offset": tile.file_offset,
                    "stable_id": tile.stable_id,
                    "error": str(exc),
                })
            if callback:
                callback(i + 1, total)
        return paths, failures

    def create_collage(
        self,
        tiles: list[Tile],
        tiles_per_row: int = 64,
        skip_blank: bool = False,
        output_name: str = "collage.png",
        callback=None,
    ) -> tuple[str, list[dict]]:
        """Create a single collage image from all tiles arranged in a grid.

        Args:
            tiles: List of Tile objects.
            tiles_per_row: Number of tiles per row in the collage.
            skip_blank: Skip blank tiles.
            output_name: Output filename.
            callback: Optional callable(current, total) for progress.

        Returns:
            ``(filepath, paste_failures)`` where ``filepath`` is the saved
            collage path (empty string if no tiles to render) and
            ``paste_failures`` is a list of per-tile failure dicts containing
            ``{source_file, source_path, tile_index, file_offset, stable_id, error}``.
        """
        filtered = [t for t in tiles if not (skip_blank and t.is_blank)]

        if not filtered:
            return "", []

        # Determine tile dimensions (use the most common size)
        tile_w = max(set(t.width for t in filtered), key=lambda w: sum(1 for t in filtered if t.width == w))
        tile_h = max(set(t.height for t in filtered), key=lambda h: sum(1 for t in filtered if t.height == h))

        num_tiles = len(filtered)
        cols = min(tiles_per_row, num_tiles)
        rows = math.ceil(num_tiles / cols)

        collage_w = cols * tile_w
        collage_h = rows * tile_h

        collage = Image.new("RGBA", (collage_w, collage_h), (0, 0, 0, 255))

        paste_failures = []
        placement_records: list[dict] = []
        for i, tile in enumerate(filtered):
            row = i // cols
            col = i % cols
            x = col * tile_w
            y = row * tile_h

            try:
                img = self.tile_to_image(tile)
                # Resize if tile doesn't match the grid cell size
                if img.width != tile_w or img.height != tile_h:
                    img = img.resize((tile_w, tile_h), Image.NEAREST)
                collage.paste(img, (x, y))
                placement_records.append({
                    "row": row,
                    "col": col,
                    "x": x,
                    "y": y,
                    "width": tile.width,
                    "height": tile.height,
                    "stable_id": tile.stable_id,
                    "source_file": tile.source_file,
                    "source_path": tile.source_path,
                    "tile_index": tile.tile_index,
                    "file_offset": tile.file_offset,
                    "key_hex": tile.key_hex,
                    "bpp": tile.bpp,
                })
            except Exception as exc:
                paste_failures.append({
                    "source_file": tile.source_file,
                    "source_path": tile.source_path,
                    "tile_index": tile.tile_index,
                    "file_offset": tile.file_offset,
                    "stable_id": tile.stable_id,
                    "error": str(exc),
                })

            if callback:
                callback(i + 1, num_tiles)

        filepath = os.path.join(self.output_dir, output_name)
        collage.save(filepath)

        # Write forensic sidecar JSON alongside the collage image
        self._write_sidecar(filepath, output_name, placement_records)

        return filepath, paste_failures

    @staticmethod
    def _write_sidecar(image_path: str, image_name: str,
                       placement_records: list[dict]) -> None:
        """Write a .json forensic sidecar next to *image_path*.

        The sidecar maps every tile's pixel coordinates in the output image
        back to its full source provenance (source file, byte offset, key).
        """
        sidecar = {
            "tool": "rdp-cache-parser",
            "version": _TOOL_VERSION,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_image": image_name,
            "tile_count": len(placement_records),
            "tiles": placement_records,
        }
        sidecar_path = os.path.splitext(image_path)[0] + ".json"
        try:
            with open(sidecar_path, "w", encoding="utf-8") as f:
                json.dump(sidecar, f, indent=2)
        except OSError:
            pass  # Non-fatal — sidecar is optional

    def create_collage_by_source(
        self,
        tiles: list[Tile],
        tiles_per_row: int = 64,
        skip_blank: bool = False,
        callback=None,
    ) -> tuple[list[str], list[dict]]:
        """Create separate collage images grouped by source file.

        Returns (paths, failures) where failures is a list of per-tile error dicts.
        """
        # Group tiles by source file
        groups: dict[str, list[Tile]] = {}
        for tile in tiles:
            source = tile.source_file or "unknown"
            groups.setdefault(source, []).append(tile)

        paths = []
        all_failures = []
        for source, group_tiles in groups.items():
            safe_name = source.replace(".", "_").replace(" ", "_")
            name = f"collage_{safe_name}.png"
            result = self.create_collage(
                group_tiles, tiles_per_row, skip_blank, name, callback
            )
            if result:
                path, failures = result
                if path:
                    paths.append(path)
                all_failures.extend(failures)

        return paths, all_failures
