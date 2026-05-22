"""
LEGACY MODULE — superseded by analysis/smart_reconstruct.py.

Kept for reference only.  Do not add new features here.
smart_reconstruct.py covers everything this module does plus:
  - auto-detected screen resolution
  - temporal grouping
  - screen-level composites
  - numpy-accelerated BGRA conversion

This file may be removed in a future version.
"""
import os
import numpy as np
from PIL import Image
from models.tile import Tile
from analysis.strip_detector import (
    detect_strips, arrange_strip_to_row, _get_rgb, _edge_scores
)


def find_connected_blocks(tiles: list[Tile], threshold: float = 100.0) -> list[list[list[int]]]:
    """
    Find all connected blocks from a list of non-blank tiles.

    Returns: list of blocks, each block is a list of rows,
             each row is a list of tile indices (left-to-right).
             Sorted by total tile count (largest first).
    """
    strips = detect_strips(tiles, threshold)
    h_strips = [s for s in strips
                if s['type'] in ('horizontal', 'mixed') and len(s['indices']) >= 3]
    h_strips.sort(key=lambda s: s['indices'][0])

    if not h_strips:
        return []

    arranged = [arrange_strip_to_row(s) for s in h_strips]

    blocks = []
    current_block = [arranged[0]]
    current_meta = [h_strips[0]]

    for i in range(1, len(arranged)):
        prev_row = current_block[-1]
        curr_row = arranged[i]
        prev_strip = current_meta[-1]
        curr_strip = h_strips[i]

        gap = curr_strip['indices'][0] - prev_strip['indices'][-1]
        max_w = max(len(prev_row), len(curr_row))
        min_w = min(len(prev_row), len(curr_row))
        width_ratio = min_w / max_w if max_w > 0 else 0

        connected = False
        if gap <= 5 and width_ratio > 0.5:
            vm = vc = 0
            for k in range(min(len(prev_row), len(curr_row), 8)):
                t1, t2 = tiles[prev_row[k]], tiles[curr_row[k]]
                if t1.width != t2.width or t1.height != t2.height:
                    continue
                d1, d2 = _get_rgb(t1), _get_rgb(t2)
                vf = float(np.mean((d1[-1, :, :] - d2[0, :, :]) ** 2))
                vr = float(np.mean((d2[-1, :, :] - d1[0, :, :]) ** 2))
                vc += 1
                if min(vf, vr) < threshold:
                    vm += 1
            connected = vc >= 2 and vm >= vc * 0.5

        if connected:
            current_block.append(curr_row)
            current_meta.append(curr_strip)
        else:
            if len(current_block) >= 2:
                blocks.append(current_block[:])
            current_block = [curr_row]
            current_meta = [curr_strip]

    if len(current_block) >= 2:
        blocks.append(current_block[:])

    blocks.sort(key=lambda b: sum(len(r) for r in b), reverse=True)
    return blocks


def render_block(tiles: list[Tile], block: list[list[int]]) -> Image.Image:
    """
    Render a connected block as a PIL Image.

    Each row may have different width — the image width is the max row width.
    Missing cells are left as dark gray.
    """
    if not block:
        return None

    # Get tile dimensions from first tile
    first_tile = tiles[block[0][0]]
    tw, th = first_tile.width, first_tile.height

    max_cols = max(len(row) for row in block)
    n_rows = len(block)

    img_w = max_cols * tw
    img_h = n_rows * th

    # Dark background for missing tiles
    img = Image.new('RGB', (img_w, img_h), (30, 30, 40))

    for r, row in enumerate(block):
        for c, tile_idx in enumerate(row):
            tile = tiles[tile_idx]
            # Convert BGRA to RGBA
            data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
                tile.height, tile.width, 4
            )
            rgb = data[:, :, :3]  # BGR -> just take RGB (already in correct order from parser)
            tile_img = Image.fromarray(rgb, 'RGB')
            img.paste(tile_img, (c * tw, r * th))

    return img


def auto_reconstruct(tiles: list[Tile], output_dir: str,
                     min_block_tiles: int = 20,
                     threshold: float = 100.0) -> list[str]:
    """
    Automatically reconstruct screen fragments from cache tiles.

    1. Detects sequential strips from file order
    2. Groups into connected blocks
    3. Renders each block as a PNG

    Args:
        tiles: list of non-blank Tile objects
        output_dir: directory to save PNG files
        min_block_tiles: minimum tiles in a block to render (skip tiny fragments)
        threshold: MSE threshold for edge matching

    Returns: list of saved file paths
    """
    os.makedirs(output_dir, exist_ok=True)

    blocks = find_connected_blocks(tiles, threshold)

    saved = []
    for i, block in enumerate(blocks):
        total_tiles = sum(len(row) for row in block)
        if total_tiles < min_block_tiles:
            continue

        img = render_block(tiles, block)
        if img is None:
            continue

        n_rows = len(block)
        max_cols = max(len(row) for row in block)
        filename = f"block_{i:02d}_{n_rows}rows_{max_cols}cols_{total_tiles}tiles.png"
        filepath = os.path.join(output_dir, filename)
        img.save(filepath)
        saved.append(filepath)

    return saved


def auto_reconstruct_full(tiles: list[Tile], output_dir: str,
                          screen_w: int = 1920, screen_h: int = 1088,
                          threshold: float = 100.0) -> str:
    """
    Build a single composite image from all blocks.

    Places blocks top-to-bottom in the output image.
    Returns path to saved composite image.
    """
    os.makedirs(output_dir, exist_ok=True)

    blocks = find_connected_blocks(tiles, threshold)
    if not blocks:
        return ""

    # Get tile dimensions
    first_tile = tiles[blocks[0][0][0]]
    tw, th = first_tile.width, first_tile.height

    # Calculate total height needed
    total_rows = 0
    for block in blocks:
        total_tiles = sum(len(row) for row in block)
        if total_tiles < 10:
            continue
        total_rows += len(block)
        total_rows += 1  # gap between blocks

    img_w = screen_w
    img_h = max(total_rows * th, screen_h)

    composite = Image.new('RGB', (img_w, img_h), (30, 30, 40))

    current_y = 0
    for block in blocks:
        total_tiles = sum(len(row) for row in block)
        if total_tiles < 10:
            continue

        block_img = render_block(tiles, block)
        if block_img:
            composite.paste(block_img, (0, current_y))
            current_y += block_img.height + th  # gap between blocks

    filepath = os.path.join(output_dir, "reconstructed_composite.png")
    composite.save(filepath)
    return filepath
