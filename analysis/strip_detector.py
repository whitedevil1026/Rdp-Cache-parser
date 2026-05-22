"""
Sequential strip detector for RDP cache tiles.

RDP bitmap cache stores tiles in screen order:
- Consecutive tiles in the file are often adjacent on screen
- Strips of ~30 tiles = one screen row (1920/64 = 30 columns)
- Consecutive strips often stack vertically (screen rows top to bottom)
- Some strips zigzag (alternating left/right direction)

This module detects these strips and arranges them into a 2D grid
BEFORE edge matching, giving the auto-fill a huge head start.
"""
import numpy as np
from models.tile import Tile


def _get_rgb(tile: Tile) -> np.ndarray:
    """Get tile pixel data as float32 RGB array (h, w, 3)."""
    return np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
        tile.height, tile.width, 4
    )[:, :, :3].astype(np.float32)


def _edge_scores(d1: np.ndarray, d2: np.ndarray) -> tuple:
    """
    Compute 4 directional edge match scores between two tile arrays.
    Returns (h_fwd, h_rev, v_fwd, v_rev) where:
    - h_fwd: t2 goes to the RIGHT of t1
    - h_rev: t2 goes to the LEFT of t1
    - v_fwd: t2 goes BELOW t1
    - v_rev: t2 goes ABOVE t1
    """
    h_fwd = float(np.mean((d1[:, -1, :] - d2[:, 0, :]) ** 2))
    h_rev = float(np.mean((d2[:, -1, :] - d1[:, 0, :]) ** 2))
    v_fwd = float(np.mean((d1[-1, :, :] - d2[0, :, :]) ** 2))
    v_rev = float(np.mean((d2[-1, :, :] - d1[0, :, :]) ** 2))
    return h_fwd, h_rev, v_fwd, v_rev


def detect_strips(tiles: list[Tile], threshold: float = 100.0) -> list[dict]:
    """
    Detect sequential strips of adjacent tiles.

    Returns list of strip dicts:
    {
        'indices': [tile indices in the non_blank list],
        'directions': ['right'/'left'/'below'/'above' for each consecutive pair],
        'type': 'horizontal' / 'vertical' / 'mixed'
    }
    """
    if len(tiles) < 2:
        return []

    strips = []
    current_indices = [0]
    current_dirs = []

    for i in range(1, len(tiles)):
        t1 = tiles[i - 1]
        t2 = tiles[i]

        # Different sized tiles can't be adjacent
        if t1.width != t2.width or t1.height != t2.height:
            if len(current_indices) >= 2:
                strips.append(_make_strip(current_indices, current_dirs))
            current_indices = [i]
            current_dirs = []
            continue

        d1 = _get_rgb(t1)
        d2 = _get_rgb(t2)
        h_fwd, h_rev, v_fwd, v_rev = _edge_scores(d1, d2)

        best = min(h_fwd, h_rev, v_fwd, v_rev)
        direction = ['right', 'left', 'below', 'above'][
            [h_fwd, h_rev, v_fwd, v_rev].index(best)
        ]

        if best < threshold:
            current_indices.append(i)
            current_dirs.append(direction)
        else:
            if len(current_indices) >= 2:
                strips.append(_make_strip(current_indices, current_dirs))
            current_indices = [i]
            current_dirs = []

    if len(current_indices) >= 2:
        strips.append(_make_strip(current_indices, current_dirs))

    return strips


def _make_strip(indices: list[int], directions: list[str]) -> dict:
    """Create a strip dict with type classification."""
    h_count = sum(1 for d in directions if d in ('right', 'left'))
    v_count = sum(1 for d in directions if d in ('below', 'above'))

    if h_count > v_count * 2:
        strip_type = 'horizontal'
    elif v_count > h_count * 2:
        strip_type = 'vertical'
    else:
        strip_type = 'mixed'

    return {
        'indices': indices[:],
        'directions': directions[:],
        'type': strip_type,
    }


def arrange_strip_to_row(strip: dict) -> list[int]:
    """
    Given a horizontal strip, arrange tile indices left-to-right.

    Handles zigzag patterns (alternating right/left directions).
    Returns ordered list of tile indices from leftmost to rightmost.
    """
    indices = strip['indices']
    directions = strip['directions']

    if len(indices) <= 1:
        return indices[:]

    # Build a linked list: for each tile, track what's to its left and right
    # Start with first tile at position 0, then place others relative to it
    positions = {indices[0]: 0}

    for i, direction in enumerate(directions):
        prev_idx = indices[i]
        next_idx = indices[i + 1]
        prev_pos = positions[prev_idx]

        if direction == 'right':
            # next tile is to the RIGHT of prev
            positions[next_idx] = prev_pos + 1
        elif direction == 'left':
            # next tile is to the LEFT of prev
            positions[next_idx] = prev_pos - 1
        elif direction == 'below':
            # treat as right for horizontal arrangement (same row continues)
            positions[next_idx] = prev_pos + 1
        elif direction == 'above':
            positions[next_idx] = prev_pos + 1
        else:
            positions[next_idx] = prev_pos + 1

    # Sort by position to get left-to-right order
    sorted_tiles = sorted(positions.items(), key=lambda x: x[1])
    return [idx for idx, pos in sorted_tiles]


def build_grid_from_strips(tiles: list[Tile], grid_cols: int = 30,
                           grid_rows: int = 17,
                           threshold: float = 100.0) -> dict:
    """
    Build a (row, col) -> tile_index grid by:
    1. Detecting sequential strips from file order
    2. Finding connected blocks (strips that connect vertically)
    3. ONLY placing verified connected blocks (not random strips)
    4. Leaves gaps for edge matching to fill later

    Conservative: only places tiles we're SURE about.
    Returns: dict mapping (row, col) -> tile_index
    """
    strips = detect_strips(tiles, threshold)
    if not strips:
        return {}

    # Get all horizontal/mixed strips with at least 3 tiles
    h_strips = [s for s in strips
                if s['type'] in ('horizontal', 'mixed') and len(s['indices']) >= 3]

    # Sort by file position (important for vertical connection detection)
    h_strips.sort(key=lambda s: s['indices'][0])

    if not h_strips:
        return {}

    # Arrange each strip into a left-to-right row
    arranged_rows = []
    for strip in h_strips:
        row = arrange_strip_to_row(strip)
        if len(row) > grid_cols:
            row = row[:grid_cols]
        arranged_rows.append(row)

    # Find connected blocks: groups of consecutive strips that match vertically
    blocks = []
    current_block = [arranged_rows[0]]
    current_strips = [h_strips[0]]

    for i in range(1, len(arranged_rows)):
        prev_row = current_block[-1]
        curr_row = arranged_rows[i]
        prev_strip = current_strips[-1]
        curr_strip = h_strips[i]

        # Must be close in file order
        gap = curr_strip['indices'][0] - prev_strip['indices'][-1]
        if gap > 5:
            if len(current_block) >= 2:
                blocks.append(current_block[:])
            current_block = [curr_row]
            current_strips = [curr_strip]
            continue

        # Must have similar width
        width_ratio = min(len(prev_row), len(curr_row)) / max(len(prev_row), len(curr_row))
        if width_ratio < 0.6:
            if len(current_block) >= 2:
                blocks.append(current_block[:])
            current_block = [curr_row]
            current_strips = [curr_strip]
            continue

        # Check vertical edge match
        v_matches = 0
        v_checks = 0
        for k in range(min(len(prev_row), len(curr_row), 8)):
            t1 = tiles[prev_row[k]]
            t2 = tiles[curr_row[k]]
            if t1.width != t2.width or t1.height != t2.height:
                continue
            d1 = _get_rgb(t1)
            d2 = _get_rgb(t2)
            v_fwd = float(np.mean((d1[-1, :, :] - d2[0, :, :]) ** 2))
            v_rev = float(np.mean((d2[-1, :, :] - d1[0, :, :]) ** 2))
            v_checks += 1
            if min(v_fwd, v_rev) < threshold:
                v_matches += 1

        if v_checks >= 2 and v_matches >= v_checks * 0.5:
            current_block.append(curr_row)
            current_strips.append(curr_strip)
        else:
            if len(current_block) >= 2:
                blocks.append(current_block[:])
            current_block = [curr_row]
            current_strips = [curr_strip]

    if len(current_block) >= 2:
        blocks.append(current_block[:])

    if not blocks:
        return {}

    # Sort blocks by total tiles (largest = most complete screen region)
    blocks.sort(key=lambda b: sum(len(r) for r in b), reverse=True)

    # Place blocks onto the grid
    # Each block is a group of verified connected rows
    grid = {}
    used_tiles = set()
    next_row = 0

    for block in blocks:
        if next_row >= grid_rows:
            break

        for row_data in block:
            if next_row >= grid_rows:
                break

            for col, tile_idx in enumerate(row_data):
                if col >= grid_cols:
                    break
                if tile_idx not in used_tiles:
                    grid[(next_row, col)] = tile_idx
                    used_tiles.add(tile_idx)

            next_row += 1

    return grid
