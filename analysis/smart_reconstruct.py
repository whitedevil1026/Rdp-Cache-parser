"""
Smart screen reconstruction from RDP cache tiles.

Improvements over auto_reconstruct.py:
1. Cross-block matching: connects blocks that are vertically/horizontally adjacent
2. Screen position estimation: determines WHERE each block belongs on the 1920x1088 screen
3. Latest-wins compositing: when blocks overlap, most recent (highest file index) wins
4. Super-block assembly: merges connected blocks into larger fragments

Key insight: RDP sends tiles in raster order (left-to-right, top-to-bottom) for each
screen update. Connected blocks from strip_detector represent verified screen rectangles.
By matching blocks to each other, we can reconstruct larger screen regions.

Blocks are typed `Block` objects and positioned blocks are typed
`PositionedBlock` objects (see analysis/types.py).
"""
import json
import os
import numpy as np
from datetime import datetime, timezone
from PIL import Image
from models.tile import Tile
from analysis.types import Block, PositionedBlock, ScreenHypothesis
from analysis.strip_detector import detect_strips, arrange_strip_to_row, _get_rgb

_TOOL_VERSION = "0.18.0"


# ---------------------------------------------------------------------------
#  Step 1: Detect connected blocks (same as auto_reconstruct but with metadata)
# ---------------------------------------------------------------------------

def _find_blocks_with_meta(tiles, threshold=100.0):
    """
    Find connected blocks with position metadata.

    Returns a list of `Block` objects (analysis/types.py).
    """
    strips = detect_strips(tiles, threshold)
    h_strips = [s for s in strips
                if s['type'] in ('horizontal', 'mixed') and len(s['indices']) >= 3]
    h_strips.sort(key=lambda s: s['indices'][0])

    if not h_strips:
        return []

    arranged = [arrange_strip_to_row(s) for s in h_strips]

    blocks = []
    cur_rows = [arranged[0]]
    cur_meta = [h_strips[0]]

    for i in range(1, len(arranged)):
        prev_row = cur_rows[-1]
        curr_row = arranged[i]
        prev_strip = cur_meta[-1]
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
            cur_rows.append(curr_row)
            cur_meta.append(curr_strip)
        else:
            if len(cur_rows) >= 2:
                blocks.append(_make_block_meta(cur_rows, cur_meta))
            cur_rows = [curr_row]
            cur_meta = [curr_strip]

    if len(cur_rows) >= 2:
        blocks.append(_make_block_meta(cur_rows, cur_meta))

    blocks.sort(key=lambda b: b.total_tiles, reverse=True)
    return blocks


def _make_block_meta(rows, strips):
    """Build a typed `Block` from a list of tile-index rows and their strips."""
    all_idx = []
    for s in strips:
        all_idx.extend(s['indices'])
    return Block(
        rows=rows,
        first_idx=min(all_idx),
        last_idx=max(all_idx),
        n_rows=len(rows),
        n_cols=max(len(r) for r in rows),
    )


# ---------------------------------------------------------------------------
#  Step 2: Cross-block matching — find which blocks connect to each other
# ---------------------------------------------------------------------------

def _block_edge_row(tiles, row_indices, edge='bottom'):
    """Get the pixel data along one edge of a row of tiles.
    edge='bottom': bottom pixel row of each tile, concatenated
    edge='top': top pixel row of each tile, concatenated
    Returns float32 array of shape (1, total_width_px, 3) or None.
    """
    pixels = []
    for idx in row_indices:
        t = tiles[idx]
        d = _get_rgb(t)  # (h, w, 3) float32
        if edge == 'bottom':
            pixels.append(d[-1:, :, :])  # (1, w, 3)
        else:
            pixels.append(d[:1, :, :])   # (1, w, 3)
    if not pixels:
        return None
    return np.concatenate(pixels, axis=1)  # (1, total_w, 3)


def _block_edge_col(tiles, block_rows, edge='right'):
    """Get pixel data along the left or right edge of a block.
    Returns float32 array of shape (total_height_px, 1, 3) or None.
    """
    pixels = []
    for row in block_rows:
        if not row:
            continue
        idx = row[-1] if edge == 'right' else row[0]
        t = tiles[idx]
        d = _get_rgb(t)  # (h, w, 3)
        if edge == 'right':
            pixels.append(d[:, -1:, :])  # (h, 1, 3)
        else:
            pixels.append(d[:, :1, :])   # (h, 1, 3)
    if not pixels:
        return None
    return np.concatenate(pixels, axis=0)  # (total_h, 1, 3)


def match_blocks_vertically(tiles, blocks, threshold=60.0):
    """
    For each pair of blocks, check if bottom of A matches top of B.
    Strict matching: requires width compatibility, file proximity, and low MSE.
    Returns list of (block_a_idx, block_b_idx, direction, score).

    NOTE: kept for future cross-block assembly; not currently called by
    build_positioned_layout().
    """
    connections = []
    n = len(blocks)

    for i in range(n):
        bi = blocks[i]
        bottom_i = _block_edge_row(tiles, bi.rows[-1], 'bottom')
        if bottom_i is None:
            continue
        w_i = bottom_i.shape[1]

        for j in range(n):
            if i == j:
                continue
            bj = blocks[j]

            # Width must be very similar (within 2 tiles)
            col_diff = abs(bi.n_cols - bj.n_cols)
            if col_diff > 2:
                continue

            # File proximity: blocks from same screen update should be close
            idx_gap = abs(bj.first_idx - bi.last_idx)
            if idx_gap > 200:
                continue

            top_j = _block_edge_row(tiles, bj.rows[0], 'top')
            if top_j is None:
                continue
            w_j = top_j.shape[1]

            overlap = min(w_i, w_j)
            if overlap < 64 * 3:  # at least 3 tiles overlap
                continue

            score = float(np.mean((bottom_i[:, :overlap, :] - top_j[:, :overlap, :]) ** 2))
            if score < threshold:
                connections.append((i, j, 'below', score))

    return connections


def match_blocks_horizontally(tiles, blocks, threshold=60.0):
    """
    Check if right edge of A matches left edge of B.
    Strict: requires height compatibility and file proximity.
    """
    connections = []
    n = len(blocks)

    for i in range(n):
        bi = blocks[i]
        right_i = _block_edge_col(tiles, bi.rows, 'right')
        if right_i is None:
            continue

        for j in range(n):
            if i == j:
                continue
            bj = blocks[j]

            # Height must be similar
            row_diff = abs(bi.n_rows - bj.n_rows)
            if row_diff > 2:
                continue

            # File proximity
            idx_gap = abs(bj.first_idx - bi.last_idx)
            if idx_gap > 200:
                continue

            # Combined width must not exceed screen
            if bi.n_cols + bj.n_cols > 32:
                continue

            left_j = _block_edge_col(tiles, bj.rows, 'left')
            if left_j is None:
                continue

            h_i = right_i.shape[0]
            h_j = left_j.shape[0]
            overlap = min(h_i, h_j)
            if overlap < 64 * 2:
                continue

            score = float(np.mean((right_i[:overlap, :, :] - left_j[:overlap, :, :]) ** 2))
            if score < threshold:
                connections.append((i, j, 'right', score))

    return connections


# ---------------------------------------------------------------------------
#  Step 3: Build positioned layout from blocks + connections
# ---------------------------------------------------------------------------

def _group_blocks_by_time(blocks, max_gap=150):
    """
    Group blocks into temporal clusters based on file index proximity.
    Blocks from the same screen update burst are close in file order.

    Returns list of groups, each group is a list of block indices.
    Sorted by total tiles (largest group first).
    """
    if not blocks:
        return []

    sorted_indices = sorted(range(len(blocks)), key=lambda i: blocks[i].first_idx)

    groups = []
    current_group = [sorted_indices[0]]

    for i in range(1, len(sorted_indices)):
        idx = sorted_indices[i]
        prev_idx = sorted_indices[i - 1]
        gap = blocks[idx].first_idx - blocks[prev_idx].last_idx

        if gap <= max_gap:
            current_group.append(idx)
        else:
            groups.append(current_group[:])
            current_group = [idx]

    groups.append(current_group[:])

    groups.sort(
        key=lambda g: sum(blocks[i].total_tiles for i in g),
        reverse=True
    )
    return groups


def _estimate_screen_cols(blocks, default=30):
    """Estimate screen columns from full-width block widths.

    Full-width blocks (those spanning nearly the entire screen) reveal the
    actual screen width.  E.g. 1920/64=30, 2560/64=40, 1366/64≈21.

    Standard column counts and their pixel widths:
      20 → 1280,  21 → 1366 (common laptop),  22 → 1408,  24 → 1536,
      30 → 1920,  34 → 2176, 40 → 2560, 48 → 3072, 60 → 3840

    Threshold is set to >=15 so that 1280-wide screens (20 cols) are not
    silently dropped by the old >=25 guard.  We then pick the most-common
    width and snap it to the nearest standard within ±2 tiles.
    """
    if not blocks:
        return default

    STANDARD_COLS = {
        20: 1280, 21: 1366, 22: 1408, 24: 1536,
        30: 1920, 34: 2176, 40: 2560, 48: 3072, 60: 3840,
    }

    from collections import Counter
    # >=15 cols catches 1280-wide (20) and all wider resolutions
    widths = [b.n_cols for b in blocks if b.n_cols >= 15]
    if not widths:
        return default

    most_common = Counter(widths).most_common(1)[0][0]
    # Snap to the NEAREST standard within 2 tiles (not just the first one found)
    candidates = [(abs(most_common - s), s) for s in STANDARD_COLS if abs(most_common - s) <= 2]
    if candidates:
        return min(candidates)[1]
    return most_common


def _estimate_screen_rows(screen_cols, tile_h=64, default=17):
    """Estimate screen rows from column count assuming 16:9 aspect ratio."""
    screen_w = screen_cols * 64
    screen_h = int(screen_w * 9 / 16)
    # Round up to next tile boundary
    rows = (screen_h + tile_h - 1) // tile_h
    return max(rows, 8)


def _position_group_by_file_order(blocks, group_indices, screen_cols=30, screen_rows=17):
    """
    Position blocks within one temporal group using file-order row estimation.

    Row estimation: row = (first_idx - group_start) // screen_cols
    This works well because each screen row = ~30 tiles (1920/64).

    Column strategy (based on data analysis):
    - Full-width blocks (>=28 cols): col=0 (confirmed by raster analysis)
    - Partial blocks: col=0 by default. RDP sends partial updates in
      non-raster order (zigzag, reverse), so column offset CANNOT be
      reliably determined from file order. When blocks conflict at col=0,
      shift the smaller block right to fill remaining screen width.

    Returns list of `PositionedBlock` objects.
    """
    if not group_indices:
        return []

    group_blocks = [(i, blocks[i]) for i in group_indices]
    group_blocks.sort(key=lambda x: x[1].first_idx)

    group_start = group_blocks[0][1].first_idx

    # Place full-width blocks first (positions are certain)
    result = []
    occupied = set()

    # Pass 1: Place full-width blocks (certain positions)
    remaining = []
    for orig_idx, block in group_blocks:
        relative_idx = block.first_idx - group_start
        est_row = relative_idx // screen_cols
        est_row = max(0, min(est_row, screen_rows - block.n_rows))

        if block.n_cols >= screen_cols - 2:
            # Full width — position is certain
            for dr in range(block.n_rows):
                for dc in range(block.n_cols):
                    occupied.add((est_row + dr, dc))
            result.append(PositionedBlock(block=block, screen_row=est_row, screen_col=0))
        else:
            remaining.append((orig_idx, block, est_row))

    # Pass 2: Place partial blocks, fitting around full-width anchors
    for orig_idx, block, est_row in remaining:
        col = 0
        placed = False

        # Try estimated row at col=0 first
        if not _has_conflict(occupied, est_row, col, block.n_rows, block.n_cols):
            placed = True
        else:
            # Try right-aligning (block might be right side of screen)
            right_col = screen_cols - block.n_cols
            if right_col > 0 and not _has_conflict(occupied, est_row, right_col, block.n_rows, block.n_cols):
                col = right_col
                placed = True
            else:
                # Try any free column at this row
                for try_col in range(0, screen_cols - block.n_cols + 1):
                    if not _has_conflict(occupied, est_row, try_col, block.n_rows, block.n_cols):
                        col = try_col
                        placed = True
                        break

        if not placed:
            # Try nearby rows (+/- 2)
            for try_row in range(max(0, est_row - 2), min(screen_rows - block.n_rows + 1, est_row + 3)):
                if try_row == est_row:
                    continue
                for try_col in [0, screen_cols - block.n_cols]:
                    if try_col >= 0 and not _has_conflict(occupied, try_row, try_col, block.n_rows, block.n_cols):
                        est_row = try_row
                        col = try_col
                        placed = True
                        break
                if placed:
                    break

        if not placed:
            continue  # Skip — can't fit without overlapping

        for dr in range(block.n_rows):
            for dc in range(block.n_cols):
                occupied.add((est_row + dr, col + dc))

        result.append(PositionedBlock(block=block, screen_row=est_row, screen_col=col))

    result.sort(key=lambda pb: (pb.screen_row, pb.screen_col))
    return result


def _has_conflict(occupied, row, col, n_rows, n_cols):
    """Check if placing a block at (row, col) conflicts with occupied cells."""
    for dr in range(n_rows):
        for dc in range(n_cols):
            if (row + dr, col + dc) in occupied:
                return True
    return False


def _position_group_edge_aware(tiles, blocks, group_indices,
                               screen_cols=30, screen_rows=17,
                               threshold=60.0):
    """Position a temporal group's blocks using pixel EDGE MATCHING.

    RDP cache files store no screen coordinates, so file order tells us almost
    nothing about *where* a block sits.  This routine instead glues blocks
    together by matching their border pixels:

      * if block A's bottom edge matches block B's top edge  -> B goes below A
      * if block A's right edge  matches block B's left edge -> B goes right of A

    A connection graph is built from the (verified, low-MSE) matches and the
    blocks are placed relative to the largest "anchor" block.  Blocks with no
    confident edge connection fall back to file-order estimation, stacked below
    the edge-assembled region.  This is still an inferred hypothesis — but a
    visually coherent one wherever the pixels actually agree, instead of a
    file-index guess.

    Returns: list of `PositionedBlock` objects.
    """
    if not group_indices:
        return []

    group = [blocks[i] for i in group_indices]
    if len(group) == 1:
        return [PositionedBlock(group[0], 0, 0)]

    # Verified edge matches among this group's blocks (low MSE only).
    vconn = match_blocks_vertically(tiles, group, threshold)    # (a, b, 'below', s)
    hconn = match_blocks_horizontally(tiles, group, threshold)  # (a, b, 'right', s)
    edges = ([(a, b, 'v', s) for (a, b, _, s) in vconn]
             + [(a, b, 'h', s) for (a, b, _, s) in hconn])

    # No confident edge connection anywhere — nothing to glue; use file order.
    if not edges:
        return _position_group_by_file_order(
            blocks, group_indices, screen_cols, screen_rows
        )

    edges.sort(key=lambda e: e[3])  # best (lowest MSE) connection first

    # Anchor = the largest block; everything else is placed relative to it.
    anchor = max(range(len(group)), key=lambda i: group[i].total_tiles)
    pos: dict = {anchor: (0, 0)}

    # Propagate placements across the connection graph until nothing changes.
    changed = True
    while changed:
        changed = False
        for a, b, kind, _score in edges:
            if a in pos and b not in pos:
                ar, ac = pos[a]
                pos[b] = ((ar + group[a].n_rows, ac) if kind == 'v'
                          else (ar, ac + group[a].n_cols))
                changed = True
            elif b in pos and a not in pos:
                br, bc = pos[b]
                pos[a] = ((br - group[a].n_rows, bc) if kind == 'v'
                          else (br, bc - group[a].n_cols))
                changed = True

    # Normalise the edge-assembled region so its top-left is (0, 0).
    placed: list = []
    used_rows = 0
    if pos:
        min_r = min(r for r, _ in pos.values())
        min_c = min(c for _, c in pos.values())
        for local_idx, (r, c) in pos.items():
            placed.append(PositionedBlock(
                group[local_idx], r - min_r, c - min_c
            ))
        used_rows = max(pb.screen_row + pb.block.n_rows for pb in placed)

    # Blocks with no edge connection -> file-order fallback, stacked below.
    unplaced = [i for i in range(len(group)) if i not in pos]
    if unplaced:
        unplaced_global = [group_indices[i] for i in unplaced]
        fallback = _position_group_by_file_order(
            blocks, unplaced_global, screen_cols, screen_rows
        )
        offset = used_rows + (1 if used_rows else 0)
        for pb in fallback:
            pb.screen_row += offset
        placed.extend(fallback)

    placed.sort(key=lambda pb: (pb.screen_row, pb.screen_col))
    return placed


def build_positioned_layout(tiles, blocks, screen_cols=30, screen_rows=17, threshold=60.0):
    """
    Position all blocks using temporal grouping + edge-matched assembly.

    1. Group blocks by file-order proximity (same screen update)
    2. Within each group, glue blocks together by pixel edge matching
       (_position_group_edge_aware); blocks with no confident edge match
       fall back to file-order estimation
    3. Stack temporal groups vertically with gaps

    Returns: list of `PositionedBlock` objects with screen_row/screen_col.
    """
    if not blocks:
        return []

    groups = _group_blocks_by_time(blocks, max_gap=150)

    all_positioned = []
    current_row = 0

    for group_indices in groups:
        group_pos = _position_group_edge_aware(
            tiles, blocks, group_indices, screen_cols, screen_rows
        )

        # Offset to current_row
        for pb in group_pos:
            pb.screen_row += current_row
            all_positioned.append(pb)

        if group_pos:
            max_row_in_group = max(
                pb.screen_row + pb.block.n_rows
                for pb in group_pos
            )
            current_row = max_row_in_group + 1  # 1-row gap between groups

    return all_positioned


# ---------------------------------------------------------------------------
#  Step 4: Render the final composite
# ---------------------------------------------------------------------------

def render_positioned_composite(tiles, positioned_blocks, bg_color=(30, 30, 40)):
    """
    Render all positioned blocks into a single composite image.
    Later blocks (higher file indices) overwrite earlier ones.

    Returns PIL Image.
    """
    if not positioned_blocks:
        return None

    # Get tile dimensions
    first_block = positioned_blocks[0].block
    first_tile = tiles[first_block.rows[0][0]]
    tw, th = first_tile.width, first_tile.height

    # Calculate canvas size
    max_row = 0
    max_col = 0
    for pb in positioned_blocks:
        block = pb.block
        r = pb.screen_row + block.n_rows
        c = pb.screen_col + block.n_cols
        max_row = max(max_row, r)
        max_col = max(max_col, c)

    img_w = max_col * tw
    img_h = max_row * th

    # Safety cap — only a pathological canvas (≈12k px per side, ~575 MB RGB)
    # would hit this; clip + warn in that rare case. The normal "too tall"
    # overview canvas is handled by downscaling after render (see below).
    SAFETY = 12000
    if img_w > SAFETY or img_h > SAFETY:
        import warnings
        warnings.warn(
            f"render_positioned_composite: canvas {img_w}x{img_h} exceeds the "
            f"{SAFETY}px safety cap and will be clipped. Check the individual "
            "block images in the output folder.",
            stacklevel=2,
        )
        img_w = min(img_w, SAFETY)
        img_h = min(img_h, SAFETY)

    composite = Image.new('RGB', (img_w, img_h), bg_color)

    # Sort by file order (earliest first) so latest overwrites
    sorted_blocks = sorted(positioned_blocks, key=lambda pb: pb.block.first_idx)

    for pb in sorted_blocks:
        block = pb.block
        base_row = pb.screen_row
        base_col = pb.screen_col

        for r, row in enumerate(block.rows):
            for c, tile_idx in enumerate(row):
                px = (base_col + c) * tw
                py = (base_row + r) * th
                if px + tw > img_w or py + th > img_h:
                    continue

                tile = tiles[tile_idx]
                data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
                    tile.height, tile.width, 4
                )
                rgb = data[:, :, :3]
                tile_img = Image.fromarray(rgb, 'RGB')
                composite.paste(tile_img, (px, py))

    # The composite is an overview that stacks every temporal group; it can be
    # tall. Downscale (don't clip) to a sensible display size so it opens in
    # any viewer — nothing is lost, the image is just scaled proportionally.
    FIT_W, FIT_H = 3840, 2160
    if composite.width > FIT_W or composite.height > FIT_H:
        scale = min(FIT_W / composite.width, FIT_H / composite.height)
        composite = composite.resize(
            (max(1, int(composite.width * scale)),
             max(1, int(composite.height * scale))),
            Image.LANCZOS,
        )

    return composite


def render_block_image(tiles, block):
    """Render a single `Block` as an image."""
    rows = block.rows
    if not rows:
        return None

    first_tile = tiles[rows[0][0]]
    tw, th = first_tile.width, first_tile.height
    max_cols = max(len(r) for r in rows)
    n_rows = len(rows)

    img = Image.new('RGB', (max_cols * tw, n_rows * th), (30, 30, 40))
    for r, row in enumerate(rows):
        for c, tile_idx in enumerate(row):
            tile = tiles[tile_idx]
            data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
                tile.height, tile.width, 4
            )
            rgb = data[:, :, :3]
            tile_img = Image.fromarray(rgb, 'RGB')
            img.paste(tile_img, (c * tw, r * th))
    return img


# ---------------------------------------------------------------------------
#  Step 4b: Confidence model + forensic caveat labelling
# ---------------------------------------------------------------------------

# Banner colours (RGB) per confidence level — drawn ABOVE the screen content
# so the reconstruction itself is never obscured.
_BANNER_COLORS = {
    "high":   (28, 96, 44),    # green
    "medium": (140, 90, 20),   # amber
    "low":    (130, 36, 36),   # red
}
_BANNER_HEIGHT = 30


def _classify_screen_confidence(positioned_blocks, screen_cols, screen_rows):
    """Classify how trustworthy a reconstructed screen is.

    This is an inference, never a fact — see ScreenHypothesis. Confidence is
    driven by (a) how much of the screen grid is filled and (b) whether a
    full-width anchor block is present (full-width blocks have certain column
    positions; partial blocks do not).

    Returns (level, score, reasons) where level is "high"/"medium"/"low",
    score is a 0-1 float, and reasons is a list of human-readable strings.
    """
    total = sum(pb.block.total_tiles for pb in positioned_blocks)
    capacity = max(1, screen_cols * screen_rows)
    coverage = total / capacity
    has_full_width = any(
        pb.block.n_cols >= screen_cols - 2 for pb in positioned_blocks
    )

    reasons = [f"grid coverage {coverage * 100:.0f}% ({total}/{capacity} cells)"]
    if has_full_width:
        reasons.append("contains a full-width anchor block (column position certain)")
    else:
        reasons.append("no full-width anchor — partial-block column offsets are estimated")

    if has_full_width and coverage >= 0.55:
        level = "high"
        score = min(0.95, 0.55 + coverage * 0.4)
    elif coverage >= 0.30:
        level = "medium"
        score = 0.30 + coverage * 0.30
    else:
        level = "low"
        score = max(0.05, coverage)

    return level, round(float(score), 3), reasons


def _add_caveat_banner(screen_img, group_id, total_tiles, level, score):
    """Return a new image with a forensic caveat banner above *screen_img*.

    The banner makes it unmistakable that the image is an inferred hypothesis,
    not a captured screenshot. It is drawn in an added strip above the content
    so no reconstructed pixels are covered.
    """
    from PIL import ImageDraw

    w, h = screen_img.size
    color = _BANNER_COLORS.get(level, _BANNER_COLORS["low"])
    out = Image.new("RGB", (w, h + _BANNER_HEIGHT), color)
    out.paste(screen_img, (0, _BANNER_HEIGHT))

    draw = ImageDraw.Draw(out)
    text = (
        f"INFERRED SCREEN STATE - NOT TIMESTAMPED  |  "
        f"group {group_id} - {total_tiles} tiles - "
        f"confidence: {level.upper()} ({score:.2f})"
    )
    draw.text((8, 8), text, fill=(240, 240, 240))
    return out


def _add_slide_banner(screen_img, slide_no, total_slides, total_tiles,
                      level, score):
    """Like _add_caveat_banner, but labelled as an ordered slide in a sequence.

    Used by the OCR-driven slide reconstruction so each output reads
    "INFERRED SLIDE n/m" — making the session's screen-state ordering explicit
    while still flagging that the order is inferred, not timestamped.
    """
    from PIL import ImageDraw

    w, h = screen_img.size
    color = _BANNER_COLORS.get(level, _BANNER_COLORS["low"])
    out = Image.new("RGB", (w, h + _BANNER_HEIGHT), color)
    out.paste(screen_img, (0, _BANNER_HEIGHT))

    draw = ImageDraw.Draw(out)
    text = (
        f"INFERRED SLIDE {slide_no}/{total_slides} - ORDER INFERRED, "
        f"NOT TIMESTAMPED  |  {total_tiles} tiles - "
        f"confidence: {level.upper()} ({score:.2f})"
    )
    draw.text((8, 8), text, fill=(240, 240, 240))
    return out


# ---------------------------------------------------------------------------
#  Step 5: Main entry point
# ---------------------------------------------------------------------------

def smart_reconstruct(tiles, output_dir, min_block_tiles=15, threshold=100.0,
                      do_stitch=True):
    """
    Smart screen reconstruction:
    1. Detect connected blocks from sequential file order
    2. Match blocks to each other (cross-block edge matching)
    3. Position blocks on screen canvas
    4. Render composite with latest-wins layering

    Args:
        tiles: list of non-blank Tile objects
        output_dir: directory to save output images
        min_block_tiles: minimum tiles per block to include
        threshold: MSE threshold for edge matching

    Returns: dict with paths to saved images
    """
    os.makedirs(output_dir, exist_ok=True)
    saved = {'blocks': [], 'composite': '', 'screen': ''}

    # Step 1: Find blocks with metadata
    blocks = _find_blocks_with_meta(tiles, threshold)
    if not blocks:
        return saved

    # Filter small blocks
    blocks = [b for b in blocks if b.total_tiles >= min_block_tiles]
    if not blocks:
        return saved

    # Auto-detect screen resolution from block widths
    screen_cols = _estimate_screen_cols(blocks)
    screen_rows = _estimate_screen_rows(screen_cols)
    screen_w = screen_cols * 64
    screen_h = screen_rows * 64

    # Step 2: Save individual blocks
    for i, block in enumerate(blocks):
        total = block.total_tiles
        img = render_block_image(tiles, block)
        if img:
            fname = f"block_{i:02d}_{block.n_rows}r_{block.n_cols}c_{total}t.png"
            path = os.path.join(output_dir, fname)
            img.save(path)
            saved['blocks'].append(path)

    # Step 3: Position ALL blocks and render composite (all temporal groups stacked)
    positioned = build_positioned_layout(
        tiles, blocks, screen_cols=screen_cols, screen_rows=screen_rows,
        threshold=min(threshold, 60.0)
    )

    composite = render_positioned_composite(tiles, positioned)
    if composite:
        path = os.path.join(output_dir, "smart_composite.png")
        composite.save(path)
        saved['composite'] = path

    # Step 4: Render per-temporal-group screen images
    # Each temporal group = one screen state at one point in time
    groups = _group_blocks_by_time(blocks, max_gap=150)
    saved['screens'] = []

    for gi, group_indices in enumerate(groups):
        group_total = sum(blocks[i].total_tiles for i in group_indices)
        if group_total < 30:  # skip tiny groups
            continue

        group_pos = _position_group_edge_aware(
            tiles, blocks, group_indices, screen_cols, screen_rows
        )
        screen = _render_screen(tiles, group_pos, screen_w, screen_h)
        if screen:
            level, score, reasons = _classify_screen_confidence(
                group_pos, screen_cols, screen_rows
            )
            hypothesis = ScreenHypothesis(
                group_id=gi, positioned_blocks=group_pos,
                screen_cols=screen_cols, screen_rows=screen_rows,
                confidence=score, notes="; ".join(reasons),
            )
            labeled = _add_caveat_banner(screen, gi, group_total, level, score)
            fname = "screen_%02d_%dtiles.png" % (gi, group_total)
            path = os.path.join(output_dir, fname)
            labeled.save(path)
            _write_screen_sidecar(tiles, group_pos, screen_w, screen_h, path,
                                  hypothesis=hypothesis, confidence_level=level)
            saved['screens'].append(path)
            if not saved['screen']:
                saved['screen'] = path  # first (largest) group = main screen

    # Expose detected screen width (in tiles) for the GUI stitch canvas
    saved['screen_cols'] = screen_cols

    # Edge-match stitched slides — tile-level greedy edge matching with a
    # reported match percentage per slide. This is the most coherent automatic
    # output; the block screens above are kept for comparison.
    saved['stitch_slides'] = []
    if do_stitch:
        try:
            from analysis.auto_stitch import stitch_reconstruct
            saved['stitch_slides'] = stitch_reconstruct(tiles, output_dir)['paths']
        except Exception:
            pass  # stitching must never break the core reconstruction

    return saved


def _write_screen_sidecar(tiles: list, positioned_blocks: list,
                           screen_w: int, screen_h: int,
                           png_path: str,
                           hypothesis: ScreenHypothesis = None,
                           confidence_level: str = "") -> None:
    """Write a forensic JSON sidecar alongside a reconstructed screen PNG.

    The sidecar maps every tile's pixel coordinates back to its full source
    provenance: stable_id, source file, byte offset within that file, and key.
    This enables forensic examiners to trace any pixel region in the output
    image back to an exact byte offset in the original cache file.

    When a ScreenHypothesis is supplied, a ``reconstruction`` block records the
    confidence model and an explicit ``timestamped: false`` flag so downstream
    consumers cannot mistake the output for a captured screenshot.
    """
    tw = th = 64
    if positioned_blocks:
        first_block = positioned_blocks[0].block
        if first_block.rows and first_block.rows[0]:
            t = tiles[first_block.rows[0][0]]
            tw, th = t.width, t.height

    screen_cols_n = screen_w // tw
    screen_rows_n = screen_h // th

    tile_records: list[dict] = []
    for pb in sorted(positioned_blocks, key=lambda x: x.block.first_idx):
        block = pb.block
        base_row = pb.screen_row
        base_col = pb.screen_col

        for r, row in enumerate(block.rows):
            for c, tile_idx in enumerate(row):
                grid_r = base_row + r
                grid_c = base_col + c
                if grid_r < 0 or grid_c < 0:
                    continue
                if grid_r >= screen_rows_n or grid_c >= screen_cols_n:
                    continue
                tile = tiles[tile_idx]
                tile_records.append({
                    "grid_row": grid_r,
                    "grid_col": grid_c,
                    "x": grid_c * tw,
                    "y": grid_r * th,
                    "width": tw,
                    "height": th,
                    "stable_id": tile.stable_id,
                    "source_file": tile.source_file,
                    "source_path": tile.source_path,
                    "tile_index": tile.tile_index,
                    "file_offset": tile.file_offset,
                    "key_hex": tile.key_hex,
                    "bpp": tile.bpp,
                })

    sidecar = {
        "tool": "rdp-cache-parser",
        "version": _TOOL_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_image": os.path.basename(png_path),
        "screen_width": screen_w,
        "screen_height": screen_h,
        "tile_count": len(tile_records),
    }
    if hypothesis is not None:
        sidecar["reconstruction"] = {
            "type": "inferred_screen_state",
            "timestamped": False,
            "group_id": hypothesis.group_id,
            "confidence": hypothesis.confidence,
            "confidence_level": confidence_level,
            "notes": hypothesis.notes,
            # Tile x/y below are content-relative; the saved PNG offsets the
            # content downward by this many pixels for the caveat banner.
            "image_content_y_offset": _BANNER_HEIGHT,
        }
    sidecar["tiles"] = tile_records
    sidecar_path = os.path.splitext(png_path)[0] + ".json"
    try:
        with open(sidecar_path, "w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=2)
    except OSError:
        pass  # Non-fatal


def _render_screen(tiles, positioned_blocks, screen_w=1920, screen_h=1088):
    """
    Render positioned blocks onto a fixed 1920x1088 canvas.
    Only renders blocks that fit within screen bounds.
    """
    if not positioned_blocks:
        return None

    first_block = positioned_blocks[0].block
    first_tile = tiles[first_block.rows[0][0]]
    tw, th = first_tile.width, first_tile.height

    screen_cols = screen_w // tw
    screen_rows = screen_h // th

    canvas = Image.new('RGB', (screen_w, screen_h), (30, 30, 40))

    # Sort by file order (earliest first, latest overwrites)
    sorted_blocks = sorted(positioned_blocks, key=lambda pb: pb.block.first_idx)

    for pb in sorted_blocks:
        block = pb.block
        base_row = pb.screen_row
        base_col = pb.screen_col

        for r, row in enumerate(block.rows):
            for c, tile_idx in enumerate(row):
                grid_r = base_row + r
                grid_c = base_col + c
                if grid_r >= screen_rows or grid_c >= screen_cols:
                    continue
                if grid_r < 0 or grid_c < 0:
                    continue

                tile = tiles[tile_idx]
                data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
                    tile.height, tile.width, 4
                )
                rgb = data[:, :, :3]
                tile_img = Image.fromarray(rgb, 'RGB')
                canvas.paste(tile_img, (grid_c * tw, grid_r * th))

    return canvas


def count_reconstructable_screens(tiles: list, min_group_tiles: int = 30) -> int:
    """
    Fast estimate of how many screen images can be reconstructed from a tile list.

    Runs strip detection + temporal grouping but does NO rendering.
    Uses the same thresholds as smart_reconstruct() so the number matches
    what will actually be saved.

    Args:
        tiles:           non-blank Tile objects for ONE source file
        min_group_tiles: minimum tiles a temporal group must have to count
                         as a reconstructable screen (matches smart_reconstruct)

    Returns:
        int: estimated number of screen images that will be produced
    """
    if not tiles:
        return 0

    blocks = _find_blocks_with_meta(tiles)
    if not blocks:
        return 0

    # Mirror the filter in smart_reconstruct (min_block_tiles=15)
    blocks = [b for b in blocks if b.total_tiles >= 15]
    if not blocks:
        return 0

    groups = _group_blocks_by_time(blocks, max_gap=150)
    return sum(
        1 for g in groups
        if sum(blocks[i].total_tiles for i in g) >= min_group_tiles
    )


def smart_reconstruct_all(tiles_by_source, output_dir, threshold=100.0):
    """
    Process multiple cache files and create per-source + combined reconstructions.

    Args:
        tiles_by_source: dict of {source_name: [Tile, ...]}
        output_dir: base output directory

    Returns: dict of results per source + 'combined'
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # Per-source reconstruction
    for source, source_tiles in tiles_by_source.items():
        non_blank = [t for t in source_tiles if not t.is_blank]
        if len(non_blank) < 20:
            continue
        src_dir = os.path.join(output_dir, source.replace('.bin', '').replace('.bmc', ''))
        results[source] = smart_reconstruct(non_blank, src_dir, threshold=threshold)

    # Combined reconstruction using all tiles
    all_tiles = []
    for source_tiles in tiles_by_source.values():
        all_tiles.extend([t for t in source_tiles if not t.is_blank])

    if len(all_tiles) >= 20:
        combined_dir = os.path.join(output_dir, "all_combined")
        # Skip edge-match stitching on the combined set — it is large and
        # redundant with the per-source stitches (each source is stitched
        # individually above).
        results['combined'] = smart_reconstruct(
            all_tiles, combined_dir, threshold=threshold, do_stitch=False
        )

    return results
