"""
Headless edge-match screen stitcher.

This ports the proven stitch-canvas autofill algorithm out of the GUI so the
automatic reconstruction can place tiles the same way an analyst would: by
pixel EDGE MATCHING, not by file-order arithmetic.

For every empty cell next to placed tiles, the tile whose borders best match
its neighbours is chosen; the cell records a **match percentage** (100% = a
perfect pixel-edge match, 0% = no agreement). The stitched screen therefore
comes with an explainable, per-cell confidence — and an overall mean match %.

RDP cache stores no coordinates, so this is still an inferred hypothesis; the
match percentage is exactly how trustworthy each placement is.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from analysis.edge_matcher import EdgeMatcher
from analysis.strip_detector import build_grid_from_strips

_BANNER_H = 30
_BANNER_COLORS = {"high": (28, 96, 44), "medium": (140, 90, 20), "low": (130, 36, 36)}

# Directions used for neighbour lookups: name -> (drow, dcol)
_DIRS = {"top": (-1, 0), "bottom": (1, 0), "left": (0, -1), "right": (0, 1)}


class EdgeStitcher:
    """Greedy edge-match tile stitcher (headless port of AutoFillWorker)."""

    def __init__(self, tiles: list, grid_cols: int, grid_rows: int,
                 initial_threshold: float = 0.06):
        self.tiles = tiles
        self.grid_cols = max(1, grid_cols)
        self.grid_rows = max(1, grid_rows)
        self.initial_threshold = initial_threshold
        self.matcher = EdgeMatcher(tiles)
        self.grid: dict = {}          # (row, col) -> tile index
        self.match_pct: dict = {}     # (row, col) -> 0-100 match percentage

    # -- public --------------------------------------------------------------

    def stitch(self, cancel_cb=None) -> dict:
        """Run the full stitch. Returns a result dict (see _result)."""
        if not self.tiles:
            return self._result()
        if not self.matcher.precompute(cancel_check=cancel_cb):
            return self._result()

        # Phase 0 — seed the grid with verified sequential strips.
        strip_grid = build_grid_from_strips(
            self.tiles, self.grid_cols, self.grid_rows
        )
        for (r, c), idx in strip_grid.items():
            if 0 <= r < self.grid_rows and 0 <= c < self.grid_cols:
                self.grid[(r, c)] = idx
                self.matcher.mark_used(idx)

        # Phase 1 — distinctive seed tiles if the grid is still nearly empty.
        if len(self.grid) < 5:
            self._place_seeds()

        # Phase 2 — multi-pass greedy edge-match fill, escalating thresholds.
        thresholds = [self.initial_threshold * m for m in (1.0, 2.0, 4.0, 8.0)]
        for pass_num, threshold in enumerate(thresholds):
            placed = self._greedy_fill_pass(threshold, cancel_cb)
            if len(self.grid) / (self.grid_rows * self.grid_cols) > 0.95:
                break
            if placed == 0 and pass_num < 2:
                self._place_seeds(max_seeds=3)

        self._compute_match_scores()
        return self._result()

    # -- seeding -------------------------------------------------------------

    def _place_seeds(self, max_seeds: int = 5) -> int:
        if self.matcher.tops is None:
            return 0
        candidates = []
        for i in range(self.matcher.n):
            if self.matcher.is_used(i):
                continue
            if self.matcher.is_solid is not None and self.matcher.is_solid[i]:
                continue
            edges = np.concatenate([self.matcher.tops[i], self.matcher.bottoms[i],
                                    self.matcher.lefts[i], self.matcher.rights[i]])
            candidates.append((i, float(np.var(edges))))
        if not candidates:
            return 0
        candidates.sort(key=lambda x: -x[1])

        seeds: list = []
        for idx, _var in candidates:
            if len(seeds) >= max_seeds:
                break
            if self.matcher.mean_colors is not None and seeds:
                col = self.matcher.mean_colors[idx]
                if any(float(np.sqrt(np.sum((col - self.matcher.mean_colors[s]) ** 2)))
                       < 30 for s in seeds):
                    continue
            seeds.append(idx)
        if not seeds:
            seeds = [candidates[0][0]]

        placed = 0
        for i, (sr, sc) in zip(range(len(seeds)),
                               self._seed_positions(len(seeds))):
            r, c = self._nearest_empty(sr, sc)
            if r < 0:
                continue
            self.grid[(r, c)] = seeds[i]
            self.matcher.mark_used(seeds[i])
            placed += 1
        return placed

    def _seed_positions(self, n: int) -> list:
        if n == 1:
            return [(self.grid_rows // 2, self.grid_cols // 2)]
        if n == 2:
            return [(self.grid_rows // 3, self.grid_cols // 3),
                    (2 * self.grid_rows // 3, 2 * self.grid_cols // 3)]
        positions = []
        rows_per = max(1, int(n ** 0.5))
        cols_per = max(1, (n + rows_per - 1) // rows_per)
        for ri in range(rows_per):
            for ci in range(cols_per):
                if len(positions) >= n:
                    break
                positions.append(((ri + 1) * self.grid_rows // (rows_per + 1),
                                  (ci + 1) * self.grid_cols // (cols_per + 1)))
        return positions

    def _nearest_empty(self, r: int, c: int) -> tuple:
        if ((r, c) not in self.grid and 0 <= r < self.grid_rows
                and 0 <= c < self.grid_cols):
            return (r, c)
        for radius in range(1, max(self.grid_rows, self.grid_cols)):
            for dr in range(-radius, radius + 1):
                for dc in range(-radius, radius + 1):
                    if abs(dr) != radius and abs(dc) != radius:
                        continue
                    nr, nc = r + dr, c + dc
                    if (0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols
                            and (nr, nc) not in self.grid):
                        return (nr, nc)
        return (-1, -1)

    # -- greedy fill ---------------------------------------------------------

    def _greedy_fill_pass(self, threshold: float, cancel_cb=None) -> int:
        placed = 0
        stale = 0
        for _ in range(self.grid_rows * self.grid_cols):
            if cancel_cb and cancel_cb():
                break
            frontier = self._frontier()
            if not frontier:
                break

            best_cell, best_tile, best_score = None, -1, 999.0
            for (r, c, neighbors) in frontier[:30]:
                suggestions = self.matcher.find_best_for_cell(
                    neighbors, top_n=3, exclude_used=True
                )
                if not suggestions:
                    continue
                tile_idx, score = suggestions[0]
                if self.matcher.mean_colors is not None:
                    score = score * 0.8 + self._color_bonus(tile_idx, neighbors) * 0.2
                if score < best_score:
                    best_cell, best_tile, best_score = (r, c), tile_idx, score

            if best_cell is None or best_score > threshold:
                stale += 1
                if stale >= 5:
                    break
                continue
            stale = 0
            self.grid[best_cell] = best_tile
            self.matcher.mark_used(best_tile)
            placed += 1
        return placed

    def _color_bonus(self, tile_idx: int, neighbors: dict) -> float:
        tcol = self.matcher.mean_colors[tile_idx]
        dists = []
        for n_idx in neighbors.values():
            if n_idx < self.matcher.n:
                ncol = self.matcher.mean_colors[n_idx]
                dists.append(float(np.sqrt(np.sum((tcol - ncol) ** 2))) / 441.7)
        return sum(dists) / len(dists) if dists else 0.5

    def _frontier(self) -> list:
        frontier, seen = [], set()
        for (r, c) in self.grid:
            for dr, dc in _DIRS.values():
                nr, nc = r + dr, c + dc
                if (nr, nc) in self.grid or (nr, nc) in seen:
                    continue
                if not (0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols):
                    continue
                neighbors = self._neighbors_of(nr, nc)
                if neighbors:
                    frontier.append((nr, nc, neighbors))
                    seen.add((nr, nc))
        frontier.sort(key=lambda x: -len(x[2]))
        return frontier

    def _neighbors_of(self, r: int, c: int) -> dict:
        neighbors = {}
        for name, (dr, dc) in _DIRS.items():
            if (r + dr, c + dc) in self.grid:
                neighbors[name] = self.grid[(r + dr, c + dc)]
        return neighbors

    # -- scoring -------------------------------------------------------------

    def _compute_match_scores(self) -> None:
        """Per-cell match %: 100 * (1 - normalised edge MSE vs placed neighbours).

        Cells with no placed neighbour (isolated seeds) get None — they are
        unverified, not 0%."""
        for (r, c), tile_idx in self.grid.items():
            neighbors = self._neighbors_of(r, c)
            if not neighbors:
                self.match_pct[(r, c)] = None
                continue
            mse = self.matcher.score_tile_at_cell(tile_idx, neighbors)
            self.match_pct[(r, c)] = max(0.0, min(100.0, (1.0 - mse) * 100.0))

    def _result(self) -> dict:
        verified = [v for v in self.match_pct.values() if v is not None]
        mean_match = sum(verified) / len(verified) if verified else 0.0
        capacity = self.grid_rows * self.grid_cols
        return {
            "grid": dict(self.grid),
            "match_pct": dict(self.match_pct),
            "mean_match": round(mean_match, 1),
            "placed": len(self.grid),
            "coverage": round(100.0 * len(self.grid) / capacity, 1) if capacity else 0.0,
        }


# ---------------------------------------------------------------------------
#  Rendering
# ---------------------------------------------------------------------------

def render_stitch(tiles: list, grid: dict, grid_cols: int, grid_rows: int,
                  bg=(30, 30, 40)) -> Image.Image:
    """Render a stitched grid to an RGB image."""
    tw = th = 64
    if tiles:
        tw, th = tiles[0].width, tiles[0].height
    img = Image.new("RGB", (grid_cols * tw, grid_rows * th), bg)
    for (r, c), idx in grid.items():
        if not (0 <= r < grid_rows and 0 <= c < grid_cols):
            continue
        if not (0 <= idx < len(tiles)):
            continue
        tile = tiles[idx]
        arr = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
            tile.height, tile.width, 4)[:, :, :3]
        img.paste(Image.fromarray(arr, "RGB"), (c * tw, r * th))
    return img


def _match_level(mean_match: float) -> str:
    if mean_match >= 85.0:
        return "high"
    if mean_match >= 65.0:
        return "medium"
    return "low"


def _add_match_banner(img: Image.Image, slide_no: int, total_slides: int,
                      mean_match: float, coverage: float,
                      placed: int) -> Image.Image:
    """Add a caveat banner stating the edge-match percentage."""
    level = _match_level(mean_match)
    color = _BANNER_COLORS[level]
    out = Image.new("RGB", (img.width, img.height + _BANNER_H), color)
    out.paste(img, (0, _BANNER_H))
    draw = ImageDraw.Draw(out)
    draw.text((8, 8),
              f"EDGE-MATCH STITCH - INFERRED, NOT TIMESTAMPED  |  "
              f"slide {slide_no}/{total_slides} - {placed} tiles - "
              f"mean edge match: {mean_match:.0f}% - grid {coverage:.0f}% filled",
              fill=(240, 240, 240))
    return out


# ---------------------------------------------------------------------------
#  Per-slide reconstruction entry point
# ---------------------------------------------------------------------------

def stitch_reconstruct(tiles: list, output_dir: str,
                       max_slide_tiles: int = 3500,
                       progress_cb=None) -> dict:
    """Identify slides (temporal groups) and stitch each by edge matching.

    For every temporal group of tiles this:
      1. estimates the screen geometry,
      2. runs the greedy edge-match stitcher on that slide's tiles,
      3. renders ``stitch_slide_NN.png`` with a match-percentage banner.

    Returns {'slides': [ {slide, image, mean_match, coverage, placed, tiles} ],
             'paths': [...] }.
    """
    import os
    from analysis.smart_reconstruct import (
        _find_blocks_with_meta, _group_blocks_by_time,
        _estimate_screen_cols, _estimate_screen_rows,
    )

    result: dict = {"slides": [], "paths": []}
    if not tiles:
        return result

    blocks = _find_blocks_with_meta(tiles)
    blocks = [b for b in blocks if b.total_tiles >= 15]
    if not blocks:
        return result

    groups = _group_blocks_by_time(blocks, max_gap=150)
    screen_cols = _estimate_screen_cols(blocks)
    screen_rows = _estimate_screen_rows(screen_cols)
    os.makedirs(output_dir, exist_ok=True)

    # Renderable slides, ordered by earliest tile (the inferred sequence).
    renderable = sorted(
        (g for g in groups
         if sum(blocks[bi].total_tiles for bi in g) >= 30),
        key=lambda g: min(blocks[bi].first_idx for bi in g),
    )
    total = len(renderable)

    for slide_no, group in enumerate(renderable, start=1):
        if progress_cb:
            progress_cb(slide_no - 1, total)
        # Collect this slide's tiles (de-duplicated, file order preserved).
        seen, slide_idx = set(), []
        for bi in group:
            for idx in blocks[bi].tile_indices:
                if idx not in seen:
                    seen.add(idx)
                    slide_idx.append(idx)
        if len(slide_idx) > max_slide_tiles:
            slide_idx = slide_idx[:max_slide_tiles]
        slide_tiles = [tiles[i] for i in slide_idx]

        stitcher = EdgeStitcher(slide_tiles, screen_cols, screen_rows)
        res = stitcher.stitch()
        img = render_stitch(slide_tiles, res["grid"], screen_cols, screen_rows)
        labeled = _add_match_banner(img, slide_no, total, res["mean_match"],
                                    res["coverage"], res["placed"])
        path = os.path.join(output_dir, f"stitch_slide_{slide_no:02d}.png")
        labeled.save(path)
        result["paths"].append(path)
        result["slides"].append({
            "slide": slide_no,
            "image": os.path.basename(path),
            "tiles": len(slide_tiles),
            "placed": res["placed"],
            "mean_match": res["mean_match"],
            "coverage": res["coverage"],
        })

    if progress_cb:
        progress_cb(total, total)
    return result
