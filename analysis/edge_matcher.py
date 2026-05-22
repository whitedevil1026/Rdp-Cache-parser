"""
Edge-matching algorithm for RDP cache tile stitching.
Uses numpy for fast vectorized edge comparison.
Precomputes neighbor lists so auto-fill lookups are instant.
"""
import numpy as np
from typing import Optional
from models.tile import Tile


class EdgeMatcher:
    """
    Fast edge-matching engine using numpy arrays.

    Precomputes:
    1. Edge pixel arrays for every tile (top/bottom/left/right)
    2. For each tile, top-N best matches in each direction

    This makes auto-fill nearly instant after the one-time precompute.
    """

    NEIGHBOR_CACHE_SIZE = 30  # Precompute top-30 matches per direction
    EDGE_STRIP_WIDTH = 1     # Default: raw 1px border for ranking adjacent tiles

    def __init__(self, tiles: list[Tile], strip_width: int = EDGE_STRIP_WIDTH):
        """
        Args:
            tiles: tiles to match.
            strip_width: edge strip width in pixels.  1 = raw single-pixel
                border (sharpest, most alignment-sensitive).  3 or 5 average a
                wider strip — more robust on anti-aliased UI text at the cost
                of sensitivity to exact alignment.  Clamped to >= 1.
        """
        self.tiles = tiles
        self.n = len(tiles)
        self.strip_width = max(1, int(strip_width))
        self._used_indices: set[int] = set()

        # Will be populated by precompute()
        self.tops = None       # shape (n, edge_len, 3)
        self.bottoms = None
        self.lefts = None
        self.rights = None
        self.is_solid = None   # shape (n,) bool
        self.mean_colors = None  # shape (n, 3) mean RGB per tile

        # Precomputed neighbor caches: dict direction -> (n, CACHE_SIZE) indices
        self._right_neighbors = None  # for tile i, best tiles to place to its right
        self._bottom_neighbors = None
        self._right_scores = None
        self._bottom_scores = None

    def precompute(self, progress_callback=None, cancel_check=None):
        """Pre-compute all edge arrays and neighbor caches.

        Args:
            progress_callback: optional callable(current, total) for UI updates.
            cancel_check: optional zero-arg callable returning True when the
                caller wants to abort. Checked periodically inside the loop so
                a Stop button can interrupt a long precompute without
                resorting to ``QThread.terminate()``.

        Returns:
            ``True`` on completion, ``False`` if cancelled mid-loop.
        """
        if self.n == 0:
            return True

        def _cancelled() -> bool:
            return bool(cancel_check and cancel_check())

        # Step 1: Extract edge arrays
        if progress_callback:
            progress_callback(0, self.n)

        # Find common dimensions (most tiles are same size)
        w0 = self.tiles[0].width
        h0 = self.tiles[0].height

        top_list = []
        bottom_list = []
        left_list = []
        right_list = []

        sw = self.strip_width  # strip width (pixels)
        mean_colors = []

        for i, tile in enumerate(self.tiles):
            # Cooperative cancellation — check every 256 tiles to keep
            # overhead negligible while still aborting promptly (~0.05s).
            if i % 256 == 0 and _cancelled():
                return False

            data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
                tile.height, tile.width, 4
            )[:, :, :3].astype(np.float32)  # Drop alpha, use float for math

            w, h = tile.width, tile.height
            mean_colors.append(data.mean(axis=(0, 1)))

            # Extract multi-pixel edge strips and average across strip width
            # Top: average of first sw rows -> (w, 3)
            top_edge = data[:min(sw, h), :, :].mean(axis=0)
            # Bottom: average of last sw rows -> (w, 3)
            bottom_edge = data[max(0, h - sw):, :, :].mean(axis=0)
            # Left: average of first sw cols -> (h, 3)
            left_edge = data[:, :min(sw, w), :].mean(axis=1)
            # Right: average of last sw cols -> (h, 3)
            right_edge = data[:, max(0, w - sw):, :].mean(axis=1)

            # Pad/truncate to common size if tiles differ
            top_list.append(self._pad_edge(top_edge, w0))
            bottom_list.append(self._pad_edge(bottom_edge, w0))
            left_list.append(self._pad_edge(left_edge, h0))
            right_list.append(self._pad_edge(right_edge, h0))

            if progress_callback and i % 1000 == 0:
                progress_callback(i, self.n)

        if _cancelled():
            return False

        self.mean_colors = np.stack(mean_colors)  # (n, 3)

        self.tops = np.stack(top_list)       # (n, w0, 3)
        self.bottoms = np.stack(bottom_list)
        self.lefts = np.stack(left_list)
        self.rights = np.stack(right_list)

        # Detect solid-edge tiles
        self.is_solid = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            all_edges = np.concatenate([
                self.tops[i], self.bottoms[i], self.lefts[i], self.rights[i]
            ])
            self.is_solid[i] = np.ptp(all_edges) < 10  # peak-to-peak < 10

        # Step 2: Precompute neighbor caches
        # Right neighbors: for tile i, which tiles best match to its right?
        # Compare tile i's right edge vs all tiles' left edges
        if progress_callback:
            progress_callback(self.n // 2, self.n)

        if _cancelled():
            return False

        self._right_neighbors, self._right_scores = self._batch_match(
            self.rights, self.lefts
        )

        if _cancelled():
            return False

        self._bottom_neighbors, self._bottom_scores = self._batch_match(
            self.bottoms, self.tops
        )

        if progress_callback:
            progress_callback(self.n, self.n)
        return True

    @staticmethod
    def _pad_edge(edge: np.ndarray, target_len: int) -> np.ndarray:
        """Pad or truncate edge to target length."""
        if len(edge) == target_len:
            return edge
        if len(edge) > target_len:
            return edge[:target_len]
        padded = np.zeros((target_len, 3), dtype=np.float32)
        padded[:len(edge)] = edge
        return padded

    def _batch_match(self, source_edges: np.ndarray,
                     target_edges: np.ndarray) -> tuple:
        """
        For each tile i, find top-N best matching tiles by comparing
        source_edges[i] against all target_edges[j].

        Uses chunked matrix operations to avoid memory explosion.
        Handles small tile sets (n < NEIGHBOR_CACHE_SIZE) safely.

        Returns: (indices array (n, N), scores array (n, N))
          Unused slots are filled with index=-1 and score=999.0.
        """
        n = self.n
        N = self.NEIGHBOR_CACHE_SIZE

        # With n tiles we can have at most n-1 distinct neighbours.
        # If n == 1 there are no valid neighbours at all.
        candidate_count = min(N, max(0, n - 1))

        all_indices = np.full((n, N), -1, dtype=np.int32)
        all_scores = np.full((n, N), 999.0, dtype=np.float32)

        if candidate_count == 0:
            # Single tile or empty set — no matches possible.
            return all_indices, all_scores

        chunk_size = 30  # Small chunks to prevent RAM crash on 16GB systems

        # target_edges: (n, edge_len, 3) -> flatten to (n, edge_len*3)
        targets_flat = target_edges.reshape(n, -1)  # (n, edge_len*3)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            sources_flat = source_edges[start:end].reshape(end - start, -1)

            # Compute pairwise MSE: (chunk, 1, features) - (1, n, features)
            diff = sources_flat[:, np.newaxis, :] - targets_flat[np.newaxis, :, :]
            mse = np.mean(diff ** 2, axis=2)  # (chunk, n)

            # Normalize to 0-1 range
            mse = mse / (255.0 * 255.0)

            # Zero out self-matches (tile matching itself)
            for i in range(end - start):
                mse[i, start + i] = 999.0

            # argpartition requires kth < n; use candidate_count-1 as kth
            top_indices = np.argpartition(mse, candidate_count - 1, axis=1)[:, :candidate_count]
            for i in range(end - start):
                idx = top_indices[i]
                scores = mse[i, idx]
                order = np.argsort(scores)
                all_indices[start + i, :candidate_count] = idx[order]
                all_scores[start + i, :candidate_count] = scores[order]

        return all_indices, all_scores

    def mark_used(self, tile_index: int):
        self._used_indices.add(tile_index)

    def unmark_used(self, tile_index: int):
        self._used_indices.discard(tile_index)

    def is_used(self, tile_index: int) -> bool:
        return tile_index in self._used_indices

    def find_right_neighbor(self, tile_idx: int, top_n: int = 10,
                            exclude_used: bool = True) -> list[tuple[int, float]]:
        """Find tiles that best match to the RIGHT of the given tile."""
        return self._lookup_cache(
            self._right_neighbors, self._right_scores,
            tile_idx, top_n, exclude_used
        )

    def find_bottom_neighbor(self, tile_idx: int, top_n: int = 10,
                             exclude_used: bool = True) -> list[tuple[int, float]]:
        """Find tiles that best match BELOW the given tile."""
        return self._lookup_cache(
            self._bottom_neighbors, self._bottom_scores,
            tile_idx, top_n, exclude_used
        )

    def find_left_neighbor(self, tile_idx: int, top_n: int = 10,
                           exclude_used: bool = True) -> list[tuple[int, float]]:
        """Find tiles that best match to the LEFT (reverse lookup via right cache)."""
        if self._right_neighbors is None or tile_idx >= self.n:
            return []
        # Tile j's right matches tile i's left -> look up who has tile_idx in their right cache
        # Fallback: do a direct comparison
        return self._direct_match(self.lefts[tile_idx], self.rights, top_n, exclude_used, {tile_idx})

    def find_top_neighbor(self, tile_idx: int, top_n: int = 10,
                          exclude_used: bool = True) -> list[tuple[int, float]]:
        """Find tiles that best match ABOVE the given tile."""
        if self._bottom_neighbors is None or tile_idx >= self.n:
            return []
        return self._direct_match(self.tops[tile_idx], self.bottoms, top_n, exclude_used, {tile_idx})

    def find_best_for_cell(self, neighbors: dict, top_n: int = 10,
                           exclude_used: bool = True) -> list[tuple[int, float]]:
        """
        Find best tiles for a grid cell given its placed neighbors.
        Uses precomputed caches for speed.
        """
        if not neighbors or self._right_neighbors is None:
            return []

        candidate_scores: dict[int, list[float]] = {}

        for direction, neighbor_idx in neighbors.items():
            if neighbor_idx >= self.n:
                continue

            # Get precomputed matches for this neighbor in the appropriate direction
            if direction == "top":
                matches = self._lookup_cache(
                    self._bottom_neighbors, self._bottom_scores,
                    neighbor_idx, self.NEIGHBOR_CACHE_SIZE, exclude_used
                )
            elif direction == "bottom":
                # Neighbor below -> its top should match candidate's bottom
                matches = self._direct_match(
                    self.tops[neighbor_idx], self.bottoms,
                    self.NEIGHBOR_CACHE_SIZE, exclude_used, set(neighbors.values())
                )
            elif direction == "left":
                matches = self._lookup_cache(
                    self._right_neighbors, self._right_scores,
                    neighbor_idx, self.NEIGHBOR_CACHE_SIZE, exclude_used
                )
            elif direction == "right":
                matches = self._direct_match(
                    self.lefts[neighbor_idx], self.rights,
                    self.NEIGHBOR_CACHE_SIZE, exclude_used, set(neighbors.values())
                )
            else:
                continue

            for idx, score in matches:
                if idx not in candidate_scores:
                    candidate_scores[idx] = []
                candidate_scores[idx].append(score)

        results = []
        for idx, scores in candidate_scores.items():
            avg_score = sum(scores) / len(scores)
            confidence = len(scores) / len(neighbors)
            final_score = avg_score / confidence if confidence > 0 else avg_score
            results.append((idx, final_score))

        results.sort(key=lambda x: x[1])
        return results[:top_n]

    def _lookup_cache(self, cache_indices, cache_scores,
                      tile_idx: int, top_n: int,
                      exclude_used: bool) -> list[tuple[int, float]]:
        """Look up precomputed matches from cache, filtering used tiles."""
        if cache_indices is None or tile_idx >= self.n:
            return []

        results = []
        indices = cache_indices[tile_idx]
        scores = cache_scores[tile_idx]

        for i in range(len(indices)):
            idx = int(indices[i])
            if idx < 0:
                continue  # sentinel — unused cache slot
            if exclude_used and idx in self._used_indices:
                continue
            results.append((idx, float(scores[i])))
            if len(results) >= top_n:
                break

        return results

    def _direct_match(self, ref_edge: np.ndarray, all_edges: np.ndarray,
                      top_n: int, exclude_used: bool,
                      exclude: set) -> list[tuple[int, float]]:
        """Direct vectorized comparison of one edge against all edges."""
        diff = all_edges - ref_edge[np.newaxis, :, :]  # (n, edge_len, 3)
        mse = np.mean(diff ** 2, axis=(1, 2)) / (255.0 * 255.0)  # (n,)

        # Mask out excluded
        for idx in exclude:
            if idx < len(mse):
                mse[idx] = 999.0

        if exclude_used:
            for idx in self._used_indices:
                if idx < len(mse):
                    mse[idx] = 999.0

        top_indices = np.argpartition(mse, min(top_n, len(mse) - 1))[:top_n]
        results = [(int(i), float(mse[i])) for i in top_indices if mse[i] < 999.0]
        results.sort(key=lambda x: x[1])
        return results[:top_n]

    def score_tile_at_cell(self, tile_idx: int, neighbors: dict) -> float:
        """
        Compute how well a specific tile fits at a cell with given neighbors.
        Returns average MSE score (lower = better fit).
        Used by reverse hints to check one tile against many positions.
        """
        if self.tops is None or tile_idx >= self.n:
            return 999.0

        scores = []
        for direction, neighbor_idx in neighbors.items():
            if neighbor_idx >= self.n:
                continue
            if direction == "top":
                # Neighbor above: its bottom should match our top
                diff = self.bottoms[neighbor_idx] - self.tops[tile_idx]
            elif direction == "bottom":
                # Neighbor below: its top should match our bottom
                diff = self.tops[neighbor_idx] - self.bottoms[tile_idx]
            elif direction == "left":
                # Neighbor left: its right should match our left
                diff = self.rights[neighbor_idx] - self.lefts[tile_idx]
            elif direction == "right":
                # Neighbor right: its left should match our right
                diff = self.lefts[neighbor_idx] - self.rights[tile_idx]
            else:
                continue
            mse = float(np.mean(diff ** 2) / (255.0 * 255.0))
            scores.append(mse)

        if not scores:
            return 999.0
        return sum(scores) / len(scores)

    # Legacy compatibility properties
    @property
    def edges(self_inner):
        """Compatibility: return list-like object for code that checks len(matcher.edges)."""
        class _EdgeList:
            def __init__(self, matcher):
                self._m = matcher
            def __len__(self):
                return self._m.n if self._m.tops is not None else 0
            def __bool__(self):
                return self._m.tops is not None and self._m.n > 0
            def __getitem__(self, i):
                return type('EdgeData', (), {
                    'tile': self._m.tiles[i],
                    'is_solid_edge': bool(self._m.is_solid[i]) if self._m.is_solid is not None else False
                })()
        return _EdgeList(self_inner)
