"""
Stitching Canvas - allows manual reconstruction of RDP screens
by dragging tiles onto a grid with edge-matching hints.
"""
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGraphicsScene, QGraphicsView,
    QGraphicsPixmapItem, QGraphicsRectItem, QLabel, QPushButton,
    QSpinBox, QScrollArea, QFrame, QGridLayout, QComboBox,
    QProgressBar, QSplitter, QCheckBox, QMessageBox, QFileDialog,
    QToolTip, QGroupBox
)
from PySide6.QtGui import (
    QPixmap, QImage, QPen, QColor, QBrush, QPainter, QCursor
)
from PySide6.QtCore import Qt, QRectF, QThread, Signal, QPointF
from PIL import Image
import os

from models.tile import Tile
from analysis.edge_matcher import EdgeMatcher
from analysis.dedup import get_unique_indices
from analysis.strip_detector import build_grid_from_strips


class PrecomputeWorker(QThread):
    """Background worker to precompute edge data."""
    progress = Signal(int, int)
    done = Signal()  # avoid shadowing QThread.finished

    def __init__(self, matcher: EdgeMatcher):
        super().__init__()
        self.matcher = matcher
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        def safe_callback(cur, total):
            if not self._stop:
                self.progress.emit(cur, total)
        # Pass a cancel-check so precompute can abort mid-loop without
        # needing QThread.terminate(); avoids leaving Qt in a bad state.
        self.matcher.precompute(
            progress_callback=safe_callback,
            cancel_check=self._should_stop,
        )
        if not self._stop:
            self.done.emit()


class AutoFillWorker(QThread):
    """
    Automatic tile placement using sequential strip detection + edge matching.

    Strategy:
    0. FIRST: Detect sequential strips from file order (tiles stored in screen order)
       and place them as connected rows/columns — this gives the best results
    1. THEN: Use edge matching to fill remaining gaps
    2. Multi-pass with escalating thresholds for gap filling
    """
    progress = Signal(str)  # status message
    tile_placed = Signal(int, int, int)  # row, col, tile_idx
    done = Signal(int)  # avoid shadowing QThread.finished

    def __init__(self, matcher: EdgeMatcher, grid: dict, grid_rows: int,
                 grid_cols: int, threshold: float = 0.06,
                 tiles: list = None):
        super().__init__()
        self.matcher = matcher
        self.grid = dict(grid)  # copy
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.initial_threshold = threshold
        self.tiles = tiles or []  # needed for strip detection
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        import numpy as np
        placed = 0

        try:
            # Phase 0: Sequential strip detection (the big win)
            if not self.grid and self.tiles:
                self.progress.emit("Phase 0: Detecting sequential strips from file order...")
                strip_grid = build_grid_from_strips(
                    self.tiles, self.grid_cols, self.grid_rows
                )
                if strip_grid:
                    for (r, c), tile_idx in strip_grid.items():
                        if self._stop:
                            break
                        self.grid[(r, c)] = tile_idx
                        self.matcher.mark_used(tile_idx)
                        self.tile_placed.emit(r, c, tile_idx)
                        placed += 1

                    self.progress.emit(
                        f"Strip detection placed {placed} tiles from file order"
                    )

            # Phase 1: Place seed tiles if grid is still mostly empty
            if len(self.grid) < 5:
                placed += self._place_seeds()
                if self._stop or not self.grid:
                    self.done.emit(placed)
                    return

            # Phase 2: Multi-pass greedy fill with escalating thresholds
            thresholds = [
                self.initial_threshold,       # Pass 1: strict (high confidence)
                self.initial_threshold * 2.0,  # Pass 2: relaxed
                self.initial_threshold * 4.0,  # Pass 3: permissive
                self.initial_threshold * 8.0,  # Pass 4: gap fill
            ]

            for pass_num, threshold in enumerate(thresholds):
                if self._stop:
                    break

                self.progress.emit(
                    f"Pass {pass_num + 1}/{len(thresholds)} "
                    f"(threshold: {threshold:.3f}, placed: {placed})"
                )

                pass_placed = self._greedy_fill_pass(threshold)
                placed += pass_placed

                self.progress.emit(
                    f"Pass {pass_num + 1} done: +{pass_placed} tiles "
                    f"(total: {placed}/{self.grid_rows * self.grid_cols})"
                )

                # If canvas is mostly full, stop
                fill_ratio = len(self.grid) / (self.grid_rows * self.grid_cols)
                if fill_ratio > 0.95:
                    break

                # If this pass placed nothing and we still have frontier, try new seeds
                if pass_placed == 0 and pass_num < 2:
                    new_seeds = self._place_seeds(max_seeds=3)
                    placed += new_seeds
                    if new_seeds > 0:
                        self.progress.emit(f"Planted {new_seeds} new seed tiles for next pass")

        except Exception as e:
            self.progress.emit(f"Error during auto-fill: {e}")

        total_cells = self.grid_rows * self.grid_cols
        self.progress.emit(
            f"Auto-fill complete: {placed} tiles placed. "
            f"Canvas: {len(self.grid)}/{total_cells} "
            f"({100 * len(self.grid) / total_cells:.1f}% filled)"
        )
        self.done.emit(placed)

    def _place_seeds(self, max_seeds: int = 5) -> int:
        """
        Place multiple distinctive seed tiles spread across the grid.
        Returns number of seeds placed.
        """
        import numpy as np

        if self.matcher.tops is None:
            return 0

        # Rank all unused non-solid tiles by visual distinctiveness (edge variance)
        candidates = []
        for i in range(self.matcher.n):
            if self.matcher.is_used(i):
                continue
            if self.matcher.is_solid is not None and self.matcher.is_solid[i]:
                continue
            all_edges = np.concatenate([
                self.matcher.tops[i], self.matcher.bottoms[i],
                self.matcher.lefts[i], self.matcher.rights[i]
            ])
            var = float(np.var(all_edges))
            candidates.append((i, var))

        if not candidates:
            return 0

        # Sort by variance descending (most distinctive first)
        candidates.sort(key=lambda x: -x[1])

        # Pick top seeds that are visually diverse from each other
        seeds = []
        for idx, var in candidates:
            if len(seeds) >= max_seeds:
                break
            # Ensure this seed has different color from existing seeds
            if self.matcher.mean_colors is not None and seeds:
                new_color = self.matcher.mean_colors[idx]
                too_similar = False
                for existing_idx in seeds:
                    existing_color = self.matcher.mean_colors[existing_idx]
                    color_dist = float(np.sqrt(np.sum((new_color - existing_color) ** 2)))
                    if color_dist < 30:  # Too similar in color
                        too_similar = True
                        break
                if too_similar:
                    continue
            seeds.append(idx)

        if not seeds:
            # Fallback: just use the most distinctive tile
            seeds = [candidates[0][0]]

        # Place seeds spread across the grid
        placed = 0
        seed_positions = self._get_seed_positions(len(seeds))

        for i, seed_idx in enumerate(seeds):
            if self._stop:
                break
            if i >= len(seed_positions):
                break

            r, c = seed_positions[i]
            # Find nearest empty cell if position is taken
            r, c = self._nearest_empty(r, c)
            if r < 0:
                continue

            self.grid[(r, c)] = seed_idx
            self.matcher.mark_used(seed_idx)
            self.tile_placed.emit(r, c, seed_idx)
            placed += 1
            self.progress.emit(
                f"Seed {i + 1}/{len(seeds)}: tile #{seed_idx} at ({r},{c})"
            )

        return placed

    def _get_seed_positions(self, n_seeds: int) -> list[tuple[int, int]]:
        """Generate spread-out grid positions for seed tiles."""
        positions = []
        if n_seeds == 1:
            positions.append((self.grid_rows // 2, self.grid_cols // 2))
        elif n_seeds == 2:
            positions.append((self.grid_rows // 3, self.grid_cols // 3))
            positions.append((2 * self.grid_rows // 3, 2 * self.grid_cols // 3))
        else:
            # Distribute in a grid pattern
            rows_per = max(1, int(n_seeds ** 0.5))
            cols_per = max(1, (n_seeds + rows_per - 1) // rows_per)
            for ri in range(rows_per):
                for ci in range(cols_per):
                    if len(positions) >= n_seeds:
                        break
                    r = (ri + 1) * self.grid_rows // (rows_per + 1)
                    c = (ci + 1) * self.grid_cols // (cols_per + 1)
                    positions.append((r, c))
        return positions

    def _nearest_empty(self, r: int, c: int) -> tuple[int, int]:
        """Find nearest empty cell to (r, c) using spiral search."""
        if (r, c) not in self.grid and 0 <= r < self.grid_rows and 0 <= c < self.grid_cols:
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

    def _greedy_fill_pass(self, threshold: float) -> int:
        """Run one pass of greedy frontier expansion with given threshold."""
        import numpy as np
        placed = 0
        stale = 0
        max_stale = 5

        max_iters = self.grid_rows * self.grid_cols
        for iteration in range(max_iters):
            if self._stop:
                break

            frontier = self._get_frontier()
            if not frontier:
                break

            best_cell = None
            best_tile = -1
            best_score = 999.0

            # Check top 30 most constrained frontier cells
            for (r, c, neighbors) in frontier[:30]:
                if self._stop:
                    break

                suggestions = self.matcher.find_best_for_cell(
                    neighbors, top_n=3, exclude_used=True
                )
                if not suggestions:
                    continue

                tile_idx, score = suggestions[0]

                # Bonus: color coherence with neighbors
                if self.matcher.mean_colors is not None:
                    color_bonus = self._color_coherence_bonus(
                        tile_idx, neighbors
                    )
                    score = score * 0.8 + color_bonus * 0.2

                if score < best_score:
                    best_score = score
                    best_tile = tile_idx
                    best_cell = (r, c)

            if best_cell is None or best_score > threshold:
                stale += 1
                if stale >= max_stale:
                    break
                continue

            stale = 0
            r, c = best_cell
            self.grid[(r, c)] = best_tile
            self.matcher.mark_used(best_tile)
            self.tile_placed.emit(r, c, best_tile)
            placed += 1

            if placed % 20 == 0:
                self.progress.emit(
                    f"Placed {placed} tiles... "
                    f"(score: {best_score:.4f}, threshold: {threshold:.3f})"
                )

        return placed

    def _color_coherence_bonus(self, tile_idx: int, neighbors: dict) -> float:
        """
        Compute color distance between tile and its placed neighbors.
        Returns 0-1 score (lower = more coherent).
        """
        import numpy as np
        tile_color = self.matcher.mean_colors[tile_idx]
        dists = []
        for n_idx in neighbors.values():
            if n_idx < self.matcher.n:
                n_color = self.matcher.mean_colors[n_idx]
                dist = float(np.sqrt(np.sum((tile_color - n_color) ** 2)))
                dists.append(dist / 441.7)  # Normalize: max RGB dist = sqrt(3*255^2)
        return sum(dists) / len(dists) if dists else 0.5

    def _get_frontier(self) -> list:
        """Get empty cells adjacent to placed tiles, with their neighbor info."""
        frontier = []
        seen = set()

        for (r, c) in self.grid:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) in self.grid or (nr, nc) in seen:
                    continue
                if 0 <= nr < self.grid_rows and 0 <= nc < self.grid_cols:
                    neighbors = {}
                    if (nr - 1, nc) in self.grid:
                        neighbors["top"] = self.grid[(nr - 1, nc)]
                    if (nr + 1, nc) in self.grid:
                        neighbors["bottom"] = self.grid[(nr + 1, nc)]
                    if (nr, nc - 1) in self.grid:
                        neighbors["left"] = self.grid[(nr, nc - 1)]
                    if (nr, nc + 1) in self.grid:
                        neighbors["right"] = self.grid[(nr, nc + 1)]

                    if neighbors:
                        frontier.append((nr, nc, neighbors))
                        seen.add((nr, nc))

        # Prefer cells with more placed neighbors (better constraints)
        frontier.sort(key=lambda x: -len(x[2]))
        return frontier


class TileButton(QLabel):
    """Clickable tile thumbnail in the suggestion/palette panel."""
    clicked = None  # Will be set per instance

    def __init__(self, tile: Tile, index: int, size: int = 64):
        super().__init__()
        self.tile = tile
        self.tile_index = index
        self.display_size = size
        self.setFixedSize(size, size)
        self.setCursor(QCursor(Qt.PointingHandCursor))
        self._set_pixmap()
        self.setToolTip(f"Tile #{index} ({tile.width}x{tile.height})\n"
                        f"Source: {tile.source_file}\nKey: {tile.key_hex}")

    def _set_pixmap(self):
        img = QImage(self.tile.pixel_data, self.tile.width, self.tile.height,
                     self.tile.width * 4, QImage.Format_RGBA8888)
        pm = QPixmap.fromImage(img).scaled(
            self.display_size, self.display_size,
            Qt.KeepAspectRatio, Qt.FastTransformation
        )
        self.setPixmap(pm)
        self.setAlignment(Qt.AlignCenter)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and callable(self.clicked):
            self.clicked(self.tile_index)


class StitchCanvas(QWidget):
    """
    Main stitching workspace.

    Layout:
    - Left: Grid canvas (QGraphicsView) where tiles are placed
    - Right: Tile palette + suggestion panel
    - Bottom: Controls (canvas size, export, hints)
    """

    def __init__(self, tiles: list[Tile], detected_cols: int = 0, parent=None):
        super().__init__(parent)
        self.all_tiles = tiles
        self.non_blank_tiles = [t for t in tiles if not t.is_blank]

        # Grid state — use detected resolution if smart reconstruction ran,
        # otherwise fall back to 1920×1088 (30×17 tiles of 64px each).
        self.grid_cols = detected_cols if detected_cols > 0 else 30
        self.grid_rows = 17  # 1080/64 ~= 17
        self.tile_w = 64
        self.tile_h = 64
        self.grid: dict[tuple[int, int], int] = {}  # (row,col) -> tile_index

        # Dedup
        self._unique_indices: set[int] = None  # Computed lazily
        self._hover_preview_item = None  # For hover preview on canvas

        # Edge matcher
        self.matcher = EdgeMatcher(self.non_blank_tiles)
        self.selected_tile_idx: int = -1
        self.selected_cell: tuple[int, int] = (-1, -1)

        # Worker references
        self._worker = None
        self._auto_worker = None
        self._stopped = False

        self._build_ui()
        self._draw_empty_grid()
        self._start_precompute()

    def cleanup(self):
        """Stop all background workers safely. Call before deleting this widget.

        Cooperative path first (workers honour cancel_check / _should_stop).
        Falls back to QThread.terminate() only if a worker refuses to exit
        within 3 seconds — which logs a warning because terminate is unsafe
        and indicates a worker without proper cancellation hooks.
        """
        import sys
        self._stopped = True
        # Stop precompute worker
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            try:
                self._worker.progress.disconnect()
                self._worker.done.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._worker.wait(3000)
            if self._worker.isRunning():
                print(
                    "[stitch_canvas] WARN: PrecomputeWorker did not stop "
                    "cooperatively within 3s — forcing terminate()",
                    file=sys.stderr,
                )
                self._worker.terminate()
                self._worker.wait(1000)
        # Stop auto-fill worker
        if self._auto_worker is not None and self._auto_worker.isRunning():
            self._auto_worker.stop()
            try:
                self._auto_worker.progress.disconnect()
                self._auto_worker.tile_placed.disconnect()
                self._auto_worker.done.disconnect()
            except (RuntimeError, TypeError):
                pass
            self._auto_worker.wait(3000)
            if self._auto_worker.isRunning():
                print(
                    "[stitch_canvas] WARN: AutoFillWorker did not stop "
                    "cooperatively within 3s — forcing terminate()",
                    file=sys.stderr,
                )
                self._auto_worker.terminate()
                self._auto_worker.wait(1000)

    def _build_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(4, 4, 4, 4)

        splitter = QSplitter(Qt.Horizontal)

        # === LEFT: Canvas area ===
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Canvas controls
        ctrl_bar = QHBoxLayout()

        ctrl_bar.addWidget(QLabel("Screen:"))
        self.width_spin = QSpinBox()
        self.width_spin.setRange(640, 3840)
        self.width_spin.setValue(self.grid_cols * 64)  # reflects detected resolution
        self.width_spin.setSuffix("px")
        self.width_spin.setSingleStep(64)
        ctrl_bar.addWidget(self.width_spin)

        ctrl_bar.addWidget(QLabel("x"))
        self.height_spin = QSpinBox()
        self.height_spin.setRange(480, 2160)
        self.height_spin.setValue(self.grid_rows * 64)  # 17*64=1088, close to 1080
        self.height_spin.setSuffix("px")
        self.height_spin.setSingleStep(64)
        ctrl_bar.addWidget(self.height_spin)

        self.btn_resize = QPushButton("Apply Size")
        self.btn_resize.clicked.connect(self._apply_canvas_size)
        ctrl_bar.addWidget(self.btn_resize)

        ctrl_bar.addStretch()

        self.btn_autofill = QPushButton("AUTO-FILL")
        self.btn_autofill.clicked.connect(self._start_autofill)
        self.btn_autofill.setStyleSheet(
            "QPushButton { background: #e94560; color: white; font-weight: bold; "
            "border-radius: 6px; padding: 8px 20px; font-size: 13px; }"
            "QPushButton:hover { background: #ff6b81; }"
            "QPushButton:disabled { background: #555; color: #888; }"
        )
        self.btn_autofill.setEnabled(False)  # Enabled after precompute
        ctrl_bar.addWidget(self.btn_autofill)

        self.btn_stop_auto = QPushButton("Stop")
        self.btn_stop_auto.clicked.connect(self._stop_autofill)
        self.btn_stop_auto.setStyleSheet(
            "QPushButton { background: #333; color: #e94560; border-radius: 6px; padding: 8px 12px; }"
        )
        self.btn_stop_auto.setEnabled(False)
        ctrl_bar.addWidget(self.btn_stop_auto)

        ctrl_bar.addSpacing(10)

        self.btn_clear = QPushButton("Clear Canvas")
        self.btn_clear.clicked.connect(self._clear_canvas)
        self.btn_clear.setStyleSheet("color: #e94560;")
        ctrl_bar.addWidget(self.btn_clear)

        self.btn_export = QPushButton("Export PNG")
        self.btn_export.clicked.connect(self._export_canvas)
        self.btn_export.setStyleSheet("background: #0a7e3d; color: white;")
        ctrl_bar.addWidget(self.btn_export)

        self.btn_crop_export = QPushButton("Crop Export")
        self.btn_crop_export.clicked.connect(self._crop_export_canvas)
        self.btn_crop_export.setToolTip("Export only the filled bounding box area")
        self.btn_crop_export.setStyleSheet("background: #0a5e2d; color: white;")
        ctrl_bar.addWidget(self.btn_crop_export)

        left_layout.addLayout(ctrl_bar)

        # Graphics scene and view
        self.scene = QGraphicsScene()
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing, False)
        self.view.setDragMode(QGraphicsView.ScrollHandDrag)
        self.view.setStyleSheet("background: #0d0d1a; border: 1px solid #333;")
        self.view.setMouseTracking(True)
        left_layout.addWidget(self.view)

        # Status bar
        self.canvas_status = QLabel("Click a grid cell to select it, then pick a tile from the right panel.")
        self.canvas_status.setStyleSheet("color: #8888aa; padding: 4px;")
        left_layout.addWidget(self.canvas_status)

        splitter.addWidget(left_widget)

        # === RIGHT: Tile palette + suggestions ===
        right_widget = QWidget()
        right_widget.setMinimumWidth(300)
        right_widget.setMaximumWidth(500)
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 0, 0, 0)

        # Precompute progress
        self.precompute_bar = QProgressBar()
        self.precompute_bar.setFormat("Computing edges: %p%")
        self.precompute_bar.setStyleSheet(
            "QProgressBar { background: #1a1a2e; border: 1px solid #333; height: 20px; }"
            "QProgressBar::chunk { background: #00d4ff; }"
        )
        right_layout.addWidget(self.precompute_bar)

        # Suggestions group
        suggest_group = QGroupBox("Edge-Match Suggestions")
        suggest_group.setStyleSheet(
            "QGroupBox { color: #00d4ff; border: 1px solid #333; "
            "border-radius: 4px; margin-top: 8px; padding-top: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
        )
        suggest_layout = QVBoxLayout(suggest_group)

        self.suggest_label = QLabel("Select a cell on the canvas to see suggestions.")
        self.suggest_label.setStyleSheet("color: #8888aa;")
        self.suggest_label.setWordWrap(True)
        suggest_layout.addWidget(self.suggest_label)

        self.btn_reverse_hint = QPushButton("Find Best Position for Selected Tile")
        self.btn_reverse_hint.setToolTip(
            "Select a tile from the palette, then click this to highlight\n"
            "the best empty cells on the canvas where it fits."
        )
        self.btn_reverse_hint.clicked.connect(self._reverse_hint)
        self.btn_reverse_hint.setStyleSheet(
            "QPushButton { background: #1a3a5c; color: #00d4ff; border-radius: 4px; padding: 6px; }"
            "QPushButton:hover { background: #254a6e; }"
        )
        suggest_layout.addWidget(self.btn_reverse_hint)

        self.suggest_scroll = QScrollArea()
        self.suggest_scroll.setWidgetResizable(True)
        self.suggest_scroll.setMinimumHeight(200)
        self.suggest_scroll.setStyleSheet("background: #12122a; border: none;")
        self.suggest_container = QWidget()
        self.suggest_grid = QGridLayout(self.suggest_container)
        self.suggest_grid.setSpacing(4)
        self.suggest_scroll.setWidget(self.suggest_container)
        suggest_layout.addWidget(self.suggest_scroll)

        right_layout.addWidget(suggest_group)

        # Tile palette group
        palette_group = QGroupBox(f"All Tiles ({len(self.non_blank_tiles)} non-blank)")
        palette_group.setStyleSheet(
            "QGroupBox { color: #00d4ff; border: 1px solid #333; "
            "border-radius: 4px; margin-top: 8px; padding-top: 16px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 10px; }"
        )
        palette_layout = QVBoxLayout(palette_group)

        # Filter controls
        filter_row = QHBoxLayout()
        self.chk_hide_used = QCheckBox("Hide used")
        self.chk_hide_used.setChecked(True)
        self.chk_hide_used.stateChanged.connect(self._refresh_palette)
        filter_row.addWidget(self.chk_hide_used)

        self.chk_dedup = QCheckBox("Hide duplicates")
        self.chk_dedup.setChecked(False)
        self.chk_dedup.setToolTip("Remove visually identical tiles (keeps one per group)")
        self.chk_dedup.stateChanged.connect(self._on_dedup_changed)
        filter_row.addWidget(self.chk_dedup)

        self.source_filter = QComboBox()
        self.source_filter.addItem("All sources")
        sources = sorted(set(t.source_file for t in self.non_blank_tiles))
        for s in sources:
            self.source_filter.addItem(s)
        self.source_filter.currentIndexChanged.connect(self._refresh_palette)
        filter_row.addWidget(self.source_filter)
        palette_layout.addLayout(filter_row)

        # Page controls
        page_row = QHBoxLayout()
        self.btn_prev_page = QPushButton("< Prev")
        self.btn_prev_page.clicked.connect(self._prev_page)
        page_row.addWidget(self.btn_prev_page)
        self.page_label = QLabel("Page 1")
        self.page_label.setAlignment(Qt.AlignCenter)
        page_row.addWidget(self.page_label)
        self.btn_next_page = QPushButton("Next >")
        self.btn_next_page.clicked.connect(self._next_page)
        page_row.addWidget(self.btn_next_page)
        palette_layout.addLayout(page_row)

        self.palette_scroll = QScrollArea()
        self.palette_scroll.setWidgetResizable(True)
        self.palette_scroll.setStyleSheet("background: #12122a; border: none;")
        self.palette_container = QWidget()
        self.palette_grid = QGridLayout(self.palette_container)
        self.palette_grid.setSpacing(3)
        self.palette_scroll.setWidget(self.palette_container)
        palette_layout.addWidget(self.palette_scroll)

        right_layout.addWidget(palette_group)

        splitter.addWidget(right_widget)
        splitter.setSizes([700, 300])

        main_layout.addWidget(splitter)

        # Palette paging state
        self.palette_page = 0
        self.palette_page_size = 100  # tiles per page
        self._filtered_indices = []

    def _start_precompute(self):
        """Start background edge precomputation."""
        self.precompute_bar.setMaximum(len(self.non_blank_tiles))
        self.precompute_bar.setValue(0)

        self._worker = PrecomputeWorker(self.matcher)
        self._worker.progress.connect(
            lambda cur, total: self.precompute_bar.setValue(cur) if not self._stopped else None
        )
        self._worker.done.connect(self._on_precompute_done)
        self._worker.start()

    def _on_precompute_done(self):
        self.precompute_bar.setValue(self.precompute_bar.maximum())
        self.precompute_bar.setFormat("Edge computation complete! Auto-filling...")
        self.btn_autofill.setEnabled(True)
        self._refresh_palette()

        # Auto-start filling immediately
        self._start_autofill()

    def _draw_empty_grid(self):
        """Draw the empty grid on the canvas."""
        self.scene.clear()
        self._cell_items = {}  # (row,col) -> QGraphicsRectItem
        self._tile_items = {}  # (row,col) -> QGraphicsPixmapItem

        pen = QPen(QColor(50, 50, 80), 1)
        selected_pen = QPen(QColor(0, 212, 255), 2)

        total_w = self.grid_cols * self.tile_w
        total_h = self.grid_rows * self.tile_h

        # Background
        bg = self.scene.addRect(0, 0, total_w, total_h,
                                QPen(Qt.NoPen),
                                QBrush(QColor(20, 20, 40)))

        # Grid cells
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                x = c * self.tile_w
                y = r * self.tile_h
                rect = self.scene.addRect(
                    x, y, self.tile_w, self.tile_h,
                    pen, QBrush(QColor(25, 25, 50))
                )
                rect.setData(0, r)  # store row
                rect.setData(1, c)  # store col
                rect.setAcceptHoverEvents(True)
                self._cell_items[(r, c)] = rect

        # Make view interactive
        self.view.setScene(self.scene)
        self.view.setSceneRect(0, 0, total_w, total_h)
        self.scene.mousePressEvent = self._scene_click
        self.scene.mouseMoveEvent = self._scene_hover

        # Redraw placed tiles
        for (r, c), tile_idx in self.grid.items():
            self._place_tile_visual(r, c, tile_idx)

    def _scene_click(self, event):
        """Handle click on canvas to select a cell."""
        pos = event.scenePos()
        c = int(pos.x() // self.tile_w)
        r = int(pos.y() // self.tile_h)

        if 0 <= r < self.grid_rows and 0 <= c < self.grid_cols:
            # Deselect old cell
            if self.selected_cell != (-1, -1):
                old_r, old_c = self.selected_cell
                if (old_r, old_c) in self._cell_items:
                    self._cell_items[(old_r, old_c)].setPen(
                        QPen(QColor(50, 50, 80), 1)
                    )

            self.selected_cell = (r, c)
            self._clear_reverse_highlights()
            # Highlight selected cell
            self._cell_items[(r, c)].setPen(QPen(QColor(0, 212, 255), 2))

            if (r, c) in self.grid:
                tile_idx = self.grid[(r, c)]
                self.canvas_status.setText(
                    f"Cell ({r},{c}) — Tile #{tile_idx} placed. "
                    f"Right-click to remove. Select a tile to replace."
                )
            else:
                self.canvas_status.setText(
                    f"Cell ({r},{c}) selected — Pick a tile from suggestions or palette."
                )

            # If tile is selected, place it
            if self.selected_tile_idx >= 0:
                self._place_tile(r, c, self.selected_tile_idx)
                self.selected_tile_idx = -1

            # Show suggestions for this cell
            self._update_suggestions(r, c)

    def _place_tile(self, row: int, col: int, tile_idx: int):
        """Place a tile at the given grid position."""
        # Remove old tile if present
        if (row, col) in self.grid:
            old_idx = self.grid[(row, col)]
            self.matcher.unmark_used(old_idx)

        self.grid[(row, col)] = tile_idx
        self.matcher.mark_used(tile_idx)
        self._place_tile_visual(row, col, tile_idx)

        placed = len(self.grid)
        self.canvas_status.setText(
            f"Placed tile #{tile_idx} at ({row},{col}). "
            f"Total placed: {placed}/{self.grid_rows * self.grid_cols}"
        )

        if self.chk_hide_used.isChecked():
            self._refresh_palette()

    def _place_tile_visual(self, row: int, col: int, tile_idx: int):
        """Draw the tile pixmap on the canvas."""
        # Remove old visual if any
        if (row, col) in self._tile_items:
            self.scene.removeItem(self._tile_items[(row, col)])

        tile = self.non_blank_tiles[tile_idx]
        img = QImage(tile.pixel_data, tile.width, tile.height,
                     tile.width * 4, QImage.Format_RGBA8888)
        pm = QPixmap.fromImage(img)
        if pm.width() != self.tile_w or pm.height() != self.tile_h:
            pm = pm.scaled(self.tile_w, self.tile_h,
                           Qt.IgnoreAspectRatio, Qt.FastTransformation)

        item = self.scene.addPixmap(pm)
        item.setPos(col * self.tile_w, row * self.tile_h)
        item.setZValue(1)  # Above grid lines
        self._tile_items[(row, col)] = item

    def _remove_tile(self, row: int, col: int):
        """Remove a tile from the grid."""
        if (row, col) in self.grid:
            tile_idx = self.grid.pop((row, col))
            self.matcher.unmark_used(tile_idx)
            if (row, col) in self._tile_items:
                self.scene.removeItem(self._tile_items.pop((row, col)))
            # Reset cell appearance
            self._cell_items[(row, col)].setBrush(QBrush(QColor(25, 25, 50)))
            self.canvas_status.setText(f"Removed tile from ({row},{col}).")
            if self.chk_hide_used.isChecked():
                self._refresh_palette()

    def _update_suggestions(self, row: int, col: int):
        """Update the suggestion panel for the selected cell."""
        # Clear old suggestions
        while self.suggest_grid.count():
            item = self.suggest_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not self.matcher.edges:
            self.suggest_label.setText("Edge computation still in progress...")
            return

        # Find neighbors
        neighbors = {}
        if (row - 1, col) in self.grid:
            neighbors["top"] = self.grid[(row - 1, col)]
        if (row + 1, col) in self.grid:
            neighbors["bottom"] = self.grid[(row + 1, col)]
        if (row, col - 1) in self.grid:
            neighbors["left"] = self.grid[(row, col - 1)]
        if (row, col + 1) in self.grid:
            neighbors["right"] = self.grid[(row, col + 1)]

        if not neighbors:
            self.suggest_label.setText(
                "No placed neighbors. Place adjacent tiles first for suggestions.\n"
                "Tip: Start by placing recognizable tiles (text, icons) manually."
            )
            return

        suggestions = self.matcher.find_best_for_cell(
            neighbors, top_n=20, exclude_used=self.chk_hide_used.isChecked()
        )

        if not suggestions:
            self.suggest_label.setText("No suggestions found.")
            return

        self.suggest_label.setText(
            f"Top {len(suggestions)} matches for cell ({row},{col}) "
            f"based on {len(neighbors)} neighbor(s):"
        )

        cols = 5
        for i, (tile_idx, score) in enumerate(suggestions):
            tile = self.non_blank_tiles[tile_idx]
            btn = TileButton(tile, tile_idx, size=52)
            btn.clicked = lambda idx, r=row, c=col: self._place_tile(r, c, idx)
            btn.setStyleSheet(
                f"border: 2px solid {self._score_color(score)}; border-radius: 3px;"
            )
            btn.setToolTip(
                f"Tile #{tile_idx} — Score: {score:.4f}\n"
                f"({tile.width}x{tile.height}) from {tile.source_file}"
            )
            r = i // cols
            c_pos = i % cols
            self.suggest_grid.addWidget(btn, r, c_pos)

    def _score_color(self, score: float) -> str:
        """Return color based on match score (lower = greener)."""
        if score < 0.01:
            return "#00ff00"
        elif score < 0.05:
            return "#88ff00"
        elif score < 0.10:
            return "#ffff00"
        elif score < 0.20:
            return "#ff8800"
        else:
            return "#ff0000"

    def _refresh_palette(self):
        """Refresh the tile palette with current filters."""
        # Clear
        while self.palette_grid.count():
            item = self.palette_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        # Build filtered list
        hide_used = self.chk_hide_used.isChecked()
        hide_dupes = self.chk_dedup.isChecked()
        source = self.source_filter.currentText()

        self._filtered_indices = []
        for i, tile in enumerate(self.non_blank_tiles):
            if hide_used and self.matcher.is_used(i):
                continue
            if source != "All sources" and tile.source_file != source:
                continue
            if hide_dupes and self._unique_indices is not None and i not in self._unique_indices:
                continue
            self._filtered_indices.append(i)

        # Paginate
        total = len(self._filtered_indices)
        total_pages = max(1, (total + self.palette_page_size - 1) // self.palette_page_size)
        self.palette_page = min(self.palette_page, total_pages - 1)

        start = self.palette_page * self.palette_page_size
        end = min(start + self.palette_page_size, total)
        page_indices = self._filtered_indices[start:end]

        self.page_label.setText(f"Page {self.palette_page + 1}/{total_pages} ({total} tiles)")

        cols = 5
        for i, tile_idx in enumerate(page_indices):
            tile = self.non_blank_tiles[tile_idx]
            btn = TileButton(tile, tile_idx, size=48)
            btn.clicked = self._on_palette_tile_click
            btn.setStyleSheet("border: 1px solid #444; border-radius: 2px;")
            r = i // cols
            c = i % cols
            self.palette_grid.addWidget(btn, r, c)

    def _on_palette_tile_click(self, tile_idx: int):
        """Handle click on a palette tile."""
        self.selected_tile_idx = tile_idx
        r, c = self.selected_cell
        if r >= 0 and c >= 0:
            # Cell is already selected — place immediately
            self._place_tile(r, c, tile_idx)
            self.selected_tile_idx = -1
            # Auto-advance to next cell
            next_c = c + 1
            next_r = r
            if next_c >= self.grid_cols:
                next_c = 0
                next_r += 1
            if next_r < self.grid_rows:
                self.selected_cell = (next_r, next_c)
                # Highlight
                if (r, c) in self._cell_items:
                    self._cell_items[(r, c)].setPen(QPen(QColor(50, 50, 80), 1))
                if (next_r, next_c) in self._cell_items:
                    self._cell_items[(next_r, next_c)].setPen(
                        QPen(QColor(0, 212, 255), 2)
                    )
                self._update_suggestions(next_r, next_c)
        else:
            self.canvas_status.setText(
                f"Tile #{tile_idx} selected. Now click a cell on the canvas to place it."
            )

    def _prev_page(self):
        if self.palette_page > 0:
            self.palette_page -= 1
            self._refresh_palette()

    def _next_page(self):
        total = len(self._filtered_indices)
        total_pages = max(1, (total + self.palette_page_size - 1) // self.palette_page_size)
        if self.palette_page < total_pages - 1:
            self.palette_page += 1
            self._refresh_palette()

    def _apply_canvas_size(self):
        """Resize the grid based on width/height spinboxes."""
        w = self.width_spin.value()
        h = self.height_spin.value()
        new_cols = w // self.tile_w
        new_rows = h // self.tile_h

        if new_cols == self.grid_cols and new_rows == self.grid_rows:
            return

        # Remove tiles that fall outside new bounds
        to_remove = []
        for (r, c), idx in self.grid.items():
            if r >= new_rows or c >= new_cols:
                to_remove.append((r, c))
        for rc in to_remove:
            self._remove_tile(*rc)

        self.grid_cols = new_cols
        self.grid_rows = new_rows
        self._draw_empty_grid()
        self.canvas_status.setText(
            f"Canvas resized to {new_cols * self.tile_w}x{new_rows * self.tile_h} "
            f"({new_cols}x{new_rows} cells)"
        )

    def _clear_canvas(self):
        """Clear all placed tiles."""
        reply = QMessageBox.question(
            self, "Clear Canvas",
            "Remove all placed tiles?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            for (r, c) in list(self.grid.keys()):
                idx = self.grid[(r, c)]
                self.matcher.unmark_used(idx)
            self.grid.clear()
            self._draw_empty_grid()
            self._refresh_palette()
            self.canvas_status.setText("Canvas cleared.")

    def save_session(self, filepath):
        """Save grid state to JSON file (version 2 — stable_id based)."""
        import json
        grid_entries = []
        for (r, c), idx in self.grid.items():
            if 0 <= idx < len(self.non_blank_tiles):
                tile = self.non_blank_tiles[idx]
                grid_entries.append({
                    "row": r,
                    "col": c,
                    "stable_id": tile.stable_id,
                    "source_file": tile.source_file,
                    "source_path": tile.source_path,
                    "tile_index": tile.tile_index,
                    "file_offset": tile.file_offset,
                    "key_hex": tile.key_hex,
                    "bpp": tile.bpp,
                })
        data = {
            "version": 2,
            "grid_cols": self.grid_cols,
            "grid_rows": self.grid_rows,
            "source_files": list(set(t.source_file for t in self.all_tiles)),
            "grid": grid_entries,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_session(self, filepath):
        """Restore grid state from saved JSON file.

        Version 2: uses stable_id lookup for robust cross-session restore.
        Version 1 / legacy: falls back to index-based restore (backward compat).
        """
        import json
        with open(filepath, 'r') as f:
            data = json.load(f)

        version = data.get("version", 1)
        loaded = skipped = 0

        # Unmark all currently placed tiles before clearing
        for (r, c), idx in list(self.grid.items()):
            self.matcher.unmark_used(idx)
        self.grid.clear()

        if version == 2:
            # Build stable_id -> non_blank_tiles index map
            sid_map: dict[str, int] = {
                t.stable_id: i for i, t in enumerate(self.non_blank_tiles)
            }

            # Warn if session source files differ from current tiles
            session_sources = set(data.get("source_files", []))
            current_sources = set(t.source_file for t in self.all_tiles)
            if session_sources and session_sources != current_sources:
                missing = session_sources - current_sources
                extra = current_sources - session_sources
                msgs = []
                if missing:
                    msgs.append(f"session had {missing} (not loaded)")
                if extra:
                    msgs.append(f"current has {extra} (new)")
                self.canvas_status.setText(
                    f"Warning: source files differ — {'; '.join(msgs)}"
                )

            for entry in data.get("grid", []):
                try:
                    r = int(entry["row"])
                    c = int(entry["col"])
                    sid = entry["stable_id"]
                except (KeyError, ValueError):
                    skipped += 1
                    continue
                idx = sid_map.get(sid)
                if idx is None:
                    skipped += 1
                    continue
                if 0 <= r < self.grid_rows and 0 <= c < self.grid_cols:
                    self.grid[(r, c)] = idx
                    self.matcher.mark_used(idx)
                    loaded += 1
                else:
                    skipped += 1

            if skipped:
                print(f"[session] {skipped} grid entries had no matching stable_id in current tiles")
        else:
            # Legacy version 1: grid values are "r,c" -> int index
            max_idx = len(self.non_blank_tiles) - 1
            for key, idx in data.get('grid', {}).items():
                try:
                    r, c = map(int, key.split(','))
                except ValueError:
                    skipped += 1
                    continue
                if (isinstance(idx, int)
                        and 0 <= idx <= max_idx
                        and 0 <= r < self.grid_rows
                        and 0 <= c < self.grid_cols):
                    self.grid[(r, c)] = idx
                    self.matcher.mark_used(idx)
                    loaded += 1
                else:
                    skipped += 1

        self._draw_empty_grid()
        self._refresh_palette()
        msg = f"Session loaded: {loaded} tiles restored."
        if skipped:
            msg += f"  ({skipped} entries not matched)"
        self.canvas_status.setText(msg)

    def _start_autofill(self):
        """Start automatic tile placement."""
        self.btn_autofill.setEnabled(False)
        self.btn_stop_auto.setEnabled(True)
        self.canvas_status.setText("Auto-fill running...")

        self._auto_worker = AutoFillWorker(
            self.matcher, self.grid,
            self.grid_rows, self.grid_cols,
            threshold=0.08,
            tiles=self.non_blank_tiles
        )
        self._auto_worker.progress.connect(
            lambda msg: self.canvas_status.setText(msg) if not self._stopped else None
        )
        self._auto_worker.tile_placed.connect(self._on_auto_tile_placed)
        self._auto_worker.done.connect(self._on_autofill_done)
        self._auto_worker.start()

    def _stop_autofill(self):
        """Stop the auto-fill process."""
        if hasattr(self, '_auto_worker') and self._auto_worker.isRunning():
            self._auto_worker.stop()
            self.canvas_status.setText("Stopping auto-fill...")

    def _on_auto_tile_placed(self, row: int, col: int, tile_idx: int):
        """Called when auto-fill places a tile."""
        self.grid[(row, col)] = tile_idx
        self.matcher.mark_used(tile_idx)
        self._place_tile_visual(row, col, tile_idx)

    def _on_autofill_done(self, total_placed: int):
        """Called when auto-fill completes."""
        self.btn_autofill.setEnabled(True)
        self.btn_stop_auto.setEnabled(False)
        self.canvas_status.setText(
            f"Auto-fill done: {total_placed} tiles placed. "
            f"Total on canvas: {len(self.grid)}/{self.grid_rows * self.grid_cols}. "
            f"You can manually adjust or run auto-fill again."
        )
        self._refresh_palette()

    def _export_canvas(self):
        """Export the current canvas as a PNG image."""
        if not self.grid:
            QMessageBox.warning(self, "Export", "No tiles placed on canvas.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Reconstructed Screen", "",
            "PNG Image (*.png);;BMP Image (*.bmp)"
        )
        if not path:
            return

        # Build image
        w = self.grid_cols * self.tile_w
        h = self.grid_rows * self.tile_h
        result = Image.new("RGBA", (w, h), (0, 0, 0, 255))

        for (r, c), tile_idx in self.grid.items():
            tile = self.non_blank_tiles[tile_idx]
            tile_img = Image.frombytes("RGBA", (tile.width, tile.height), tile.pixel_data)
            if tile_img.size != (self.tile_w, self.tile_h):
                tile_img = tile_img.resize((self.tile_w, self.tile_h), Image.NEAREST)
            result.paste(tile_img, (c * self.tile_w, r * self.tile_h))

        result.save(path)
        self.canvas_status.setText(f"Exported to {path}")
        QMessageBox.information(self, "Export", f"Saved reconstructed screen to:\n{path}")

    # === NEW FEATURES: Dedup, Reverse Hints, Hover Preview, Crop Export ===

    def _on_dedup_changed(self, state):
        """Compute unique indices lazily on first toggle, then refresh palette."""
        if state and self._unique_indices is None:
            self.canvas_status.setText("Computing duplicate hashes...")
            from PySide6.QtWidgets import QApplication
            QApplication.processEvents()
            unique = get_unique_indices(self.non_blank_tiles)
            self._unique_indices = set(unique)
            self.canvas_status.setText(
                f"Dedup: {len(self.non_blank_tiles)} tiles → "
                f"{len(self._unique_indices)} unique"
            )
        self._refresh_palette()

    def _reverse_hint(self):
        """Highlight the best empty canvas cells for the currently selected tile."""
        if self.selected_tile_idx < 0:
            QMessageBox.information(
                self, "Reverse Hint",
                "Select a tile from the palette first, then click this button."
            )
            return

        if not self.matcher.edges:
            QMessageBox.information(
                self, "Reverse Hint",
                "Edge computation is still in progress. Please wait."
            )
            return

        tile_idx = self.selected_tile_idx
        # Clear any previous highlights
        self._clear_reverse_highlights()

        # Find all empty cells that have at least one placed neighbor
        candidates = []
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                if (r, c) in self.grid:
                    continue
                neighbors = {}
                if (r - 1, c) in self.grid:
                    neighbors["top"] = self.grid[(r - 1, c)]
                if (r + 1, c) in self.grid:
                    neighbors["bottom"] = self.grid[(r + 1, c)]
                if (r, c - 1) in self.grid:
                    neighbors["left"] = self.grid[(r, c - 1)]
                if (r, c + 1) in self.grid:
                    neighbors["right"] = self.grid[(r, c + 1)]
                if neighbors:
                    # Compute how well this specific tile fits here
                    score = self.matcher.score_tile_at_cell(tile_idx, neighbors)
                    candidates.append((r, c, score))

        if not candidates:
            self.canvas_status.setText(
                "No empty cells with placed neighbors found. Place some tiles first."
            )
            return

        # Sort by score (lower = better), take top 10
        candidates.sort(key=lambda x: x[2])
        top_n = min(10, len(candidates))
        best = candidates[:top_n]

        # Highlight cells with green-to-yellow gradient
        self._reverse_highlight_items = []
        for rank, (r, c, score) in enumerate(best):
            alpha = max(40, 180 - rank * 15)
            color = QColor(0, 255, 100, alpha) if rank < 3 else QColor(255, 255, 0, alpha)
            highlight = self.scene.addRect(
                c * self.tile_w + 2, r * self.tile_h + 2,
                self.tile_w - 4, self.tile_h - 4,
                QPen(color, 2), QBrush(QColor(color.red(), color.green(), color.blue(), 40))
            )
            highlight.setZValue(5)
            self._reverse_highlight_items.append(highlight)

        self.canvas_status.setText(
            f"Reverse hint: Top {top_n} positions for tile #{tile_idx}. "
            f"Best score: {best[0][2]:.4f} at ({best[0][0]},{best[0][1]})"
        )

    def _clear_reverse_highlights(self):
        """Remove all reverse hint highlights from canvas."""
        if hasattr(self, '_reverse_highlight_items'):
            for item in self._reverse_highlight_items:
                self.scene.removeItem(item)
            self._reverse_highlight_items = []

    def _scene_hover(self, event):
        """Show a semi-transparent preview of the selected tile under the cursor."""
        if self.selected_tile_idx < 0:
            # No tile selected — remove any existing preview
            if self._hover_preview_item:
                self.scene.removeItem(self._hover_preview_item)
                self._hover_preview_item = None
            return

        pos = event.scenePos()
        c = int(pos.x() // self.tile_w)
        r = int(pos.y() // self.tile_h)

        if 0 <= r < self.grid_rows and 0 <= c < self.grid_cols and (r, c) not in self.grid:
            tile = self.non_blank_tiles[self.selected_tile_idx]
            img = QImage(tile.pixel_data, tile.width, tile.height,
                         tile.width * 4, QImage.Format_RGBA8888)
            pm = QPixmap.fromImage(img)
            if pm.width() != self.tile_w or pm.height() != self.tile_h:
                pm = pm.scaled(self.tile_w, self.tile_h,
                               Qt.IgnoreAspectRatio, Qt.FastTransformation)

            if self._hover_preview_item:
                self.scene.removeItem(self._hover_preview_item)

            self._hover_preview_item = self.scene.addPixmap(pm)
            self._hover_preview_item.setPos(c * self.tile_w, r * self.tile_h)
            self._hover_preview_item.setOpacity(0.5)
            self._hover_preview_item.setZValue(10)
        else:
            if self._hover_preview_item:
                self.scene.removeItem(self._hover_preview_item)
                self._hover_preview_item = None

    def _crop_export_canvas(self):
        """Export only the bounding box of placed tiles (no empty borders)."""
        if not self.grid:
            QMessageBox.warning(self, "Crop Export", "No tiles placed on canvas.")
            return

        # Find bounding box of placed tiles
        min_r = min(r for r, c in self.grid)
        max_r = max(r for r, c in self.grid)
        min_c = min(c for r, c in self.grid)
        max_c = max(c for r, c in self.grid)

        crop_w = (max_c - min_c + 1) * self.tile_w
        crop_h = (max_r - min_r + 1) * self.tile_h

        path, _ = QFileDialog.getSaveFileName(
            self, "Crop Export Reconstructed Screen", "",
            "PNG Image (*.png);;BMP Image (*.bmp)"
        )
        if not path:
            return

        result = Image.new("RGBA", (crop_w, crop_h), (0, 0, 0, 255))

        for (r, c), tile_idx in self.grid.items():
            tile = self.non_blank_tiles[tile_idx]
            tile_img = Image.frombytes("RGBA", (tile.width, tile.height), tile.pixel_data)
            if tile_img.size != (self.tile_w, self.tile_h):
                tile_img = tile_img.resize((self.tile_w, self.tile_h), Image.NEAREST)
            x = (c - min_c) * self.tile_w
            y = (r - min_r) * self.tile_h
            result.paste(tile_img, (x, y))

        result.save(path)
        self.canvas_status.setText(
            f"Crop exported to {path} "
            f"({max_c - min_c + 1}x{max_r - min_r + 1} cells, {crop_w}x{crop_h}px)"
        )
        QMessageBox.information(
            self, "Crop Export",
            f"Saved cropped reconstruction to:\n{path}\n"
            f"Size: {crop_w}x{crop_h}px ({max_c - min_c + 1}x{max_r - min_r + 1} cells)"
        )

    def contextMenuEvent(self, event):
        """Right-click to remove tile from selected cell."""
        r, c = self.selected_cell
        if r >= 0 and c >= 0 and (r, c) in self.grid:
            self._remove_tile(r, c)
            self._update_suggestions(r, c)
