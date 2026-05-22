"""
Tile viewer widget - scrollable grid that displays extracted bitmap tiles.
Uses a paginated approach to avoid creating thousands of widgets at once.
"""
from PySide6.QtWidgets import (
    QWidget, QScrollArea, QGridLayout, QLabel, QVBoxLayout, QHBoxLayout,
    QSlider, QCheckBox, QComboBox, QLineEdit, QPushButton, QSpinBox
)
from PySide6.QtGui import QImage, QPixmap, QPainter
from PySide6.QtCore import Qt, Signal, QTimer, QThread
from models.tile import Tile


class TileLabel(QLabel):
    """Clickable label that displays a single tile."""
    clicked = Signal(int)

    def __init__(self, tile: Tile, index: int, zoom: int = 1):
        super().__init__()
        self.tile = tile
        self.index = index
        self.zoom = zoom
        self._update_pixmap()
        self.setToolTip(
            f"Tile #{tile.tile_index} | {tile.width}x{tile.height} | "
            f"Key: {tile.key_hex} | Source: {tile.source_file}"
        )
        self.setStyleSheet("border: 1px solid #333;")

    def _update_pixmap(self):
        img = QImage(
            self.tile.pixel_data,
            self.tile.width,
            self.tile.height,
            self.tile.width * 4,
            QImage.Format_RGBA8888,
        )
        pixmap = QPixmap.fromImage(img)
        if self.zoom != 1:
            pixmap = pixmap.scaled(
                self.tile.width * self.zoom,
                self.tile.height * self.zoom,
                Qt.KeepAspectRatio,
                Qt.FastTransformation,
            )
        self.setPixmap(pixmap)

    def set_zoom(self, zoom: int):
        self.zoom = zoom
        self._update_pixmap()

    def mousePressEvent(self, event):
        self.clicked.emit(self.index)


class TileViewer(QWidget):
    """Paginated grid widget that displays parsed tiles without freezing."""

    tile_selected = Signal(int)  # Emits tile index when clicked
    PAGE_SIZE = 500  # Max tiles to show per page

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tiles: list[Tile] = []
        self.tile_labels: list[TileLabel] = []
        self.zoom = 1
        self.cols = 16
        self.hide_blank = False
        self.filter_source = ""
        self.dedup_enabled = False
        self._unique_indices: set[int] = set()
        self._filtered: list[tuple[int, Tile]] = []
        self._page = 0

        # Make widget keyboard-focusable for arrow-key page navigation
        self.setFocusPolicy(Qt.StrongFocus)

        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Controls bar
        controls = QHBoxLayout()

        # Zoom slider
        controls.addWidget(QLabel("Zoom:"))
        self.zoom_slider = QSlider(Qt.Horizontal)
        self.zoom_slider.setMinimum(1)
        self.zoom_slider.setMaximum(5)
        self.zoom_slider.setValue(1)
        self.zoom_slider.setTickInterval(1)
        self.zoom_slider.setFixedWidth(120)
        self.zoom_slider.valueChanged.connect(self._on_zoom_changed)
        controls.addWidget(self.zoom_slider)
        self.zoom_label = QLabel("1x")
        controls.addWidget(self.zoom_label)

        controls.addSpacing(20)

        # Columns
        controls.addWidget(QLabel("Columns:"))
        self.cols_input = QLineEdit("16")
        self.cols_input.setFixedWidth(50)
        self.cols_input.returnPressed.connect(self._on_cols_changed)
        controls.addWidget(self.cols_input)

        controls.addSpacing(20)

        # Hide blank checkbox
        self.blank_cb = QCheckBox("Hide blank tiles")
        self.blank_cb.stateChanged.connect(self._on_blank_toggled)
        controls.addWidget(self.blank_cb)

        controls.addSpacing(20)

        # Source filter
        controls.addWidget(QLabel("Source:"))
        self.source_combo = QComboBox()
        self.source_combo.addItem("All files")
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        controls.addWidget(self.source_combo)

        controls.addSpacing(20)

        # Deduplication toggle
        self.dedup_cb = QCheckBox("Dedup")
        self.dedup_cb.setToolTip(
            "Hide visually duplicate tiles (perceptual hash).\n"
            "Only one representative tile per duplicate group is shown."
        )
        self.dedup_cb.stateChanged.connect(self._on_dedup_toggled)
        controls.addWidget(self.dedup_cb)

        controls.addStretch()

        # Tile count label
        self.count_label = QLabel("0 tiles")
        controls.addWidget(self.count_label)

        layout.addLayout(controls)

        # Page controls
        page_bar = QHBoxLayout()
        self.btn_prev = QPushButton("< Previous Page")
        self.btn_prev.clicked.connect(self._prev_page)
        self.btn_prev.setStyleSheet(
            "QPushButton { background: #0f3460; color: #e0e0e0; border-radius: 4px; padding: 5px 12px; }"
            "QPushButton:hover { background: #1a5276; }"
        )
        page_bar.addWidget(self.btn_prev)

        self.page_label = QLabel("Page 1 / 1")
        self.page_label.setAlignment(Qt.AlignCenter)
        self.page_label.setStyleSheet("color: #00d4ff; font-weight: bold;")
        page_bar.addWidget(self.page_label)

        self.btn_next = QPushButton("Next Page >")
        self.btn_next.clicked.connect(self._next_page)
        self.btn_next.setStyleSheet(
            "QPushButton { background: #0f3460; color: #e0e0e0; border-radius: 4px; padding: 5px 12px; }"
            "QPushButton:hover { background: #1a5276; }"
        )
        page_bar.addWidget(self.btn_next)
        layout.addLayout(page_bar)

        # Scroll area for tile grid
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.grid_widget = QWidget()
        self.grid_layout = QGridLayout(self.grid_widget)
        self.grid_layout.setSpacing(2)
        self.grid_layout.setContentsMargins(4, 4, 4, 4)
        self.scroll.setWidget(self.grid_widget)

        layout.addWidget(self.scroll)

    def set_tiles(self, tiles: list[Tile]):
        """Load a new set of tiles into the viewer."""
        self.tiles = tiles

        # Reset deduplication state for new tile set
        self._unique_indices = set()
        if self.dedup_enabled:
            from analysis.dedup import get_unique_indices
            self._unique_indices = set(get_unique_indices(self.tiles))

        # Update source filter dropdown
        sources = sorted(set(t.source_file for t in tiles))
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        self.source_combo.addItem("All files")
        for src in sources:
            self.source_combo.addItem(src)
        self.source_combo.blockSignals(False)

        self._page = 0
        self._apply_filters()
        self._rebuild_grid()

    def _apply_filters(self):
        """Rebuild the filtered tile list."""
        self._filtered = []
        for i, tile in enumerate(self.tiles):
            if self.hide_blank and tile.is_blank:
                continue
            if self.filter_source and tile.source_file != self.filter_source:
                continue
            if self.dedup_enabled and i not in self._unique_indices:
                continue
            self._filtered.append((i, tile))

    def _total_pages(self) -> int:
        return max(1, (len(self._filtered) + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

    def _rebuild_grid(self):
        """Clear and rebuild the tile grid for the current page only."""
        # Clear existing labels
        for lbl in self.tile_labels:
            lbl.setParent(None)
            lbl.deleteLater()
        self.tile_labels.clear()

        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        total = len(self._filtered)
        total_pages = self._total_pages()
        self._page = min(self._page, total_pages - 1)

        start = self._page * self.PAGE_SIZE
        end = min(start + self.PAGE_SIZE, total)
        page_items = self._filtered[start:end]

        self.count_label.setText(
            f"Showing {start+1}-{end} of {total} tiles (of {len(self.tiles)} total)"
        )
        self.page_label.setText(f"Page {self._page + 1} / {total_pages}")
        self.btn_prev.setEnabled(self._page > 0)
        self.btn_next.setEnabled(self._page < total_pages - 1)

        for idx, (orig_idx, tile) in enumerate(page_items):
            row = idx // self.cols
            col = idx % self.cols
            lbl = TileLabel(tile, orig_idx, self.zoom)
            lbl.clicked.connect(self.tile_selected.emit)
            self.grid_layout.addWidget(lbl, row, col)
            self.tile_labels.append(lbl)

        # Scroll to top after page change
        self.scroll.verticalScrollBar().setValue(0)

    def _prev_page(self):
        if self._page > 0:
            self._page -= 1
            self._rebuild_grid()

    def _next_page(self):
        if self._page < self._total_pages() - 1:
            self._page += 1
            self._rebuild_grid()

    def _on_zoom_changed(self, value):
        self.zoom = value
        self.zoom_label.setText(f"{value}x")
        for lbl in self.tile_labels:
            lbl.set_zoom(value)

    def _on_cols_changed(self):
        try:
            val = int(self.cols_input.text())
            if 1 <= val <= 200:
                self.cols = val
                self._rebuild_grid()
        except ValueError:
            pass

    def _on_blank_toggled(self, state):
        self.hide_blank = state == Qt.Checked.value
        self._page = 0
        self._apply_filters()
        self._rebuild_grid()

    def _on_source_changed(self, text):
        if text == "All files":
            self.filter_source = ""
        else:
            self.filter_source = text
        self._page = 0
        self._apply_filters()
        self._rebuild_grid()

    def _on_dedup_toggled(self, state):
        """Enable/disable perceptual-hash deduplication filter."""
        self.dedup_enabled = (state == Qt.Checked.value)
        if self.dedup_enabled and self.tiles:
            from analysis.dedup import get_unique_indices
            self._unique_indices = set(get_unique_indices(self.tiles))
        else:
            self._unique_indices = set()
        self._page = 0
        self._apply_filters()
        self._rebuild_grid()

    # ------------------------------------------------------------------
    #  Keyboard navigation
    # ------------------------------------------------------------------

    def keyPressEvent(self, event):
        """
        Arrow keys / Page Up/Down for pagination.

        ←  or  Page Up   — previous page
        →  or  Page Down  — next page
        Home               — first page
        End                — last page
        """
        key = event.key()
        if key in (Qt.Key_Right, Qt.Key_PageDown):
            self._next_page()
        elif key in (Qt.Key_Left, Qt.Key_PageUp):
            self._prev_page()
        elif key == Qt.Key_Home:
            if self._page != 0:
                self._page = 0
                self._rebuild_grid()
        elif key == Qt.Key_End:
            last = self._total_pages() - 1
            if self._page != last:
                self._page = last
                self._rebuild_grid()
        else:
            super().keyPressEvent(event)
