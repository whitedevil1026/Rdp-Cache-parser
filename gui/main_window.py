"""
Main application window for the RDP Cache Parser GUI.
Features a welcome/landing page, drag-and-drop, and step-by-step workflow.
"""
import os
import sys
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QInputDialog, QLabel, QTextEdit, QProgressBar, QTabWidget,
    QGroupBox, QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox, QMessageBox,
    QSplitter, QStackedWidget, QFrame, QSizePolicy,
    QGridLayout, QListWidget, QLineEdit
)
from PySide6.QtGui import QFont, QPixmap, QImage, QAction, QDragEnterEvent, QDropEvent
from PySide6.QtCore import Qt, QThread, Signal, QSettings

from parsers.bin_parser import BinParser
from parsers.bmc_parser import BmcParser
from exporters.image_export import ImageExporter
from models.tile import Tile
from gui.tile_viewer import TileViewer
from gui.stitch_canvas import StitchCanvas


# ---------------------------------------------------------------------------
#  Stylesheet
# ---------------------------------------------------------------------------
DARK_STYLE = """
QMainWindow { background: #1a1a2e; }
QWidget { background: #1a1a2e; color: #e0e0e0; }

/* Welcome Page */
#welcomePage { background: #1a1a2e; }
#appTitle {
    font-size: 32px; font-weight: bold;
    color: #00d4ff; padding: 10px;
}
#appSubtitle {
    font-size: 14px; color: #8888aa; padding-bottom: 20px;
}
#dropZone {
    background: #16213e;
    border: 3px dashed #0f3460;
    border-radius: 20px;
    min-height: 180px;
}
#dropZone:hover { border-color: #00d4ff; background: #1a2744; }
#dropIcon { font-size: 48px; color: #0f3460; }
#dropText { font-size: 16px; color: #7788aa; }
#dropSubText { font-size: 11px; color: #556677; }

/* Action buttons */
#bigButton {
    background: #0f3460;
    border: 2px solid #1a5276;
    border-radius: 12px;
    padding: 18px 24px;
    font-size: 14px; font-weight: bold;
    color: #e0e0e0;
    min-width: 220px; min-height: 80px;
}
#bigButton:hover { background: #1a5276; border-color: #00d4ff; }
#bigButton:pressed { background: #0a2240; }

#scanButton {
    background: #e94560; border: none; border-radius: 12px;
    padding: 18px 30px; font-size: 14px; font-weight: bold;
    color: white; min-width: 220px; min-height: 80px;
}
#scanButton:hover { background: #ff6b81; }
#scanButton:disabled { background: #555; color: #888; }

/* Info cards */
#infoCard {
    background: #16213e;
    border: 1px solid #0f3460;
    border-radius: 10px;
    padding: 15px;
}
#infoTitle { font-size: 13px; font-weight: bold; color: #00d4ff; }
#infoText { font-size: 11px; color: #8899aa; line-height: 1.5; }

/* File list */
#fileList {
    background: #16213e; border: 1px solid #0f3460;
    border-radius: 8px; padding: 5px;
    font-family: Consolas; font-size: 11px;
}
#fileList::item { padding: 4px 8px; border-radius: 4px; }
#fileList::item:selected { background: #0f3460; }

/* Viewer page */
#viewerToolbar {
    background: #16213e; border-bottom: 2px solid #0f3460;
    padding: 8px;
}
#toolbarBtn {
    background: #0f3460; border: 1px solid #1a5276;
    border-radius: 6px; padding: 8px 16px;
    font-size: 12px; color: #e0e0e0;
}
#toolbarBtn:hover { background: #1a5276; border-color: #00d4ff; }

#progressBar {
    background: #16213e; border: 1px solid #0f3460;
    border-radius: 6px; text-align: center;
    color: #e0e0e0; font-size: 11px;
}
#progressBar::chunk { background: #00d4ff; border-radius: 5px; }

/* Log */
#logBox {
    background: #0d1117; border: 1px solid #0f3460;
    border-radius: 8px; font-family: Consolas;
    font-size: 11px; color: #7ee787; padding: 8px;
}

/* Status labels */
#statusGood { color: #7ee787; font-weight: bold; }
#statusBad { color: #e94560; font-weight: bold; }
#statusInfo { color: #00d4ff; }

/* Tab widget */
QTabWidget::pane { border: 1px solid #0f3460; background: #1a1a2e; }
QTabBar::tab {
    background: #16213e; border: 1px solid #0f3460;
    padding: 8px 20px; margin-right: 2px;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
}
QTabBar::tab:selected { background: #0f3460; color: #00d4ff; }
QTabBar::tab:hover { background: #1a3a5c; }
"""


# ---------------------------------------------------------------------------
#  Workers (background threads)
# ---------------------------------------------------------------------------
class ParseWorker(QThread):
    progress = Signal(str)
    file_done = Signal(str, int, int)
    # Payload: {"tiles": list[Tile], "parse_stats": list[dict], "warnings": list[str]}
    # Replaces the earlier list-only payload so we keep authoritative parser
    # metadata (size warnings, real error counts, etc.) for the forensic report.
    done = Signal(dict)  # avoid shadowing QThread.finished

    def __init__(self, file_paths):
        super().__init__()
        self.file_paths = file_paths
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        all_tiles: list = []
        parse_stats: list[dict] = []
        warnings: list[str] = []

        for fpath in self.file_paths:
            # Cooperative cancellation — check before each file
            if self._should_stop():
                self.progress.emit("[!] Parse cancelled by user.")
                self.done.emit({
                    "tiles": all_tiles,
                    "parse_stats": parse_stats,
                    "warnings": warnings,
                    "cancelled": True,
                })
                return

            fname = os.path.basename(fpath)
            ext = os.path.splitext(fpath)[1].lower()
            self.progress.emit(f"[*] Parsing {fname} ...")

            try:
                if ext == ".bin":
                    parser = BinParser(fpath)
                    if not parser.validate():
                        self.progress.emit(f"  [-] SKIP: invalid .bin")
                        warnings.append(f"{fname}: invalid .bin header")
                        continue
                elif ext == ".bmc":
                    parser = BmcParser(fpath)
                    if not parser.validate():
                        self.progress.emit(f"  [-] SKIP: invalid .bmc")
                        warnings.append(f"{fname}: invalid .bmc header")
                        continue
                else:
                    self.progress.emit(f"  [-] SKIP: unsupported extension")
                    warnings.append(f"{fname}: unsupported extension")
                    continue

                tiles = parser.parse()
                all_tiles.extend(tiles)
                s = parser.get_stats()
                parse_stats.append(s)
                self.file_done.emit(fname, s["total_tiles"], s["errors"])
                self.progress.emit(
                    f"  [+] {s['total_tiles']} tiles "
                    f"({s['non_blank_tiles']} non-blank, {s['errors']} errors)"
                )
                if s.get("size_warning"):
                    self.progress.emit(f"      WARN: {s['size_warning']}")
                    warnings.append(f"{fname}: {s['size_warning']}")
                for err in parser.errors[:3]:
                    self.progress.emit(f"      WARN: {err}")
                    warnings.append(f"{fname}: {err}")

            except Exception as e:
                self.progress.emit(f"  [!] ERROR: {e}")
                warnings.append(f"{fname}: ERROR {e}")

        self.progress.emit(f"\n[+] DONE - {len(all_tiles)} total tiles extracted")
        self.done.emit({
            "tiles": all_tiles,
            "parse_stats": parse_stats,
            "warnings": warnings,
            "cancelled": False,
        })


class SmartReconstructWorker(QThread):
    """Background worker to run smart screen reconstruction."""
    progress = Signal(str)
    done = Signal(dict)  # avoid shadowing QThread.finished

    def __init__(self, tiles, output_dir):
        super().__init__()
        self.tiles = tiles
        self.output_dir = output_dir
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        from analysis.smart_reconstruct import smart_reconstruct_all, count_reconstructable_screens
        from collections import defaultdict

        self.progress.emit("Starting smart screen reconstruction...")

        # Group tiles by source file
        tiles_by_source = defaultdict(list)
        for t in self.tiles:
            tiles_by_source[t.source_file].append(t)

        # ── Pre-analysis: count expected screens per source file ──────────────
        self.progress.emit(
            f"\n[*] Pre-analysis — estimating reconstructable screens "
            f"across {len(tiles_by_source)} source file(s):"
        )
        total_expected = 0
        for source, src_tiles in tiles_by_source.items():
            if self._should_stop():
                self.progress.emit("[!] Reconstruction cancelled by user.")
                self.done.emit({})
                return
            non_blank = [t for t in src_tiles if not t.is_blank]
            count = count_reconstructable_screens(non_blank)
            total_expected += count
            self.progress.emit(
                f"    {source}  →  ~{count} reconstructable screen image(s)"
            )
        self.progress.emit(
            f"    ─────────────────────────────────────────────"
        )
        self.progress.emit(
            f"    TOTAL estimated screens : {total_expected}"
        )
        self.progress.emit("")

        if self._should_stop():
            self.progress.emit("[!] Reconstruction cancelled by user.")
            self.done.emit({})
            return

        try:
            results = smart_reconstruct_all(
                dict(tiles_by_source), self.output_dir
            )

            # Count actual rendered screens per source
            per_source_counts = {}
            total_actual = 0
            for source, r in results.items():
                if source == 'combined':
                    continue
                n = len(r.get('screens', []))
                per_source_counts[source] = n
                total_actual += n

            total_blocks = sum(
                len(r.get('blocks', []))
                for r in results.values()
            )

            self.progress.emit(
                f"[+] Reconstruction complete — {total_actual} screen image(s) saved"
            )

            # Attach per-source counts so the UI can display them
            results['__screen_counts__'] = per_source_counts
            results['__total_screens__'] = total_actual

            # Attach detected screen width (most common across sources)
            all_cols = [
                r.get('screen_cols', 0)
                for r in results.values()
                if isinstance(r, dict) and r.get('screen_cols', 0) > 0
            ]
            if all_cols:
                from collections import Counter
                results['__screen_cols__'] = Counter(all_cols).most_common(1)[0][0]

            self.done.emit(results)
        except Exception as e:
            self.progress.emit(f"Reconstruction error: {e}")
            self.done.emit({})


class ExportWorker(QThread):
    progress = Signal(int, int)
    status = Signal(str)
    # Structured payload — see _on_exp_done for schema.  Replaces the prior
    # status-string-only signal so audit log records true failure counts.
    done = Signal(dict)  # avoid shadowing QThread.finished

    def __init__(self, tiles, output_dir, export_tiles, export_collage,
                 fmt, tiles_per_row, skip_blank):
        super().__init__()
        self.tiles = tiles
        self.output_dir = output_dir
        self.export_tiles = export_tiles
        self.export_collage = export_collage
        self.fmt = fmt
        self.tiles_per_row = tiles_per_row
        self.skip_blank = skip_blank
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        exporter = ImageExporter(self.output_dir)
        summary_parts: list[str] = []
        tiles_exported = 0
        collages_created = 0
        tile_failures: list[dict] = []
        collage_failures: list[dict] = []

        def _progress_cb(c, t):
            if self._should_stop():
                raise InterruptedError("export cancelled")
            self.progress.emit(c, t)

        try:
            if self.export_tiles:
                self.status.emit("Exporting individual tiles...")
                paths, failures = exporter.export_all_tiles(
                    self.tiles, self.fmt, self.skip_blank, callback=_progress_cb)
                tiles_exported = len(paths)
                tile_failures = failures
                summary_parts.append(f"{tiles_exported} tiles exported")
                if failures:
                    self.status.emit(f"  [{len(failures)} tile export failure(s)]")
                    for f in failures[:5]:
                        self.status.emit(
                            f"    FAIL: {f['source_file']} tile {f['tile_index']} "
                            f"@ {f['file_offset']:#010x}: {f['error']}"
                        )
            if self.export_collage and not self._should_stop():
                self.status.emit("Building collage...")
                paths, failures = exporter.create_collage_by_source(
                    self.tiles, self.tiles_per_row, self.skip_blank, callback=_progress_cb)
                collages_created = len(paths)
                collage_failures = failures
                summary_parts.append(f"{collages_created} collage(s) created")
                if failures:
                    self.status.emit(f"  [{len(failures)} collage paste failure(s)]")
                    for f in failures[:5]:
                        self.status.emit(
                            f"    FAIL: {f['source_file']} tile {f['tile_index']} "
                            f"@ {f['file_offset']:#010x}: {f['error']}"
                        )
        except InterruptedError:
            self.done.emit({
                "cancelled": True,
                "summary": "Export cancelled. Partial output may exist in output folder.",
                "tiles_exported": tiles_exported,
                "collages_created": collages_created,
                "tile_failures": tile_failures,
                "collage_failures": collage_failures,
                "failure_count": len(tile_failures) + len(collage_failures),
                "output_dir": self.output_dir,
            })
            return

        self.done.emit({
            "cancelled": False,
            "summary": " | ".join(summary_parts) + f"\nSaved to: {self.output_dir}",
            "tiles_exported": tiles_exported,
            "collages_created": collages_created,
            "tile_failures": tile_failures,
            "collage_failures": collage_failures,
            "failure_count": len(tile_failures) + len(collage_failures),
            "output_dir": self.output_dir,
        })


class OCRWorker(QThread):
    """Background worker that runs OCR on all non-blank tiles."""
    progress = Signal(int, int)   # (current, total)
    log = Signal(str)
    done = Signal(dict)           # payload dict — see _on_ocr_done for schema

    def __init__(self, tiles):
        super().__init__()
        self.tiles = tiles
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        try:
            from analysis.ocr_engine import TileOCR
            self.log.emit("[*] Initialising OCR engine (first run downloads ~500 MB model)…")
            ocr = TileOCR()
            non_blank = sum(1 for t in self.tiles if not t.is_blank)
            self.log.emit(f"[*] Scanning {non_blank} non-blank tiles…")
            def _ocr_progress(cur, tot):
                if self._should_stop():
                    raise InterruptedError("OCR cancelled")
                self.progress.emit(cur, tot)

            results, errors = ocr.batch_extract(
                self.tiles,
                progress_cb=_ocr_progress,
            )
            self.log.emit(f"[+] OCR complete: {len(results)} tiles with text, {len(errors)} errors")
            self.done.emit({"__results__": results, "__errors__": errors})
        except InterruptedError:
            self.log.emit("[!] OCR scan cancelled by user.")
            self.done.emit({"__error__": "OCR scan cancelled."})
        except ImportError as exc:
            self.log.emit(f"[!] {exc}")
            self.done.emit({"__error__": str(exc)})
        except Exception as exc:
            self.log.emit(f"[!] OCR error: {exc}")
            self.done.emit({"__error__": str(exc)})


class InstallWorker(QThread):
    """Installs a pip package in a background thread so the GUI stays responsive."""
    log = Signal(str)
    done = Signal(bool, str)   # (success, message)

    def __init__(self, package: str):
        super().__init__()
        self.package = package
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        import subprocess
        self.log.emit(f"[*] Running: pip install {self.package} …")
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", self.package],
                capture_output=True,
                text=True,
                timeout=600,   # 10-minute hard cap
            )
            if result.returncode == 0:
                self.log.emit(f"[+] {self.package} installed successfully.")
                self.done.emit(True, "")
            else:
                msg = result.stderr.strip() or result.stdout.strip()
                self.log.emit(f"[!] pip install failed:\n{msg}")
                self.done.emit(False, msg)
        except subprocess.TimeoutExpired:
            self.done.emit(False, "pip install timed out after 10 minutes.")
        except Exception as exc:
            self.done.emit(False, str(exc))


class OCRReconstructWorker(QThread):
    """
    Runs OCR-enhanced screen reconstruction after an OCR scan completes.

    Uses text similarity (Jaccard on word tokens) to merge temporal groups
    that share vocabulary — e.g. a terminal window scrolling across multiple
    screen updates gets merged into one reconstructed screen image instead of
    being split into many small fragments.
    """
    log = Signal(str)
    done = Signal(dict)   # {'screens': [...], 'groups_before': N, 'groups_after': M}

    def __init__(self, tiles: list, ocr_results: dict, output_dir: str):
        super().__init__()
        self.tiles = tiles
        self.ocr_results = ocr_results
        self.output_dir = output_dir
        self._stop = False

    def stop(self):
        self._stop = True
        self.requestInterruption()

    def _should_stop(self) -> bool:
        return self._stop or self.isInterruptionRequested()

    def run(self):
        from analysis.ocr_reconstruct import ocr_enhanced_reconstruct
        self.log.emit(
            "\n[*] OCR-Enhanced Reconstruction — merging groups by text similarity…"
        )
        try:
            result = ocr_enhanced_reconstruct(
                self.tiles, self.ocr_results, self.output_dir
            )
            if result.get("skipped"):
                self.log.emit(
                    "[!] OCR-Enhanced Reconstruction skipped — "
                    "too few tiles have readable text (< 3 %)."
                )
            else:
                n_before = result["groups_before"]
                n_after  = result["groups_after"]
                n_screens = len(result["screens"])
                self.log.emit(
                    f"[+] OCR grouping: {n_before} temporal group(s) → "
                    f"{n_after} text-merged group(s) → {n_screens} screen image(s)"
                )
                for p in result["screens"]:
                    self.log.emit(f"    > {p}")
            self.done.emit(result)
        except Exception as exc:
            self.log.emit(f"[!] OCR-Enhanced Reconstruction error: {exc}")
            self.done.emit({"screens": [], "skipped": True})


# ---------------------------------------------------------------------------
#  Drop Zone Widget
# ---------------------------------------------------------------------------
class DropZone(QFrame):
    """Drag-and-drop zone that accepts .bin / .bmc files or folders."""
    files_dropped = Signal(list)

    def __init__(self):
        super().__init__()
        self.setObjectName("dropZone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(180)

        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignCenter)

        icon = QLabel("DROP FILES HERE")
        icon.setObjectName("dropIcon")
        icon.setAlignment(Qt.AlignCenter)
        layout.addWidget(icon)

        text = QLabel("Drag & drop .bin or .bmc files / cache folder here")
        text.setObjectName("dropText")
        text.setAlignment(Qt.AlignCenter)
        layout.addWidget(text)

        sub = QLabel("Or use the buttons below")
        sub.setObjectName("dropSubText")
        sub.setAlignment(Qt.AlignCenter)
        layout.addWidget(sub)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet(
                "#dropZone { border-color: #00d4ff; background: #1a2744; }"
            )

    def dragLeaveEvent(self, event):
        self.setStyleSheet("")

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("")
        paths = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isdir(p):
                # sorted() — deterministic, reproducible tile ordering across OSes
                for f in sorted(os.listdir(p), key=str.lower):
                    ext = os.path.splitext(f)[1].lower()
                    if ext in (".bin", ".bmc"):
                        paths.append(os.path.join(p, f))
            elif os.path.isfile(p):
                ext = os.path.splitext(p)[1].lower()
                if ext in (".bin", ".bmc"):
                    paths.append(p)

        if paths:
            self.files_dropped.emit(paths)
        else:
            QMessageBox.warning(
                self, "No Valid Files",
                "No .bin or .bmc files found in the dropped items.\n\n"
                "Expected files like:\n"
                "  Cache0000.bin, Cache0001.bin, ...\n"
                "  bcache24.bmc, bcache22.bmc, ..."
            )


# ---------------------------------------------------------------------------
#  Main Window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self._settings = QSettings("RDPCacheParser", "RDPCacheParser")
        self.setWindowTitle("RDP Cache Parser")
        self.setMinimumSize(1280, 850)
        self.tiles = []
        self.loaded_files = []
        self.worker = None
        self.recon_worker = None
        self.export_worker = None
        self.ocr_worker = None
        self.install_worker = None
        self.ocr_recon_worker = None
        self.ocr_results: dict = {}         # stable_id → entry_dict
        self.parse_stats: list[dict] = []   # per-file stats for forensic report
        self.recon_screen_paths: list[str] = []  # screen images from smart recon
        self.detected_screen_cols: int = 0      # screen cols detected by smart recon
        self._ocr_min_conf: float = 0.0     # min OCR confidence threshold for filtering
        self._audit_log = None              # AuditLog instance, created on first load

        self.setStyleSheet(DARK_STYLE)

        # Stacked widget: page 0 = welcome, page 1 = viewer, page 2 = stitch
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)

        self._build_welcome_page()
        self._build_viewer_page()
        self._build_stitch_page()

        self.stack.setCurrentIndex(0)  # Start on welcome
        self._setup_menu()
        self._restore_settings()

    # ---------------------------------------------------------------
    #  Cleanup
    # ---------------------------------------------------------------
    def closeEvent(self, event):
        """Stop all background threads before closing."""
        for attr in ('worker', 'recon_worker', 'export_worker', 'ocr_worker',
                     'install_worker', 'ocr_recon_worker'):
            thread = getattr(self, attr, None)
            if thread is not None and thread.isRunning():
                if hasattr(thread, 'stop'):
                    thread.stop()
                else:
                    thread.requestInterruption()
                thread.wait(3000)
                if thread.isRunning():
                    thread.terminate()
                    thread.wait(1000)
        if hasattr(self, 'stitch_canvas') and self.stitch_canvas:
            self.stitch_canvas.cleanup()
        self._save_settings()
        super().closeEvent(event)

    # ---------------------------------------------------------------
    #  QSettings: save / restore preferences
    # ---------------------------------------------------------------
    def _restore_settings(self):
        """Restore persisted preferences from QSettings."""
        s = self._settings
        # fmt_combo and tpr_spin may not be built yet when this is called from
        # __init__ (they are created in _build_viewer_page), so guard with hasattr.
        if hasattr(self, 'fmt_combo'):
            fmt = s.value("export_format", "png")
            idx = self.fmt_combo.findText(fmt)
            if idx >= 0:
                self.fmt_combo.setCurrentIndex(idx)
        if hasattr(self, 'tpr_spin'):
            self.tpr_spin.setValue(int(s.value("tiles_per_row", 64)))
        if hasattr(self, 'skip_blank_cb'):
            self.skip_blank_cb.setChecked(s.value("skip_blank", True, type=bool))
        if hasattr(self, 'auto_recon_cb'):
            self.auto_recon_cb.setChecked(s.value("auto_reconstruct", True, type=bool))

    def _save_settings(self):
        """Persist preferences to QSettings."""
        s = self._settings
        if hasattr(self, 'fmt_combo'):
            s.setValue("export_format", self.fmt_combo.currentText())
        if hasattr(self, 'tpr_spin'):
            s.setValue("tiles_per_row", self.tpr_spin.value())
        if hasattr(self, 'skip_blank_cb'):
            s.setValue("skip_blank", self.skip_blank_cb.isChecked())
        if hasattr(self, 'auto_recon_cb'):
            s.setValue("auto_reconstruct", self.auto_recon_cb.isChecked())

    # ---------------------------------------------------------------
    #  Menu
    # ---------------------------------------------------------------
    def _setup_menu(self):
        mb = self.menuBar()
        mb.setStyleSheet(
            "QMenuBar { background: #16213e; color: #e0e0e0; }"
            "QMenuBar::item:selected { background: #0f3460; }"
            "QMenu { background: #16213e; color: #e0e0e0; border: 1px solid #0f3460; }"
            "QMenu::item:selected { background: #0f3460; }"
        )

        fm = mb.addMenu("&File")
        a = QAction("Open File(s)...", self)
        a.setShortcut("Ctrl+O")
        a.triggered.connect(self._open_files)
        fm.addAction(a)
        a = QAction("Open Folder...", self)
        a.setShortcut("Ctrl+Shift+O")
        a.triggered.connect(self._open_folder)
        fm.addAction(a)
        fm.addSeparator()
        a = QAction("Save Session...", self)
        a.setShortcut("Ctrl+S")
        a.triggered.connect(self._save_session)
        fm.addAction(a)
        a = QAction("Load Session...", self)
        a.setShortcut("Ctrl+L")
        a.triggered.connect(self._load_session)
        fm.addAction(a)
        fm.addSeparator()
        a = QAction("Back to Home", self)
        a.setShortcut("Ctrl+H")
        a.triggered.connect(lambda: self.stack.setCurrentIndex(0))
        fm.addAction(a)
        fm.addSeparator()
        a = QAction("Exit", self)
        a.setShortcut("Ctrl+Q")
        a.triggered.connect(self.close)
        fm.addAction(a)

        hm = mb.addMenu("&Help")
        a = QAction("About", self)
        a.triggered.connect(self._show_about)
        hm.addAction(a)

    # ---------------------------------------------------------------
    #  PAGE 0 : Welcome / Landing
    # ---------------------------------------------------------------
    def _build_welcome_page(self):
        page = QWidget()
        page.setObjectName("welcomePage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(40, 20, 40, 30)

        # Title
        title = QLabel("RDP Cache Parser")
        title.setObjectName("appTitle")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Windows forensic tool  --  Extract & view RDP bitmap cache tiles")
        subtitle.setObjectName("appSubtitle")
        subtitle.setAlignment(Qt.AlignCenter)
        layout.addWidget(subtitle)

        # Drop zone
        self.drop_zone = DropZone()
        self.drop_zone.files_dropped.connect(self._on_files_ready)
        layout.addWidget(self.drop_zone)

        layout.addSpacing(15)

        # Action buttons row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(15)

        btn1 = QPushButton("  OPEN FILE(s)\n  Select .bin / .bmc files")
        btn1.setObjectName("bigButton")
        btn1.clicked.connect(self._open_files)
        btn_row.addWidget(btn1)

        btn2 = QPushButton("  OPEN FOLDER\n  Select the Cache directory")
        btn2.setObjectName("bigButton")
        btn2.clicked.connect(self._open_folder)
        btn_row.addWidget(btn2)

        btn3 = QPushButton("  AUTO-DETECT\n  Scan this PC's RDP cache")
        btn3.setObjectName("scanButton")
        btn3.clicked.connect(self._auto_detect)
        btn_row.addWidget(btn3)

        layout.addLayout(btn_row)

        layout.addSpacing(15)

        # Info cards
        cards = QHBoxLayout()
        cards.setSpacing(12)

        cards.addWidget(self._make_card(
            "What Files Do I Need?",
            "Go to this path on the target machine:\n"
            "C:\\Users\\<user>\\AppData\\Local\\Microsoft\\\n"
            "Terminal Server Client\\Cache\n\n"
            "Copy ALL files from that folder."
        ))
        cards.addWidget(self._make_card(
            "Supported File Types",
            "Cache0000.bin - Cache0005.bin\n"
            "   Windows 7+, 32-bit color, ~100MB each\n\n"
            "bcache2.bmc   (8-bit color)\n"
            "bcache22.bmc  (16-bit color)\n"
            "bcache24.bmc  (24/32-bit color)"
        ))
        cards.addWidget(self._make_card(
            "How It Works",
            "RDP splits the remote screen into 64x64\n"
            "pixel tiles and caches them locally.\n\n"
            "This tool extracts those tiles so you\n"
            "can see what was displayed during the\n"
            "RDP session."
        ))

        layout.addLayout(cards)
        layout.addStretch()

        self.stack.addWidget(page)

    def _make_card(self, title_text, body_text):
        card = QFrame()
        card.setObjectName("infoCard")
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lay = QVBoxLayout(card)
        t = QLabel(title_text)
        t.setObjectName("infoTitle")
        lay.addWidget(t)
        b = QLabel(body_text)
        b.setObjectName("infoText")
        b.setWordWrap(True)
        lay.addWidget(b)
        lay.addStretch()
        return card

    # ---------------------------------------------------------------
    #  PAGE 1 : Viewer / Results
    # ---------------------------------------------------------------
    def _build_viewer_page(self):
        page = QWidget()
        main_lay = QVBoxLayout(page)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        # Top toolbar
        toolbar = QFrame()
        toolbar.setObjectName("viewerToolbar")
        tb_lay = QHBoxLayout(toolbar)
        tb_lay.setContentsMargins(10, 6, 10, 6)

        btn_home = QPushButton("Home")
        btn_home.setObjectName("toolbarBtn")
        btn_home.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        tb_lay.addWidget(btn_home)

        btn_add = QPushButton("+ Add Files")
        btn_add.setObjectName("toolbarBtn")
        btn_add.clicked.connect(self._open_files)
        tb_lay.addWidget(btn_add)

        tb_lay.addSpacing(15)

        self.viewer_status = QLabel("")
        self.viewer_status.setObjectName("statusInfo")
        tb_lay.addWidget(self.viewer_status)

        tb_lay.addStretch()

        # Export buttons in toolbar
        self.btn_exp_tiles = QPushButton("Export Tiles")
        self.btn_exp_tiles.setObjectName("toolbarBtn")
        self.btn_exp_tiles.clicked.connect(lambda: self._export(True, False))
        self.btn_exp_tiles.setEnabled(False)
        tb_lay.addWidget(self.btn_exp_tiles)

        self.btn_exp_collage = QPushButton("Export Collage")
        self.btn_exp_collage.setObjectName("toolbarBtn")
        self.btn_exp_collage.clicked.connect(lambda: self._export(False, True))
        self.btn_exp_collage.setEnabled(False)
        tb_lay.addWidget(self.btn_exp_collage)

        self.btn_exp_all = QPushButton("Export All")
        self.btn_exp_all.setObjectName("toolbarBtn")
        self.btn_exp_all.setStyleSheet(
            "#toolbarBtn { background: #e94560; border-color: #e94560; }"
            "#toolbarBtn:hover { background: #ff6b81; }"
        )
        self.btn_exp_all.clicked.connect(lambda: self._export(True, True))
        self.btn_exp_all.setEnabled(False)
        tb_lay.addWidget(self.btn_exp_all)

        tb_lay.addSpacing(10)

        self.btn_stitch = QPushButton("Reconstruct Screen")
        self.btn_stitch.setObjectName("toolbarBtn")
        self.btn_stitch.setStyleSheet(
            "#toolbarBtn { background: #0a7e3d; border-color: #0a7e3d; font-weight: bold; }"
            "#toolbarBtn:hover { background: #0ea04d; }"
        )
        self.btn_stitch.clicked.connect(self._open_stitch)
        self.btn_stitch.setEnabled(False)
        tb_lay.addWidget(self.btn_stitch)

        self.btn_ocr = QPushButton("OCR Scan")
        self.btn_ocr.setObjectName("toolbarBtn")
        self.btn_ocr.setStyleSheet(
            "#toolbarBtn { background: #6a0dad; border-color: #8a2be2; font-weight: bold; }"
            "#toolbarBtn:hover { background: #8a2be2; }"
        )
        self.btn_ocr.clicked.connect(self._run_ocr)
        self.btn_ocr.setEnabled(False)
        tb_lay.addWidget(self.btn_ocr)

        self.btn_report = QPushButton("Generate Report")
        self.btn_report.setObjectName("toolbarBtn")
        self.btn_report.setStyleSheet(
            "#toolbarBtn { background: #1a5c1a; border-color: #2a7a2a; font-weight: bold; }"
            "#toolbarBtn:hover { background: #2a7a2a; }"
        )
        self.btn_report.clicked.connect(self._generate_report)
        self.btn_report.setEnabled(False)
        tb_lay.addWidget(self.btn_report)

        main_lay.addWidget(toolbar)

        # Progress bar (hidden by default)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("progressBar")
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(22)
        main_lay.addWidget(self.progress_bar)

        # Splitter: viewer on top, bottom tabs below
        splitter = QSplitter(Qt.Vertical)

        # Tile viewer
        self.tile_viewer = TileViewer()
        self.tile_viewer.tile_selected.connect(self._on_tile_selected)
        splitter.addWidget(self.tile_viewer)

        # Bottom tabs — stored as instance attribute so _run_ocr() can switch to OCR tab
        tabs = QTabWidget()
        self.viewer_tabs = tabs

        # --- Parse Log tab ---
        log_w = QWidget()
        log_l = QVBoxLayout(log_w)
        log_l.setContentsMargins(5, 5, 5, 5)
        self.log_text = QTextEdit()
        self.log_text.setObjectName("logBox")
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 10))
        log_l.addWidget(self.log_text)
        tabs.addTab(log_w, "Parse Log")

        # --- Tile Detail tab ---
        det_w = QWidget()
        det_l = QHBoxLayout(det_w)
        self.detail_image = QLabel("Click a tile to inspect")
        self.detail_image.setAlignment(Qt.AlignCenter)
        self.detail_image.setMinimumSize(200, 200)
        self.detail_image.setStyleSheet("border: 1px solid #0f3460; background: #0d1117; border-radius: 8px;")
        det_l.addWidget(self.detail_image)
        self.detail_info = QTextEdit()
        self.detail_info.setReadOnly(True)
        self.detail_info.setObjectName("logBox")
        self.detail_info.setFont(QFont("Consolas", 11))
        det_l.addWidget(self.detail_info)
        tabs.addTab(det_w, "Tile Detail")

        # --- Export Options tab ---
        exp_w = QWidget()
        exp_l = QVBoxLayout(exp_w)
        exp_l.setContentsMargins(15, 15, 15, 15)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Image Format:"))
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["png", "bmp"])
        self.fmt_combo.setFixedWidth(80)
        row1.addWidget(self.fmt_combo)
        row1.addSpacing(25)
        row1.addWidget(QLabel("Tiles per row (collage):"))
        self.tpr_spin = QSpinBox()
        self.tpr_spin.setRange(4, 200)
        self.tpr_spin.setValue(64)
        self.tpr_spin.setFixedWidth(70)
        row1.addWidget(self.tpr_spin)
        row1.addSpacing(25)
        self.skip_blank_cb = QCheckBox("Skip blank/empty tiles")
        self.skip_blank_cb.setChecked(True)
        row1.addWidget(self.skip_blank_cb)
        row1.addStretch()
        exp_l.addLayout(row1)

        row2 = QHBoxLayout()
        self.auto_recon_cb = QCheckBox("Auto-reconstruct after parse")
        self.auto_recon_cb.setChecked(True)
        self.auto_recon_cb.setToolTip(
            "Automatically run smart screen reconstruction after parsing files.\n"
            "Uncheck to skip reconstruction and go straight to tile viewer."
        )
        row2.addWidget(self.auto_recon_cb)
        row2.addStretch()
        exp_l.addLayout(row2)

        exp_l.addSpacing(10)
        self.export_status_label = QLabel("")
        self.export_status_label.setObjectName("statusInfo")
        exp_l.addWidget(self.export_status_label)
        exp_l.addStretch()
        tabs.addTab(exp_w, "Export Options")

        # --- OCR Results tab ---
        ocr_w = QWidget()
        ocr_l = QVBoxLayout(ocr_w)
        ocr_l.setContentsMargins(8, 8, 8, 8)
        ocr_l.setSpacing(6)

        # Top controls row
        ocr_ctrl = QHBoxLayout()
        self.ocr_status_label = QLabel("No OCR scan run yet.  Click 'OCR Scan' in the toolbar to start.")
        self.ocr_status_label.setObjectName("statusInfo")
        ocr_ctrl.addWidget(self.ocr_status_label)
        ocr_ctrl.addStretch()

        # Min-confidence filter — drop noisy false-positive OCR readings
        ocr_ctrl.addWidget(QLabel("Min conf:"))
        self.ocr_min_conf_spin = QDoubleSpinBox()
        self.ocr_min_conf_spin.setRange(0.0, 1.0)
        self.ocr_min_conf_spin.setSingleStep(0.05)
        self.ocr_min_conf_spin.setDecimals(2)
        self.ocr_min_conf_spin.setValue(0.0)
        self.ocr_min_conf_spin.setFixedWidth(80)
        self.ocr_min_conf_spin.setToolTip(
            "Minimum OCR confidence (0.00 = show all, 1.00 = only perfect reads).\n"
            "Filters both All Results and IOC Hits views.\n"
            "Useful for cutting noisy false-positive OCR readings."
        )
        self.ocr_min_conf_spin.setStyleSheet(
            "QDoubleSpinBox { background: #0d1117; border: 1px solid #0f3460; "
            "border-radius: 4px; color: #e0e0e0; padding: 3px 6px; }"
        )
        self.ocr_min_conf_spin.valueChanged.connect(self._ocr_min_conf_changed)
        ocr_ctrl.addWidget(self.ocr_min_conf_spin)

        ocr_ctrl.addWidget(QLabel("Keyword filter:"))
        self.ocr_filter_edit = QLineEdit()
        self.ocr_filter_edit.setPlaceholderText("e.g.  password  (leave blank = show all)")
        self.ocr_filter_edit.setFixedWidth(280)
        self.ocr_filter_edit.setStyleSheet(
            "QLineEdit { background: #0d1117; border: 1px solid #0f3460; "
            "border-radius: 4px; color: #e0e0e0; padding: 4px 8px; }"
        )
        self.ocr_filter_edit.textChanged.connect(self._ocr_filter_changed)
        ocr_ctrl.addWidget(self.ocr_filter_edit)
        ocr_l.addLayout(ocr_ctrl)

        # Progress bar for OCR
        self.ocr_progress = QProgressBar()
        self.ocr_progress.setObjectName("progressBar")
        self.ocr_progress.setFixedHeight(18)
        self.ocr_progress.setVisible(False)
        ocr_l.addWidget(self.ocr_progress)

        # Results area: two sub-tabs — All Results | IOC Hits
        ocr_tabs = QTabWidget()
        ocr_tabs.setStyleSheet("QTabBar::tab { padding: 5px 14px; }")

        # All Results
        all_res_w = QWidget()
        all_res_l = QVBoxLayout(all_res_w)
        all_res_l.setContentsMargins(0, 4, 0, 0)
        self.ocr_all_text = QTextEdit()
        self.ocr_all_text.setReadOnly(True)
        self.ocr_all_text.setObjectName("logBox")
        self.ocr_all_text.setFont(QFont("Consolas", 10))
        self.ocr_all_text.setPlaceholderText("OCR text from all tiles will appear here.")
        all_res_l.addWidget(self.ocr_all_text)
        ocr_tabs.addTab(all_res_w, "All Results")

        # IOC Hits
        ioc_w = QWidget()
        ioc_l = QVBoxLayout(ioc_w)
        ioc_l.setContentsMargins(0, 4, 0, 0)
        self.ocr_ioc_text = QTextEdit()
        self.ocr_ioc_text.setReadOnly(True)
        self.ocr_ioc_text.setObjectName("logBox")
        self.ocr_ioc_text.setFont(QFont("Consolas", 10))
        self.ocr_ioc_text.setPlaceholderText(
            "Tiles matching forensic keywords (mimikatz, powershell, password, etc.) will appear here."
        )
        ioc_l.addWidget(self.ocr_ioc_text)
        ocr_tabs.addTab(ioc_w, "IOC Hits")

        self.ocr_sub_tabs = ocr_tabs
        ocr_l.addWidget(ocr_tabs)
        self.ocr_tab = ocr_w   # stored so _run_ocr() can switch here by widget ref
        tabs.addTab(ocr_w, "OCR Results")

        # --- File Guide tab ---
        guide_w = QWidget()
        guide_l = QVBoxLayout(guide_w)
        guide_l.setContentsMargins(5, 5, 5, 5)
        guide_t = QTextEdit()
        guide_t.setReadOnly(True)
        guide_t.setObjectName("logBox")
        guide_t.setFont(QFont("Consolas", 10))
        guide_t.setHtml(self._guide_html())
        guide_l.addWidget(guide_t)
        tabs.addTab(guide_w, "File Guide")

        splitter.addWidget(tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

        main_lay.addWidget(splitter)

        # Status bar
        self.statusBar().showMessage("Ready")
        self.statusBar().setStyleSheet(
            "QStatusBar { background: #16213e; color: #8888aa; border-top: 1px solid #0f3460; }"
        )

        self.stack.addWidget(page)

    # ---------------------------------------------------------------
    #  File opening actions
    # ---------------------------------------------------------------
    def _open_files(self):
        last_dir = self._settings.value("last_input_folder", "")
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select RDP Cache Files", last_dir,
            "RDP Cache Files (*.bin *.bmc);;All Files (*)"
        )
        if files:
            self._settings.setValue("last_input_folder", os.path.dirname(files[0]))
            self._on_files_ready(files)

    def _open_folder(self):
        last_dir = self._settings.value("last_input_folder", "")
        folder = QFileDialog.getExistingDirectory(self, "Select Cache Folder", last_dir)
        if not folder:
            return
        self._settings.setValue("last_input_folder", folder)
        files = [
            os.path.join(folder, f) for f in sorted(os.listdir(folder), key=str.lower)
            if os.path.splitext(f)[1].lower() in (".bin", ".bmc")
        ]
        if not files:
            QMessageBox.warning(
                self, "No Cache Files",
                "No .bin or .bmc files found in that folder.\n\n"
                "Expected files like:\n"
                "  Cache0000.bin, Cache0001.bin ...\n"
                "  bcache24.bmc, bcache22.bmc ..."
            )
            return
        self._on_files_ready(files)

    def _auto_detect(self):
        username = os.environ.get("USERNAME", os.environ.get("USER", ""))
        cache_dir = os.path.join(
            "C:\\Users", username,
            "AppData", "Local", "Microsoft",
            "Terminal Server Client", "Cache"
        )

        if not os.path.isdir(cache_dir):
            QMessageBox.information(
                self, "No RDP Cache Found",
                f"No cache directory found at:\n{cache_dir}\n\n"
                "This means either:\n"
                "  - No RDP sessions have been made from this PC\n"
                "  - The cache was cleared\n\n"
                "Try using 'Open Folder' to manually select a folder\n"
                "containing copied cache files."
            )
            return

        files = [
            os.path.join(cache_dir, f) for f in sorted(os.listdir(cache_dir), key=str.lower)
            if os.path.splitext(f)[1].lower() in (".bin", ".bmc")
        ]

        if not files:
            QMessageBox.information(
                self, "Cache Empty",
                f"The cache folder exists but contains no .bin/.bmc files:\n"
                f"{cache_dir}"
            )
            return

        reply = QMessageBox.question(
            self, "RDP Cache Found",
            f"Found {len(files)} cache file(s) at:\n{cache_dir}\n\n"
            + "\n".join(f"  {os.path.basename(f)}" for f in files)
            + "\n\nParse these files?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self._on_files_ready(files)

    # ---------------------------------------------------------------
    #  Parse pipeline
    # ---------------------------------------------------------------
    def _on_files_ready(self, file_paths):
        """Called when files are selected (by any method). Starts parsing.

        Also resets all per-run analysis state so a new investigation does
        not inherit OCR results, parse stats, or screen-paths from the prior
        case.  Without this reset, forensic reports leak between cases.
        """
        # Sort deterministically so GUI ingestion matches the CLI ordering
        from gui.pipeline_helpers import sort_cache_files
        file_paths = sort_cache_files(list(file_paths))

        self.loaded_files = file_paths

        # ── Full per-run state reset (prevents cross-case contamination) ──
        self.tiles.clear()
        self.ocr_results = {}
        self.parse_stats = []
        self.recon_screen_paths = []
        self.detected_screen_cols = 0
        self._ocr_min_conf = 0.0
        if hasattr(self, "ocr_min_conf_spin"):
            try:
                self.ocr_min_conf_spin.blockSignals(True)
                self.ocr_min_conf_spin.setValue(0.0)
                self.ocr_min_conf_spin.blockSignals(False)
            except Exception:
                pass
        if hasattr(self, "ocr_filter_edit"):
            try:
                self.ocr_filter_edit.blockSignals(True)
                self.ocr_filter_edit.clear()
                self.ocr_filter_edit.blockSignals(False)
            except Exception:
                pass
        if hasattr(self, "ocr_all_text"):
            self.ocr_all_text.clear()
        if hasattr(self, "ocr_ioc_text"):
            self.ocr_ioc_text.clear()
        if hasattr(self, "ocr_status_label"):
            self.ocr_status_label.setText(
                "No OCR scan run yet.  Click 'OCR Scan' in the toolbar to start."
            )

        # Create or relocate audit log next to the first input file
        try:
            from exporters.audit_log import AuditLog
            log_dir = os.path.dirname(file_paths[0]) if file_paths else os.path.expanduser("~")
            self._audit_log = AuditLog(os.path.join(log_dir, "rdp_cache_audit.jsonl"))
            self._audit_log.log_app_start()
            self._audit_log.log_files_loaded(file_paths)
        except Exception:
            pass  # Audit log failure must never break the GUI

        # Switch to viewer page
        self.stack.setCurrentIndex(1)

        self.log_text.clear()
        self._log(f"=== Loading {len(file_paths)} file(s) ===")
        for fp in file_paths:
            self._log(f"  {fp}")
        self._log("")

        self.viewer_status.setText(f"Parsing {len(file_paths)} file(s)...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate

        self.worker = ParseWorker(file_paths)
        self.worker.progress.connect(self._log)
        self.worker.done.connect(self._on_parse_done)
        self.worker.start()

    def _on_parse_done(self, payload):
        """Consume the structured payload emitted by ParseWorker.

        Accepts either:
          - dict (new schema): {tiles, parse_stats, warnings, cancelled}
          - list[Tile] (legacy fallback for old tests / scripts)
        """
        from gui.pipeline_helpers import should_show_no_tiles_dialog

        # Backward-compat: accept legacy list payload
        if isinstance(payload, list):
            tiles = payload
            parser_stats: list[dict] = []
        else:
            tiles = payload.get("tiles", [])
            parser_stats = payload.get("parse_stats", [])

        self.tiles = tiles
        self.tile_viewer.set_tiles(tiles)

        self.progress_bar.setVisible(False)

        has = len(tiles) > 0
        self.btn_exp_tiles.setEnabled(has)
        self.btn_exp_collage.setEnabled(has)
        self.btn_exp_all.setEnabled(has)
        self.btn_stitch.setEnabled(has)
        self.btn_ocr.setEnabled(has)
        self.btn_report.setEnabled(has)

        # Prefer parser-origin stats (carries size_warning, true error counts);
        # fall back to tile-derived stats only if the worker omitted them.
        if parser_stats:
            self.parse_stats = parser_stats
        elif has:
            from collections import defaultdict
            stats_by_file: dict = defaultdict(
                lambda: {"total_tiles": 0, "non_blank_tiles": 0,
                         "blank_tiles": 0, "errors": 0}
            )
            for tile in tiles:
                s = stats_by_file[tile.source_file]
                s["total_tiles"] += 1
                if tile.is_blank:
                    s["blank_tiles"] += 1
                else:
                    s["non_blank_tiles"] += 1
            self.parse_stats = [
                {"file": fname, **counts}
                for fname, counts in stats_by_file.items()
            ]

        non_blank = sum(1 for t in tiles if not t.is_blank)
        sources = len(set(t.source_file for t in tiles))
        self.viewer_status.setText(
            f"{len(tiles)} tiles extracted  |  "
            f"{non_blank} non-blank  |  "
            f"{sources} source file(s)"
        )
        self.statusBar().showMessage(
            "Parse complete — analysing tiles and running reconstruction…", 5000
        )

        # Audit log
        try:
            if self._audit_log:
                self._audit_log.log_parse_complete(self.parse_stats, len(tiles))
        except Exception:
            pass

        # Decide what to do next.  Three explicit cases:
        #   A. no tiles                        → show 'No Tiles Found' dialog
        #   B. tiles + auto-reconstruct on     → kick off reconstruction
        #   C. tiles + auto-reconstruct off    → silent ready state (no dialog!)
        auto_recon = self.auto_recon_cb.isChecked()
        if should_show_no_tiles_dialog(has, auto_recon):
            QMessageBox.information(
                self, "No Tiles Found",
                "No bitmap cache tiles were found in the selected file(s).\n\n"
                "Possible reasons:\n"
                "- The file is not a valid RDP bitmap cache\n"
                "- The RDP session used H.264/AVC encoding (EGFX pipeline),\n"
                "  which does not produce traditional bitmap cache artifacts\n"
                "- Azure Virtual Desktop may disable bitmap caching\n\n"
                "Traditional bitmap caching is used by mstsc.exe with\n"
                "legacy graphics settings (not RemoteFX/H.264)."
            )
        elif has and auto_recon:
            # Run smart reconstruction first; open stitch canvas only after it
            # finishes to avoid two heavy threads competing for memory.
            self._run_smart_reconstruct()
        else:
            # Tiles loaded but auto-reconstruct disabled — normal ready state.
            self.statusBar().showMessage(
                "Parse complete — auto-reconstruct disabled. "
                "Use the toolbar to export, OCR, or open the stitch canvas.",
                8000,
            )

    def _run_smart_reconstruct(self):
        """Run smart reconstruction in background thread."""
        if not self.tiles:
            return

        # Output next to the loaded files, or in a default location
        if self.loaded_files:
            base_dir = os.path.dirname(self.loaded_files[0])
        else:
            base_dir = os.path.expanduser("~")
        output_dir = os.path.join(base_dir, "smart_reconstruction")

        self._log(f"\n[*] Smart reconstruction → {output_dir}")
        self.recon_worker = SmartReconstructWorker(self.tiles, output_dir)
        self.recon_worker.progress.connect(self._log)
        self.recon_worker.done.connect(self._on_smart_recon_done)
        self.recon_worker.start()

    def _on_smart_recon_done(self, results):
        """Called when smart reconstruction finishes.

        Stays on the viewer page after reconstruction completes.
        The user can open the stitch canvas manually via the toolbar button.
        """
        if not results:
            self._log("[!] Smart reconstruction produced no results")
            self.statusBar().showMessage(
                "Reconstruction complete — click 'Reconstruct Screen' to open the canvas", 8000
            )
            return

        from gui.pipeline_helpers import (
            collect_screen_paths, collect_composite_paths,
            dedupe_preserve_order,
        )

        total_blocks = sum(
            len(r.get('blocks', []))
            for r in results.values()
            if isinstance(r, dict)
        )
        screens = collect_screen_paths(results)        # already deduped
        composites = collect_composite_paths(results)  # already deduped

        # Store for forensic report — dedupe again to be safe across runs
        self.recon_screen_paths = dedupe_preserve_order(screens + composites)

        # Per-source actual screen counts (injected by worker)
        per_source = results.get('__screen_counts__', {})
        total_actual = results.get('__total_screens__', len(screens))

        # Store detected screen resolution for stitch canvas
        detected_cols = results.get('__screen_cols__', 0)
        if detected_cols > 0:
            self.detected_screen_cols = detected_cols

        self._log(f"[+] Reconstruction complete — {total_actual} screen image(s) built:")
        for source, count in per_source.items():
            self._log(f"    {source}  →  {count} screen image(s)")
        if not per_source:
            self._log(f"    {len(screens)} screen(s) across all files")
        self._log(f"    {len(composites)} composite image(s)  |  {total_blocks} block images")
        self._log(f"    Each screen = one temporal snapshot of the remote desktop")

        for path in screens[:6]:
            self._log(f"    > {path}")
        if len(screens) > 6:
            self._log(f"    ... and {len(screens) - 6} more")

        if composites or screens:
            output_dir = os.path.dirname((composites + screens)[0])
            self._log(f"\n[*] Output saved to: {output_dir}")

        # Update the top viewer status to show screen count
        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        sources = len(set(t.source_file for t in self.tiles))
        self.viewer_status.setText(
            f"{len(self.tiles)} tiles  |  "
            f"{non_blank} non-blank  |  "
            f"{sources} source file(s)  |  "
            f"{total_actual} screen(s) reconstructed"
        )

        self.statusBar().showMessage(
            f"Reconstruction done: {total_actual} screen(s) saved — "
            "click 'Reconstruct Screen' to open manual canvas",
            12000
        )

        # Audit log
        try:
            if self._audit_log and (composites or screens):
                out_dir = os.path.dirname((composites + screens)[0])
                self._audit_log.log_reconstruction_complete(total_actual, out_dir)
        except Exception:
            pass

    def _log(self, msg):
        self.log_text.append(msg)

    # ---------------------------------------------------------------
    #  Tile detail
    # ---------------------------------------------------------------
    def _on_tile_selected(self, index):
        if 0 <= index < len(self.tiles):
            tile = self.tiles[index]
            img = QImage(
                tile.pixel_data, tile.width, tile.height,
                tile.width * 4, QImage.Format_RGBA8888
            )
            pixmap = QPixmap.fromImage(img).scaled(
                256, 256, Qt.KeepAspectRatio, Qt.FastTransformation
            )
            self.detail_image.setPixmap(pixmap)
            ocr_entry = self.ocr_results.get(tile.stable_id, {})
            ocr_text = ocr_entry.get("text", "") if ocr_entry else ""
            if ocr_text:
                ocr_conf = ocr_entry.get("confidence", 0.0)
                conf_str = f"  (conf {ocr_conf:.2f})" if ocr_conf > 0.0 else ""
                ocr_line = f"\n  OCR Text:     {ocr_text}{conf_str}"
            else:
                ocr_line = "\n  OCR Text:     (run OCR Scan)"
            self.detail_info.setPlainText(
                f"  Tile Index:   {tile.tile_index}\n"
                f"  Source File:  {tile.source_file}\n"
                f"  File Offset:  0x{tile.file_offset:08X}\n"
                f"  Dimensions:   {tile.width} x {tile.height}\n"
                f"  BPP:          {tile.bpp}\n"
                f"  Key (hex):    {tile.key_hex}\n"
                f"  Key1:         {tile.key1}\n"
                f"  Key2:         {tile.key2}\n"
                f"  Data Size:    {tile.data_size:,} bytes\n"
                f"  Is Blank:     {tile.is_blank}"
                f"{ocr_line}\n"
            )

    # ---------------------------------------------------------------
    #  Export
    # ---------------------------------------------------------------
    def _export(self, tiles, collage):
        if not self.tiles:
            return
        last_dir = self._settings.value("last_output_folder", "")
        out = QFileDialog.getExistingDirectory(self, "Select Output Folder", last_dir)
        if not out:
            return
        self._settings.setValue("last_output_folder", out)

        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_bar.setRange(0, len(self.tiles))
        self.btn_exp_tiles.setEnabled(False)
        self.btn_exp_collage.setEnabled(False)
        self.btn_exp_all.setEnabled(False)

        self.export_worker = ExportWorker(
            self.tiles, out, tiles, collage,
            self.fmt_combo.currentText(),
            self.tpr_spin.value(),
            self.skip_blank_cb.isChecked()
        )
        self.export_worker.progress.connect(self._on_exp_progress)
        self.export_worker.status.connect(
            lambda m: self.export_status_label.setText(m))
        self.export_worker.done.connect(self._on_exp_done)
        self.export_worker.start()

    def _on_exp_progress(self, cur, total):
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(cur)

    def _on_exp_done(self, payload):
        # Backward-compatible: accept either a dict payload (new structured form)
        # or a plain string (legacy callers, e.g. tests).
        if isinstance(payload, str):
            payload = {
                "summary": payload, "tiles_exported": 0, "collages_created": 0,
                "tile_failures": [], "collage_failures": [], "failure_count": 0,
                "output_dir": getattr(self.export_worker, "output_dir", ""),
                "cancelled": False,
            }

        msg = payload.get("summary", "Export complete.")
        self.progress_bar.setVisible(False)
        self.export_status_label.setText(msg)
        self.btn_exp_tiles.setEnabled(True)
        self.btn_exp_collage.setEnabled(True)
        self.btn_exp_all.setEnabled(True)
        self.statusBar().showMessage("Export complete", 5000)
        try:
            if self._audit_log:
                out = payload.get("output_dir") or getattr(
                    self.export_worker, 'output_dir', ''
                )
                exported_count = (
                    payload.get("tiles_exported", 0)
                    + payload.get("collages_created", 0)
                )
                failure_count = payload.get("failure_count", 0)
                self._audit_log.log_export_complete(
                    out, exported_count, failure_count
                )
        except Exception:
            pass
        QMessageBox.information(self, "Export Complete", msg)

    # ---------------------------------------------------------------
    #  OCR
    # ---------------------------------------------------------------
    def _run_ocr(self):
        if not self.tiles:
            return
        if self.ocr_worker and self.ocr_worker.isRunning():
            QMessageBox.information(self, "OCR Running", "An OCR scan is already in progress.")
            return

        # Preflight: offer automatic install if easyocr is missing
        from analysis.ocr_engine import _is_available
        if not _is_available():
            reply = QMessageBox.question(
                self, "Install easyocr?",
                "OCR scanning requires easyocr, which is not installed.\n\n"
                "Install it now automatically?\n\n"
                "Note: the first run downloads the recognition model (~500 MB).\n"
                "Subsequent runs use the cached model and are much faster.",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self._install_easyocr_then_scan()
            return

        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        self.ocr_status_label.setText(
            f"Scanning {non_blank} tiles… (first run downloads model, may take several minutes)"
        )
        self.ocr_progress.setVisible(True)
        self.ocr_progress.setRange(0, non_blank if non_blank else 1)
        self.ocr_progress.setValue(0)
        self.btn_ocr.setEnabled(False)
        self.ocr_all_text.clear()
        self.ocr_ioc_text.clear()

        # Switch to the OCR Results tab so the user can watch progress
        self.viewer_tabs.setCurrentWidget(self.ocr_tab)

        self.ocr_worker = OCRWorker(self.tiles)
        self.ocr_worker.progress.connect(self._on_ocr_progress)
        self.ocr_worker.log.connect(self._log)
        self.ocr_worker.done.connect(self._on_ocr_done)
        self.ocr_worker.start()

    def _on_ocr_progress(self, cur: int, total: int):
        self.ocr_progress.setMaximum(total if total else 1)
        self.ocr_progress.setValue(cur)

    def _on_ocr_done(self, payload: dict):
        """Called when OCRWorker finishes.

        payload keys:
          '__results__' → dict[stable_id, entry_dict]
          '__errors__'  → dict[stable_id, error_str]  (may be absent)
          '__error__'   → str  (fatal error / ImportError)
        """
        self.ocr_progress.setVisible(False)
        self.btn_ocr.setEnabled(True)

        if "__error__" in payload:
            self.ocr_status_label.setText(f"OCR error — see log")
            QMessageBox.warning(
                self, "OCR Failed",
                f"{payload['__error__']}"
            )
            return

        results = payload.get("__results__", {})
        errors  = payload.get("__errors__",  {})

        self.ocr_results = results
        count = len(results)
        err_count = len(errors)

        status = f"OCR complete — {count} tile(s) with text"
        if err_count:
            status += f"  |  {err_count} tile(s) failed (see Parse Log)"
            for msg in list(errors.values())[:5]:
                self._log(f"  [OCR WARN] {msg}")

        self.ocr_status_label.setText(
            status + "  |  Running OCR-enhanced reconstruction…"
        )
        self._populate_ocr_all(results)
        self._populate_ioc_hits(results)
        self.statusBar().showMessage(status + " — improving reconstruction with OCR…", 8000)

        # Audit log
        try:
            if self._audit_log:
                from analysis.ocr_engine import TileOCR
                hits = TileOCR.search_keywords(results)
                self._audit_log.log_ocr_complete(count, len(hits))
        except Exception:
            pass

        # ── Automatically trigger OCR-enhanced reconstruction ─────────────────
        if results and self.tiles:
            self._run_ocr_reconstruct(results)

    def _run_ocr_reconstruct(self, ocr_results: dict):
        """Start the OCR-enhanced reconstruction worker."""
        if self.loaded_files:
            base_dir = os.path.dirname(self.loaded_files[0])
        else:
            base_dir = os.path.expanduser("~")
        output_dir = os.path.join(base_dir, "smart_reconstruction", "ocr_enhanced")

        self.ocr_recon_worker = OCRReconstructWorker(
            self.tiles, ocr_results, output_dir
        )
        self.ocr_recon_worker.log.connect(self._log)
        self.ocr_recon_worker.done.connect(self._on_ocr_recon_done)
        self.ocr_recon_worker.start()

    def _on_ocr_recon_done(self, result: dict):
        """Called when OCR-enhanced reconstruction finishes."""
        if result.get("skipped"):
            self.ocr_status_label.setText(
                "OCR complete — not enough text for enhanced reconstruction. "
                "Check All Results and IOC Hits tabs."
            )
            return

        n_screens = len(result.get("screens", []))
        n_before  = result.get("groups_before", "?")
        n_after   = result.get("groups_after", "?")

        # Add new OCR-enhanced screens to the report path list, deduped
        from gui.pipeline_helpers import dedupe_preserve_order
        self.recon_screen_paths = dedupe_preserve_order(
            self.recon_screen_paths + list(result.get("screens", []))
        )

        self.ocr_status_label.setText(
            f"OCR complete + reconstruction improved: "
            f"{n_before} → {n_after} group(s), {n_screens} enhanced screen(s) saved"
        )

        # Update viewer status
        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        sources = len(set(t.source_file for t in self.tiles))
        total_screens = len([p for p in self.recon_screen_paths if "ocr_screen" not in p])
        self.viewer_status.setText(
            f"{len(self.tiles)} tiles  |  "
            f"{non_blank} non-blank  |  "
            f"{sources} source file(s)  |  "
            f"{total_screens} screen(s)  +  {n_screens} OCR-enhanced"
        )

        self.statusBar().showMessage(
            f"OCR-enhanced reconstruction done: {n_screens} improved screen(s) saved",
            10000
        )

    def _populate_ocr_all(self, results: dict, filter_text: str = ""):
        """Fill the 'All Results' text area, optionally filtered by keyword
        and the current min-confidence threshold.

        results is dict[stable_id → {text, source_file, tile_index, file_offset}].
        """
        self.ocr_all_text.clear()
        if not results:
            self.ocr_all_text.setPlainText("No text was detected in any tile.")
            return

        lines = []
        filt = filter_text.strip().lower()
        min_conf = self._ocr_min_conf
        dropped_by_conf = 0
        for entry in sorted(results.values(), key=lambda e: (e["source_file"], e["tile_index"])):
            text = entry.get("text", "")
            # Confidence gate
            entry_conf = max(
                entry.get("max_confidence", 0.0),
                entry.get("confidence", 0.0),
            )
            if min_conf > 0.0 and entry_conf < min_conf:
                dropped_by_conf += 1
                continue
            if filt and filt not in text.lower():
                continue
            conf = entry.get("confidence", 0.0)
            conf_str = f"  (conf {conf:.2f})" if conf > 0.0 else ""
            lines.append(
                f"[{entry['source_file']} tile {entry['tile_index']:05d} "
                f"@ {entry['file_offset']:#010x}]{conf_str}  {text}"
            )

        if lines:
            header = ""
            if min_conf > 0.0 and dropped_by_conf:
                header = (
                    f"  [filter] min confidence {min_conf:.2f} — "
                    f"hiding {dropped_by_conf} low-confidence tile(s)\n\n"
                )
            self.ocr_all_text.setPlainText(header + "\n".join(lines))
        else:
            extra = ""
            if min_conf > 0.0:
                extra = f"  (min confidence {min_conf:.2f} also active)"
            self.ocr_all_text.setPlainText(
                f"No results match filter: '{filter_text}'{extra}"
            )

    def _populate_ioc_hits(self, results: dict):
        """Fill the 'IOC Hits' text area with keyword-matched tiles, applying
        the current min-confidence threshold."""
        from analysis.ocr_engine import TileOCR
        hits = TileOCR.search_keywords(results, min_confidence=self._ocr_min_conf)
        self.ocr_ioc_text.clear()
        if not hits:
            extra = ""
            if self._ocr_min_conf > 0.0:
                extra = f"  (min confidence {self._ocr_min_conf:.2f} active)"
            self.ocr_ioc_text.setPlainText(f"No forensic keywords detected.{extra}")
            return

        header_extra = ""
        if self._ocr_min_conf > 0.0:
            header_extra = f"  (min confidence {self._ocr_min_conf:.2f})"
        lines = [f"  {len(hits)} tile(s) contain forensic keywords{header_extra}:\n"]
        for hit in hits:
            kw_str = ", ".join(hit["keywords"])
            conf = hit.get("confidence", 0.0)
            conf_str = f"  (conf {conf:.2f})" if conf > 0.0 else ""
            lines.append(
                f"[{hit['source_file']} tile {hit['tile_index']:05d} "
                f"@ {hit['file_offset']:#010x}]{conf_str}  KEYWORDS: [{kw_str}]\n"
                f"    Text: {hit['text']}\n"
            )
        self.ocr_ioc_text.setPlainText("\n".join(lines))

    def _install_easyocr_then_scan(self):
        """Install easyocr via pip in a background thread, then start OCR scan."""
        self.btn_ocr.setEnabled(False)
        self.viewer_tabs.setCurrentWidget(self.ocr_tab)
        self.ocr_status_label.setText(
            "Installing easyocr — downloading ~500 MB, please wait…"
        )
        self.ocr_progress.setVisible(True)
        self.ocr_progress.setRange(0, 0)   # indeterminate spinner

        self.install_worker = InstallWorker("easyocr")
        self.install_worker.log.connect(self._log)
        self.install_worker.done.connect(self._on_install_done)
        self.install_worker.start()

    def _on_install_done(self, success: bool, message: str):
        """Called when InstallWorker finishes."""
        self.ocr_progress.setVisible(False)
        self.btn_ocr.setEnabled(True)
        if success:
            self.ocr_status_label.setText("easyocr installed — starting OCR scan…")
            self._run_ocr()   # retry — _is_available() will now return True
        else:
            self.ocr_status_label.setText("Installation failed — see Parse Log")
            QMessageBox.critical(
                self, "Installation Failed",
                f"Failed to install easyocr:\n\n{message}\n\n"
                "You can install it manually:\n  pip install easyocr"
            )

    def _ocr_filter_changed(self, text: str):
        """Re-filter the All Results view when the user types in the filter box."""
        if self.ocr_results:
            self._populate_ocr_all(self.ocr_results, text)

    def _ocr_min_conf_changed(self, value: float):
        """Update min-confidence threshold and re-render both OCR views."""
        self._ocr_min_conf = float(value)
        if self.ocr_results:
            self._populate_ocr_all(
                self.ocr_results, self.ocr_filter_edit.text()
            )
            self._populate_ioc_hits(self.ocr_results)

    # ---------------------------------------------------------------
    #  Forensic Report
    # ---------------------------------------------------------------
    def _generate_report(self):
        """Generate HTML + JSON forensic report for chain-of-custody documentation."""
        if not self.tiles:
            QMessageBox.warning(self, "No Data", "Load cache files first.")
            return

        last_dir = self._settings.value("last_output_folder", "")
        out = QFileDialog.getExistingDirectory(self, "Select Report Output Folder", last_dir)
        if not out:
            return
        self._settings.setValue("last_output_folder", out)

        # Collect optional metadata — non-modal prompts so the user can cancel
        case_name, ok = QInputDialog.getText(
            self, "Report — Case Name",
            "Enter case / investigation name:",
            text="RDP Cache Analysis",
        )
        if not ok:
            return
        examiner, ok = QInputDialog.getText(
            self, "Report — Examiner",
            "Enter examiner name (press OK to skip):",
            text="",
        )
        if not ok:
            examiner = ""
        notes, ok = QInputDialog.getText(
            self, "Report — Notes",
            "Enter free-text notes (press OK to skip):",
            text="",
        )
        if not ok:
            notes = ""

        from exporters.forensic_report import ForensicReport
        from analysis.ocr_engine import TileOCR

        report = ForensicReport(
            case_name=case_name or "RDP Cache Analysis",
            examiner=examiner,
            notes=notes,
        )

        # Source files with SHA-256 for chain of custody
        for fpath in self.loaded_files:
            report.add_source_file(fpath)

        # Per-file parse statistics
        for s in self.parse_stats:
            report.add_parse_stats(s)

        # Total / non-blank tile counts
        total = len(self.tiles)
        non_blank = sum(1 for t in self.tiles if not t.is_blank)
        report.set_tile_count(total, non_blank)

        # OCR IOC hits (only if an OCR scan has been run)
        if self.ocr_results:
            hits = TileOCR.search_keywords(self.ocr_results)
            report.add_ocr_hits(hits)

        # Reconstructed screen images
        for p in self.recon_screen_paths:
            report.add_screen_image(p)

        try:
            html_path, json_path = report.save(out)
        except Exception as exc:
            QMessageBox.critical(
                self, "Report Error",
                f"Failed to write report:\n{exc}"
            )
            return

        self.statusBar().showMessage(f"Report saved to {out}", 8000)
        try:
            if self._audit_log:
                self._audit_log.log_report_generated(html_path, json_path)
        except Exception:
            pass
        QMessageBox.information(
            self, "Report Generated",
            f"Forensic report written to:\n\n"
            f"  HTML:  {html_path}\n"
            f"  JSON:  {json_path}\n\n"
            "Open report.html in a web browser to review the full report."
        )

    # ---------------------------------------------------------------
    #  PAGE 2 : Stitch / Reconstruct
    # ---------------------------------------------------------------
    def _build_stitch_page(self):
        """Placeholder page - actual StitchCanvas is created when tiles are loaded."""
        self.stitch_page = QWidget()
        lay = QVBoxLayout(self.stitch_page)

        # Top bar with back button
        top_bar = QHBoxLayout()
        btn_back = QPushButton("< Back to Viewer")
        btn_back.setObjectName("toolbarBtn")
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        top_bar.addWidget(btn_back)

        lbl = QLabel("Screen Reconstruction — Manual Tile Stitching")
        lbl.setStyleSheet("color: #00d4ff; font-size: 16px; font-weight: bold; padding-left: 15px;")
        top_bar.addWidget(lbl)
        top_bar.addStretch()
        lay.addLayout(top_bar)

        self.stitch_placeholder = QLabel(
            "Load cache files first, then click 'Reconstruct Screen'."
        )
        self.stitch_placeholder.setAlignment(Qt.AlignCenter)
        self.stitch_placeholder.setStyleSheet("color: #8888aa; font-size: 14px;")
        lay.addWidget(self.stitch_placeholder)

        self.stitch_canvas = None
        self.stack.addWidget(self.stitch_page)

    def _open_stitch(self):
        """Open the stitch page with current tiles."""
        if not self.tiles:
            QMessageBox.warning(self, "No Tiles", "Load cache files first.")
            return

        # Remove old canvas if present — stop workers first to prevent crash
        if self.stitch_canvas:
            self.stitch_canvas.cleanup()
            self.stitch_page.layout().removeWidget(self.stitch_canvas)
            self.stitch_canvas.deleteLater()
            self.stitch_canvas = None

        # Hide placeholder
        self.stitch_placeholder.setVisible(False)

        # Create new stitch canvas — pass detected screen cols if available
        self.stitch_canvas = StitchCanvas(
            self.tiles,
            detected_cols=self.detected_screen_cols,
        )
        self.stitch_page.layout().addWidget(self.stitch_canvas)

        self.stack.setCurrentIndex(2)

    def _save_session(self):
        """Save stitch canvas session to JSON."""
        if not self.stitch_canvas or not self.stitch_canvas.grid:
            QMessageBox.information(self, "Nothing to Save",
                                   "No tiles placed on the canvas yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Session", "", "Session Files (*.json)"
        )
        if path:
            self.stitch_canvas.save_session(path)
            self.statusBar().showMessage(f"Session saved: {path}", 5000)

    def _load_session(self):
        """Load stitch canvas session from JSON."""
        if not self.tiles:
            QMessageBox.warning(self, "No Tiles",
                                "Load cache files first, then load a session.")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Session", "", "Session Files (*.json)"
        )
        if path:
            # Ensure stitch canvas exists
            if not self.stitch_canvas:
                self._open_stitch()
            self.stitch_canvas.load_session(path)
            self.stack.setCurrentIndex(2)
            self.statusBar().showMessage(f"Session loaded: {path}", 5000)

    # ---------------------------------------------------------------
    #  Dialogs
    # ---------------------------------------------------------------
    def _show_about(self):
        QMessageBox.about(
            self, "About",
            "<h3>RDP Cache Parser</h3>"
            "<p>Windows forensic tool for parsing RDP bitmap cache files.</p>"
            "<p>Supports .bin (Win7+) and .bmc (Vista/2008) formats.</p>"
            "<p>Source: <code>C:\\Users\\&lt;user&gt;\\AppData\\Local\\"
            "Microsoft\\Terminal Server Client\\Cache</code></p>"
        )

    @staticmethod
    def _guide_html():
        return """
<h3 style="color:#00d4ff;">RDP Cache File Guide</h3>
<hr style="border-color:#0f3460;">

<h4 style="color:#00d4ff;">What are RDP Cache Files?</h4>
<p>When you use Remote Desktop (RDP), the client splits the remote screen into
<b>64x64 pixel tiles</b> and caches them locally. These cached tiles <b>persist
after the session ends</b> - which makes them valuable for forensic analysis.</p>

<h4 style="color:#00d4ff;">Where to Find Them</h4>
<pre style="background:#0d1117; padding:10px; border-radius:6px;">
C:\\Users\\&lt;username&gt;\\AppData\\Local\\Microsoft\\Terminal Server Client\\Cache
</pre>

<h4 style="color:#00d4ff;">Supported File Types</h4>
<table border="1" cellpadding="8" cellspacing="0" style="border-color:#0f3460;">
<tr style="background:#0f3460;">
    <th>File</th><th>Windows</th><th>Color</th><th>Size</th></tr>
<tr><td>Cache0000.bin - Cache0005.bin</td>
    <td>7 and later</td><td>32-bit BGRA</td><td>~100MB each</td></tr>
<tr><td>bcache2.bmc</td>
    <td>Vista/2008</td><td>8-bit indexed</td><td>~20MB</td></tr>
<tr><td>bcache22.bmc</td>
    <td>Vista/2008</td><td>16-bit RGB565</td><td>~20MB</td></tr>
<tr><td>bcache24.bmc</td>
    <td>Vista/2008</td><td>24/32-bit</td><td>~20MB</td></tr>
</table>

<h4 style="color:#00d4ff;">Limitations</h4>
<ul>
<li>Tiles have <b>no screen position</b> - you can see content but not layout</li>
<li>Tiles have <b>no timestamps</b> - you can't tell when they were cached</li>
<li>Tiles have <b>no session ID</b> - can't link to specific RDP sessions</li>
<li>Cache is a rolling buffer - old tiles get overwritten by new ones</li>
</ul>

<h4 style="color:#00d4ff;">Step-by-Step Workflow</h4>
<ol>
<li>Copy the Cache folder from the target machine</li>
<li>Open this tool and drag files in (or use Open File/Folder)</li>
<li>Browse tiles in the grid - zoom in, filter, hide blanks</li>
<li>Click tiles to inspect them individually</li>
<li>Export as individual images or a collage for your report</li>
</ol>
"""
