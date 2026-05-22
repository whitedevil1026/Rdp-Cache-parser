"""
Pure helper functions for the GUI parse / reconstruct / export pipeline.

Extracted so they can be unit-tested without launching Qt.  Keep these free of
Qt imports.  Anything that touches widgets stays in main_window.py.
"""
from __future__ import annotations

import os


# Cache file extensions we care about
CACHE_EXTENSIONS = (".bin", ".bmc")


def should_show_no_tiles_dialog(has_tiles: bool, auto_recon: bool) -> bool:
    """Return True only when the user *should* see the 'no tiles found' dialog.

    The dialog must appear ONLY when no tiles were extracted.  Disabling
    auto-reconstruct must never trigger it — that is a normal workflow choice.
    """
    return not has_tiles


def dedupe_preserve_order(paths: list[str]) -> list[str]:
    """Return *paths* with duplicates removed, preserving first-seen order.

    Used to clean up reconstructed-screen path lists where a single screen
    PNG can appear in both ``r['screen']`` (the "main" pointer) and
    ``r['screens']`` (the full list).
    """
    seen: set[str] = set()
    out: list[str] = []
    for p in paths:
        if not p:
            continue
        if p in seen:
            continue
        seen.add(p)
        out.append(p)
    return out


def sort_cache_files(paths: list[str]) -> list[str]:
    """Sort cache file paths deterministically by basename.

    Mirrors the CLI's behaviour (``cli._collect_files``) so that GUI
    drag-and-drop and folder-pick produce the same parse / reconstruction
    order as the CLI.  Sorting by basename is stable across platforms whose
    folder iteration order varies (NTFS vs ext4).
    """
    return sorted(paths, key=lambda p: os.path.basename(p).lower())


def collect_screen_paths(results: dict) -> list[str]:
    """Build a deduplicated list of reconstructed screen image paths.

    *results* is the dict emitted by ``smart_reconstruct_all``.  Each
    per-source entry may carry ``stitch_slides`` (edge-match stitched slides —
    the most coherent output, listed first), ``screen`` (a primary pointer)
    and ``screens`` (a full list); the primary often appears in both, so we
    must dedupe.  Internal ``__*__`` keys are skipped.
    """
    def _entries():
        for key, r in results.items():
            if not isinstance(key, str) or key.startswith("__"):
                continue
            if isinstance(r, dict):
                yield r

    screens: list[str] = []
    # Edge-match stitched slides first — the most coherent automatic output.
    for r in _entries():
        screens.extend(r.get("stitch_slides", []) or [])
    # Then the block-positioned screens.
    for r in _entries():
        primary = r.get("screen")
        if primary:
            screens.append(primary)
        screens.extend(r.get("screens", []) or [])
    return dedupe_preserve_order(screens)


def collect_composite_paths(results: dict) -> list[str]:
    """Build a deduplicated list of composite image paths from results."""
    composites: list[str] = []
    for key, r in results.items():
        if not isinstance(key, str) or key.startswith("__"):
            continue
        if not isinstance(r, dict):
            continue
        c = r.get("composite")
        if c:
            composites.append(c)
    return dedupe_preserve_order(composites)
