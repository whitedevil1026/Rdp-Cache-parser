"""
OCR-enhanced screen reconstruction for RDP bitmap cache tiles.

After OCR has extracted text from tiles, we use text similarity as an
additional grouping signal on top of the file-order temporal grouping:

  • Temporal grouping (file-index gap) works well for single rapid screen
    updates but splits long interactions (e.g. a terminal scrolling over
    several minutes) into many small groups.

  • OCR grouping merges those fragments back together: two groups whose
    tiles share significant vocabulary (ipconfig output, psexec output,
    a browser URL, etc.) are almost certainly the same window at different
    points in time.

The result is a separate set of screen images named ocr_screen_NN.png
saved alongside the original smart_reconstruction output.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

# Meaningless tokens filtered out before similarity scoring
_STOP = {
    "the", "and", "for", "are", "was", "with", "this", "that", "from",
    "not", "you", "have", "had", "your", "but", "all", "one", "can",
    "her", "him", "his", "our", "its", "out", "who", "what",
}


def _block_words(block, tile_text: dict[int, str]) -> set[str]:
    """Collect meaningful word tokens from all tiles in a block."""
    words: set[str] = set()
    for row in block.rows:
        for idx in row:
            text = tile_text.get(idx, "")
            if not text:
                continue
            for tok in text.lower().split():
                # Keep only alpha tokens longer than 2 chars, skip stop words
                clean = "".join(c for c in tok if c.isalpha())
                if len(clean) > 2 and clean not in _STOP:
                    words.add(clean)
    return words


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _merge_groups_by_text(
    groups: list[list[int]],
    group_words: list[set[str]],
    threshold: float = 0.20,
    min_shared: int = 3,
) -> list[list[int]]:
    """
    Merge temporal groups whose tile vocabulary overlaps significantly.

    Two groups are merged when:
      Jaccard(words_A, words_B) >= threshold   AND
      |words_A ∩ words_B| >= min_shared

    Uses a simple Union-Find so transitive chains are merged correctly.
    """
    n = len(groups)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        parent[_find(x)] = _find(y)

    for i in range(n):
        for j in range(i + 1, n):
            wi, wj = group_words[i], group_words[j]
            if len(wi & wj) >= min_shared and _jaccard(wi, wj) >= threshold:
                _union(i, j)

    # Collect merged groups preserving order within each component
    buckets: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        buckets[_find(i)].extend(groups[i])

    return [sorted(set(v)) for v in buckets.values()]


def ocr_enhanced_reconstruct(
    tiles: list,
    ocr_results: dict,
    output_dir: str,
    text_threshold: float = 0.20,
    min_shared_words: int = 3,
) -> dict:
    """
    Reconstruct screen images using OCR text similarity to refine groupings.

    Works on the full flat tile list (all source files combined) because
    a single RDP session commonly spans multiple .bin files.

    Args:
        tiles:           all Tile objects (blank tiles will be skipped)
        ocr_results:     output of TileOCR.batch_extract() —
                         dict[stable_id → {text, tile_index, file_offset, …}]
        output_dir:      folder where ocr_screen_NN.png files will be saved
        text_threshold:  Jaccard similarity needed to merge two groups
        min_shared_words: minimum shared words (reduces noisy merges)

    Returns:
        dict with keys:
          'screens'     — list of saved PNG paths
          'groups_before' — temporal group count before OCR merging
          'groups_after'  — group count after merging
          'skipped'     — True if too few tiles have OCR text to be useful
    """
    from analysis.smart_reconstruct import (
        _find_blocks_with_meta,
        _group_blocks_by_time,
        _position_group_edge_aware,
        _render_screen,
        _estimate_screen_cols,
        _estimate_screen_rows,
        _classify_screen_confidence,
        _add_slide_banner,
    )

    saved: dict = {
        "screens": [],
        "groups_before": 0,
        "groups_after": 0,
        "skipped": False,
    }

    # Work only on non-blank tiles
    non_blank = [t for t in tiles if not t.is_blank]
    if not non_blank:
        saved["skipped"] = True
        return saved

    # ── Build flat-index → OCR text mapping ───────────────────────────────────
    # ocr_results keys are stable_id; each entry has tile_index + file_offset
    # Match by stable_id for exact identification
    tile_text: dict[int, str] = {}
    stable_id_to_idx: dict[str, int] = {t.stable_id: i for i, t in enumerate(non_blank)}
    for stable_id, entry in ocr_results.items():
        idx = stable_id_to_idx.get(stable_id)
        if idx is not None:
            text = entry.get("text", "").strip()
            if text:
                tile_text[idx] = text

    # Skip if OCR coverage is too low to be useful (< 3 % of tiles have text)
    coverage = len(tile_text) / max(len(non_blank), 1)
    if coverage < 0.03:
        saved["skipped"] = True
        return saved

    # ── Detect blocks (same strip detection as smart_reconstruct) ─────────────
    blocks = _find_blocks_with_meta(non_blank)
    blocks = [b for b in blocks if b.total_tiles >= 15]
    if not blocks:
        saved["skipped"] = True
        return saved

    # ── Base temporal grouping ────────────────────────────────────────────────
    base_groups = _group_blocks_by_time(blocks, max_gap=150)
    saved["groups_before"] = len(base_groups)

    # ── Compute word vocabulary per group ─────────────────────────────────────
    group_words: list[set[str]] = []
    for group_indices in base_groups:
        words: set[str] = set()
        for bi in group_indices:
            words.update(_block_words(blocks[bi], tile_text))
        group_words.append(words)

    # ── Merge groups sharing significant text ────────────────────────────────
    merged_groups = _merge_groups_by_text(
        base_groups, group_words, text_threshold, min_shared_words
    )
    saved["groups_after"] = len(merged_groups)

    # ── Render one slide image per merged group, IN SEQUENCE ─────────────────
    screen_cols = _estimate_screen_cols(blocks)
    screen_rows = _estimate_screen_rows(screen_cols)
    screen_w = screen_cols * 64
    screen_h = screen_rows * 64

    os.makedirs(output_dir, exist_ok=True)

    # A merged group is a set of block indices. Order the groups into a slide
    # sequence by the earliest tile (lowest file index) any of their blocks
    # contains — this is the tool's best inference of "which screen came next".
    def _group_start(group_indices):
        return min((blocks[bi].first_idx for bi in group_indices),
                   default=10 ** 9)

    renderable = sorted(
        (g for g in merged_groups
         if sum(blocks[bi].total_tiles for bi in g) >= 30),
        key=_group_start,
    )
    total_slides = len(renderable)
    manifest: list[dict] = []

    for slide_no, group_indices in enumerate(renderable, start=1):
        group_total = sum(blocks[bi].total_tiles for bi in group_indices)
        group_pos = _position_group_edge_aware(
            non_blank, blocks, group_indices, screen_cols, screen_rows
        )
        screen = _render_screen(non_blank, group_pos, screen_w, screen_h)
        if not screen:
            continue

        level, score, reasons = _classify_screen_confidence(
            group_pos, screen_cols, screen_rows
        )
        labeled = _add_slide_banner(
            screen, slide_no, total_slides, group_total, level, score
        )
        fname = f"slide_{slide_no:02d}.png"
        path = os.path.join(output_dir, fname)
        labeled.save(path)
        saved["screens"].append(path)
        manifest.append({
            "slide": slide_no,
            "of": total_slides,
            "image": fname,
            "tiles": group_total,
            "first_tile_index": _group_start(group_indices),
            "confidence": score,
            "confidence_level": level,
            "notes": "; ".join(reasons),
        })

    # Slide manifest — the explicit, ordered "what the attacker saw, in
    # sequence" index. Order is inferred from file position, never timestamped.
    manifest_path = os.path.join(output_dir, "slides_manifest.json")
    try:
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump({
                "tool": "rdp-cache-parser",
                "type": "inferred_slide_sequence",
                "timestamped": False,
                "slide_count": total_slides,
                "slides": manifest,
            }, fh, indent=2)
        saved["manifest"] = manifest_path
    except OSError:
        saved["manifest"] = ""

    saved["slide_count"] = total_slides
    return saved


def ocr_driven_slides(tiles: list, output_dir: str, engine: str = "auto",
                      progress_cb=None) -> dict:
    """One-call pipeline: OCR every tile, then reconstruct ordered slides.

    Builds an OCR backend (Tesseract preferred via ``engine="auto"``),
    recognises text on every non-blank tile, then runs
    ``ocr_enhanced_reconstruct`` to produce ordered ``slide_NN.png`` images and
    a ``slides_manifest.json``.  If no OCR engine is installed the backend is a
    NullBackend and the result is reported as skipped — the tool never crashes.

    Args:
        tiles:      all Tile objects (blank tiles are skipped)
        output_dir: folder for slide_NN.png + slides_manifest.json
        engine:     "auto" | "tesseract" | "easyocr" | "none"
        progress_cb: optional callable(current, total) for the OCR pass

    Returns:
        the ocr_enhanced_reconstruct result dict, plus ``engine`` and
        ``ocr_tiles`` (count of tiles that yielded text).
    """
    from ocr import build_backend

    backend = build_backend(engine)
    non_blank = [t for t in tiles if not t.is_blank]
    total = len(non_blank)
    ocr_results: dict = {}

    for i, tile in enumerate(non_blank):
        if progress_cb:
            progress_cb(i, total)
        fragments = backend.recognize(
            tile.pixel_data, tile.width, tile.height,
            tile_index=tile.tile_index, source_file=tile.source_file,
        )
        if not fragments:
            continue
        text = " ".join(f.text for f in fragments).strip()
        if not text:
            continue
        conf = sum(f.confidence for f in fragments) / len(fragments)
        ocr_results[tile.stable_id] = {
            "text": text,
            "confidence": conf,
            "source_file": tile.source_file,
            "source_path": tile.source_path,
            "tile_index": tile.tile_index,
            "file_offset": tile.file_offset,
        }
    if progress_cb:
        progress_cb(total, total)

    result = ocr_enhanced_reconstruct(tiles, ocr_results, output_dir)
    result["engine"] = backend.name
    result["ocr_tiles"] = len(ocr_results)
    return result
