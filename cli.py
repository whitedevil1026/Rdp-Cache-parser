"""
cli.py — Headless / batch command-line interface for RDP Cache Parser.

Forensic investigators often need to script evidence processing without
launching a GUI.  This module handles the full pipeline:
  parse -> export -> reconstruct -> OCR -> report

Usage examples
--------------
# Parse a full cache folder and run everything
python cli.py C:/cache_folder --reconstruct --ocr --report

# Parse specific files, export tiles, make a collage
python cli.py Cache0000.bin Cache0001.bin --export-tiles --export-collage -o ./output

# Just reconstruct and generate a report with a case name
python cli.py Cache0000.bin --reconstruct --report --case-name "Incident-2024-001" --examiner "J.Smith"

# Allow non-standard tile sizes (may indicate corrupted cache)
python cli.py Cache0000.bin --allow-nonstandard-dims
"""
from __future__ import annotations

import argparse
import os
import sys


def _collect_files(inputs: list[str]) -> list[str]:
    """Expand file paths and folder arguments into a flat list of .bin/.bmc paths."""
    file_paths: list[str] = []
    for inp in inputs:
        if os.path.isdir(inp):
            for f in sorted(os.listdir(inp)):
                if os.path.splitext(f)[1].lower() in (".bin", ".bmc"):
                    file_paths.append(os.path.join(inp, f))
        elif os.path.isfile(inp):
            ext = os.path.splitext(inp)[1].lower()
            if ext in (".bin", ".bmc"):
                file_paths.append(inp)
            else:
                print(f"[!] Skipping unsupported file: {inp}", file=sys.stderr)
        else:
            print(f"[!] Not found: {inp}", file=sys.stderr)
    return file_paths


def _parse_files(
    file_paths: list[str],
    allow_nonstandard: bool,
) -> tuple[list, list[dict]]:
    """Parse all files, return (all_tiles, parse_stats_list)."""
    from parsers.bin_parser import BinParser
    from parsers.bmc_parser import BmcParser

    all_tiles: list = []
    parse_stats: list[dict] = []

    for fpath in file_paths:
        fname = os.path.basename(fpath)
        ext = os.path.splitext(fpath)[1].lower()
        print(f"[*] Parsing {fname} ...")

        try:
            if ext == ".bin":
                parser = BinParser(fpath)
            elif ext == ".bmc":
                parser = BmcParser(fpath)
            else:
                print(f"  [-] Skip — unsupported extension")
                continue

            parser.allow_nonstandard_dims = allow_nonstandard

            if not parser.validate():
                print(f"  [-] Skip — invalid file header")
                continue

            if getattr(parser, '_size_warning', ''):
                print(f"  [!] {parser._size_warning}")

            tiles = parser.parse()
            all_tiles.extend(tiles)

            s = parser.get_stats()
            parse_stats.append(s)

            non_blank = sum(1 for t in tiles if not t.is_blank)
            print(
                f"  [+] {s['total_tiles']} tiles  "
                f"({non_blank} non-blank  |  {s['errors']} error(s))"
            )
            for err in parser.errors[:3]:
                print(f"      WARN: {err}")

        except Exception as exc:
            print(f"  [!] Error parsing {fname}: {exc}", file=sys.stderr)

    return all_tiles, parse_stats


def _run_export(
    all_tiles: list,
    output_dir: str,
    fmt: str,
    tiles_per_row: int,
    skip_blank: bool,
    do_tiles: bool,
    do_collage: bool,
) -> None:
    from exporters.image_export import ImageExporter
    exporter = ImageExporter(output_dir)

    if do_tiles:
        print("[*] Exporting individual tiles ...")
        paths, failures = exporter.export_all_tiles(all_tiles, fmt, skip_blank)
        print(f"  [+] {len(paths)} tiles saved   {len(failures)} failed")
        for f in failures[:3]:
            print(f"      FAIL: {f['stable_id']}  {f['error']}")

    if do_collage:
        print("[*] Creating collage ...")
        paths, failures = exporter.create_collage_by_source(
            all_tiles, tiles_per_row, skip_blank
        )
        print(f"  [+] {len(paths)} collage(s) saved   {len(failures)} failed")
        for f in failures[:3]:
            print(f"      FAIL: {f['stable_id']}  {f['error']}")


def _run_reconstruct(all_tiles: list, output_dir: str) -> list[str]:
    from analysis.smart_reconstruct import (
        smart_reconstruct_all,
        count_reconstructable_screens,
    )
    from collections import defaultdict

    tiles_by_source: dict = defaultdict(list)
    for t in all_tiles:
        tiles_by_source[t.source_file].append(t)

    recon_dir = os.path.join(output_dir, "smart_reconstruction")
    print(f"[*] Smart reconstruction  ->  {recon_dir}")

    # Pre-analysis
    total_expected = 0
    for src, src_tiles in tiles_by_source.items():
        nb = [t for t in src_tiles if not t.is_blank]
        c = count_reconstructable_screens(nb)
        total_expected += c
        print(f"  {src}  ->  ~{c} screen(s) estimated")

    results = smart_reconstruct_all(dict(tiles_by_source), recon_dir)

    screen_paths: list[str] = []
    for src, r in results.items():
        if src.startswith("__"):
            continue
        screens = r.get("screens", [])
        screen_paths.extend(screens)
        print(f"  [+] {src}: {len(screens)} screen image(s) saved")

    print(f"  [+] Total: {len(screen_paths)} screen(s)")
    return screen_paths


def _run_ocr(all_tiles: list) -> dict:
    try:
        from analysis.ocr_engine import TileOCR, _is_available
    except ImportError:
        print("[!] ocr_engine not available", file=sys.stderr)
        return {}

    if not _is_available():
        print(
            "[!] easyocr is not installed.\n"
            "    Install with:  pip install easyocr",
            file=sys.stderr,
        )
        return {}

    print("[*] OCR scan ...")
    ocr = TileOCR()
    non_blank = sum(1 for t in all_tiles if not t.is_blank)

    _last: list[int] = [0]

    def _progress(cur: int, tot: int) -> None:
        if cur != _last[0]:
            pct = int(100 * cur / max(tot, 1))
            print(f"\r  OCR: {cur}/{tot}  ({pct}%)   ", end="", flush=True)
            _last[0] = cur

    results, errors = ocr.batch_extract(all_tiles, progress_cb=_progress)
    print()  # newline after progress

    if errors:
        print(f"  [!] {len(errors)} tile(s) failed OCR")

    hits = TileOCR.search_keywords(results)
    conf_label = ""
    print(
        f"  [+] {len(results)} tile(s) with text  |  "
        f"{len(hits)} IOC hit(s)"
    )
    for hit in hits[:20]:
        kw_str = ", ".join(hit["keywords"])
        conf = hit.get("confidence", 0.0)
        conf_label = f"  [conf {conf:.2f}]" if conf else ""
        text_short = hit["text"][:80]
        print(
            f"    !! [{hit['source_file']} tile {hit['tile_index']:05d} "
            f"@ {hit.get('file_offset', 0):#010x}]{conf_label}"
            f"  [{kw_str}]  {text_short}"
        )
    if len(hits) > 20:
        print(f"    ... and {len(hits) - 20} more IOC hit(s)")

    return results


def _run_report(
    file_paths: list[str],
    parse_stats: list[dict],
    all_tiles: list,
    ocr_results: dict,
    screen_paths: list[str],
    output_dir: str,
    case_name: str,
    examiner: str,
    notes: str,
) -> None:
    from exporters.forensic_report import ForensicReport
    from analysis.ocr_engine import TileOCR

    print("[*] Generating forensic report ...")
    report = ForensicReport(case_name=case_name, examiner=examiner, notes=notes)

    for fpath in file_paths:
        report.add_source_file(fpath)
    for s in parse_stats:
        report.add_parse_stats(s)

    total = len(all_tiles)
    non_blank = sum(1 for t in all_tiles if not t.is_blank)
    report.set_tile_count(total, non_blank)

    if ocr_results:
        hits = TileOCR.search_keywords(ocr_results)
        report.add_ocr_hits(hits)

    for p in screen_paths:
        report.add_screen_image(p)

    html_p, json_p = report.save(output_dir)
    print(f"  [+] HTML : {html_p}")
    print(f"  [+] JSON : {json_p}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rdp-cache-parser",
        description=(
            "RDP Cache Parser — forensic extraction and reconstruction "
            "of Windows Remote Desktop bitmap cache tiles."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "input",
        nargs="+",
        metavar="FILE_OR_FOLDER",
        help="One or more .bin/.bmc files, or a folder containing them.",
    )
    p.add_argument(
        "--output-dir", "-o",
        default="./rdp_output",
        metavar="DIR",
        help="Destination folder for all output files (default: ./rdp_output).",
    )

    # ── Parse options ─────────────────────────────────────────────────────────
    parse_grp = p.add_argument_group("Parse options")
    parse_grp.add_argument(
        "--allow-nonstandard-dims",
        action="store_true",
        help="Accept tiles that are not 64x64 (default: skip with warning).",
    )

    # ── Export options ────────────────────────────────────────────────────────
    exp_grp = p.add_argument_group("Export options")
    exp_grp.add_argument(
        "--export-tiles",
        action="store_true",
        help="Export every extracted tile as an individual image.",
    )
    exp_grp.add_argument(
        "--export-collage",
        action="store_true",
        help="Export one collage image per source file.",
    )
    exp_grp.add_argument(
        "--format",
        choices=["png", "bmp"],
        default="png",
        help="Image format for tile/collage export (default: png).",
    )
    exp_grp.add_argument(
        "--tiles-per-row",
        type=int,
        default=64,
        metavar="N",
        help="Columns per row in collage image (default: 64).",
    )
    exp_grp.add_argument(
        "--no-skip-blank",
        action="store_true",
        help="Include blank/solid-colour tiles in exports.",
    )

    # ── Reconstruction ────────────────────────────────────────────────────────
    recon_grp = p.add_argument_group("Reconstruction")
    recon_grp.add_argument(
        "--reconstruct",
        action="store_true",
        help="Run automatic screen reconstruction (file-order strip detection).",
    )

    # ── OCR ───────────────────────────────────────────────────────────────────
    ocr_grp = p.add_argument_group("OCR (requires: pip install easyocr)")
    ocr_grp.add_argument(
        "--ocr",
        action="store_true",
        help="Run OCR on all non-blank tiles and report IOC keyword hits.",
    )

    # ── Report ────────────────────────────────────────────────────────────────
    rep_grp = p.add_argument_group("Forensic report")
    rep_grp.add_argument(
        "--report",
        action="store_true",
        help="Generate a forensic HTML + JSON report.",
    )
    rep_grp.add_argument(
        "--case-name",
        default="RDP Cache Analysis",
        metavar="NAME",
        help='Case / investigation name (default: "RDP Cache Analysis").',
    )
    rep_grp.add_argument(
        "--examiner",
        default="",
        metavar="NAME",
        help="Examiner name included in the report.",
    )
    rep_grp.add_argument(
        "--notes",
        default="",
        metavar="TEXT",
        help="Free-text notes included in the report.",
    )

    p.add_argument(
        "--version",
        action="version",
        version="RDP Cache Parser 0.18.0",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # ── Collect input files ───────────────────────────────────────────────────
    file_paths = _collect_files(args.input)
    if not file_paths:
        print("[!] No .bin or .bmc files found in the given paths.", file=sys.stderr)
        return 1

    print(f"[+] Found {len(file_paths)} cache file(s):")
    for fp in file_paths:
        print(f"    {fp}")
    print()

    os.makedirs(args.output_dir, exist_ok=True)
    skip_blank = not args.no_skip_blank

    # ── Parse ─────────────────────────────────────────────────────────────────
    all_tiles, parse_stats = _parse_files(file_paths, args.allow_nonstandard_dims)

    if not all_tiles:
        print(
            "\n[!] No tiles extracted.  "
            "The session may have used H.264/AVC encoding (EGFX pipeline) "
            "which does not produce bitmap cache tiles.",
            file=sys.stderr,
        )
        return 2

    non_blank_total = sum(1 for t in all_tiles if not t.is_blank)
    print(
        f"\n[+] Parse complete: {len(all_tiles)} tiles total  "
        f"({non_blank_total} non-blank)\n"
    )

    # ── Export ────────────────────────────────────────────────────────────────
    if args.export_tiles or args.export_collage:
        _run_export(
            all_tiles,
            args.output_dir,
            args.format,
            args.tiles_per_row,
            skip_blank,
            args.export_tiles,
            args.export_collage,
        )
        print()

    # ── Reconstruction ────────────────────────────────────────────────────────
    screen_paths: list[str] = []
    if args.reconstruct:
        screen_paths = _run_reconstruct(all_tiles, args.output_dir)
        print()

    # ── OCR ───────────────────────────────────────────────────────────────────
    ocr_results: dict = {}
    if args.ocr:
        ocr_results = _run_ocr(all_tiles)
        print()

    # ── Report ────────────────────────────────────────────────────────────────
    if args.report:
        _run_report(
            file_paths,
            parse_stats,
            all_tiles,
            ocr_results,
            screen_paths,
            args.output_dir,
            args.case_name,
            args.examiner,
            args.notes,
        )
        print()

    print("[+] Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
