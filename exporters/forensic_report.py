"""
Forensic report generator for RDP Cache Parser.

Produces:
  - report.html  — human-readable HTML report with full case metadata
  - report.json  — machine-readable JSON for integration with SIEM / case tools

Chain of custody fields included:
  - Source file path, size, and SHA-256 hash
  - Parse statistics per file
  - Tool version and timestamp
  - OCR hits with source file, tile index, file offset, and matched keywords
  - Reconstructed screen images (relative paths)
  - Limitations notice (EGFX/H.264 sessions produce no tiles)
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from typing import Optional

TOOL_VERSION = "0.18.0"
TOOL_NAME = "RDP Cache Parser"


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return "unavailable"


def _html_escape(s: str) -> str:
    return (s.replace("&", "&amp;")
             .replace("<", "&lt;")
             .replace(">", "&gt;")
             .replace('"', "&quot;"))


# ---------------------------------------------------------------------------
#  Report data model
# ---------------------------------------------------------------------------

class ForensicReport:
    """Accumulates case data and renders to HTML + JSON."""

    def __init__(
        self,
        case_name: str = "RDP Cache Analysis",
        examiner: str = "",
        notes: str = "",
    ):
        self.case_name = case_name
        self.examiner = examiner
        self.notes = notes
        self.created_at = datetime.now(timezone.utc).isoformat()

        # Filled by add_source_file()
        self.source_files: list[dict] = []
        # Filled by add_parse_stats()
        self.parse_stats: list[dict] = []
        # Filled by add_ocr_hits()
        self.ocr_hits: list[dict] = []
        # Filled by add_screen_image()
        self.screen_images: list[str] = []
        # Filled by set_tile_count()
        self.total_tiles = 0
        self.total_non_blank = 0

    def add_source_file(self, path: str) -> dict:
        """Register a source file and compute its SHA-256."""
        entry = {
            "path": path,
            "basename": os.path.basename(path),
            "size_bytes": _safe_getsize(path),
            "sha256": sha256_file(path),
        }
        self.source_files.append(entry)
        return entry

    def add_parse_stats(self, stats: dict):
        """Add per-file parse statistics (output of parser.get_stats())."""
        self.parse_stats.append(stats)

    def set_tile_count(self, total: int, non_blank: int):
        self.total_tiles = total
        self.total_non_blank = non_blank

    def add_ocr_hits(self, hits: list[dict]):
        """Add OCR IOC hits (from TileOCR.search_keywords())."""
        self.ocr_hits.extend(hits)

    def add_screen_image(self, path: str):
        """Register a reconstructed screen image path."""
        self.screen_images.append(path)

    # -----------------------------------------------------------------------
    #  Render
    # -----------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialise the full report to a plain dict."""
        return {
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "created_at": self.created_at,
            "case_name": self.case_name,
            "examiner": self.examiner,
            "notes": self.notes,
            "source_files": self.source_files,
            "parse_stats": self.parse_stats,
            "total_tiles": self.total_tiles,
            "total_non_blank": self.total_non_blank,
            "ocr_hits": self.ocr_hits,
            "screen_images": self.screen_images,
            "limitations": (
                "RDP sessions using H.264/AVC encoding (EGFX pipeline) "
                "produce no bitmap cache tiles.  Azure Virtual Desktop may "
                "also disable bitmap caching.  An empty cache does not rule "
                "out RDP activity."
            ),
        }

    def save_json(self, output_dir: str) -> str:
        """Write report.json and return its path."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path

    def save_html(self, output_dir: str) -> str:
        """Write report.html and return its path."""
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "report.html")
        # Pass the report directory so screen image links can be resolved
        # relative to it (so the report stays portable when the folder is
        # moved or zipped for hand-off).
        with open(path, "w", encoding="utf-8") as f:
            f.write(self._render_html(report_dir=output_dir))
        return path

    def save(self, output_dir: str) -> tuple[str, str]:
        """Write both report.html and report.json. Returns (html_path, json_path)."""
        return self.save_html(output_dir), self.save_json(output_dir)

    # -----------------------------------------------------------------------
    #  HTML rendering
    # -----------------------------------------------------------------------

    def _render_html(self, report_dir: str | None = None) -> str:
        d = self.to_dict()
        hits_section = self._hits_html(d["ocr_hits"])
        sources_section = self._sources_html(d["source_files"])
        stats_section = self._stats_html(d["parse_stats"])
        screens_section = self._screens_html(d["screen_images"], report_dir)

        ioc_badge = (
            f'<span style="color:#e94560;font-weight:bold;">'
            f'{len(d["ocr_hits"])} IOC hit(s)</span>'
            if d["ocr_hits"] else
            '<span style="color:#7ee787;">No IOC hits</span>'
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html_escape(d["case_name"])} — {TOOL_NAME} Report</title>
<style>
  body {{font-family:Consolas,monospace;background:#1a1a2e;color:#e0e0e0;margin:0;padding:20px;}}
  h1 {{color:#00d4ff;border-bottom:2px solid #0f3460;padding-bottom:8px;}}
  h2 {{color:#00d4ff;margin-top:32px;}}
  table {{border-collapse:collapse;width:100%;margin-top:8px;}}
  th {{background:#0f3460;color:#00d4ff;padding:8px 12px;text-align:left;}}
  td {{padding:6px 12px;border-bottom:1px solid #0f3460;}}
  tr:hover td {{background:#16213e;}}
  .badge {{display:inline-block;padding:3px 10px;border-radius:12px;font-size:12px;}}
  .hit-row td {{background:#2a1020;}}
  .hit-kw {{color:#e94560;font-weight:bold;}}
  .mono {{font-family:Consolas,monospace;font-size:11px;color:#8888aa;}}
  .warn {{background:#2a1a00;border:1px solid #e94560;padding:12px;border-radius:6px;margin-top:8px;}}
  .footer {{color:#556677;font-size:11px;margin-top:40px;border-top:1px solid #0f3460;padding-top:8px;}}
</style>
</head>
<body>
<h1>🔍 {_html_escape(d["case_name"])}</h1>

<table>
  <tr><th>Field</th><th>Value</th></tr>
  <tr><td>Tool</td><td>{_html_escape(d["tool"])} v{_html_escape(d["tool_version"])}</td></tr>
  <tr><td>Generated</td><td>{_html_escape(d["created_at"])}</td></tr>
  <tr><td>Examiner</td><td>{_html_escape(d["examiner"] or "—")}</td></tr>
  <tr><td>Notes</td><td>{_html_escape(d["notes"] or "—")}</td></tr>
  <tr><td>Total tiles</td><td>{d["total_tiles"]:,}</td></tr>
  <tr><td>Non-blank tiles</td><td>{d["total_non_blank"]:,}</td></tr>
  <tr><td>OCR findings</td><td>{ioc_badge}</td></tr>
</table>

<h2>Source Files</h2>
{sources_section}

<h2>Parse Statistics</h2>
{stats_section}

<h2>OCR — IOC Hits</h2>
{hits_section}

<h2>Reconstructed Screens</h2>
{screens_section}

<h2>Limitations</h2>
<div class="warn">⚠ {_html_escape(d["limitations"])}</div>

<div class="footer">
  Generated by {_html_escape(TOOL_NAME)} v{_html_escape(TOOL_VERSION)} at {_html_escape(d["created_at"])}
</div>
</body>
</html>"""

    def _sources_html(self, sources: list[dict]) -> str:
        if not sources:
            return "<p>No source files recorded.</p>"
        rows = "".join(
            f"<tr>"
            f"<td>{_html_escape(s['basename'])}</td>"
            f"<td class='mono'>{_html_escape(s['path'])}</td>"
            f"<td>{s['size_bytes']:,}</td>"
            f"<td class='mono'>{_html_escape(s['sha256'])}</td>"
            f"</tr>"
            for s in sources
        )
        return (
            "<table>"
            "<tr><th>File</th><th>Path</th><th>Size (bytes)</th><th>SHA-256</th></tr>"
            f"{rows}</table>"
        )

    def _stats_html(self, stats: list[dict]) -> str:
        if not stats:
            return "<p>No parse statistics.</p>"
        rows = "".join(
            f"<tr>"
            f"<td>{_html_escape(str(s.get('file','—')))}</td>"
            f"<td>{s.get('total_tiles',0):,}</td>"
            f"<td>{s.get('non_blank_tiles',0):,}</td>"
            f"<td>{s.get('blank_tiles',0):,}</td>"
            f"<td>{s.get('errors',0)}</td>"
            f"</tr>"
            for s in stats
        )
        return (
            "<table>"
            "<tr><th>File</th><th>Total</th><th>Non-blank</th><th>Blank</th><th>Errors</th></tr>"
            f"{rows}</table>"
        )

    def _hits_html(self, hits: list[dict]) -> str:
        if not hits:
            return "<p style='color:#7ee787;'>No forensic keywords detected in OCR results.</p>"
        rows = "".join(
            f"<tr class='hit-row'>"
            f"<td>{_html_escape(h.get('source_file',''))}</td>"
            f"<td>{h.get('tile_index',0):05d}</td>"
            f"<td class='mono'>{h.get('file_offset',0):#010x}</td>"
            f"<td class='hit-kw'>{_html_escape(', '.join(h.get('keywords',[])))}</td>"
            f"<td>{_html_escape(h.get('text',''))}</td>"
            f"</tr>"
            for h in hits
        )
        return (
            "<table>"
            "<tr><th>Source File</th><th>Tile</th><th>Offset</th>"
            "<th>Keywords</th><th>Detected Text</th></tr>"
            f"{rows}</table>"
        )

    def _screens_html(self, paths: list[str],
                      report_dir: str | None = None) -> str:
        """Render reconstructed screen images as a thumbnail gallery.

        If *report_dir* is provided, paths are emitted relative to it so the
        report stays portable when the output folder is zipped or moved.
        Falls back to the absolute path if a relative computation fails
        (e.g. paths on a different drive on Windows).
        """
        if not paths:
            return "<p>No reconstructed screens.</p>"

        cards = []
        for p in paths:
            label = os.path.basename(p) or p
            href = p
            if report_dir:
                try:
                    href = os.path.relpath(p, report_dir).replace("\\", "/")
                except ValueError:
                    href = p  # different drive on Windows
            esc_href = _html_escape(href)
            esc_label = _html_escape(label)
            esc_full = _html_escape(p)
            cards.append(
                '<div class="screen-card">'
                f'<a href="{esc_href}" target="_blank">'
                f'<img src="{esc_href}" alt="{esc_label}" '
                'loading="lazy" '
                'style="max-width:320px;max-height:200px;border:1px solid #444;">'
                "</a>"
                f'<div class="screen-caption" title="{esc_full}">'
                f'<code>{esc_label}</code></div>'
                "</div>"
            )
        gallery = (
            '<div class="screen-gallery" '
            'style="display:flex;flex-wrap:wrap;gap:12px;">'
            + "".join(cards)
            + "</div>"
        )
        return gallery


# ---------------------------------------------------------------------------
#  Convenience
# ---------------------------------------------------------------------------

def _safe_getsize(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0
