"""
Persistent JSONL audit log for forensic chain of custody.
Each line is a self-contained JSON event.

Usage:
    log = AuditLog("/path/to/audit.jsonl")
    log.log_app_start()
    log.log_files_loaded(["/path/to/Cache0000.bin"])
    ...
"""
import json
import os
from datetime import datetime, timezone

TOOL_NAME = "RDP Cache Parser"
TOOL_VERSION = "0.18.0"


class AuditLog:
    """Writes a JSONL audit trail for forensic chain-of-custody documentation."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        parent = os.path.dirname(log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _write(self, event_type: str, data: dict):
        """Write a single audit event to the JSONL file."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "event": event_type,
            **data,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def log_app_start(self):
        """Record application startup."""
        self._write("app_start", {})

    def log_files_loaded(self, file_paths: list[str]):
        """Record which files the user loaded."""
        self._write("files_loaded", {
            "count": len(file_paths),
            "files": file_paths,
        })

    def log_parse_complete(self, stats: list[dict], total_tiles: int):
        """Record parse completion with per-file statistics."""
        self._write("parse_complete", {
            "total_tiles": total_tiles,
            "files": stats,
        })

    def log_parse_error(self, file_path: str, error: str):
        """Record a parse error for a specific file."""
        self._write("parse_error", {
            "file": file_path,
            "error": error,
        })

    def log_export_complete(self, output_dir: str, count: int, failures: int):
        """Record a completed export operation."""
        self._write("export_complete", {
            "output_dir": output_dir,
            "tiles_exported": count,
            "failures": failures,
        })

    def log_ocr_complete(self, tile_count: int, hit_count: int):
        """Record OCR scan completion."""
        self._write("ocr_complete", {
            "tiles_with_text": tile_count,
            "ioc_hits": hit_count,
        })

    def log_reconstruction_complete(self, screen_count: int, output_dir: str):
        """Record smart reconstruction completion."""
        self._write("reconstruction_complete", {
            "screen_count": screen_count,
            "output_dir": output_dir,
        })

    def log_report_generated(self, html_path: str, json_path: str):
        """Record forensic report generation."""
        self._write("report_generated", {
            "html_path": html_path,
            "json_path": json_path,
        })

    def log_exception(self, context: str, error: str):
        """Record an unexpected exception for debugging."""
        self._write("exception", {
            "context": context,
            "error": error,
        })
