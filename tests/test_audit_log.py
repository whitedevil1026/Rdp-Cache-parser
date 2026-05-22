"""
Tests for AuditLog JSONL audit log (Item 10).
"""
import json
import os
import pytest
from exporters.audit_log import AuditLog, TOOL_NAME, TOOL_VERSION


def _read_events(path: str) -> list[dict]:
    """Parse all events from a JSONL file."""
    events = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


class TestAuditLog:
    def test_creates_file(self, tmp_path):
        log = AuditLog(str(tmp_path / "audit.jsonl"))
        log.log_app_start()
        assert os.path.exists(str(tmp_path / "audit.jsonl"))

    def test_creates_parent_dirs(self, tmp_path):
        nested = str(tmp_path / "a" / "b" / "audit.jsonl")
        log = AuditLog(nested)
        log.log_app_start()
        assert os.path.exists(nested)

    def test_event_structure(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_app_start()
        events = _read_events(path)
        assert len(events) == 1
        e = events[0]
        assert e["tool"] == TOOL_NAME
        assert e["tool_version"] == TOOL_VERSION
        assert e["event"] == "app_start"
        assert "timestamp" in e

    def test_log_files_loaded(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        files = ["/data/Cache0000.bin", "/data/Cache0001.bin"]
        log.log_files_loaded(files)
        events = _read_events(path)
        assert events[0]["event"] == "files_loaded"
        assert events[0]["count"] == 2
        assert events[0]["files"] == files

    def test_log_parse_complete(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        stats = [{"file": "Cache0000.bin", "total_tiles": 100}]
        log.log_parse_complete(stats, total_tiles=100)
        e = _read_events(path)[0]
        assert e["event"] == "parse_complete"
        assert e["total_tiles"] == 100

    def test_log_parse_error(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_parse_error("/data/bad.bin", "File too small")
        e = _read_events(path)[0]
        assert e["event"] == "parse_error"
        assert e["file"] == "/data/bad.bin"
        assert "File too small" in e["error"]

    def test_log_export_complete(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_export_complete("/out/dir", count=50, failures=2)
        e = _read_events(path)[0]
        assert e["event"] == "export_complete"
        assert e["tiles_exported"] == 50
        assert e["failures"] == 2

    def test_log_ocr_complete(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_ocr_complete(tile_count=30, hit_count=5)
        e = _read_events(path)[0]
        assert e["event"] == "ocr_complete"
        assert e["tiles_with_text"] == 30
        assert e["ioc_hits"] == 5

    def test_log_reconstruction_complete(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_reconstruction_complete(screen_count=8, output_dir="/out")
        e = _read_events(path)[0]
        assert e["event"] == "reconstruction_complete"
        assert e["screen_count"] == 8

    def test_log_report_generated(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_report_generated("/out/report.html", "/out/report.json")
        e = _read_events(path)[0]
        assert e["event"] == "report_generated"
        assert e["html_path"] == "/out/report.html"

    def test_log_exception(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_exception("export", "RuntimeError: disk full")
        e = _read_events(path)[0]
        assert e["event"] == "exception"
        assert e["context"] == "export"

    def test_multiple_events_appended(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_app_start()
        log.log_files_loaded(["/data/a.bin"])
        log.log_parse_complete([], 0)
        events = _read_events(path)
        assert len(events) == 3
        assert [e["event"] for e in events] == [
            "app_start", "files_loaded", "parse_complete"
        ]

    def test_version_is_current(self, tmp_path):
        path = str(tmp_path / "audit.jsonl")
        log = AuditLog(path)
        log.log_app_start()
        e = _read_events(path)[0]
        assert e["tool_version"] == "0.18.0"
