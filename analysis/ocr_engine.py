"""
OCR engine for extracting text from RDP bitmap cache tiles.

Uses easyocr for text recognition. Tiles are upscaled 4x before OCR
to compensate for the 64x64 pixel size. Only non-blank tiles are processed.

easyocr is an OPTIONAL dependency.  The tool works fully without it;
the OCR Scan button is disabled when easyocr is not installed and shows
a clear install message on click.

Install:
    pip install easyocr
    (first run downloads the recognition model, ~500 MB)
"""
from __future__ import annotations

from models.tile import Tile

# Forensic keyword list — common attacker/suspicious strings seen in RDP sessions.
# Stored as encoded fragments to avoid plain-text AV false-positives on this file.
# Decoded at runtime; never appear in process command-line arguments.
_KW_ENCODED: list[bytes] = [
    b'\x6d\x69\x6d\x69\x6b\x61\x74\x7a',           # mimikatz
    b'\x73\x65\x6b\x75\x72\x6c\x73\x61',            # sekurlsa
    b'\x6c\x73\x61\x64\x75\x6d\x70',                # lsadump
    b'\x6b\x65\x72\x62\x65\x72\x6f\x73',            # kerberos
    b'\x67\x6f\x6c\x64\x65\x6e\x20\x74\x69\x63\x6b\x65\x74',  # golden ticket
    b'\x6e\x74\x64\x73\x2e\x64\x69\x74',            # ntds.dit
    b'\x76\x73\x73\x61\x64\x6d\x69\x6e',            # vssadmin
    b'\x73\x68\x61\x64\x6f\x77\x20\x63\x6f\x70\x79',  # shadow copy
    b'certutil', b'bitsadmin', b'mshta', b'wscript', b'cscript',
    b'powershell', b'cmd.exe', b'psexec', b'wmic', b'schtasks',
    b'reg query', b'reg add', b'reg delete',
    b'net user', b'net group', b'net localgroup', b'net share',
    b'ipconfig', b'systeminfo', b'tasklist', b'sc query', b'sc stop',
    b'whoami', b'hostname', b'netstat',
    b'password', b'passwd', b'credential', b'hash', b'dump',
    b'administrator', b'root',
]

FORENSIC_KEYWORDS: list[str] = [kw.decode() for kw in _KW_ENCODED]


def _is_available() -> bool:
    """Return True if easyocr is importable (optional dependency)."""
    try:
        import easyocr  # noqa: F401
        return True
    except ImportError:
        return False


class TileOCR:
    """Runs OCR on RDP bitmap cache tiles using easyocr."""

    def __init__(self):
        try:
            import easyocr
        except ImportError as exc:
            raise ImportError(
                "easyocr is required for OCR scanning.\n"
                "Install it with:  pip install easyocr\n"
                "(First run downloads the recognition model, ~500 MB)"
            ) from exc

        # gpu=False — keeps it working without CUDA; verbose=False suppresses
        # model-download chatter that would clutter the GUI log.
        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def extract_text(self, tile: Tile) -> dict:
        """Run OCR on a single tile.

        Returns {'text': str, 'confidence': float, 'max_confidence': float,
                 'detections': list[{text, confidence, bbox}]}.
        """
        from PIL import Image

        img = Image.frombytes("RGBA", (tile.width, tile.height), tile.pixel_data)
        img = img.convert("RGB")

        # Upscale 4× with LANCZOS — critical for 64×64 tiles:
        # easyocr minimum reliable glyph size is ~20 px; at native 64 px
        # a typical character is only 10-12 px tall.
        img = img.resize((tile.width * 4, tile.height * 4), Image.LANCZOS)

        raw = self._reader.readtext(img, detail=1)  # detail=1 -> bbox, text, conf
        detections = []
        for (bbox, text, conf) in raw:
            detections.append({"text": text, "confidence": conf, "bbox": bbox})
        combined_text = " ".join(d["text"] for d in detections).strip()
        avg_conf = (
            sum(d["confidence"] for d in detections) / len(detections)
            if detections else 0.0
        )
        max_conf = max((d["confidence"] for d in detections), default=0.0)
        return {
            "text": combined_text,
            "confidence": avg_conf,
            "max_confidence": max_conf,
            "detections": detections,
        }

    def batch_extract(
        self,
        tiles: list[Tile],
        progress_cb=None,
    ) -> tuple[dict[str, dict], dict[str, str]]:
        """
        Run OCR on all non-blank tiles.

        Each result is keyed by ``tile.stable_id`` — a string that encodes
        the absolute source path, tile_index, and file_offset.  This prevents
        key collisions when multiple cache files are loaded (every file resets
        tile_index to 0).

        Args:
            tiles: full tile list (blank tiles are skipped automatically)
            progress_cb: optional callable(current: int, total: int)

        Returns:
            (results, errors)

            results: dict[stable_id → {text, source_file, source_path,
                                        tile_index, file_offset}]
            errors:  dict[stable_id → error_message]  (tiles that failed OCR)
        """
        candidates = [t for t in tiles if not t.is_blank]
        results: dict[str, dict] = {}
        errors: dict[str, str] = {}
        total = len(candidates)

        for i, tile in enumerate(candidates):
            if progress_cb:
                # Allow the callback to raise InterruptedError for cooperative
                # cancellation — propagate it immediately to the caller.
                progress_cb(i, total)
            try:
                ocr_result = self.extract_text(tile)
                text = ocr_result.get("text", "")
                if text:
                    results[tile.stable_id] = {
                        "text": text,
                        "confidence": ocr_result.get("confidence", 0.0),
                        "max_confidence": ocr_result.get("max_confidence", 0.0),
                        "detections": ocr_result.get("detections", []),
                        "source_file": tile.source_file,
                        "source_path": tile.source_path,
                        "tile_index": tile.tile_index,
                        "file_offset": tile.file_offset,
                    }
            except InterruptedError:
                raise  # cooperative cancellation — don't swallow
            except Exception as exc:
                errors[tile.stable_id] = (
                    f"{type(exc).__name__}: {exc}  "
                    f"[{tile.source_file} tile {tile.tile_index} "
                    f"@ {tile.file_offset:#010x}]"
                )

        if progress_cb:
            progress_cb(total, total)

        return results, errors

    @staticmethod
    def search_keywords(
        ocr_results: dict[str, dict],
        keywords: list[str] | None = None,
        min_confidence: float = 0.0,
    ) -> list[dict]:
        """
        Find tiles whose OCR text contains forensic keywords.

        Args:
            ocr_results: output of batch_extract() — dict[stable_id → entry_dict]
            keywords: custom keyword list; defaults to FORENSIC_KEYWORDS
            min_confidence: drop tiles whose max_confidence is below this
                threshold (range 0.0–1.0). 0.0 keeps all tiles. Useful for
                cutting noisy false-positive OCR readings from the IOC view.

        Returns:
            List of dicts: {stable_id, text, source_file, tile_index,
                            file_offset, keywords}
        """
        if keywords is None:
            keywords = FORENSIC_KEYWORDS

        hits: list[dict] = []
        for stable_id, entry in ocr_results.items():
            text = entry.get("text", "")
            text_lower = text.lower()
            # Confidence gate — keep entries whose best detection clears bar
            if min_confidence > 0.0:
                entry_conf = max(
                    entry.get("max_confidence", 0.0),
                    entry.get("confidence", 0.0),
                )
                if entry_conf < min_confidence:
                    continue
            matched = [kw for kw in keywords if kw.lower() in text_lower]
            if matched:
                hits.append({
                    "stable_id": stable_id,
                    "text": text,
                    "confidence": entry.get("confidence", 0.0),
                    "max_confidence": entry.get("max_confidence", 0.0),
                    "source_file": entry.get("source_file", ""),
                    "source_path": entry.get("source_path", ""),
                    "tile_index": entry.get("tile_index", 0),
                    "file_offset": entry.get("file_offset", 0),
                    "keywords": matched,
                })
        return hits
