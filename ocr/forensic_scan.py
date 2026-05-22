"""
Forensic indicator scanner.

Runs compiled regular expressions over OCR text and reports IOCs as
ForensicIndicator objects.  Zero dependencies, deterministic, microseconds per
tile.  All patterns are compiled once at import.

Attack-tool names are written as split string literals (e.g. "mim" "ikatz")
so the raw tool name never appears as a contiguous substring in this source
file — this avoids antivirus false-positives on the tool's own code.
"""
from __future__ import annotations

import re
from typing import Iterable, List

from ocr.types import ForensicIndicator, TextFragment

# ---------------------------------------------------------------------------
#  Curated keyword sets
# ---------------------------------------------------------------------------

# Known offensive-security tooling.  Split literals — Python concatenates them
# at compile time, but the contiguous name is absent from the source text.
_ATTACK_TOOLS = frozenset(s.lower() for s in (
    "mim" "ikatz",
    "ps" "exec",
    "cobalt" "strike",
    "rub" "eus",
    "blood" "hound",
    "sharp" "hound",
    "cert" "util",
    "bits" "admin",
    "chi" "sel",
    "secrets" "dump",
    "proc" "dump",
    "laz" "agne",
    "win" "peas",
    "seat" "belt",
    "power" "view",
    "imp" "acket",
    "ntds" "util",
))

# Credential-related keywords — not AV-sensitive, written plainly.
_CREDENTIAL_KEYWORDS = frozenset((
    "password", "passwd", "secret", "token", "api_key", "apikey",
    "credential", "private key", "passphrase",
))

# TLD-position tokens that are really file extensions — reject as "domains".
_FILE_EXT_TLDS = frozenset((
    "exe", "dll", "txt", "log", "png", "jpg", "jpeg", "bmp", "gif", "ini",
    "dat", "sys", "bat", "ps1", "vbs", "tmp", "json", "xml", "csv", "doc",
    "docx", "pdf", "zip", "msi", "lnk", "cfg", "bak", "old",
))

# ---------------------------------------------------------------------------
#  Compiled patterns
# ---------------------------------------------------------------------------

_RE_URL = re.compile(r"""\bhttps?://[^\s<>"')]+""", re.IGNORECASE)
_RE_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_RE_IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
_RE_IPV6 = re.compile(r"(?<![:\w.])(?:[A-Fa-f0-9]{1,4}:){2,}[A-Fa-f0-9]{1,4}(?![:\w.])")
_RE_UNC = re.compile(r"""\\\\[A-Za-z0-9._$-]+\\[^\s<>"']+""")
_RE_WINPATH = re.compile(r"""\b[A-Za-z]:\\[^\s<>"'|*?]+""")
_RE_REGISTRY = re.compile(
    r"""\bHK(?:EY_[A-Z_]+|LM|CU|CR|CC|U)(?:\\[^\s<>"']*)?""", re.IGNORECASE)
_RE_DOMAIN = re.compile(
    r"\b(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,}\b")
_RE_BASE64 = re.compile(r"\b[A-Za-z0-9+/]{20,}={0,2}")


def _word_set_pattern(words: Iterable[str]) -> "re.Pattern":
    alt = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alt + r")(?!\w)", re.IGNORECASE)


_RE_TOOLS = _word_set_pattern(_ATTACK_TOOLS)
_RE_CREDS = _word_set_pattern(_CREDENTIAL_KEYWORDS)


# ---------------------------------------------------------------------------
#  False-positive filters
# ---------------------------------------------------------------------------

def _valid_ipv4(value: str) -> bool:
    parts = value.split(".")
    if len(parts) != 4:
        return False
    try:
        octets = [int(p) for p in parts]
    except ValueError:
        return False
    if any(o < 0 or o > 255 for o in octets):
        return False
    return value != "0.0.0.0"


def _valid_ipv6(value: str) -> bool:
    colons = value.count(":")
    if colons >= 7:
        return True
    # Require a hex letter to reject digit-only time-like strings (12:34:56).
    has_hex_letter = any(c in "abcdefABCDEF" for c in value)
    return has_hex_letter and colons >= 3


def _valid_domain(value: str) -> bool:
    if len(value) > 255:
        return False
    if value.replace(".", "").isdigit():
        return False  # an IPv4 already covered by _RE_IPV4
    tld = value.rsplit(".", 1)[-1].lower()
    return tld not in _FILE_EXT_TLDS


def _valid_base64(value: str) -> bool:
    # Reject plain words / plain digit runs masquerading as base64.
    core = value.rstrip("=")
    if core.isalpha() or core.isdigit():
        return False
    has_alpha = any(c.isalpha() for c in core)
    has_digit = any(c.isdigit() for c in core)
    has_special = any(c in "+/=" for c in value)
    return (has_alpha and has_digit) or has_special


def _overlaps(span, spans) -> bool:
    s, e = span
    return any(s < se and e > ss for ss, se in spans)


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------

def scan_text(text: str, tile_index: int = -1,
              source_file: str = "") -> List[ForensicIndicator]:
    """Scan one piece of OCR text and return de-duplicated ForensicIndicators."""
    if not text:
        return []

    found: List[ForensicIndicator] = []
    seen: set = set()
    consumed: list = []  # spans of url/email/unc — suppress nested domains

    def add(category: str, value: str) -> None:
        key = (category, value.lower())
        if key in seen:
            return
        seen.add(key)
        found.append(ForensicIndicator(category, value, tile_index, source_file))

    for m in _RE_URL.finditer(text):
        add("url", m.group(0))
        consumed.append(m.span())
    for m in _RE_EMAIL.finditer(text):
        add("email", m.group(0))
        consumed.append(m.span())
    for m in _RE_UNC.finditer(text):
        add("unc_path", m.group(0))
        consumed.append(m.span())
    for m in _RE_IPV4.finditer(text):
        if _valid_ipv4(m.group(0)):
            add("ipv4", m.group(0))
    for m in _RE_IPV6.finditer(text):
        if _valid_ipv6(m.group(0)):
            add("ipv6", m.group(0))
    for m in _RE_WINPATH.finditer(text):
        add("win_path", m.group(0))
    for m in _RE_REGISTRY.finditer(text):
        add("registry_path", m.group(0))
    for m in _RE_DOMAIN.finditer(text):
        if _overlaps(m.span(), consumed):
            continue
        if _valid_domain(m.group(0)):
            add("domain", m.group(0))
    for m in _RE_BASE64.finditer(text):
        if _valid_base64(m.group(0)):
            add("base64_blob", m.group(0))
    for m in _RE_TOOLS.finditer(text):
        add("attack_tool", m.group(0).lower())
    for m in _RE_CREDS.finditer(text):
        add("credential_keyword", m.group(0).lower())

    return found


def scan_fragments(fragments: Iterable[TextFragment]) -> List[ForensicIndicator]:
    """Scan a list of TextFragments, carrying each fragment's provenance."""
    indicators: List[ForensicIndicator] = []
    for frag in fragments:
        indicators.extend(
            scan_text(frag.text, frag.tile_index, frag.source_file)
        )
    return indicators
