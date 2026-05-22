"""
Typed data containers for the OCR layer.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class TextFragment:
    """One recognised text span from one tile.

    ``bounding_rect`` is (x, y, w, h) in pixels within the *preprocessed*
    (upscaled) image the backend was given.
    """
    text: str
    confidence: float
    bounding_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
    tile_index: int = -1
    source_file: str = ""
    backend_name: str = ""


@dataclass
class ForensicIndicator:
    """A forensically interesting pattern found in OCR text.

    ``category`` is one of: ipv4, ipv6, url, domain, win_path, unc_path,
    email, credential_keyword, registry_path, base64_blob, attack_tool.
    """
    category: str
    value: str
    tile_index: int = -1
    source_file: str = ""
