"""
Duplicate tile detection using average perceptual hashing.
Groups visually identical tiles so only one representative is kept.
"""
import numpy as np
from models.tile import Tile


def compute_tile_hash(tile: Tile, hash_size: int = 8) -> int:
    """
    Compute a perceptual hash for a tile.
    Downsamples to hash_size x hash_size, converts to grayscale,
    then produces a binary hash based on whether each pixel is
    above or below the mean.
    """
    w, h = tile.width, tile.height
    data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(h, w, 4)

    # Convert to grayscale: 0.299*R + 0.587*G + 0.114*B
    gray = (0.299 * data[:, :, 0] + 0.587 * data[:, :, 1] +
            0.114 * data[:, :, 2])

    # Downsample to hash_size x hash_size using block averaging
    bh = max(1, h // hash_size)
    bw = max(1, w // hash_size)
    small = np.zeros((hash_size, hash_size), dtype=np.float32)
    for r in range(hash_size):
        for c in range(hash_size):
            r0, r1 = r * bh, min((r + 1) * bh, h)
            c0, c1 = c * bw, min((c + 1) * bw, w)
            small[r, c] = np.mean(gray[r0:r1, c0:c1])

    # Binary hash: 1 if pixel > mean, 0 otherwise
    mean_val = np.mean(small)
    bits = (small > mean_val).flatten()

    # Convert to integer
    hash_val = 0
    for bit in bits:
        hash_val = (hash_val << 1) | int(bit)
    return hash_val


def find_duplicates(tiles: list[Tile],
                    progress_callback=None) -> dict[int, list[int]]:
    """
    Find groups of visually duplicate tiles.

    Returns: dict mapping representative_index -> [duplicate_indices]
             Only groups with 2+ tiles are included.
    """
    hash_to_indices: dict[int, list[int]] = {}

    for i, tile in enumerate(tiles):
        h = compute_tile_hash(tile)
        if h not in hash_to_indices:
            hash_to_indices[h] = []
        hash_to_indices[h].append(i)
        if progress_callback and i % 500 == 0:
            progress_callback(i, len(tiles))

    # Return only groups with duplicates
    groups = {}
    for indices in hash_to_indices.values():
        if len(indices) > 1:
            groups[indices[0]] = indices[1:]

    return groups


def get_unique_indices(tiles: list[Tile],
                       progress_callback=None) -> list[int]:
    """
    Return indices of unique tiles (one per duplicate group).
    """
    hash_seen: dict[int, int] = {}
    unique = []

    for i, tile in enumerate(tiles):
        h = compute_tile_hash(tile)
        if h not in hash_seen:
            hash_seen[h] = i
            unique.append(i)
        if progress_callback and i % 500 == 0:
            progress_callback(i, len(tiles))

    return unique
