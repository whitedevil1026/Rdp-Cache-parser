"""
Tile clustering by color histogram similarity.
Groups tiles that likely belong to the same screen region
before spatial reconstruction, reducing the search space dramatically.
"""
import numpy as np
from models.tile import Tile


def compute_color_histogram(tile: Tile, bins: int = 8) -> np.ndarray:
    """
    Compute a compact color histogram for a tile.
    Quantizes RGB to bins^3 buckets and returns normalized histogram.
    """
    data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
        tile.height, tile.width, 4
    )[:, :, :3]  # RGB only

    # Quantize each channel to [0, bins-1]
    quantized = (data.astype(np.float32) * (bins / 256.0)).astype(np.int32)
    quantized = np.clip(quantized, 0, bins - 1)

    # Flatten to single index: r*bins^2 + g*bins + b
    flat = quantized[:, :, 0] * (bins * bins) + quantized[:, :, 1] * bins + quantized[:, :, 2]
    hist = np.bincount(flat.ravel(), minlength=bins ** 3).astype(np.float32)

    # Normalize
    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def cluster_tiles_by_color(tiles: list[Tile], n_clusters: int = 16,
                           progress_callback=None) -> dict[int, list[int]]:
    """
    Cluster tiles into groups by color histogram similarity using k-means.

    Returns: dict of cluster_id -> list of tile indices
    """
    n = len(tiles)
    if n == 0:
        return {}

    # Compute histograms
    hists = np.zeros((n, 512), dtype=np.float32)  # 8^3 = 512 bins
    for i, tile in enumerate(tiles):
        hists[i] = compute_color_histogram(tile, bins=8)
        if progress_callback and i % 1000 == 0:
            progress_callback(i, n, "Computing histograms")

    # Simple k-means clustering (no sklearn dependency)
    n_clusters = min(n_clusters, n)

    # Initialize centroids with k-means++ style
    centroids = np.zeros((n_clusters, 512), dtype=np.float32)
    centroids[0] = hists[np.random.randint(n)]

    for k in range(1, n_clusters):
        # Pick next centroid proportional to distance from nearest existing centroid
        dists = np.min([
            np.sum((hists - centroids[j]) ** 2, axis=1)
            for j in range(k)
        ], axis=0)
        total_dist = float(dists.sum())
        if total_dist <= 1e-12:
            # All histograms are identical — choose any remaining index at random
            # rather than letting np.random.choice fail with probabilities summing to 0.
            centroids[k] = hists[np.random.randint(n)]
        else:
            prob = dists / total_dist
            # Normalise to exactly 1.0 to avoid floating-point rounding errors
            prob = prob / prob.sum()
            centroids[k] = hists[np.random.choice(n, p=prob)]

    # Run k-means iterations
    labels = np.zeros(n, dtype=np.int32)
    for iteration in range(20):
        # Assign each tile to nearest centroid
        old_labels = labels.copy()
        for i in range(0, n, 2000):
            batch = hists[i:i+2000]
            # (batch_size, 1, 512) - (1, k, 512)
            diffs = batch[:, np.newaxis, :] - centroids[np.newaxis, :, :]
            dists = np.sum(diffs ** 2, axis=2)  # (batch_size, k)
            labels[i:i+len(batch)] = np.argmin(dists, axis=1)

        # Update centroids
        for k in range(n_clusters):
            mask = labels == k
            if mask.any():
                centroids[k] = hists[mask].mean(axis=0)

        # Check convergence
        if np.all(labels == old_labels):
            break

        if progress_callback:
            progress_callback(iteration, 20, "Clustering")

    # Build result
    clusters = {}
    for i in range(n):
        c = int(labels[i])
        if c not in clusters:
            clusters[c] = []
        clusters[c].append(i)

    return clusters


def compute_mean_color(tile: Tile) -> np.ndarray:
    """Compute mean RGB color of a tile as (3,) float array."""
    data = np.frombuffer(tile.pixel_data, dtype=np.uint8).reshape(
        tile.height, tile.width, 4
    )[:, :, :3].astype(np.float32)
    return data.mean(axis=(0, 1))
