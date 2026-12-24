"""Handcrafted feature extraction: Local Binary Patterns (LBP) + RGB colour histograms."""

from concurrent.futures import ProcessPoolExecutor
import os

import numpy as np
from skimage.feature import local_binary_pattern
from tqdm import tqdm


def _extract_single(img: np.ndarray) -> np.ndarray:
    """Extract L1-normalized multi-scale LBP and RGB colour histogram for one 96x96x3 patch."""
    # Grayscale luminance for LBP
    gray = (
        0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    ).astype(np.uint8)

    # LBP (P=8, R=1, uniform) -> 10 bins
    lbp1 = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist_lbp1, _ = np.histogram(lbp1.ravel(), bins=10, range=(0, 10))
    hist_lbp1 = hist_lbp1.astype(np.float32)
    hist_lbp1 /= hist_lbp1.sum() + 1e-8

    # LBP (P=16, R=2, uniform) -> 18 bins
    lbp2 = local_binary_pattern(gray, P=16, R=2, method="uniform")
    hist_lbp2, _ = np.histogram(lbp2.ravel(), bins=18, range=(0, 18))
    hist_lbp2 = hist_lbp2.astype(np.float32)
    hist_lbp2 /= hist_lbp2.sum() + 1e-8

    # RGB colour histograms (16 bins per channel -> 48 features)
    colour_hists = []
    for c in range(3):
        h, _ = np.histogram(img[:, :, c].ravel(), bins=16, range=(0, 256))
        h = h.astype(np.float32)
        h /= h.sum() + 1e-8
        colour_hists.append(h)

    return np.concatenate([hist_lbp1, hist_lbp2, *colour_hists], axis=0)


def _extract_chunk(imgs: np.ndarray) -> np.ndarray:
    return np.vstack([_extract_single(img) for img in imgs])


def extract_features_batch(
    images: np.ndarray, desc: str = "Extracting LBP + Colour Hist", n_workers: int | None = None
) -> np.ndarray:
    """Extract 76-dim LBP + RGB colour histogram features for a batch of images."""
    if n_workers is None:
        n_workers = max(1, min(8, (os.cpu_count() or 2) - 1))

    n = len(images)
    chunk_size = 500
    chunks = [images[i : i + chunk_size] for i in range(0, n, chunk_size)]

    if n_workers == 1 or len(chunks) == 1:
        parts = [_extract_chunk(c) for c in tqdm(chunks, desc=desc)]
        return np.vstack(parts)

    parts = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in tqdm(ex.map(_extract_chunk, chunks), total=len(chunks), desc=desc):
            parts.append(res)
    return np.vstack(parts)
