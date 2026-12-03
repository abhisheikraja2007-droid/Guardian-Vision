from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree


def generate_density_map(
    height: int,
    width: int,
    points: list[list[float]],
    method: str = "adaptive",
    fixed_sigma: float = 15.0,
    adaptive_beta: float = 0.3,
    k_neighbors: int = 3,
    min_sigma: float = 1.0,
    max_sigma: float = 50.0,
    downsample_factor: int = 1,
    roi_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    out_h = max(1, height // downsample_factor)
    out_w = max(1, width // downsample_factor)
    density = np.zeros((out_h, out_w), dtype=np.float32)

    if not points:
        return density

    pts = np.asarray(points, dtype=np.float32)[:, :2]
    scaled_pts = pts / float(downsample_factor)

    if method == "fixed" or len(pts) < 2:
        sigma = fixed_sigma / float(downsample_factor)
        for x, y in scaled_pts:
            ix = int(np.clip(round(x), 0, out_w - 1))
            iy = int(np.clip(round(y), 0, out_h - 1))
            density[iy, ix] += 1.0
        density = gaussian_filter(density, sigma=sigma, mode="constant")
    else:
        tree = KDTree(scaled_pts)
        k = min(k_neighbors + 1, len(scaled_pts))
        dists, _ = tree.query(scaled_pts, k=k)
        for idx, (x, y) in enumerate(scaled_pts):
            ix = int(np.clip(round(x), 0, out_w - 1))
            iy = int(np.clip(round(y), 0, out_h - 1))
            mean_dist = float(np.mean(dists[idx, 1:])) if k > 1 else fixed_sigma
            sigma = float(np.clip(adaptive_beta * mean_dist, min_sigma, max_sigma))
            rad = int(np.ceil(3.0 * sigma))
            y0, y1 = max(0, iy - rad), min(out_h, iy + rad + 1)
            x0, x1 = max(0, ix - rad), min(out_w, ix + rad + 1)
            yy, xx = np.ogrid[y0 - iy : y1 - iy, x0 - ix : x1 - ix]
            kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma)).astype(np.float32)
            s = float(kernel.sum())
            if s > 0:
                kernel /= s
            density[y0:y1, x0:x1] += kernel

    if roi_mask is not None:
        if roi_mask.shape != density.shape:
            raise ValueError(f"ROI mask shape {roi_mask.shape} != density map shape {density.shape}")
        density = density * roi_mask.astype(np.float32)

    return density
