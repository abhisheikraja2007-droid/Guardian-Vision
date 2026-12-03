from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from datasets.base_dataset import SpatialSample
from datasets.validation import get_image_size, validate_points


def _load_worldexpo_points(mat_path: Path) -> list[list[float]]:
    mat = loadmat(str(mat_path))
    for key in ("point_position", "annPoints", "points"):
        if key in mat:
            arr = np.asarray(mat[key], dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, :2].tolist()
    raise KeyError(f"Unsupported WorldExpo .mat keys in {mat_path}: {list(mat.keys())}")


def parse_worldexpo(root_dir: str | Path, split: str = "train") -> dict[str, Any]:
    root = Path(root_dir)
    if not root.exists():
        return {"samples": [], "malformed": [], "missing": [str(root)], "status": "missing"}

    samples: list[SpatialSample] = []
    malformed_reports: list[dict[str, Any]] = []
    missing: list[str] = []

    img_files = sorted(root.rglob("*.jpg")) + sorted(root.rglob("*.png"))
    for img_path in img_files:
        if split.lower() not in str(img_path).lower():
            continue
        mat_path = img_path.with_suffix(".mat")
        if not mat_path.exists():
            missing.append(str(img_path))
            continue

        width, height = get_image_size(img_path)
        raw_points = _load_worldexpo_points(mat_path)
        valid_pts, bad_pts = validate_points(raw_points, width, height)
        if bad_pts:
            malformed_reports.append({"image": str(img_path), "malformed_points": bad_pts})

        samples.append(
            SpatialSample(
                dataset="worldexpo10",
                image_path=str(img_path),
                image_id=f"worldexpo_{split}_{img_path.parent.name}_{img_path.stem}",
                width=width,
                height=height,
                points=valid_pts,
                boxes=[],
                scale_supervision_available=False,
                metadata={
                    "split": split,
                    "camera_id": img_path.parent.name,
                    "original_point_count": len(raw_points),
                },
            )
        )

    return {"samples": samples, "malformed": malformed_reports, "missing": missing, "status": "ok"}
