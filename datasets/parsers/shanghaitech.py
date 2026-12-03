from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from datasets.base_dataset import SpatialSample
from datasets.validation import get_image_size, validate_points


def _extract_points_from_mat(mat_path: Path) -> list[list[float]]:
    mat = loadmat(str(mat_path))
    if "image_info" in mat:
        info = mat["image_info"]
        pts = info[0, 0][0, 0][0]
        return np.asarray(pts, dtype=np.float32).tolist()
    if "annPoints" in mat:
        return np.asarray(mat["annPoints"], dtype=np.float32).tolist()
    raise KeyError(f"Unsupported .mat structure in {mat_path}: keys={list(mat.keys())}")


def parse_shanghaitech(
    root_dir: str | Path,
    part: str = "part_A",
    split: str = "train_data",
) -> dict[str, Any]:
    root = Path(root_dir)
    part_dir = root / part / split
    if not part_dir.exists() and (root / "ShanghaiTech" / part / split).exists():
        part_dir = root / "ShanghaiTech" / part / split
    img_dir = part_dir / "images"
    gt_dir = part_dir / "ground-truth"
    if not gt_dir.exists():
        gt_dir = part_dir / "ground_truth"

    if not img_dir.exists():
        return {"samples": [], "malformed": [], "missing": [str(img_dir)], "status": "missing"}

    samples: list[SpatialSample] = []
    malformed_reports: list[dict[str, Any]] = []
    missing_annotations: list[str] = []

    for img_path in sorted(img_dir.glob("*.jpg")):
        gt_name = f"GT_{img_path.stem}.mat"
        gt_path = gt_dir / gt_name
        if not gt_path.exists():
            missing_annotations.append(str(img_path))
            continue

        width, height = get_image_size(img_path)
        raw_points = _extract_points_from_mat(gt_path)
        valid_pts, bad_pts = validate_points(raw_points, width, height)
        if bad_pts:
            malformed_reports.append({"image": str(img_path), "malformed_points": bad_pts})

        samples.append(
            SpatialSample(
                dataset=f"shanghaitech_{part}",
                image_path=str(img_path),
                image_id=f"{part}_{split}_{img_path.stem}",
                width=width,
                height=height,
                points=valid_pts,
                boxes=[],
                scale_supervision_available=False,
                metadata={
                    "part": part,
                    "split": split,
                    "original_point_count": len(raw_points),
                    "valid_point_count": len(valid_pts),
                },
            )
        )

    return {
        "samples": samples,
        "malformed": malformed_reports,
        "missing": missing_annotations,
        "status": "ok",
    }
