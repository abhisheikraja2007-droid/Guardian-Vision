import json
from pathlib import Path
from typing import Any

from datasets.base_dataset import SpatialSample
from datasets.validation import get_image_size, validate_points


def parse_nwpu(root_dir: str | Path, split: str = "train") -> dict[str, Any]:
    root = Path(root_dir)
    img_dir = root / "images"
    js_dir = root / "jsons"

    if not img_dir.exists():
        return {"samples": [], "malformed": [], "missing": [str(img_dir)], "status": "missing"}

    samples: list[SpatialSample] = []
    malformed: list[dict[str, Any]] = []
    missing: list[str] = []

    for img_path in sorted(img_dir.glob("*.jpg")):
        js_path = js_dir / f"{img_path.stem}.json"
        if not js_path.exists():
            missing.append(str(img_path))
            continue

        with open(js_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        width, height = get_image_size(img_path)
        raw_pts = data.get("points", [])
        valid_pts, bad_pts = validate_points(raw_pts, width, height)
        if bad_pts:
            malformed.append({"image": str(img_path), "malformed_points": bad_pts})

        samples.append(
            SpatialSample(
                dataset="nwpu_crowd",
                image_path=str(img_path),
                image_id=f"nwpu_{split}_{img_path.stem}",
                width=width,
                height=height,
                points=valid_pts,
                boxes=[],
                scale_supervision_available=False,
                metadata={"split": split, "original_point_count": len(raw_pts)},
            )
        )

    return {"samples": samples, "malformed": malformed, "missing": missing, "status": "ok"}
