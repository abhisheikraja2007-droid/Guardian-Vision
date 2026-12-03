from pathlib import Path
from typing import Any

from datasets.base_dataset import SpatialSample
from datasets.validation import get_image_size, validate_bboxes_xywh, validate_points


def _parse_jhu_annotation_file(
    gt_path: Path,
    width: int,
    height: int,
    is_yolo_labels: bool,
) -> tuple[list[list[float]], list[list[float]]]:
    points: list[list[float]] = []
    boxes: list[list[float]] = []
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            if is_yolo_labels and len(parts) >= 5:
                xc = float(parts[1]) * width
                yc = float(parts[2]) * height
                w = float(parts[3]) * width
                h = float(parts[4]) * height
                points.append([xc, yc])
                if w > 0 and h > 0:
                    boxes.append([xc - w / 2.0, yc - h / 2.0, w, h])
            elif len(parts) >= 2:
                x, y = float(parts[0]), float(parts[1])
                points.append([x, y])
                if len(parts) >= 4:
                    w, h = float(parts[2]), float(parts[3])
                    if w > 0 and h > 0:
                        boxes.append([x - w / 2.0, y - h / 2.0, w, h])
    return points, boxes


def parse_jhu_crowd(root_dir: str | Path, split: str = "train") -> dict[str, Any]:
    root = Path(root_dir)
    split_dir = root / split
    if not split_dir.exists() and split == "val" and (root / "valid").exists():
        split_dir = root / "valid"
    elif not split_dir.exists() and split == "valid" and (root / "val").exists():
        split_dir = root / "val"

    img_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
    gt_dir = split_dir / "gt"
    is_yolo_labels = labels_dir.exists()
    ann_dir = labels_dir if is_yolo_labels else gt_dir

    if not img_dir.exists():
        return {"samples": [], "malformed": [], "missing": [str(img_dir)], "status": "missing"}

    img_files = sorted(img_dir.glob("*.jpg"))
    ann_files = sorted(ann_dir.glob("*.txt")) if ann_dir.exists() else []
    ann_stems = {p.stem: p for p in ann_files}
    img_stems = {p.stem for p in img_files}

    samples: list[SpatialSample] = []
    malformed: list[dict[str, Any]] = []
    missing: list[str] = []
    corrupt_images: list[str] = []
    empty_annotations = 0
    seen_ids: set[str] = set()
    duplicate_samples = 0

    for img_path in img_files:
        gt_path = ann_stems.get(img_path.stem)
        if gt_path is None or not gt_path.exists():
            missing.append(str(img_path))
            continue

        try:
            width, height = get_image_size(img_path)
        except Exception as exc:
            corrupt_images.append(f"{img_path}: {exc}")
            continue

        raw_pts, raw_boxes = _parse_jhu_annotation_file(gt_path, width, height, is_yolo_labels)
        if len(raw_pts) == 0:
            empty_annotations += 1

        valid_pts, bad_pts = validate_points(raw_pts, width, height)
        valid_boxes, bad_boxes = validate_bboxes_xywh(raw_boxes, width, height) if raw_boxes else ([], [])

        if bad_pts or bad_boxes:
            malformed.append({"image": str(img_path), "bad_points": bad_pts, "bad_boxes": bad_boxes})

        sample_id = f"jhu_{split}_{img_path.stem}"
        if sample_id in seen_ids:
            duplicate_samples += 1
        seen_ids.add(sample_id)

        samples.append(
            SpatialSample(
                dataset="jhu_crowd",
                image_path=str(img_path),
                image_id=sample_id,
                width=width,
                height=height,
                points=valid_pts,
                boxes=valid_boxes,
                scale_supervision_available=len(valid_boxes) > 0,
                metadata={
                    "split": split,
                    "annotation_path": str(gt_path),
                    "original_point_count": len(raw_pts),
                    "format": "yolo_normalized" if is_yolo_labels else "pixel_txt",
                },
            )
        )

    unmatched_annotations = [str(p) for stem, p in ann_stems.items() if stem not in img_stems]
    return {
        "samples": samples,
        "malformed": malformed,
        "missing": missing,
        "status": "ok",
        "stats": {
            "total_images": len(img_files),
            "total_annotation_files": len(ann_files),
            "matched_pairs": len(samples),
            "unmatched_images": len(missing),
            "unmatched_annotations": len(unmatched_annotations),
            "corrupt_images": len(corrupt_images),
            "malformed_annotations": len(malformed),
            "empty_annotations": empty_annotations,
            "duplicate_samples": duplicate_samples,
        },
    }
