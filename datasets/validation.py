from pathlib import Path
from typing import Any


def validate_points(
    points: list[list[float]],
    width: int,
    height: int,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    valid: list[list[float]] = []
    malformed: list[dict[str, Any]] = []
    for idx, pt in enumerate(points):
        if len(pt) < 2:
            malformed.append({"index": idx, "point": pt, "reason": "fewer than 2 coordinates"})
            continue
        x, y = float(pt[0]), float(pt[1])
        if not (0.0 <= x < width and 0.0 <= y < height):
            malformed.append({"index": idx, "point": [x, y], "reason": f"out of bounds ({width}x{height})"})
            continue
        valid.append([x, y])
    return valid, malformed


def validate_bboxes_xywh(
    boxes: list[list[float]],
    width: int,
    height: int,
) -> tuple[list[list[float]], list[dict[str, Any]]]:
    valid: list[list[float]] = []
    malformed: list[dict[str, Any]] = []
    for idx, box in enumerate(boxes):
        if len(box) < 4:
            malformed.append({"index": idx, "box": box, "reason": "fewer than 4 values"})
            continue
        x, y, w, h = map(float, box[:4])
        if w <= 0 or h <= 0:
            malformed.append({"index": idx, "box": [x, y, w, h], "reason": "non-positive width or height"})
            continue
        if x < 0 or y < 0 or x + w > width or y + h > height:
            malformed.append({"index": idx, "box": [x, y, w, h], "reason": f"out of bounds ({width}x{height})"})
            continue
        valid.append([x, y, w, h])
    return valid, malformed


def get_image_size(image_path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(image_path) as img:
        return img.size  # (width, height)
