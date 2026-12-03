from typing import Any, Optional

import numpy as np


def compute_scale_targets_from_boxes(
    boxes_xywh: list[list[float]],
    calibration_const: float = 0.19,
    min_box_size_px: float = 2.0,
    mode: str = "width",
) -> tuple[np.ndarray, np.ndarray]:
    if not boxes_xywh:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=bool)

    scales = np.zeros((len(boxes_xywh),), dtype=np.float32)
    valid_mask = np.zeros((len(boxes_xywh),), dtype=bool)

    for idx, box in enumerate(boxes_xywh):
        if len(box) < 4:
            continue
        denom = float(box[2]) if mode == "width" else float(box[3])
        if denom >= min_box_size_px:
            scales[idx] = float(calibration_const) / denom
            valid_mask[idx] = True

    return scales, valid_mask


def validate_perspective_alignment(
    perspective_map: Optional[np.ndarray],
    image_height: int,
    image_width: int,
) -> dict[str, Any]:
    if perspective_map is None:
        return {"available": False, "aligned": False, "reason": "missing perspective_map"}

    if perspective_map.ndim not in (2, 3):
        return {"available": True, "aligned": False, "reason": f"unexpected ndim={perspective_map.ndim}"}

    h, w = perspective_map.shape[:2]
    aligned = (h == image_height) and (w == image_width)
    return {
        "available": True,
        "aligned": aligned,
        "shape": list(perspective_map.shape),
        "expected": [image_height, image_width],
    }
