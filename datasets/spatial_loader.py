from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.base_dataset import SpatialSample
from datasets.density_map import generate_density_map
from datasets.perspective import compute_scale_targets_from_boxes
from datasets.transforms import image_to_tensor


class SpatialCrowdDataset(Dataset):
    def __init__(
        self,
        samples: list[SpatialSample],
        density_method: str = "adaptive",
        downsample_factor: int = 1,
        calibration_const: float = 0.19,
    ) -> None:
        self.samples = samples
        self.density_method = density_method
        self.downsample_factor = downsample_factor
        self.calibration_const = calibration_const

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        with Image.open(sample.image_path) as img:
            img_rgb = np.asarray(img.convert("RGB"))

        h, w = img_rgb.shape[:2]
        image_tensor = image_to_tensor(img_rgb)

        density = generate_density_map(
            height=h,
            width=w,
            points=sample.points,
            method=self.density_method,
            downsample_factor=self.downsample_factor,
            roi_mask=sample.roi_mask,
        )
        density_tensor = torch.from_numpy(density).unsqueeze(0)

        scales, scale_mask = compute_scale_targets_from_boxes(
            sample.boxes,
            calibration_const=self.calibration_const,
        )

        return {
            "image": image_tensor,
            "density_map": density_tensor,
            "points": sample.points,
            "boxes": sample.boxes,
            "scale_targets": torch.from_numpy(scales),
            "scale_mask": torch.from_numpy(scale_mask),
            "scale_supervision_available": sample.scale_supervision_available,
            "image_id": sample.image_id,
            "dataset": sample.dataset,
            "width": w,
            "height": h,
            "metadata": sample.metadata,
        }


def spatial_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) == 1:
        item = batch[0]
        return {
            "image": item["image"].unsqueeze(0),
            "density_map": item["density_map"].unsqueeze(0),
            "points": [item["points"]],
            "boxes": [item["boxes"]],
            "scale_targets": [item["scale_targets"]],
            "scale_mask": [item["scale_mask"]],
            "scale_supervision_available": [item["scale_supervision_available"]],
            "image_id": [item["image_id"]],
            "dataset": [item["dataset"]],
            "width": [item["width"]],
            "height": [item["height"]],
            "metadata": [item["metadata"]],
        }
    return {
        "image": [b["image"] for b in batch],
        "density_map": [b["density_map"] for b in batch],
        "points": [b["points"] for b in batch],
        "boxes": [b["boxes"] for b in batch],
        "scale_targets": [b["scale_targets"] for b in batch],
        "scale_mask": [b["scale_mask"] for b in batch],
        "scale_supervision_available": [b["scale_supervision_available"] for b in batch],
        "image_id": [b["image_id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
        "width": [b["width"] for b in batch],
        "height": [b["height"] for b in batch],
        "metadata": [b["metadata"] for b in batch],
    }
