from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SpatialCrowdDataset(Dataset):
    """Cached Stage 1 spatial crowd dataset with scale-consistent augmentations."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        crop_size: int = 512,
        train: bool = True,
        scale_range: tuple[float, float] = (0.8, 1.2),
        seed: int = 42,
    ) -> None:
        self.records = records
        self.crop_size = crop_size
        self.train = train
        self.scale_range = scale_range
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _load_item(self, rec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        img_path = PROJECT_ROOT / rec["image_path"]
        cache_path = PROJECT_ROOT / rec["cache_path"]
        with Image.open(img_path) as im:
            img = np.asarray(im.convert("RGB"), dtype=np.uint8)
        with np.load(cache_path, allow_pickle=False) as d:
            dmap = d["density_map"].astype(np.float32)
            smap = d["scale_map"].astype(np.float32) if "scale_map" in d else None
            smask = d["scale_valid_mask"].astype(np.uint8) if "scale_valid_mask" in d else None
        return img, dmap, smap, smask

    def _resize_all(
        self,
        img: np.ndarray,
        dmap: np.ndarray,
        smap: np.ndarray | None,
        smask: np.ndarray | None,
        new_h: int,
        new_w: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        old_h, old_w = dmap.shape
        img_r = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        orig_mass = float(dmap.sum())
        dmap_r = cv2.resize(dmap, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        new_mass = float(dmap_r.sum())
        if new_mass > 1e-8 and orig_mass > 0.0:
            dmap_r = dmap_r * (orig_mass / new_mass)
        smap_r, smask_r = None, None
        if smap is not None and smask is not None:
            s_factor = float(new_w) / float(old_w)
            smap_r = cv2.resize(smap, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            smask_r = cv2.resize(smask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            valid = smask_r > 0
            smap_r[valid] = smap_r[valid] / max(s_factor, 1e-6)
        return img_r, dmap_r, smap_r, smask_r

    def _pad_if_needed(
        self,
        img: np.ndarray,
        dmap: np.ndarray,
        smap: np.ndarray | None,
        smask: np.ndarray | None,
        min_h: int,
        min_w: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        h, w = dmap.shape
        pad_h = max(0, min_h - h)
        pad_w = max(0, min_w - w)
        if pad_h == 0 and pad_w == 0:
            return img, dmap, smap, smask
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
        dmap = np.pad(dmap, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
        if smap is not None and smask is not None:
            smap = np.pad(smap, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
            smask = np.pad(smask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        return img, dmap, smap, smask

    def _photometric(self, img: np.ndarray) -> np.ndarray:
        out = img.astype(np.float32) / 255.0
        b = float(self.rng.uniform(0.85, 1.15))
        c = float(self.rng.uniform(0.85, 1.15))
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = np.clip((out - mean) * c + mean * b, 0.0, 1.0)
        if self.rng.random() < 0.15:
            gray = 0.299 * out[..., 0] + 0.587 * out[..., 1] + 0.114 * out[..., 2]
            out = np.stack([gray, gray, gray], axis=-1)
        return (out * 255.0).astype(np.uint8)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img, dmap, smap, smask = self._load_item(rec)
        orig_h, orig_w = dmap.shape

        if self.train:
            s = float(self.rng.uniform(self.scale_range[0], self.scale_range[1]))
            new_h, new_w = max(16, int(round(orig_h * s))), max(16, int(round(orig_w * s)))
            img, dmap, smap, smask = self._resize_all(img, dmap, smap, smask, new_h, new_w)
            img, dmap, smap, smask = self._pad_if_needed(img, dmap, smap, smask, self.crop_size, self.crop_size)
            ch, cw = dmap.shape
            y0 = int(self.rng.integers(0, ch - self.crop_size + 1))
            x0 = int(self.rng.integers(0, cw - self.crop_size + 1))
            y1, x1 = y0 + self.crop_size, x0 + self.crop_size
            img = img[y0:y1, x0:x1]
            dmap = dmap[y0:y1, x0:x1]
            if smap is not None and smask is not None:
                smap = smap[y0:y1, x0:x1]
                smask = smask[y0:y1, x0:x1]

            if self.rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                dmap = np.ascontiguousarray(dmap[:, ::-1])
                if smap is not None and smask is not None:
                    smap = np.ascontiguousarray(smap[:, ::-1])
                    smask = np.ascontiguousarray(smask[:, ::-1])
            img = self._photometric(img)
        else:
            img, dmap, smap, smask = self._resize_all(img, dmap, smap, smask, self.crop_size, self.crop_size)

        img_t = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_t = (img_t - mean) / std
        dmap_t = torch.from_numpy(dmap.astype(np.float32)).unsqueeze(0).contiguous()
        smap_t = torch.from_numpy(smap.astype(np.float32)).unsqueeze(0).contiguous() if smap is not None else None
        smask_t = torch.from_numpy(smask.astype(np.uint8)).unsqueeze(0).contiguous() if smask is not None else None

        return {
            "image": img_t,
            "density_map": dmap_t,
            "gt_scale_map": smap_t,
            "scale_valid_mask": smask_t,
            "sample_id": rec["sample_id"],
            "dataset": rec["dataset"],
            "original_size": (orig_w, orig_h),
        }


def cached_spatial_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "density_map": torch.stack([b["density_map"] for b in batch], dim=0),
        "gt_scale_map": [b["gt_scale_map"] for b in batch],
        "scale_valid_mask": [b["scale_valid_mask"] for b in batch],
        "sample_id": [b["sample_id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
        "original_size": [b["original_size"] for b in batch],
    }
