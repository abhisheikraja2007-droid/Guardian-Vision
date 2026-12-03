from collections import OrderedDict, defaultdict
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.base_dataset import VideoSample
from datasets.transforms import image_to_tensor


class VideoCrowdDataset(Dataset):
    def __init__(
        self,
        samples: list[VideoSample],
        clip_length: int = 8,
        temporal_stride: int = 1,
        max_frame_cache: int = 64,
    ) -> None:
        self.clip_length = clip_length
        self.temporal_stride = temporal_stride
        self.max_frame_cache = max_frame_cache
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()

        grouped: dict[tuple[str, str, str], list[VideoSample]] = defaultdict(list)
        for s in samples:
            grouped[(s.dataset, s.sequence_id, s.camera_id)].append(s)

        self.clips: list[list[VideoSample]] = []
        for _, seq_samples in sorted(grouped.items()):
            seq_sorted = sorted(seq_samples, key=lambda x: x.frame_id)
            span = (clip_length - 1) * temporal_stride + 1
            for start in range(0, max(0, len(seq_sorted) - span + 1)):
                clip = [seq_sorted[start + i * temporal_stride] for i in range(clip_length)]
                self.clips.append(clip)

    def _load_frame(self, path: str) -> torch.Tensor:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"))
        tensor = image_to_tensor(arr)
        if self.max_frame_cache > 0:
            self._cache[path] = tensor
            if len(self._cache) > self.max_frame_cache:
                self._cache.popitem(last=False)
        return tensor

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        clip = self.clips[idx]
        frames = torch.stack([self._load_frame(s.frame_path) for s in clip], dim=0)  # (T, C, H, W)
        return {
            "frames": frames,
            "frame_ids": [s.frame_id for s in clip],
            "tracks": [s.tracks for s in clip],
            "sequence_id": clip[0].sequence_id,
            "camera_id": clip[0].camera_id,
            "dataset": clip[0].dataset,
            "anomaly_labels": [s.anomaly_label for s in clip],
        }


def video_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    if len(batch) == 1:
        item = batch[0]
        return {
            "frames": item["frames"].unsqueeze(0),
            "frame_ids": [item["frame_ids"]],
            "tracks": [item["tracks"]],
            "sequence_id": [item["sequence_id"]],
            "camera_id": [item["camera_id"]],
            "dataset": [item["dataset"]],
            "anomaly_labels": [item["anomaly_labels"]],
        }
    return {k: [b[k] for b in batch] for k in batch[0]}
