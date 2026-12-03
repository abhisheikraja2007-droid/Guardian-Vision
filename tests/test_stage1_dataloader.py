import json
from pathlib import Path

import pytest
from torch.utils.data import DataLoader

from datasets.spatial_crowd_dataset import SpatialCrowdDataset, cached_spatial_collate_fn
from trainers.stage1_spatial import build_weighted_sampler, load_cache_records

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_weighted_sampler_and_dataloader():
    cache_dir = ROOT_DIR / "data" / "cache" / "stage1"
    if not (cache_dir / "cache_index.json").exists():
        pytest.skip("Stage 1 cache not yet generated")
    train_recs, _ = load_cache_records(cache_dir)
    sampler = build_weighted_sampler(train_recs, {"jhu_crowd": 0.5, "shanghaitech_A": 0.25, "shanghaitech_B": 0.25}, seed=42)
    ds = SpatialCrowdDataset(train_recs, crop_size=512, train=True, seed=42)
    loader = DataLoader(ds, batch_size=4, sampler=sampler, collate_fn=cached_spatial_collate_fn, num_workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape == (4, 3, 512, 512)
    assert batch["density_map"].shape == (4, 1, 512, 512)
