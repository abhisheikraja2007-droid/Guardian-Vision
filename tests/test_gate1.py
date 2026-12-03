import json
from pathlib import Path

import pytest
import torch

from datasets.parsers import parse_jhu_crowd, parse_shanghaitech, parse_crohd, parse_pets2009
from datasets.spatial_loader import SpatialCrowdDataset

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_dataset_roots_and_manifest_exist():
    manifest_path = ROOT_DIR / "data" / "manifests" / "dataset_manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "datasets" in data
    assert "shanghaitech" in data["datasets"]
    assert "jhu" in data["datasets"]


def test_jhu_crowd_real_splits_and_pairing():
    jhu_root = ROOT_DIR / "data" / "raw" / "jhu_crowd"
    if not jhu_root.exists():
        pytest.skip("jhu_crowd not downloaded")
    train_res = parse_jhu_crowd(jhu_root, "train")
    valid_res = parse_jhu_crowd(jhu_root, "valid")
    assert train_res["status"] == "ok"
    assert valid_res["status"] == "ok"
    assert len(train_res["samples"]) == 2263
    assert len(valid_res["samples"]) > 0
    assert train_res["stats"]["malformed_annotations"] == 0
    assert train_res["stats"]["unmatched_images"] == 0
    assert train_res["stats"]["duplicate_samples"] == 0

    train_ids = {s.image_id for s in train_res["samples"]}
    valid_ids = {s.image_id for s in valid_res["samples"]}
    assert train_ids.isdisjoint(valid_ids)


def test_shanghaitech_real_and_density_mass():
    st_root = ROOT_DIR / "data" / "raw" / "shanghaitech"
    if not st_root.exists():
        pytest.skip("shanghaitech not downloaded")
    res_a = parse_shanghaitech(st_root, "part_A", "train_data")
    res_b = parse_shanghaitech(st_root, "part_B", "train_data")
    assert res_a["status"] == "ok" and len(res_a["samples"]) == 300
    assert res_b["status"] == "ok" and len(res_b["samples"]) == 400

    ds = SpatialCrowdDataset(res_a["samples"][:3])
    for i in range(len(ds)):
        item = ds[i]
        dmap = item["density_map"]
        assert not torch.isnan(dmap).any()
        assert not torch.isinf(dmap).any()
        gt_count = len(res_a["samples"][i].points)
        assert abs(float(dmap.sum()) - gt_count) < 1e-2


def test_crohd_and_pets_real():
    crohd_root = ROOT_DIR / "data" / "raw" / "crohd"
    pets_root = ROOT_DIR / "data" / "raw" / "pets2009"
    if crohd_root.exists():
        res_c = parse_crohd(crohd_root, "train")
        assert res_c["status"] == "ok"
        assert len(res_c["samples"]) == 5741
    if pets_root.exists():
        res_p = parse_pets2009(pets_root)
        assert res_p["status"] == "ok"
        assert len(res_p["samples"]) == 5565
