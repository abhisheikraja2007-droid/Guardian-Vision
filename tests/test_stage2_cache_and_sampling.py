import json
from pathlib import Path

import cv2
import pytest
import torch
import yaml

from models.correlation_continuity import CoarseToFineCorrelationContinuity
from trainers.stage2_continuity import (
    PROJECT_ROOT,
    HT21PairDataset,
    apply_freeze_schedule,
    build_stage2_models,
)

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "crohd_576x1024"
CONFIG_PATH = PROJECT_ROOT / "configs" / "stage2_continuity.yaml"
EPOCH6_CKPT = PROJECT_ROOT / "runs" / "stage2_continuity" / "checkpoints" / "last_model.pt"


def test_cache_manifest_completeness_and_sample_decode():
    manifest_path = CACHE_DIR / "cache_manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["total_unique_frames"] == 5741
    assert manifest["train_frames"] == 4315
    assert manifest["val_frames"] == 1426
    assert (manifest["target_height"], manifest["target_width"]) == (576, 1024)
    entries = manifest["entries"]
    assert len(entries) == 5741
    assert len({e["cached_rel_path"] for e in entries}) == 5741
    for e in entries[::500]:
        cp = CACHE_DIR / e["cached_rel_path"]
        assert cp.is_file()
        img = cv2.imread(str(cp), cv2.IMREAD_COLOR)
        assert img is not None
        assert img.shape == (576, 1024, 3)


def test_cache_missing_entry_raises_without_fallback(tmp_path):
    bad_cache = tmp_path / "bad_cache"
    bad_cache.mkdir(parents=True)
    (bad_cache / "cache_manifest.json").write_text(
        json.dumps({"target_height": 576, "target_width": 1024, "entries": []}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        HT21PairDataset(["HT21-01"], [1, 3], resolution=(576, 1024), random_stride=False, cache_dir=bad_cache)


def test_random_train_stride_sampling_reproducible_and_epoch_varies():
    ds_a = HT21PairDataset(
        ["HT21-02", "HT21-03"],
        [1, 2, 3, 6],
        resolution=(576, 1024),
        random_stride=True,
        cache_dir=CACHE_DIR,
        seed=42,
        source_fps=25.0,
    )
    ds_b = HT21PairDataset(
        ["HT21-02", "HT21-03"],
        [1, 2, 3, 6],
        resolution=(576, 1024),
        random_stride=True,
        cache_dir=CACHE_DIR,
        seed=42,
        source_fps=25.0,
    )
    assert len(ds_a) == 4313

    ds_a.set_epoch(7)
    ds_b.set_epoch(7)
    sample_indices = [0, 17, 500, 1500, 3313, 3314, 4312]
    ep7_a = [(ds_a[i]["seq"], ds_a[i]["f0"], ds_a[i]["f1"], ds_a[i]["stride"], ds_a[i]["dt_sec"]) for i in sample_indices]
    ep7_b = [(ds_b[i]["seq"], ds_b[i]["f0"], ds_b[i]["f1"], ds_b[i]["stride"], ds_b[i]["dt_sec"]) for i in sample_indices]
    assert ep7_a == ep7_b

    for seq, f0, f1, st, dt in ep7_a:
        assert seq in {"HT21-02", "HT21-03"}
        assert st in {1, 2, 3, 6}
        assert f1 == f0 + st
        assert dt == pytest.approx(st / 25.0)
        assert f1 in ds_a.seq_fmaps[seq]

    ds_a.set_epoch(8)
    ep8_strides = [ds_a[i]["stride"] for i in range(0, 200, 5)]
    ds_a.set_epoch(7)
    ep7_strides = [ds_a[i]["stride"] for i in range(0, 200, 5)]
    assert ep7_strides != ep8_strides


def test_validation_deterministic_strides_1_and_3():
    val_ds = HT21PairDataset(
        ["HT21-01", "HT21-04"],
        [1, 3],
        resolution=(576, 1024),
        random_stride=False,
        cache_dir=CACHE_DIR,
        seed=42,
        source_fps=25.0,
    )
    assert len(val_ds) == 2844
    seen_strides = {pair[3] for pair in val_ds.pairs}
    assert seen_strides == {1, 3}
    for seq, f0, f1, st, _, _ in val_ds.pairs:
        assert seq in {"HT21-01", "HT21-04"}
        assert f1 == f0 + st
    item0 = val_ds[0]
    assert item0["img_t"].shape == (3, 576, 1024)
    assert item0["img_t1"].shape == (3, 576, 1024)


def test_epoch6_checkpoint_strict_resume_cpu():
    assert EPOCH6_CKPT.is_file()
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    rckpt = torch.load(EPOCH6_CKPT, map_location="cpu", weights_only=False)
    assert int(rckpt["epoch"]) >= 6
    assert int(rckpt["epoch"]) + 1 >= 7

    spatial_model, _ = build_stage2_models(fpn_dim=128, backbone_name="convnext_tiny", pretrained=False)
    corr_model = CoarseToFineCorrelationContinuity(in_channels=128, max_displacement=3)
    spatial_model.load_state_dict(rckpt["spatial_state"], strict=True)
    corr_model.load_state_dict(rckpt["corr_state"], strict=True)

    optimizer = torch.optim.AdamW(
        [{"params": list(corr_model.parameters()), "lr": float(cfg["training"]["corr_lr"])}],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    fpn_params = apply_freeze_schedule(spatial_model, epoch=7, unfreeze_fpn_epoch=int(cfg["model"]["unfreeze_fpn_epoch"]))
    assert len(fpn_params) == 17
    optimizer.add_param_group({"params": fpn_params, "lr": float(cfg["training"]["fpn_unfreeze_lr"])})
    optimizer.load_state_dict(rckpt["optimizer_state"])
    assert len(optimizer.param_groups) == 2
