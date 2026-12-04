from pathlib import Path

import torch
import yaml

from models.backbone_fpn import CrowdFluxBackboneFPN

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_stage1_config_valid_datasets_and_convnext():
    cfg = yaml.safe_load((ROOT_DIR / "configs" / "stage1_spatial.yaml").read_text(encoding="utf-8"))
    assert set(cfg["data"]["datasets"]) == {"jhu_crowd", "shanghaitech_a", "shanghaitech_b"}
    assert abs(sum(cfg["data"]["dataset_sampling"].values()) - 1.0) < 1e-6
    assert cfg["loss"]["patch_grids"] == [8, 16, 32]
    assert cfg["model"]["backbone"] == "convnext_tiny"
    assert cfg["model"]["pretrained"] is True

    model = CrowdFluxBackboneFPN(
        backbone_name=cfg["model"]["backbone"],
        pretrained=bool(cfg["model"]["pretrained"]),
        fpn_dim=int(cfg["model"]["fpn_dim"]),
    )
    assert model.pretrained_loaded is True
    assert model.weight_id == "ConvNeXt_Tiny_Weights.IMAGENET1K_V1"
    x = torch.randn(1, 3, 128, 128)
    out = model(x)
    assert out["density"].shape == (1, 1, 128, 128)
    assert out["scale_map"].shape == (1, 1, 128, 128)
    assert out["p2"].shape[1] == 128


def test_stage2_and_stage3_configs_inactive_and_disjoint():
    c2 = yaml.safe_load((ROOT_DIR / "configs" / "stage2_continuity.yaml").read_text(encoding="utf-8"))
    assert c2["status"] == "INACTIVE_FUTURE_STAGE"
    tr = set(c2["data"]["train_scenes"])
    va = set(c2["data"]["val_scenes"])
    assert tr.isdisjoint(va)
    crohd_train = ROOT_DIR / "data" / "raw" / "crohd" / "HT21" / "train"
    if crohd_train.exists():
        for sc in tr | va:
            assert (crohd_train / sc).is_dir()

    c3 = yaml.safe_load((ROOT_DIR / "configs" / "stage3_temporal.yaml").read_text(encoding="utf-8"))
    assert c3["status"] == "INACTIVE_FUTURE_STAGE"
    assert c3["data"]["zero_shot_eval"] == "pets2009_s3"
