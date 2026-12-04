import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import CorrelationContinuity, compute_stage2_continuity_loss


def validate_stage2_readiness(cfg: dict) -> dict:
    ckpt_path = PROJECT_ROOT / cfg["model"]["stage1_checkpoint"]
    ckpt_exists = ckpt_path.is_file()
    arch_match = "UNCHECKED"
    fpn_match = "UNCHECKED"
    if ckpt_exists:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        arch_match = "MATCH" if ckpt.get("backbone") in {"convnext_tiny", "custom_cnn"} else "MISMATCH"
        fpn_match = "MATCH" if int(ckpt.get("fpn_dim", 128)) == 128 else "MISMATCH"

    crohd_train = PROJECT_ROOT / "data" / "raw" / "crohd" / "HT21" / "train"
    tr_scenes = set(cfg["data"]["train_scenes"])
    va_scenes = set(cfg["data"]["val_scenes"])
    disjoint = tr_scenes.isdisjoint(va_scenes)
    scenes_exist = all((crohd_train / s).is_dir() for s in (tr_scenes | va_scenes)) if crohd_train.exists() else False
    split_status = "VERIFIED" if (disjoint and scenes_exist) else "UNVERIFIED"

    ready = ckpt_exists and arch_match == "MATCH" and fpn_match == "MATCH" and split_status == "VERIFIED"
    return {
        "stage1_checkpoint": "EXISTS" if ckpt_exists else "MISSING",
        "checkpoint_architecture": arch_match,
        "fpn_dimensions": fpn_match,
        "dataset_split": split_status,
        "stage2_readiness": "READY" if ready else "BLOCKED",
    }


def save_stage2_checkpoint_atomic(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def build_stage2_models(fpn_dim: int = 128, backbone_name: str = "convnext_tiny", pretrained: bool = False):
    backbone = CrowdFluxBackboneFPN(backbone_name=backbone_name, pretrained=pretrained, fpn_dim=fpn_dim)
    corr = CorrelationContinuity(in_channels=fpn_dim, max_displacement=2)
    return backbone, corr


def main() -> int:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net Stage 2 Continuity Trainer")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage2_continuity.yaml"))
    parser.add_argument("--check-readiness", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = validate_stage2_readiness(cfg)
    print(json.dumps(report, indent=2))
    if args.check_readiness:
        return 0
    if report["stage2_readiness"] != "READY":
        print("Stage 2 training blocked until Stage 1 checkpoint and splits are READY.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
