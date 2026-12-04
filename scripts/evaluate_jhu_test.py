import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.parsers import parse_jhu_crowd
from models.backbone_fpn import CrowdFluxBackboneFPN

EVAL_SCRIPT_VERSION = "1.0.0"
METRIC_VERSION = "1.0.0"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_jhu_test_split_integrity(jhu_root: Path) -> dict[str, Any]:
    tr = parse_jhu_crowd(jhu_root, "train")
    va = parse_jhu_crowd(jhu_root, "valid")
    te = parse_jhu_crowd(jhu_root, "test")

    tr_names = {Path(s.image_path).name for s in tr["samples"]}
    va_names = {Path(s.image_path).name for s in va["samples"]}
    te_names = {Path(s.image_path).name for s in te["samples"]}

    leak_train = sorted(tr_names & te_names)
    leak_val = sorted(va_names & te_names)
    total_points = sum(len(s.points) for s in te["samples"])

    ok = (
        te["status"] == "ok"
        and len(te["samples"]) > 0
        and len(leak_train) == 0
        and len(leak_val) == 0
        and te["stats"]["malformed_annotations"] == 0
        and te["stats"]["unmatched_images"] == 0
        and te["stats"]["corrupt_images"] == 0
        and te["stats"]["duplicate_samples"] == 0
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "test_samples": te["samples"],
        "stats": te["stats"],
        "total_test_annotations": total_points,
        "leakage_vs_train": len(leak_train),
        "leakage_vs_valid": len(leak_val),
    }


def validate_and_load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[CrowdFluxBackboneFPN, dict[str, Any]]:
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(f"Unexpected checkpoint wrapper in {ckpt_path}")
    backbone = ckpt.get("backbone")
    if backbone != "convnext_tiny":
        raise ValueError(f"Expected backbone='convnext_tiny', got {backbone!r}")
    weight_id = ckpt.get("weight_id")
    if not weight_id or "ConvNeXt_Tiny" not in str(weight_id):
        raise ValueError(f"Missing ConvNeXt_Tiny pretrained weight_id, got {weight_id!r}")
    fpn_dim = int(ckpt.get("fpn_dim", 128))
    cfg = ckpt.get("config", {})
    dropout2d = float(cfg.get("model", {}).get("dropout2d", 0.15))

    model = CrowdFluxBackboneFPN(
        backbone_name="convnext_tiny",
        pretrained=False,
        fpn_dim=fpn_dim,
        dropout2d=dropout2d,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, ckpt


def preprocess_image(image_path: Path, target_hw: tuple[int, int] = (512, 512)) -> tuple[torch.Tensor, int, int]:
    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    orig_h, orig_w = rgb.shape[:2]
    resized = cv2.resize(rgb, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor, orig_w, orig_h


def compute_metrics(records: list[dict[str, Any]], failed_count: int = 0) -> dict[str, Any]:
    if not records:
        return {
            "evaluated_images": 0,
            "failed_images": failed_count,
            "mae": None,
            "rmse": None,
            "mean_pred_count": None,
            "mean_gt_count": None,
            "mean_signed_error": None,
            "median_ae": None,
            "p90_ae": None,
            "max_ae": None,
        }
    ae = np.array([r["absolute_error"] for r in records], dtype=np.float64)
    se = np.array([r["squared_error"] for r in records], dtype=np.float64)
    signed = np.array([r["signed_error"] for r in records], dtype=np.float64)
    preds = np.array([r["predicted_count"] for r in records], dtype=np.float64)
    gts = np.array([r["ground_truth_count"] for r in records], dtype=np.float64)
    return {
        "evaluated_images": len(records),
        "failed_images": failed_count,
        "mae": float(ae.mean()),
        "rmse": float(math.sqrt(se.mean())),
        "mean_pred_count": float(preds.mean()),
        "mean_gt_count": float(gts.mean()),
        "mean_signed_error": float(signed.mean()),
        "median_ae": float(np.median(ae)),
        "p90_ae": float(np.percentile(ae, 90)),
        "max_ae": float(ae.max()),
    }


def save_csv_outputs(out_dir: Path, records: list[dict[str, Any]], failed: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_cols = [
        "image_id",
        "ground_truth_count",
        "predicted_count",
        "absolute_error",
        "signed_error",
        "squared_error",
        "original_width",
        "original_height",
        "prediction_width",
        "prediction_height",
        "inference_status",
    ]
    with open(out_dir / "per_image_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=pred_cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r[k] for k in pred_cols})

    with open(out_dir / "failed_images.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "image_path", "error"])
        w.writeheader()
        for r in failed:
            w.writerow(r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Locked JHU-CROWD++ Test Evaluation")
    parser.add_argument("--checkpoint", default=str(PROJECT_ROOT / "runs" / "stage1_spatial" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--jhu-root", default=str(PROJECT_ROOT / "data" / "raw" / "jhu_crowd"))
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "manifests" / "dataset_manifest.json"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "jhu_test_evaluation"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    jhu_root = Path(args.jhu_root)
    manifest_path = Path(args.manifest)
    out_dir = Path(args.out_dir)

    integrity = check_jhu_test_split_integrity(jhu_root)
    manifest_ok = manifest_path.is_file()
    if args.validate_only:
        model, ckpt = validate_and_load_checkpoint(ckpt_path, torch.device("cpu"))
        summary = {
            "mode": "validate-only",
            "manifest_exists": manifest_ok,
            "integrity_status": integrity["status"],
            "test_image_count": len(integrity["test_samples"]),
            "total_test_annotations": integrity["total_test_annotations"],
            "leakage_vs_train": integrity["leakage_vs_train"],
            "leakage_vs_valid": integrity["leakage_vs_valid"],
            "checkpoint_backbone": ckpt.get("backbone"),
            "checkpoint_weight_id": ckpt.get("weight_id"),
            "checkpoint_fpn_dim": ckpt.get("fpn_dim"),
            "checkpoint_epoch": ckpt.get("epoch"),
        }
        print(json.dumps(summary, indent=2))
        return 0 if (manifest_ok and integrity["status"] == "PASS") else 1

    if integrity["status"] != "PASS":
        raise RuntimeError(f"JHU test split integrity check failed: {integrity['stats']}")

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    model, ckpt = validate_and_load_checkpoint(ckpt_path, device)
    crop_hw = tuple(ckpt.get("config", {}).get("data", {}).get("crop_size", [512, 512]))

    records: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    with torch.inference_mode():
        for sample in integrity["test_samples"]:
            try:
                img_t, ow, oh = preprocess_image(Path(sample.image_path), (int(crop_hw[0]), int(crop_hw[1])))
                out = model(img_t.to(device))
                pred_d = out["density"]
                pred_cnt = float(pred_d.sum().item())
                gt_cnt = float(len(sample.points))
                signed_err = pred_cnt - gt_cnt
                abs_err = abs(signed_err)
                records.append({
                    "image_id": sample.image_id,
                    "ground_truth_count": gt_cnt,
                    "predicted_count": pred_cnt,
                    "absolute_error": abs_err,
                    "signed_error": signed_err,
                    "squared_error": signed_err * signed_err,
                    "original_width": ow,
                    "original_height": oh,
                    "prediction_width": int(pred_d.shape[-1]),
                    "prediction_height": int(pred_d.shape[-2]),
                    "inference_status": "OK",
                })
            except Exception as exc:
                failed.append({"image_id": sample.image_id, "image_path": sample.image_path, "error": str(exc)})

    save_csv_outputs(out_dir, records, failed)
    metrics = compute_metrics(records, failed_count=len(failed))
    metadata = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.getoutput("git rev-parse --short HEAD").strip(),
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "backbone": ckpt.get("backbone"),
        "weight_id": ckpt.get("weight_id"),
        "fpn_dim": ckpt.get("fpn_dim"),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path) if manifest_ok else None,
        "test_image_count": len(integrity["test_samples"]),
        "total_test_annotations": integrity["total_test_annotations"],
        "preprocessing": {"resize": list(crop_hw), "interpolation": "bilinear", "imagenet_norm": True},
        "device": str(device),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "python_version": sys.version.split()[0],
        "eval_script_version": EVAL_SCRIPT_VERSION,
        "metric_version": METRIC_VERSION,
        "integrity_status": integrity["status"],
        "metrics": metrics,
    }
    (out_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if len(failed) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
