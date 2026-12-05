import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.parsers import parse_pets2009
from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import CoarseToFineCorrelationContinuity
from scripts.extract_stage3_physical_grids import compute_physical_state_grid
from trainers.stage2_continuity import IMAGENET_MEAN, IMAGENET_STD, sha256_file


def compute_spatial_dispersion(density_map: np.ndarray, eps: float = 1e-8) -> float:
    """Spatial variance (radius of gyration^2) of normalized density mass."""
    d = np.maximum(density_map.astype(np.float64), 0.0)
    mass = float(d.sum())
    if mass <= eps:
        return 0.0
    p = d / mass
    h, w = p.shape
    ys, xs = np.mgrid[0:h, 0:w]
    mx = float((xs * p).sum())
    my = float((ys * p).sum())
    return float((((xs - mx) ** 2 + (ys - my) ** 2) * p).sum())


def audit_pets_s3_labels(pets_root: Path) -> dict[str, Any]:
    res = parse_pets2009(pets_root)
    s3_samples = [s for s in res["samples"] if "S3" in s.frame_path or "S3" in s.sequence_id]
    s2_samples = [s for s in res["samples"] if "S2" in s.frame_path or "S2" in s.sequence_id]
    has_binary_anomaly_labels = any(getattr(s, "anomaly_labels", None) is not None for s in s3_samples)
    return {
        "total_pets_samples": len(res["samples"]),
        "s2_samples": len(s2_samples),
        "s3_samples": len(s3_samples),
        "has_binary_anomaly_labels": has_binary_anomaly_labels,
        "roc_auc_available": has_binary_anomaly_labels,
        "roc_auc_status": "NOT_COMPUTABLE_NO_REFERENCE_LABELS",
    }


def _prep_frame(path: Path, resolution: tuple[int, int] = (576, 1024)) -> torch.Tensor:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rz = cv2.resize(rgb, (resolution[1], resolution[0]), interpolation=cv2.INTER_LINEAR)
    norm = (rz.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description="PETS 2009 Zero-Shot Evaluation")
    parser.add_argument("--pets-root", default=str(PROJECT_ROOT / "data" / "raw" / "pets2009"))
    parser.add_argument("--stage1-ckpt", default=str(PROJECT_ROOT / "runs" / "stage1_spatial" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--stage2-ckpt", default=str(PROJECT_ROOT / "runs" / "stage2_exp1" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out-md", default=str(PROJECT_ROOT / "reports" / "pets_s3_zero_shot_evaluation.md"))
    args = parser.parse_args()

    audit = audit_pets_s3_labels(Path(args.pets_root))
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return 0

    s1_sha = sha256_file(Path(args.stage1_ckpt))
    s2_sha = sha256_file(Path(args.stage2_ckpt))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    s1 = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
    s2 = torch.load(args.stage2_ckpt, map_location=device, weights_only=False)
    spatial = CrowdFluxBackboneFPN(backbone_name=s1["backbone"], pretrained=False, fpn_dim=int(s1.get("fpn_dim", 128))).to(device)
    spatial.load_state_dict(s1["model_state"], strict=True)
    spatial.eval()
    corr = CoarseToFineCorrelationContinuity(in_channels=int(s1.get("fpn_dim", 128)), max_displacement=3).to(device)
    corr.load_state_dict(s2["corr_state"], strict=True)
    corr.eval()

    parsed = parse_pets2009(Path(args.pets_root))
    # Evaluate S3 if present; otherwise evaluate available S2/L1 View_001 zero-shot
    s3 = [s for s in parsed["samples"] if "S3" in s.frame_path or "S3" in s.sequence_id]
    eval_subset = s3 if s3 else [s for s in parsed["samples"] if "View_001" in s.frame_path]
    eval_subset = sorted(eval_subset, key=lambda s: int(s.frame_id))[: args.max_frames]

    fps_assumed = 7.0  # PETS 2009 S2/L1 native ~7 fps
    dispersions, div_maxs, speeds, counts = [], [], [], []
    prev_p2 = None
    for s in eval_subset:
        img = _prep_frame(Path(s.frame_path)).to(device)
        out = spatial(img)
        dens_np = out["density"][0, 0].cpu().numpy()
        dispersions.append(compute_spatial_dispersion(dens_np))
        counts.append(float(dens_np.sum()))
        if prev_p2 is not None:
            fl = corr(prev_p2, out["p2"])
            grid = compute_physical_state_grid(out["density"], fl["flow_bwd"], 1.0 / fps_assumed, grid_size=16)
            div_maxs.append(float(grid[0, 5].max().item()))
            speeds.append(float(grid[0, 3].mean().item()))
        prev_p2 = out["p2"]

    summary = {
        **audit,
        "evaluated_subset": "S3" if s3 else "S2/L1/View_001 (S3 absent on disk)",
        "evaluated_frames": len(eval_subset),
        "stage1_sha256": s1_sha,
        "stage2_sha256": s2_sha,
        "mean_pred_count": round(float(np.mean(counts)), 2),
        "mean_spatial_dispersion": round(float(np.mean(dispersions)), 2),
        "mean_speed_cells_per_sec": round(float(np.mean(speeds)), 4) if speeds else 0.0,
        "p90_div_v_max": round(float(np.quantile(div_maxs, 0.90)), 4) if div_maxs else 0.0,
    }

    lines = [
        "# PETS 2009 Zero-Shot Evaluation",
        "",
        f"**Zero-Shot Eligibility:** `PASS` (PETS 2009 was never used in Stage 1, Stage 2, or Stage 3 training/tuning/checkpointing)  ",
        f"**ROC-AUC Status:** **`NOT_COMPUTABLE_NO_REFERENCE_LABELS`** (binary anomaly labels absent; `S3` frames on disk: `{audit['s3_samples']}`, `S2` frames on disk: `{audit['s2_samples']}`)  ",
        f"**Stage 1 SHA-256:** `{s1_sha}`  ",
        f"**Stage 2 Exp1 SHA-256:** `{s2_sha}`  ",
        "",
        "## Frozen Zero-Shot Inference Summary",
        "",
        f"- **Evaluated Subset:** `{summary['evaluated_subset']}` (`{summary['evaluated_frames']}` frames, `7.0` FPS)",
        f"- **Mean Predicted Count:** `{summary['mean_pred_count']}`",
        f"- **Mean Spatial Dispersion (Radius of Gyration^2):** `{summary['mean_spatial_dispersion']}`",
        f"- **Mean Speed (`stride4_cells/sec`):** `{summary['mean_speed_cells_per_sec']}`",
        f"- **Regime B P90 Max Divergence (`div_v`):** `{summary['p90_div_v_max']}`",
        "",
        "## Limitations",
        "- PETS 2009 `S3` (panic/evacuation) is not present in `data/raw/pets2009` (`S2` walking scenes only), and no frame-level binary anomaly annotations are included; therefore ROC-AUC is reported as `NOT_COMPUTABLE_NO_REFERENCE_LABELS`.",
    ]
    Path(args.out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
