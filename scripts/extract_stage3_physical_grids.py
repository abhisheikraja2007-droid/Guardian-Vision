import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.parsers import parse_crohd
from models.backbone_fpn import CrowdFluxBackboneFPN, exact_patch_sums
from models.correlation_continuity import CoarseToFineCorrelationContinuity
from trainers.stage2_continuity import IMAGENET_MEAN, IMAGENET_STD, sha256_file

PREPROCESSING_VERSION = "stage3_grids_v1"


def compute_physical_state_grid(
    density: torch.Tensor,
    flow_bwd: torch.Tensor | None,
    dt_sec: float,
    grid_size: int = 16,
) -> torch.Tensor:
    """
    Compute 8-channel (B, 8, 16, 16) physical-state grid from frozen Stage 1+2 outputs.
    Temporal causality: uses flow_bwd from corr(p2_{t-1}, p2_t), so velocity arriving at t is -flow_bwd / dt_sec.
    """
    b = density.shape[0]
    rho_norm = exact_patch_sums(density.float(), grid_size).squeeze(1) / 10.0  # (B, G, G)
    rho_mean = rho_norm.mean(dim=(-2, -1), keepdim=True)
    rho_std = rho_norm.std(dim=(-2, -1), unbiased=False, keepdim=True)
    z_rho = torch.where(rho_std > 1e-4, (rho_norm - rho_mean) / (rho_std + 1e-4), torch.zeros_like(rho_norm))

    if flow_bwd is None or dt_sec <= 0.0:
        zeros = torch.zeros_like(rho_norm)
        return torch.stack([rho_norm, zeros, zeros, zeros, zeros, zeros, z_rho, zeros], dim=1)

    vel = -flow_bwd.float() / float(dt_sec)  # (B, 2, Hf, Wf) in stride-4 cells/sec
    vx_f = vel[:, 0:1]
    vy_f = vel[:, 1:2]
    speed_f = torch.sqrt(vx_f * vx_f + vy_f * vy_f + 1e-12)
    dvx_dx = F.pad(vx_f[:, :, :, 1:] - vx_f[:, :, :, :-1], (0, 1, 0, 0))
    dvy_dy = F.pad(vy_f[:, :, 1:, :] - vy_f[:, :, :-1, :], (0, 0, 0, 1))
    div_f = dvx_dx + dvy_dy

    vx_g = F.adaptive_avg_pool2d(vx_f, (grid_size, grid_size)).squeeze(1)
    vy_g = F.adaptive_avg_pool2d(vy_f, (grid_size, grid_size)).squeeze(1)
    speed_g = F.adaptive_avg_pool2d(speed_f, (grid_size, grid_size)).squeeze(1)
    div_g = F.adaptive_avg_pool2d(div_f, (grid_size, grid_size)).squeeze(1)
    r_crush = rho_norm * F.relu(-div_g)
    dt_plane = torch.full_like(rho_norm, float(dt_sec))
    return torch.stack([rho_norm, vx_g, vy_g, speed_g, r_crush, div_g, z_rho, dt_plane], dim=1)


def _load_frame_tensor(path: Path) -> torch.Tensor:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to decode {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).contiguous()


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description="Extract frozen Stage 1+2 physical-state 16x16 grids for Stage 3")
    parser.add_argument("--stage1-ckpt", default=str(PROJECT_ROOT / "runs" / "stage1_spatial" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--stage2-ckpt", default=str(PROJECT_ROOT / "runs" / "stage2_exp1" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--channel-spec", default=str(PROJECT_ROOT / "configs" / "stage3_state_channels.yaml"))
    parser.add_argument("--frame-cache-dir", default=str(PROJECT_ROOT / "data" / "cache" / "crohd_576x1024"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "data" / "cache" / "stage3_grids"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--smoke-batch", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    s1_path = Path(args.stage1_ckpt)
    s2_path = Path(args.stage2_ckpt)
    spec_path = Path(args.channel_spec)
    s1_sha = sha256_file(s1_path)
    s2_sha = sha256_file(s2_path)
    spec_sha = sha256_file(spec_path)
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    grid_size = int(spec["grid_height"])
    fps = float(spec["source_fps"])
    channel_order = [c["name"] for c in spec["channels"]]

    s1_ckpt = torch.load(s1_path, map_location=device, weights_only=False)
    s2_ckpt = torch.load(s2_path, map_location=device, weights_only=False)

    spatial = CrowdFluxBackboneFPN(
        backbone_name=s1_ckpt["backbone"],
        pretrained=False,
        fpn_dim=int(s1_ckpt.get("fpn_dim", 128)),
    ).to(device)
    spatial.load_state_dict(s1_ckpt["model_state"], strict=True)
    spatial.eval()

    corr = CoarseToFineCorrelationContinuity(
        in_channels=int(s1_ckpt.get("fpn_dim", 128)),
        max_displacement=3,
    ).to(device)
    corr.load_state_dict(s2_ckpt["corr_state"], strict=True)
    corr.eval()

    frame_cache_dir = Path(args.frame_cache_dir)
    frame_manifest = json.loads((frame_cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    cache_lookup = {
        (e["sequence_id"], int(e["frame_id"])): {
            "cached_path": frame_cache_dir / e["cached_rel_path"],
            "source_rel_path": e["source_rel_path"],
            "source_sha256": e["source_sha256"],
            "split": e["split"],
        }
        for e in frame_manifest["entries"]
    }

    parsed = parse_crohd(PROJECT_ROOT / "data" / "raw" / "crohd", "train")
    by_seq: dict[str, list[Any]] = {}
    for s in parsed["samples"]:
        by_seq.setdefault(s.sequence_id, []).append(s)
    for seq in by_seq:
        by_seq[seq].sort(key=lambda s: int(s.frame_id))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0_all = time.time()
    seq_records: list[dict[str, Any]] = []
    total_frames = 0

    for seq in sorted(by_seq.keys()):
        samples = by_seq[seq]
        if args.smoke_batch:
            samples = samples[:16]
        npz_path = out_dir / f"{seq}.npz"
        split = cache_lookup[(seq, int(samples[0].frame_id))]["split"]

        if not args.smoke_batch and npz_path.is_file():
            existing = np.load(npz_path)
            if (
                existing["grids"].shape == (len(samples), len(channel_order), grid_size, grid_size)
                and np.isfinite(existing["grids"]).all()
                and str(existing["stage2_sha256"].item()) == s2_sha
            ):
                seq_records.append(
                    {
                        "sequence_id": seq,
                        "split": split,
                        "npz_rel_path": f"{seq}.npz",
                        "num_frames": len(samples),
                        "grid_shape": list(existing["grids"].shape),
                        "fps": fps,
                        "resumed_cached": True,
                    }
                )
                total_frames += len(samples)
                continue

        n = len(samples)
        grids = torch.zeros((n, len(channel_order), grid_size, grid_size), dtype=torch.float32)
        frame_ids: list[int] = []
        timestamps: list[float] = []
        frame_meta: list[dict[str, Any]] = []
        prev_p2: torch.Tensor | None = None

        for i in range(0, n, args.batch_size):
            batch_s = samples[i : i + args.batch_size]
            imgs = torch.stack([_load_frame_tensor(cache_lookup[(seq, int(s.frame_id))]["cached_path"]) for s in batch_s]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = spatial(imgs)
                p2_curr = out["p2"]
                dens_curr = out["density"]

                if prev_p2 is None:
                    grids[i : i + 1] = compute_physical_state_grid(dens_curr[0:1], None, 0.0, grid_size=grid_size).cpu()
                    if len(batch_s) > 1:
                        fl = corr(p2_curr[:-1], p2_curr[1:])
                        grids[i + 1 : i + len(batch_s)] = compute_physical_state_grid(
                            dens_curr[1:], fl["flow_bwd"], 1.0 / fps, grid_size=grid_size
                        ).cpu()
                else:
                    p2_cat = torch.cat([prev_p2, p2_curr], dim=0)
                    fl = corr(p2_cat[:-1], p2_cat[1:])
                    grids[i : i + len(batch_s)] = compute_physical_state_grid(
                        dens_curr, fl["flow_bwd"], 1.0 / fps, grid_size=grid_size
                    ).cpu()
            prev_p2 = p2_curr[-1:].detach()

            for s in batch_s:
                fid = int(s.frame_id)
                info = cache_lookup[(seq, fid)]
                frame_ids.append(fid)
                timestamps.append(round((fid - 1) / fps, 6))
                frame_meta.append(
                    {
                        "frame_id": fid,
                        "timestamp_sec": round((fid - 1) / fps, 6),
                        "source_rel_path": info["source_rel_path"],
                        "source_sha256": info["source_sha256"],
                        "has_prev_frame": fid > 1,
                        "prev_frame_id": fid - 1 if fid > 1 else None,
                    }
                )

        grids_np = grids.numpy()
        if not np.isfinite(grids_np).all():
            raise ValueError(f"Non-finite values detected in extracted grids for {seq}")

        if not args.smoke_batch:
            tmp_npz = out_dir / f".{seq}.tmp.npz"
            np.savez_compressed(
                tmp_npz,
                grids=grids_np,
                frame_ids=np.array(frame_ids, dtype=np.int32),
                timestamps=np.array(timestamps, dtype=np.float64),
                stage1_sha256=np.array(s1_sha),
                stage2_sha256=np.array(s2_sha),
            )
            os.replace(tmp_npz, npz_path)
            seq_records.append(
                {
                    "sequence_id": seq,
                    "split": split,
                    "npz_rel_path": f"{seq}.npz",
                    "num_frames": n,
                    "grid_shape": list(grids_np.shape),
                    "fps": fps,
                    "frames": frame_meta,
                }
            )
        total_frames += n
        if args.smoke_batch:
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            print(
                json.dumps(
                    {
                        "smoke_status": "PASS",
                        "seq": seq,
                        "frames": n,
                        "grid_shape": list(grids_np.shape),
                        "finite": True,
                        "peak_vram_mb": round(peak_mb, 1),
                        "duration_s": round(time.time() - t0_all, 2),
                    },
                    indent=2,
                )
            )
            return 0

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
    duration_s = round(time.time() - t0_all, 2)
    manifest = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "stage1_sha256": s1_sha,
        "stage2_sha256": s2_sha,
        "channel_spec_sha256": spec_sha,
        "channel_order": channel_order,
        "grid_shape_per_frame": [len(channel_order), grid_size, grid_size],
        "fps": fps,
        "total_frames": total_frames,
        "peak_vram_mb": round(peak_mb, 1),
        "duration_s": duration_s,
        "sequences": seq_records,
    }
    tmp_m = out_dir / ".manifest.tmp.json"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, out_dir / "manifest.json")
    print(json.dumps({"status": "PASS", "total_frames": total_frames, "duration_s": duration_s, "peak_vram_mb": round(peak_mb, 1)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
