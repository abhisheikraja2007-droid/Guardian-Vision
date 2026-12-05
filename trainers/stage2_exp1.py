import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import (
    CoarseToFineCorrelationContinuity,
    compute_stage2_exp1_loss,
    prepare_photometric_rgb,
    warp_grid_units,
)
from trainers.stage2_continuity import (
    HT21PairDataset,
    _worker_init_fn,
    save_stage2_checkpoint_atomic,
    sha256_file,
)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
        return out
    except Exception:
        return "unknown"


def _grad_norm(module: torch.nn.Module) -> float:
    sq = 0.0
    for p in module.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float((g * g).sum().item())
    return float(sq**0.5)


def freeze_spatial_completely(spatial_model: CrowdFluxBackboneFPN) -> None:
    spatial_model.eval()
    for p in spatial_model.parameters():
        p.requires_grad = False


def main() -> int:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net Stage 2 Exp1 Trainer")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "runs" / "stage2_exp1" / "configs" / "stage2_exp1.yaml"))
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "stage2_exp1"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and cfg["training"]["amp_dtype"] == "bfloat16" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    s1_path = PROJECT_ROOT / cfg["model"]["stage1_checkpoint"]
    if not s1_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 checkpoint: {s1_path}")
    s1_sha = sha256_file(s1_path)
    expected_sha = cfg["model"].get("stage1_sha256")
    if expected_sha and s1_sha.lower() != expected_sha.lower():
        raise ValueError(f"Stage 1 SHA-256 mismatch: {s1_sha} != {expected_sha}")

    s1_ckpt = torch.load(s1_path, map_location=device, weights_only=False)
    spatial_model = CrowdFluxBackboneFPN(
        backbone_name=s1_ckpt["backbone"],
        pretrained=False,
        fpn_dim=int(s1_ckpt.get("fpn_dim", 128)),
        dropout2d=float(s1_ckpt.get("config", {}).get("model", {}).get("dropout2d", 0.15)),
    ).to(device)
    spatial_model.load_state_dict(s1_ckpt["model_state"], strict=True)
    freeze_spatial_completely(spatial_model)

    corr_model = CoarseToFineCorrelationContinuity(
        in_channels=int(s1_ckpt.get("fpn_dim", 128)),
        max_displacement=int(cfg["model"].get("max_displacement", 3)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        [{"params": list(corr_model.parameters()), "lr": float(cfg["training"]["corr_lr"])}],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    global_iter = 0
    best_val_loss = float("inf")
    if args.resume:
        rckpt = torch.load(args.resume, map_location=device, weights_only=False)
        spatial_model.load_state_dict(rckpt["spatial_state"], strict=True)
        freeze_spatial_completely(spatial_model)
        corr_model.load_state_dict(rckpt["corr_state"], strict=True)
        optimizer.load_state_dict(rckpt["optimizer_state"])
        if use_scaler and "scaler_state" in rckpt:
            scaler.load_state_dict(rckpt["scaler_state"])
        start_epoch = int(rckpt["epoch"]) + 1
        global_iter = int(rckpt.get("iteration", 0))
        best_val_loss = float(rckpt.get("best_val_loss", float("inf")))
        rng_state = rckpt.get("rng_state")
        if rng_state:
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"].cpu())

    res = tuple(cfg["data"]["resolution"])
    cache_dir = (PROJECT_ROOT / cfg["data"]["cache_dir"]) if cfg["data"].get("use_cache", False) else None
    source_fps = float(cfg["data"].get("source_fps", 25))
    random_train_stride = bool(cfg["data"].get("random_train_stride", True))
    val_strides = [int(s) for s in cfg["data"].get("val_strides", [1, 3])]

    train_ds = HT21PairDataset(
        cfg["data"]["train_scenes"],
        cfg["data"]["frame_strides"],
        resolution=res,
        random_stride=random_train_stride,
        cache_dir=cache_dir,
        seed=seed,
        source_fps=source_fps,
    )
    val_ds = HT21PairDataset(
        cfg["data"]["val_scenes"],
        val_strides,
        resolution=res,
        random_stride=False,
        cache_dir=cache_dir,
        seed=seed,
        source_fps=source_fps,
    )
    nw = int(cfg["data"]["num_workers"])
    lkw: dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": bool(cfg["data"]["pin_memory"] and device.type == "cuda"),
    }
    if nw > 0:
        lkw["persistent_workers"] = False
        lkw["prefetch_factor"] = 2
        lkw["worker_init_fn"] = _worker_init_fn
    bs = int(cfg["training"]["batch_size"])
    shuffle_gen = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=shuffle_gen, **lkw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=min(2, nw), pin_memory=lkw["pin_memory"])

    total_epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    max_iters = args.max_iters if args.max_iters is not None else cfg["training"].get("max_iters")
    accum = int(cfg["training"]["grad_accum_steps"])
    run_dir = Path(args.run_dir)
    for d in ("checkpoints", "logs", "reports", "diagnostics"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)

    loss_cfg = cfg["loss"]
    git_rev = _git_commit()

    for epoch in range(start_epoch, total_epochs + 1):
        train_ds.set_epoch(epoch)
        shuffle_gen.manual_seed(seed + epoch)
        freeze_spatial_completely(spatial_model)
        corr_model.train()

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        totals = {
            "total": 0.0,
            "photo": 0.0,
            "feat": 0.0,
            "cont": 0.0,
            "fold": 0.0,
            "smooth": 0.0,
            "valid_fwd": 0.0,
            "valid_bwd": 0.0,
            "inb_fwd": 0.0,
            "det_min": 1.0,
            "det_mean": 0.0,
            "g_fwd": 0.0,
            "g_bwd": 0.0,
            "g_corr": 0.0,
            "g_proj": 0.0,
            "flow_fwd_mag": 0.0,
            "flow_bwd_mag": 0.0,
        }
        steps = 0
        train_samples = 0
        stride_counts: dict[str, int] = {}
        data_wait_s = 0.0
        compute_s = 0.0
        t_iter = time.time()

        for idx, batch in enumerate(train_loader, 1):
            data_wait_s += time.time() - t_iter
            t_comp = time.time()
            for st_val in batch["stride"].tolist():
                k = str(int(st_val))
                stride_counts[k] = stride_counts.get(k, 0) + 1
            train_samples += int(batch["img_t"].shape[0])

            img_t = batch["img_t"].to(device, non_blocking=True)
            img_t1 = batch["img_t1"].to(device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out_t = spatial_model(img_t)
                    out_t1 = spatial_model(img_t1)
                p2_t = out_t["p2"].detach()
                p2_t1 = out_t1["p2"].detach()
                rho_t = out_t["density"].detach()
                rho_t1 = out_t1["density"].detach()
                rgb_t = prepare_photometric_rgb(img_t, p2_t.shape[-2:])
                rgb_t1 = prepare_photometric_rgb(img_t1, p2_t1.shape[-2:])

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                flows = corr_model(p2_t, p2_t1)

            losses = compute_stage2_exp1_loss(
                rgb_t,
                rgb_t1,
                rho_t,
                rho_t1,
                p2_t,
                p2_t1,
                flows["flow_fwd"],
                flows["flow_bwd"],
                photo_weight=float(loss_cfg["photo_weight"]),
                feature_cosine_weight=float(loss_cfg["feature_cosine_weight"]),
                continuity_weight=float(loss_cfg["continuity_weight"]),
                fold_weight=float(loss_cfg["fold_weight"]),
                smoothness_weight=float(loss_cfg["smoothness_weight"]),
                fold_tau=float(loss_cfg["fold_tau"]),
                fb_thresh=float(loss_cfg["fb_thresh"]),
            )
            loss = losses["total_loss"] / float(accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if idx % accum == 0 or idx == len(train_loader) or (max_iters and idx >= max_iters):
                if use_scaler:
                    scaler.unscale_(optimizer)
                totals["g_fwd"] += _grad_norm(corr_model.flow_fwd_head)
                totals["g_bwd"] += _grad_norm(corr_model.flow_bwd_head)
                totals["g_corr"] += _grad_norm(corr_model.corr)
                totals["g_proj"] += _grad_norm(corr_model.coarse_proj)
                torch.nn.utils.clip_grad_norm_(corr_model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_iter += 1

            with torch.no_grad():
                fmag = torch.norm(flows["flow_fwd"].float(), dim=1).mean().item()
                bmag = torch.norm(flows["flow_bwd"].float(), dim=1).mean().item()
            totals["total"] += float(losses["total_loss"].item())
            totals["photo"] += float(losses["photo_loss"].item())
            totals["feat"] += float(losses["feature_cosine_loss"].item())
            totals["cont"] += float(losses["continuity_loss"].item())
            totals["fold"] += float(losses["fold_loss"].item())
            totals["smooth"] += float(losses["smoothness_loss"].item())
            totals["valid_fwd"] += float(losses["valid_ratio_fwd"].item())
            totals["valid_bwd"] += float(losses["valid_ratio_bwd"].item())
            totals["inb_fwd"] += float(losses["in_bounds_ratio_fwd"].item())
            totals["det_min"] = min(totals["det_min"], float(losses["det_j_min"].item()))
            totals["det_mean"] += float(losses["det_j_mean"].item())
            totals["flow_fwd_mag"] += float(fmag)
            totals["flow_bwd_mag"] += float(bmag)

            steps += 1
            compute_s += time.time() - t_comp
            t_iter = time.time()
            if max_iters and steps >= max_iters:
                break

        corr_model.eval()
        val_tot, val_photo, val_feat, val_cont, val_n, val_samples = 0.0, 0.0, 0.0, 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                val_samples += int(batch["img_t"].shape[0])
                img_t = batch["img_t"].to(device, non_blocking=True)
                img_t1 = batch["img_t1"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out_t = spatial_model(img_t)
                    out_t1 = spatial_model(img_t1)
                    p2_t, p2_t1 = out_t["p2"], out_t1["p2"]
                    rho_t, rho_t1 = out_t["density"], out_t1["density"]
                    rgb_t = prepare_photometric_rgb(img_t, p2_t.shape[-2:])
                    rgb_t1 = prepare_photometric_rgb(img_t1, p2_t1.shape[-2:])
                    flows = corr_model(p2_t, p2_t1)
                vl = compute_stage2_exp1_loss(
                    rgb_t,
                    rgb_t1,
                    rho_t,
                    rho_t1,
                    p2_t,
                    p2_t1,
                    flows["flow_fwd"],
                    flows["flow_bwd"],
                    photo_weight=float(loss_cfg["photo_weight"]),
                    feature_cosine_weight=float(loss_cfg["feature_cosine_weight"]),
                    continuity_weight=float(loss_cfg["continuity_weight"]),
                    fold_weight=float(loss_cfg["fold_weight"]),
                    smoothness_weight=float(loss_cfg["smoothness_weight"]),
                    fold_tau=float(loss_cfg["fold_tau"]),
                    fb_thresh=float(loss_cfg["fb_thresh"]),
                )
                val_tot += float(vl["total_loss"].item())
                val_photo += float(vl["photo_loss"].item())
                val_feat += float(vl["feature_cosine_loss"].item())
                val_cont += float(vl["continuity_loss"].item())
                val_n += 1
                if max_iters and val_n >= 10:
                    break

        val_loss = val_tot / max(1, val_n)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        dt = time.time() - t0
        s = max(1, steps)
        summary = {
            "experiment_id": "stage2_exp1",
            "epoch": epoch,
            "iteration": global_iter,
            "train_loss": round(totals["total"] / s, 5),
            "loss_photo": round(totals["photo"] / s, 5),
            "loss_feat": round(totals["feat"] / s, 5),
            "loss_continuity": round(totals["cont"] / s, 5),
            "loss_fold": round(totals["fold"] / s, 5),
            "loss_smooth": round(totals["smooth"] / s, 5),
            "val_loss": round(val_loss, 5),
            "val_loss_photo": round(val_photo / max(1, val_n), 5),
            "val_loss_feat": round(val_feat / max(1, val_n), 5),
            "val_loss_continuity": round(val_cont / max(1, val_n), 5),
            "valid_ratio_fwd": round(totals["valid_fwd"] / s, 4),
            "valid_ratio_bwd": round(totals["valid_bwd"] / s, 4),
            "in_bounds_ratio_fwd": round(totals["inb_fwd"] / s, 4),
            "det_j_min": round(totals["det_min"], 4),
            "det_j_mean": round(totals["det_mean"] / s, 4),
            "flow_fwd_mag_mean": round(totals["flow_fwd_mag"] / s, 4),
            "flow_bwd_mag_mean": round(totals["flow_bwd_mag"] / s, 4),
            "grad_norm_flow_fwd_head": round(totals["g_fwd"] / s, 5),
            "grad_norm_flow_bwd_head": round(totals["g_bwd"] / s, 5),
            "grad_norm_temporal_correlation": round(totals["g_corr"] / s, 5),
            "grad_norm_temporal_projection": round(totals["g_proj"] / s, 5),
            "peak_vram_mb": round(peak_mb, 1),
            "duration_s": round(dt, 2),
            "data_wait_s": round(data_wait_s, 2),
            "compute_s": round(compute_s, 2),
            "train_samples": train_samples,
            "val_samples": val_samples,
            "stride_counts": stride_counts,
        }
        print("STAGE2_EXP1_EPOCH", json.dumps(summary), flush=True)
        with open(run_dir / "logs" / "metrics.jsonl", "a", encoding="utf-8") as mf:
            mf.write(json.dumps(summary) + "\n")
        (run_dir / "reports" / "epoch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        ckpt_out = {
            "experiment_id": "stage2_exp1",
            "epoch": epoch,
            "iteration": global_iter,
            "spatial_state": spatial_model.state_dict(),
            "corr_state": corr_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "stage1_sha256": s1_sha,
            "git_commit": git_rev,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            },
            "config": cfg,
        }
        if use_scaler:
            ckpt_out["scaler_state"] = scaler.state_dict()
        save_stage2_checkpoint_atomic(ckpt_out, run_dir / "checkpoints" / "last_model.pt")
        if is_best:
            save_stage2_checkpoint_atomic(ckpt_out, run_dir / "checkpoints" / "best_model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
