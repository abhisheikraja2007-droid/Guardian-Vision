import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.spatial_crowd_dataset import SpatialCrowdDataset, cached_spatial_collate_fn
from models.backbone_fpn import BackboneFPN


class Stage1SpatialNet(nn.Module):
    def __init__(self, base_channels: int = 32, fpn_channels: int = 128, dropout2d: float = 0.15):
        super().__init__()
        self.backbone = BackboneFPN(3, base_channels, fpn_channels)
        self.density_head = nn.Sequential(
            nn.Conv2d(fpn_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout2d),
            nn.Conv2d(64, 1, 1),
            nn.Softplus(beta=1.0),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(fpn_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout2d),
            nn.Conv2d(64, 1, 1),
            nn.Softplus(beta=1.0),
        )
        nn.init.constant_(self.density_head[3].bias, -4.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        p2 = feats["p2"]
        d_low = self.density_head(p2)
        s_low = self.scale_head(p2)
        density = F.interpolate(d_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        area_ratio = (d_low.shape[-2] * d_low.shape[-1]) / float(x.shape[-2] * x.shape[-1])
        density = density * area_ratio
        scale = F.interpolate(s_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"density": density, "scale": scale}


def compute_stage1_loss(
    pred_density: torch.Tensor,
    gt_density: torch.Tensor,
    pixel_weight: float = 1.0,
    count_weight: float = 1.0,
    count_norm_const: float = 10.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pred_f = pred_density.float()
    gt_f = gt_density.float()
    pixel_loss = (pred_f - gt_f).pow(2).sum(dim=(1, 2, 3)).mean()
    pred_count = pred_f.sum(dim=(1, 2, 3))
    gt_count = gt_f.sum(dim=(1, 2, 3))
    count_loss = ((pred_count - gt_count).abs() / (gt_count + count_norm_const)).mean()
    total_loss = pixel_weight * pixel_loss + count_weight * count_loss
    return total_loss, pixel_loss, count_loss


def save_checkpoint_atomic(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_cache_records(cache_dir: Path) -> tuple[list[dict], list[dict]]:
    idx_path = cache_dir / "cache_index.json"
    data = json.loads(idx_path.read_text(encoding="utf-8"))
    train_recs, val_recs = [], []
    for rec in data["records"]:
        if rec["split"] == "train":
            train_recs.append(rec)
        elif rec["split"] == "valid":
            val_recs.append(rec)
    return train_recs, val_recs


def build_weighted_sampler(train_recs: list[dict], sampling_cfg: dict, seed: int) -> WeightedRandomSampler:
    counts = {"jhu_crowd": 0, "shanghaitech_A": 0, "shanghaitech_B": 0}
    keys = []
    for r in train_recs:
        if r["dataset"] == "jhu_crowd":
            k = "jhu_crowd"
        elif "part_A" in r["sample_id"]:
            k = "shanghaitech_A"
        else:
            k = "shanghaitech_B"
        counts[k] += 1
        keys.append(k)
    weights = [float(sampling_cfg[k]) / max(1, counts[k]) for k in keys]
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights=weights, num_samples=len(train_recs), replacement=True, generator=gen)


def _grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def _param_snapshot(model: nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def _update_norm(model: nn.Module, prev: list[torch.Tensor]) -> float:
    total = 0.0
    for p, old in zip((p for p in model.parameters() if p.requires_grad), prev):
        total += float((p.detach() - old).float().pow(2).sum().item())
    return math.sqrt(total)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage1_spatial.yaml"))
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "cache" / "stage1"))
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "stage1_spatial_recovery"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and cfg["hardware"]["device"] == "cuda" else "cpu")
    use_amp = bool(cfg["hardware"]["mixed_precision"] and device.type == "cuda")
    amp_dtype = torch.bfloat16 if cfg["hardware"]["amp_dtype"] == "bfloat16" and torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    model = Stage1SpatialNet(
        base_channels=cfg["model"]["base_channels"],
        fpn_channels=cfg["model"]["fpn_channels"],
        dropout2d=cfg["regularization"]["dropout2d"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": cfg["optimizer"]["backbone_lr"]},
            {"params": model.density_head.parameters(), "lr": cfg["optimizer"]["head_lr"]},
            {"params": model.scale_head.parameters(), "lr": cfg["optimizer"]["head_lr"]},
        ],
        weight_decay=cfg["optimizer"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1

    train_recs, val_recs = load_cache_records(Path(args.cache_dir))
    train_ds = SpatialCrowdDataset(train_recs, crop_size=cfg["data"]["crop_size"], train=True, seed=seed)
    val_ds = SpatialCrowdDataset(val_recs, crop_size=cfg["data"]["crop_size"], train=False, seed=seed)
    sampler = build_weighted_sampler(train_recs, cfg["sampling"], seed)

    nw = int(cfg["data"]["num_workers"])
    loader_kw = {"num_workers": nw, "pin_memory": bool(cfg["data"]["pin_memory"] and device.type == "cuda")}
    if nw > 0:
        loader_kw["persistent_workers"] = bool(cfg["data"]["persistent_workers"])
        loader_kw["prefetch_factor"] = int(cfg["data"]["prefetch_factor"])

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], sampler=sampler, collate_fn=cached_spatial_collate_fn, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=cached_spatial_collate_fn, num_workers=0)

    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    run_dir = Path(args.run_dir)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    git_hash = subprocess.getoutput("git rev-parse --short HEAD").strip()

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        t0 = time.time()
        tr_loss, tr_pix, tr_cnt, tr_mae, steps = 0.0, 0.0, 0.0, 0.0, 0
        for idx, batch in enumerate(train_loader, 1):
            img = batch["image"].to(device, non_blocking=True)
            gt_d = batch["density_map"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            prev_params = _param_snapshot(model)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(img)
            loss, pix_l, cnt_l = compute_stage1_loss(
                out["density"],
                gt_d,
                pixel_weight=cfg["loss"]["pixel_weight"],
                count_weight=cfg["loss"]["count_weight"],
                count_norm_const=cfg["loss"]["count_normalization_constant"],
            )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                gnorm = _grad_norm(model)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip_norm"])
                gnorm = _grad_norm(model)
                optimizer.step()

            unorm = _update_norm(model, prev_params)
            pred_d = out["density"].detach().float()
            gt_f = gt_d.detach().float()
            batch_mae = float((pred_d.sum(dim=(1, 2, 3)) - gt_f.sum(dim=(1, 2, 3))).abs().mean().item())
            tr_loss += float(loss.item())
            tr_pix += float(pix_l.item())
            tr_cnt += float(cnt_l.item())
            tr_mae += batch_mae
            steps += 1

            if args.max_iters:
                telem = {
                    "iter": idx,
                    "dataset": batch["dataset"],
                    "pred_min": round(float(pred_d.min()), 6),
                    "pred_max": round(float(pred_d.max()), 6),
                    "pred_mean": round(float(pred_d.mean()), 6),
                    "pred_sum": round(float(pred_d.sum(dim=(1, 2, 3)).mean()), 2),
                    "gt_sum": round(float(gt_f.sum(dim=(1, 2, 3)).mean()), 2),
                    "pixel_loss": round(float(pix_l.item()), 4),
                    "count_loss": round(float(cnt_l.item()), 4),
                    "total_loss": round(float(loss.item()), 4),
                    "grad_norm": round(gnorm, 4),
                    "update_norm": round(unorm, 6),
                    "nonzero_pred_frac": round(float((pred_d > 1e-6).float().mean()), 4),
                }
                print(json.dumps(telem), flush=True)
                if steps >= args.max_iters:
                    break

        model.eval()
        val_loss, val_pix, val_cnt, mae_sum, sq_sum, val_n = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device, non_blocking=True)
                gt_d = batch["density_map"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(img)
                vl, vp, vc = compute_stage1_loss(
                    out["density"],
                    gt_d,
                    pixel_weight=cfg["loss"]["pixel_weight"],
                    count_weight=cfg["loss"]["count_weight"],
                    count_norm_const=cfg["loss"]["count_normalization_constant"],
                )
                val_loss += float(vl.item())
                val_pix += float(vp.item())
                val_cnt += float(vc.item())
                err = abs(float(out["density"].sum().item()) - float(gt_d.sum().item()))
                mae_sum += err
                sq_sum += err * err
                val_n += 1
                if args.max_iters and val_n >= 20:
                    break

        mae = mae_sum / max(1, val_n)
        rmse = math.sqrt(sq_sum / max(1, val_n))
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        dt = time.time() - t0
        summary = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, steps), 4),
            "train_pixel_loss": round(tr_pix / max(1, steps), 4),
            "train_count_loss": round(tr_cnt / max(1, steps), 4),
            "train_MAE": round(tr_mae / max(1, steps), 2),
            "val_loss": round(val_loss / max(1, val_n), 4),
            "val_MAE": round(mae, 2),
            "val_RMSE": round(rmse, 2),
            "peak_vram_mb": round(peak_mb, 1),
            "duration_s": round(dt, 2),
        }
        print("EPOCH_SUMMARY", json.dumps(summary), flush=True)
        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "seed": seed,
            "git_commit": git_hash,
            "val_MAE": mae,
            "val_RMSE": rmse,
        }
        save_checkpoint_atomic(ckpt, run_dir / "checkpoints" / "last_model.pt")
        if mae < best_mae:
            best_mae = mae
            save_checkpoint_atomic(ckpt, run_dir / "checkpoints" / "best_model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
