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
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.spatial_crowd_dataset import SpatialCrowdDataset, cached_spatial_collate_fn
from models.backbone_fpn import CrowdFluxBackboneFPN, compute_stage1_losses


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


def _stack_optional_scale(batch: dict, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    smaps = batch["gt_scale_map"]
    smasks = batch["scale_valid_mask"]
    if all(s is None for s in smaps):
        return None, None
    ref = batch["density_map"]
    h, w = ref.shape[-2:]
    s_list, m_list = [], []
    for s, m in zip(smaps, smasks):
        if s is None or m is None:
            s_list.append(torch.zeros((1, h, w), dtype=torch.float32))
            m_list.append(torch.zeros((1, h, w), dtype=torch.uint8))
        else:
            s_list.append(s)
            m_list.append(m)
    return torch.stack(s_list, dim=0).to(device, non_blocking=True), torch.stack(m_list, dim=0).to(device, non_blocking=True)


def _grad_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(total)


def _param_snapshot(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters() if p.requires_grad]


def _update_norm(model: torch.nn.Module, prev: list[torch.Tensor]) -> float:
    total = 0.0
    for p, old in zip((p for p in model.parameters() if p.requires_grad), prev):
        total += float((p.detach() - old).float().pow(2).sum().item())
    return math.sqrt(total)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage1_spatial.yaml"))
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "cache" / "stage1"))
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "advanced_architecture_integration"))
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

    model = CrowdFluxBackboneFPN(
        backbone_name=cfg["model"]["backbone"],
        pretrained=bool(cfg["model"]["pretrained"]),
        fpn_dim=int(cfg["model"]["fpn_dim"]),
        dropout2d=float(cfg["model"]["dropout2d"]),
    ).to(device)

    backbone_params = [p for n, p in model.named_parameters() if "head" not in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "head" in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(cfg["training"]["backbone_lr"])},
            {"params": head_params, "lr": float(cfg["training"]["head_lr"])},
        ],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1

    crop_h = int(cfg["data"]["crop_size"][0])
    train_recs, val_recs = load_cache_records(Path(args.cache_dir))
    train_ds = SpatialCrowdDataset(train_recs, crop_size=crop_h, train=True, scale_range=tuple(cfg["data"]["random_scale_range"]), seed=seed)
    val_ds = SpatialCrowdDataset(val_recs, crop_size=crop_h, train=False, seed=seed)
    sampler = build_weighted_sampler(train_recs, cfg["data"]["dataset_sampling"], seed)

    nw = int(cfg["data"]["num_workers"])
    loader_kw = {"num_workers": nw, "pin_memory": bool(cfg["data"]["pin_memory"] and device.type == "cuda")}
    if nw > 0:
        loader_kw["persistent_workers"] = bool(cfg["data"]["persistent_workers"])
        loader_kw["prefetch_factor"] = int(cfg["data"]["prefetch_factor"])

    train_loader = DataLoader(train_ds, batch_size=int(cfg["training"]["batch_size"]), sampler=sampler, collate_fn=cached_spatial_collate_fn, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=cached_spatial_collate_fn, num_workers=0)

    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    run_dir = Path(args.run_dir)
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    git_hash = subprocess.getoutput("git rev-parse --short HEAD").strip()

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        t0 = time.time()
        tr_loss, tr_cnt, tr_pat, tr_scl, tr_mae, steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0
        for idx, batch in enumerate(train_loader, 1):
            img = batch["image"].to(device, non_blocking=True)
            gt_d = batch["density_map"].to(device, non_blocking=True)
            gt_s, mask_s = _stack_optional_scale(batch, device)

            optimizer.zero_grad(set_to_none=True)
            prev_params = _param_snapshot(model)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                out = model(img)
            losses = compute_stage1_losses(
                out["density"],
                gt_d,
                out["scale_map"],
                gt_s,
                mask_s,
                patch_grids=tuple(cfg["loss"]["patch_grids"]),
                count_weight=float(cfg["loss"]["count_weight"]),
                patch_weight=float(cfg["loss"]["patch_weight"]),
                scale_weight=float(cfg["loss"]["scale_weight"]),
                scale_smooth_weight=float(cfg["loss"]["scale_smooth_weight"]),
                count_norm_const=float(cfg["loss"]["count_normalization_constant"]),
            )
            loss = losses["total_loss"]
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                gnorm = _grad_norm(model)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                gnorm = _grad_norm(model)
                optimizer.step()

            unorm = _update_norm(model, prev_params)
            pred_d = out["density"].detach().float()
            gt_f = gt_d.detach().float()
            batch_mae = float((pred_d.sum(dim=(1, 2, 3)) - gt_f.sum(dim=(1, 2, 3))).abs().mean().item())
            tr_loss += float(loss.item())
            tr_cnt += float(losses["count_loss"].item())
            tr_pat += float(losses["patch_loss"].item())
            tr_scl += float(losses["scale_loss"].item())
            tr_mae += batch_mae
            steps += 1

            if args.max_iters:
                telem = {
                    "iter": idx,
                    "dataset": batch["dataset"],
                    "pred_sum": round(float(pred_d.sum(dim=(1, 2, 3)).mean()), 2),
                    "gt_sum": round(float(gt_f.sum(dim=(1, 2, 3)).mean()), 2),
                    "count_loss": round(float(losses["count_loss"].item()), 4),
                    "patch_loss": round(float(losses["patch_loss"].item()), 4),
                    "scale_loss": round(float(losses["scale_loss"].item()), 4),
                    "total_loss": round(float(loss.item()), 4),
                    "grad_norm": round(gnorm, 4),
                    "update_norm": round(unorm, 6),
                    "nonzero_pred_frac": round(float((pred_d > 1e-6).float().mean()), 4),
                }
                print(json.dumps(telem), flush=True)
                if steps >= args.max_iters:
                    break

        model.eval()
        val_loss, mae_sum, sq_sum, val_n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                img = batch["image"].to(device, non_blocking=True)
                gt_d = batch["density_map"].to(device, non_blocking=True)
                gt_s, mask_s = _stack_optional_scale(batch, device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out = model(img)
                vl = compute_stage1_losses(
                    out["density"],
                    gt_d,
                    out["scale_map"],
                    gt_s,
                    mask_s,
                    patch_grids=tuple(cfg["loss"]["patch_grids"]),
                    count_weight=float(cfg["loss"]["count_weight"]),
                    patch_weight=float(cfg["loss"]["patch_weight"]),
                    scale_weight=float(cfg["loss"]["scale_weight"]),
                    scale_smooth_weight=float(cfg["loss"]["scale_smooth_weight"]),
                    count_norm_const=float(cfg["loss"]["count_normalization_constant"]),
                )
                val_loss += float(vl["total_loss"].item())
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
            "train_count_loss": round(tr_cnt / max(1, steps), 4),
            "train_patch_loss": round(tr_pat / max(1, steps), 4),
            "train_scale_loss": round(tr_scl / max(1, steps), 4),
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
