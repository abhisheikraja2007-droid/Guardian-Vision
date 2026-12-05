import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.temporal_extrapolator import CrowdTemporalExtrapolator
from models.temporal_gru import TemporalGRU
from trainers.stage2_continuity import save_stage2_checkpoint_atomic


class Stage3TemporalForecaster(nn.Module):
    """Legacy pooled-feature forecaster kept for backward test compatibility."""

    def __init__(
        self,
        in_channels: int = 128,
        grid_size: int = 16,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        num_horizons: int = 3,
        noise_std: float = 0.05,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_horizons = num_horizons
        self.noise_std = noise_std
        self.proj = nn.Linear(in_channels, hidden_dim)
        self.gru = TemporalGRU(input_dim=hidden_dim, hidden_dim=hidden_dim, num_layers=num_layers)
        self.drop = nn.Dropout(p=dropout)
        self.horizon_head = nn.Linear(hidden_dim, num_horizons * grid_size * grid_size)

    def forward(self, pooled_seq: torch.Tensor) -> torch.Tensor:
        b, _, _, _, _ = pooled_seq.shape
        x = pooled_seq.mean(dim=(-2, -1))
        if self.training and self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std
        x = torch.relu(self.proj(x))
        out, _ = self.gru(x)
        last = self.drop(out[:, -1, :])
        pred = self.horizon_head(last).view(b, self.num_horizons, self.grid_size, self.grid_size)
        return torch.nn.functional.softplus(pred)


def compute_horizon_frame_offsets(horizons_sec: list[float], fps: float = 25.0, frame_stride: int = 6) -> list[int]:
    dt_step = float(frame_stride) / float(fps)
    return [max(1, int(round(h / dt_step))) for h in horizons_sec]


def maybe_apply_synthetic_socialforce_surge(
    grid_seq: np.ndarray,
    prob: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    applied = bool(rng.random() < prob)
    if not applied:
        return grid_seq, {"synthetic_surge": False, "source": "real"}
    out = grid_seq.copy()
    t, _, g, _ = out.shape
    cx, cy = int(rng.integers(2, max(3, g - 2))), int(rng.integers(2, max(3, g - 2)))
    out[t // 2 :, :, cy - 1 : cy + 2, cx - 1 : cx + 2] *= 1.5
    return out, {"synthetic_surge": True, "source": "synthetic_surge_augmentation", "seed": seed}


def build_sequence_windows(
    cache_dir: Path,
    scenes: list[str],
    seq_len: int = 32,
    frame_stride: int = 6,
    horizons_sec: list[float] = (2.0, 3.5, 5.0),
    max_mismatch_sec: float = 0.15,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    seq_grids: dict[str, np.ndarray] = {}
    windows: list[dict[str, Any]] = []
    span = (seq_len - 1) * frame_stride

    for seq in sorted(scenes):
        d = np.load(cache_dir / f"{seq}.npz")
        grids = d["grids"].astype(np.float32)  # (N, 8, 16, 16)
        ts = d["timestamps"].astype(np.float64)
        fids = d["frame_ids"].astype(np.int32)
        seq_grids[seq] = grids
        n = len(grids)

        for start in range(0, n - span):
            idxs = [start + k * frame_stride for k in range(seq_len)]
            last_idx = idxs[-1]
            t_last = float(ts[last_idx])
            target_idxs: list[int] = []
            target_mask: list[float] = []
            for h in horizons_sec:
                t_goal = t_last + float(h)
                pos = int(np.searchsorted(ts, t_goal))
                best_j = -1
                best_err = float("inf")
                for cand in (pos - 1, pos, pos + 1):
                    if last_idx < cand < n:
                        err = abs(float(ts[cand]) - t_goal)
                        if err < best_err:
                            best_err = err
                            best_j = cand
                if best_j != -1 and best_err <= max_mismatch_sec:
                    target_idxs.append(best_j)
                    target_mask.append(1.0)
                else:
                    target_idxs.append(last_idx)
                    target_mask.append(0.0)
            if sum(target_mask) <= 0.0:
                continue
            windows.append(
                {
                    "seq": seq,
                    "idxs": idxs,
                    "last_idx": last_idx,
                    "last_fid": int(fids[last_idx]),
                    "window_dt_sec": round(t_last - float(ts[idxs[0]]), 4),
                    "target_idxs": target_idxs,
                    "target_mask": target_mask,
                }
            )
    return seq_grids, windows


class Stage3CachedGridDataset(Dataset):
    def __init__(
        self,
        seq_grids: dict[str, np.ndarray],
        windows: list[dict[str, Any]],
        aug_prob: float = 0.0,
        seed: int = 42,
    ):
        self.seq_grids = seq_grids
        self.windows = windows
        self.aug_prob = float(aug_prob)
        self.seed = int(seed)
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        w = self.windows[idx]
        g = self.seq_grids[w["seq"]]
        x = g[w["idxs"]].copy()  # (T, C, 16, 16)
        y = g[w["target_idxs"]].copy()  # (K, C, 16, 16)
        mask = np.array(w["target_mask"], dtype=np.float32)

        is_syn = 0
        if self.aug_prob > 0.0:
            aug_seed = (self.seed * 1_000_003) + (self.epoch * 100_003) + idx
            rng = np.random.default_rng(aug_seed)
            if rng.random() < self.aug_prob:
                is_syn = 1
                t, _, gs, _ = x.shape
                cx, cy = int(rng.integers(2, max(3, gs - 2))), int(rng.integers(2, max(3, gs - 2)))
                x[t // 2 :, 0, cy - 1 : cy + 2, cx - 1 : cx + 2] *= 1.5
                x[t // 2 :, 4, cy - 1 : cy + 2, cx - 1 : cx + 2] *= 1.5
                y[:, 0, cy - 1 : cy + 2, cx - 1 : cx + 2] *= 1.5
                y[:, 4, cy - 1 : cy + 2, cx - 1 : cx + 2] *= 1.5

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(y),
            "mask": torch.from_numpy(mask),
            "is_synthetic": is_syn,
            "seq": w["seq"],
        }


def split_train_internal_val(
    windows: list[dict[str, Any]],
    val_frac: float = 0.15,
    gap_windows: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_seq: dict[str, list[dict[str, Any]]] = {}
    for w in windows:
        by_seq.setdefault(w["seq"], []).append(w)
    tr, va = [], []
    for seq in sorted(by_seq.keys()):
        ws = by_seq[seq]
        n = len(ws)
        val_n = max(1, int(round(n * val_frac)))
        tr_end = max(1, n - val_n - gap_windows)
        tr.extend(ws[:tr_end])
        va.extend(ws[n - val_n :])
    return tr, va


def compute_channel_scales(seq_grids: dict[str, np.ndarray], train_windows: list[dict[str, Any]]) -> np.ndarray:
    seen_seqs = sorted({w["seq"] for w in train_windows})
    stacked = np.concatenate([seq_grids[s] for s in seen_seqs], axis=0)  # (M, 8, 16, 16)
    stds = stacked.std(axis=(0, 2, 3)).astype(np.float32)
    return np.maximum(stds, 1e-3)


def compute_masked_horizon_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    # preds/targets: (B, K, C, H, W), mask: (B, K), scales: (1, 1, C, 1, 1)
    diff = (preds - targets).abs() / scales
    m = mask[:, :, None, None, None]
    denom = m.sum() * preds.shape[2] * preds.shape[3] * preds.shape[4] + 1e-8
    total = (diff * m).sum() / denom

    stats: dict[str, float] = {}
    with torch.no_grad():
        raw_diff = (preds - targets).abs()
        for k_idx in range(preds.shape[1]):
            mk = mask[:, k_idx : k_idx + 1, None, None]
            dk = mk.sum() * preds.shape[3] * preds.shape[4] + 1e-8
            stats[f"h{k_idx}_norm_l1"] = float(((diff[:, k_idx] * mk).sum() / (dk * preds.shape[2])).item())
            stats[f"h{k_idx}_rho_mae"] = float(((raw_diff[:, k_idx, 0:1] * mk).sum() / dk).item())
            stats[f"h{k_idx}_vx_mae"] = float(((raw_diff[:, k_idx, 1:2] * mk).sum() / dk).item())
            stats[f"h{k_idx}_rcrush_mae"] = float(((raw_diff[:, k_idx, 4:5] * mk).sum() / dk).item())
    return total, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net Stage 3 Temporal Forecaster")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage3_temporal.yaml"))
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "stage3_temporal"))
    parser.add_argument("--validate-cpu", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    horizons = [float(h) for h in cfg["data"]["horizons_sec"]]
    if args.validate_cpu:
        model = CrowdTemporalExtrapolator(
            in_channels=int(cfg["model"]["in_channels"]),
            grid_size=int(cfg["model"]["grid_size"]),
            hidden_dim=int(cfg["model"]["hidden_dim"]),
            num_layers=int(cfg["model"]["num_layers"]),
            dropout=float(cfg["model"]["dropout"]),
            num_horizons=len(horizons),
            noise_std=float(cfg["regularization"]["pooled_feature_noise_std"]),
        )
        x = torch.randn(2, int(cfg["data"]["seq_len"]), int(cfg["model"]["in_channels"]), 16, 16)
        y = model(x)
        print(json.dumps({"status": "CPU_OK", "arch": "CrowdTemporalExtrapolator", "output_shape": list(y.shape)}, indent=2))
        return 0

    seed = int(cfg["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = PROJECT_ROOT / cfg["data"]["grid_cache_dir"]
    train_scenes = list(cfg["data"]["train_scenes"])
    seq_grids, all_train_windows = build_sequence_windows(
        cache_dir,
        train_scenes,
        seq_len=int(cfg["data"]["seq_len"]),
        frame_stride=int(cfg["data"]["frame_stride"]),
        horizons_sec=horizons,
        max_mismatch_sec=float(cfg["data"]["max_timestamp_mismatch_sec"]),
    )
    tr_windows, va_windows = split_train_internal_val(
        all_train_windows,
        val_frac=float(cfg["data"].get("internal_val_frac", 0.15)),
        gap_windows=200,
    )
    scales_np = compute_channel_scales(seq_grids, tr_windows)
    scales_t = torch.from_numpy(scales_np).to(device).view(1, 1, -1, 1, 1)

    tr_ds = Stage3CachedGridDataset(
        seq_grids,
        tr_windows,
        aug_prob=float(cfg["augmentation"]["socialforce_surge_prob"]),
        seed=seed,
    )
    va_ds = Stage3CachedGridDataset(seq_grids, va_windows, aug_prob=0.0, seed=seed)
    bs = int(cfg["training"]["batch_size"])
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=0)
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False, num_workers=0)

    model = CrowdTemporalExtrapolator(
        in_channels=int(cfg["model"]["in_channels"]),
        grid_size=int(cfg["model"]["grid_size"]),
        hidden_dim=int(cfg["model"]["hidden_dim"]),
        num_layers=int(cfg["model"]["num_layers"]),
        dropout=float(cfg["model"]["dropout"]),
        num_horizons=len(horizons),
        noise_std=float(cfg["regularization"]["pooled_feature_noise_std"]),
    ).to(device)

    total_epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["lr"]), weight_decay=float(cfg["training"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)

    run_dir = Path(args.run_dir)
    for d in ("checkpoints", "logs", "reports"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)

    best_val = float("inf")
    patience = int(cfg["training"].get("early_stopping_patience", 10))
    no_improve = 0

    for epoch in range(1, total_epochs + 1):
        tr_ds.set_epoch(epoch)
        model.train()
        t0 = time.time()
        tr_loss_sum, syn_count, tot_count, steps = 0.0, 0, 0, 0
        for batch in tr_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            m = batch["mask"].to(device)
            syn_count += int(batch["is_synthetic"].sum().item())
            tot_count += int(x.shape[0])

            optimizer.zero_grad(set_to_none=True)
            preds = model(x)
            loss, _ = compute_masked_horizon_loss(preds, y, m, scales_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
            optimizer.step()
            tr_loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        model.eval()
        va_loss_sum, va_steps = 0.0, 0
        va_h_acc: dict[str, float] = {}
        with torch.no_grad():
            for batch in va_loader:
                x = batch["x"].to(device)
                y = batch["y"].to(device)
                m = batch["mask"].to(device)
                preds = model(x)
                vloss, vstats = compute_masked_horizon_loss(preds, y, m, scales_t)
                va_loss_sum += float(vloss.item())
                for k, v in vstats.items():
                    va_h_acc[k] = va_h_acc.get(k, 0.0) + v
                va_steps += 1

        val_loss = va_loss_sum / max(1, va_steps)
        dt = time.time() - t0
        summary = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(1, steps), 5),
            "internal_val_loss": round(val_loss, 5),
            "synthetic_aug_rate": round(syn_count / max(1, tot_count), 4),
            "train_windows": len(tr_ds),
            "internal_val_windows": len(va_ds),
            "duration_s": round(dt, 2),
            **{k: round(v / max(1, va_steps), 5) for k, v in va_h_acc.items()},
        }
        print("STAGE3_EPOCH", json.dumps(summary), flush=True)
        with open(run_dir / "logs" / "metrics.jsonl", "a", encoding="utf-8") as mf:
            mf.write(json.dumps(summary) + "\n")

        ckpt = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "channel_scales": scales_np.tolist(),
            "best_internal_val_loss": min(best_val, val_loss),
            "config": cfg,
        }
        save_stage2_checkpoint_atomic(ckpt, run_dir / "checkpoints" / "last_model.pt")
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
            save_stage2_checkpoint_atomic(ckpt, run_dir / "checkpoints" / "best_model.pt")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})", flush=True)
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
