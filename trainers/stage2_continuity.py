import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.parsers import parse_crohd
from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import (
    CoarseToFineCorrelationContinuity,
    CorrelationContinuity,
    compute_fb_occlusion_mask,
    compute_jacobian_det,
    compute_stage2_continuity_loss,
    warp_grid_units,
)

FPN_UNFREEZE_PREFIXES = ("lat2.", "lat3.", "lat4.", "lat5.", "smooth2.", "smooth3.", "smooth4.")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_stage2_readiness(cfg: dict) -> dict[str, str]:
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


def apply_freeze_schedule(spatial_model: CrowdFluxBackboneFPN, epoch: int, unfreeze_fpn_epoch: int) -> list[torch.nn.Parameter]:
    newly_unfrozen: list[torch.nn.Parameter] = []
    for p in spatial_model.parameters():
        p.requires_grad = False
    if epoch >= unfreeze_fpn_epoch:
        for name, p in spatial_model.named_parameters():
            if name.startswith(FPN_UNFREEZE_PREFIXES):
                p.requires_grad = True
                newly_unfrozen.append(p)
    return newly_unfrozen


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class HT21PairDataset(Dataset):
    def __init__(
        self,
        scenes: list[str],
        strides: list[int],
        resolution: tuple[int, int] = (576, 1024),
        random_stride: bool = False,
        cache_dir: str | Path | None = None,
        seed: int = 42,
        source_fps: float = 25.0,
    ):
        res = parse_crohd(PROJECT_ROOT / "data" / "raw" / "crohd", "train")
        by_seq: dict[str, dict[int, str]] = {}
        for s in res["samples"]:
            if s.sequence_id in scenes:
                by_seq.setdefault(s.sequence_id, {})[s.frame_id] = s.frame_path
        self.seq_fmaps = {seq: by_seq[seq] for seq in sorted(by_seq.keys())}
        self.strides = [int(st) for st in strides]
        self.resolution = resolution
        self.random_stride = bool(random_stride)
        self.seed = int(seed)
        self.epoch = 1
        self.source_fps = float(source_fps)

        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.cache_map: dict[tuple[str, int], Path] = {}
        if self.cache_dir is not None:
            manifest_path = self.cache_dir / "cache_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Missing cache manifest: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (int(manifest["target_height"]), int(manifest["target_width"])) != tuple(resolution):
                raise ValueError(
                    f"Cache resolution {(manifest['target_height'], manifest['target_width'])} != {tuple(resolution)}"
                )
            for entry in manifest["entries"]:
                self.cache_map[(entry["sequence_id"], int(entry["frame_id"]))] = self.cache_dir / entry["cached_rel_path"]

        self.base_samples: list[tuple[str, int, tuple[int, ...], str]] = []
        self.pairs: list[tuple[str, int, int, int, str, str]] = []
        for seq in sorted(self.seq_fmaps.keys()):
            fmap = self.seq_fmaps[seq]
            for fid in sorted(fmap.keys()):
                valid_strides = tuple(st for st in self.strides if (fid + st) in fmap)
                if not valid_strides:
                    continue
                if self.random_stride:
                    self.base_samples.append((seq, fid, valid_strides, fmap[fid]))
                    if self.cache_dir is not None:
                        self._require_cached_path(seq, fid)
                        for st in valid_strides:
                            self._require_cached_path(seq, fid + st)
                else:
                    for st in valid_strides:
                        self.pairs.append((seq, fid, fid + st, st, fmap[fid], fmap[fid + st]))
                        if self.cache_dir is not None:
                            self._require_cached_path(seq, fid)
                            self._require_cached_path(seq, fid + st)

    def _require_cached_path(self, seq: str, fid: int) -> Path:
        key = (seq, fid)
        if key not in self.cache_map:
            raise FileNotFoundError(f"Missing cache manifest entry for {key}")
        cp = self.cache_map[key]
        if not cp.is_file():
            raise FileNotFoundError(f"Missing cached frame file: {cp}")
        return cp

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.base_samples) if self.random_stride else len(self.pairs)

    def _load(self, seq: str, fid: int, orig_path: str) -> torch.Tensor:
        if self.cache_dir is not None:
            cp = self._require_cached_path(seq, fid)
            bgr = cv2.imread(str(cp), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Failed to decode cached frame: {cp}")
            if bgr.shape[:2] != tuple(self.resolution):
                raise ValueError(f"Cached frame {cp} shape {bgr.shape[:2]} != {tuple(self.resolution)}")
            rz = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            with Image.open(orig_path) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            rz = cv2.resize(rgb, (self.resolution[1], self.resolution[0]), interpolation=cv2.INTER_LINEAR)
        norm = (rz.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(norm).permute(2, 0, 1).contiguous()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.random_stride:
            seq, f0, valid_strides, p0 = self.base_samples[idx]
            rng = random.Random((self.seed * 1_000_003) + (self.epoch * 100_003) + idx)
            st = valid_strides[rng.randrange(len(valid_strides))]
            f1 = f0 + st
            p1 = self.seq_fmaps[seq][f1]
        else:
            seq, f0, f1, st, p0, p1 = self.pairs[idx]
        return {
            "img_t": self._load(seq, f0, p0),
            "img_t1": self._load(seq, f1, p1),
            "seq": seq,
            "f0": f0,
            "f1": f1,
            "stride": st,
            "dt_sec": float(st) / self.source_fps,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net Stage 2 Continuity Trainer")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "stage2_continuity.yaml"))
    parser.add_argument("--run-dir", default=str(PROJECT_ROOT / "runs" / "stage2_continuity"))
    parser.add_argument("--check-readiness", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-iters", type=int, default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = validate_stage2_readiness(cfg)
    if args.check_readiness:
        print(json.dumps(report, indent=2))
        return 0
    if report["stage2_readiness"] != "READY":
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 1

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and cfg["training"]["amp_dtype"] == "bfloat16" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and amp_dtype == torch.float16

    ckpt_path = PROJECT_ROOT / cfg["model"]["stage1_checkpoint"]
    s1_sha = sha256_file(ckpt_path)
    s1_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    spatial_model = CrowdFluxBackboneFPN(
        backbone_name=s1_ckpt["backbone"],
        pretrained=False,
        fpn_dim=int(s1_ckpt.get("fpn_dim", 128)),
        dropout2d=float(s1_ckpt.get("config", {}).get("model", {}).get("dropout2d", 0.15)),
    ).to(device)
    spatial_model.load_state_dict(s1_ckpt["model_state"], strict=True)
    corr_model = CoarseToFineCorrelationContinuity(in_channels=int(s1_ckpt.get("fpn_dim", 128)), max_displacement=3).to(device)

    unfreeze_ep = int(cfg["model"]["unfreeze_fpn_epoch"])
    apply_freeze_schedule(spatial_model, epoch=1, unfreeze_fpn_epoch=unfreeze_ep)
    optimizer = torch.optim.AdamW(
        [{"params": list(corr_model.parameters()), "lr": float(cfg["training"]["corr_lr"])}],
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    fpn_unfrozen = False

    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume:
        rckpt = torch.load(args.resume, map_location=device, weights_only=False)
        spatial_model.load_state_dict(rckpt["spatial_state"], strict=True)
        corr_model.load_state_dict(rckpt["corr_state"], strict=True)
        start_epoch = int(rckpt["epoch"]) + 1
        best_val_loss = float(rckpt.get("best_val_loss", float("inf")))
        if start_epoch >= unfreeze_ep:
            fpn_params = apply_freeze_schedule(spatial_model, epoch=start_epoch, unfreeze_fpn_epoch=unfreeze_ep)
            if fpn_params:
                optimizer.add_param_group({"params": fpn_params, "lr": float(cfg["training"]["fpn_unfreeze_lr"])})
                fpn_unfrozen = True
        optimizer.load_state_dict(rckpt["optimizer_state"])

    res = tuple(cfg["data"]["resolution"])
    use_cache = bool(cfg["data"].get("use_cache", False))
    cache_dir = (PROJECT_ROOT / cfg["data"]["cache_dir"]) if use_cache else None
    source_fps = float(cfg["data"].get("source_fps", 25))
    random_train_stride = bool(cfg["data"].get("random_train_stride", False))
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
        lkw["persistent_workers"] = False if random_train_stride else True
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
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, total_epochs + 1):
        train_ds.set_epoch(epoch)
        shuffle_gen.manual_seed(seed + epoch)
        if epoch >= unfreeze_ep and not fpn_unfrozen:
            fpn_params = apply_freeze_schedule(spatial_model, epoch=epoch, unfreeze_fpn_epoch=unfreeze_ep)
            if fpn_params:
                optimizer.add_param_group({"params": fpn_params, "lr": float(cfg["training"]["fpn_unfreeze_lr"])})
                fpn_unfrozen = True
                print(f"[Epoch {epoch}] Unfroze {len(fpn_params)} FPN parameter tensors at lr={cfg['training']['fpn_unfreeze_lr']}", flush=True)

        corr_model.train()
        spatial_model.eval()
        if fpn_unfrozen:
            for name, m in spatial_model.named_modules():
                if name.startswith(("lat", "smooth")):
                    m.train()

        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        tr_tot, tr_cnt, tr_fea, tr_fld, tr_smt, tr_mask, steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
        train_samples = 0
        stride_counts: dict[str, int] = {}
        data_wait_s = 0.0
        compute_s = 0.0
        last_det_min, last_det_mean = 1.0, 1.0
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
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if not fpn_unfrozen:
                    with torch.no_grad():
                        out_t = spatial_model(img_t)
                        out_t1 = spatial_model(img_t1)
                else:
                    out_t = spatial_model(img_t)
                    out_t1 = spatial_model(img_t1)
                flows = corr_model(out_t["p2"], out_t1["p2"])
                rho_t_hat, _ = warp_grid_units(out_t1["density"], flows["flow_fwd"], flow_is_pixels=True)

            mask = compute_fb_occlusion_mask(flows["flow_fwd"], flows["flow_bwd"])
            losses = compute_stage2_continuity_loss(
                out_t["density"],
                rho_t_hat,
                out_t["p2"],
                out_t1["p2"],
                flows["flow_fwd"],
                flows["flow_bwd"],
                valid_mask=mask,
                continuity_weight=float(cfg["loss"]["continuity_weight"]),
                feature_cosine_weight=float(cfg["loss"]["feature_cosine_weight"]),
                fold_weight=float(cfg["loss"]["fold_weight"]),
                smoothness_weight=float(cfg["loss"]["smoothness_weight"]),
            )
            loss = losses["total_loss"] / float(accum)
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if idx % accum == 0 or idx == len(train_loader) or (max_iters and idx >= max_iters):
                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(corr_model.parameters(), float(cfg["training"]["grad_clip_norm"]))
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            det_j = compute_jacobian_det(flows["flow_fwd"].detach())
            last_det_min = float(det_j.min().item())
            last_det_mean = float(det_j.mean().item())
            tr_tot += float(losses["total_loss"].item())
            tr_cnt += float(losses["continuity_loss"].item())
            tr_fea += float(losses["feature_cosine_loss"].item())
            tr_fld += float(losses["fold_loss"].item())
            tr_smt += float(losses["smoothness_loss"].item())
            tr_mask += float(mask.mean().item())
            steps += 1
            compute_s += time.time() - t_comp
            t_iter = time.time()
            if max_iters and steps >= max_iters:
                break

        corr_model.eval()
        spatial_model.eval()
        val_tot, val_n, val_samples = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                val_samples += int(batch["img_t"].shape[0])
                img_t = batch["img_t"].to(device, non_blocking=True)
                img_t1 = batch["img_t1"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out_t = spatial_model(img_t)
                    out_t1 = spatial_model(img_t1)
                    flows = corr_model(out_t["p2"], out_t1["p2"])
                    rho_t_hat, _ = warp_grid_units(out_t1["density"], flows["flow_fwd"], flow_is_pixels=True)
                mask = compute_fb_occlusion_mask(flows["flow_fwd"], flows["flow_bwd"])
                vl = compute_stage2_continuity_loss(
                    out_t["density"], rho_t_hat, out_t["p2"], out_t1["p2"], flows["flow_fwd"], flows["flow_bwd"], valid_mask=mask
                )
                val_tot += float(vl["total_loss"].item())
                val_n += 1
                if max_iters and val_n >= 10:
                    break

        val_loss = val_tot / max(1, val_n)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        dt = time.time() - t0
        summary = {
            "epoch": epoch,
            "train_loss": round(tr_tot / max(1, steps), 4),
            "loss_continuity": round(tr_cnt / max(1, steps), 4),
            "loss_feat": round(tr_fea / max(1, steps), 4),
            "loss_fold": round(tr_fld / max(1, steps), 4),
            "loss_smooth": round(tr_smt / max(1, steps), 4),
            "valid_mask_ratio": round(tr_mask / max(1, steps), 4),
            "det_j_min": round(last_det_min, 4),
            "det_j_mean": round(last_det_mean, 4),
            "val_loss": round(val_loss, 4),
            "peak_vram_mb": round(peak_mb, 1),
            "duration_s": round(dt, 2),
            "data_wait_s": round(data_wait_s, 2),
            "compute_s": round(compute_s, 2),
            "train_samples": train_samples,
            "val_samples": val_samples,
            "stride_counts": stride_counts,
        }
        print("STAGE2_EPOCH", json.dumps(summary), flush=True)
        with open(run_dir / "logs" / "metrics.jsonl", "a", encoding="utf-8") as mf:
            mf.write(json.dumps(summary) + "\n")
        (run_dir / "reports" / "epoch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
        s2_ckpt = {
            "epoch": epoch,
            "spatial_state": spatial_model.state_dict(),
            "corr_state": corr_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "stage1_sha256": s1_sha,
            "config": cfg,
        }
        save_stage2_checkpoint_atomic(s2_ckpt, run_dir / "checkpoints" / "last_model.pt")
        if is_best:
            save_stage2_checkpoint_atomic(s2_ckpt, run_dir / "checkpoints" / "best_model.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
