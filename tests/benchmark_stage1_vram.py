import json
import sys
import time
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.backbone_fpn import CrowdFluxBackboneFPN, compute_stage1_losses


def benchmark_batch_size(bs: int, cfg: dict, warmup: int = 2, iters: int = 5) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    h, w = cfg["data"]["crop_size"]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = CrowdFluxBackboneFPN(
        backbone_name=cfg["model"]["backbone"],
        pretrained=bool(cfg["model"]["pretrained"]),
        fpn_dim=int(cfg["model"]["fpn_dim"]),
        dropout2d=float(cfg["model"]["dropout2d"]),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["training"]["head_lr"]))

    x = torch.randn(bs, 3, h, w, device=device)
    gt_d = torch.full((bs, 1, h, w), 0.001, device=device)
    gt_s = torch.full((bs, 1, h, w), 0.02, device=device)
    mask_s = torch.ones((bs, 1, h, w), device=device)

    def _step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(x)
        losses = compute_stage1_losses(
            out["density"],
            gt_d,
            out["scale_map"],
            gt_s,
            mask_s,
            patch_grids=tuple(cfg["loss"]["patch_grids"]),
        )
        losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["training"]["grad_clip_norm"]))
        opt.step()

    for _ in range(warmup):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    for _ in range(iters):
        _step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_dt = (time.time() - t0) / iters

    alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2) if device.type == "cuda" else 0.0
    headroom_mb = total_vram_mb - res_mb

    del model, opt, x, gt_d, gt_s, mask_s
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "batch_size": bs,
        "backbone": cfg["model"]["backbone"],
        "precision": str(amp_dtype).replace("torch.", ""),
        "peak_alloc_mb": round(alloc_mb, 1),
        "peak_reserved_mb": round(res_mb, 1),
        "headroom_mb": round(headroom_mb, 1),
        "iter_time_s": round(avg_dt, 4),
        "images_per_sec": round(bs / avg_dt, 2),
        "status": "OK" if headroom_mb > 1500.0 else "LOW_HEADROOM",
    }


def main() -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "stage1_spatial.yaml").read_text(encoding="utf-8"))
    for bs in [1, 2, 4, 8]:
        try:
            res = benchmark_batch_size(bs, cfg)
            print(json.dumps(res), flush=True)
            if res["status"] != "OK" and bs >= 4:
                break
        except RuntimeError as exc:
            print(json.dumps({"batch_size": bs, "status": f"OOM_OR_ERR: {exc}"}), flush=True)
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
