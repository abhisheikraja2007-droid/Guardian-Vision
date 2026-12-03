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


def benchmark_batch_size(bs: int, cfg: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    h, w = cfg["data"]["crop_size"]

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = CrowdFluxBackboneFPN(
        backbone_name=cfg["model"]["backbone"],
        pretrained=False,
        fpn_dim=cfg["model"]["fpn_dim"],
        dropout2d=cfg["model"]["dropout2d"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["head_lr"])

    x = torch.randn(bs, 3, h, w, device=device)
    gt_d = torch.full((bs, 1, h, w), 0.001, device=device)
    gt_s = torch.full((bs, 1, h, w), 0.02, device=device)
    mask_s = torch.ones((bs, 1, h, w), device=device)

    t0 = time.time()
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
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
    opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0

    alloc_mb = torch.cuda.memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    res_mb = torch.cuda.memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0

    del model, opt, x, gt_d, gt_s, mask_s, out, losses
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "batch_size": bs,
        "precision": str(amp_dtype).replace("torch.", ""),
        "alloc_mb": round(alloc_mb, 1),
        "reserved_mb": round(res_mb, 1),
        "peak_vram_mb": round(peak_mb, 1),
        "iter_time_s": round(dt, 4),
        "grads_finite": grads_ok,
    }


def main() -> int:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "stage1_spatial.yaml").read_text(encoding="utf-8"))
    results = []
    for bs in [1, 2, 4]:
        res = benchmark_batch_size(bs, cfg)
        results.append(res)
        print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
