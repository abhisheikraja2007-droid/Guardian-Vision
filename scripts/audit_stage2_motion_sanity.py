import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets.parsers import parse_crohd
from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import (
    CoarseToFineCorrelationContinuity,
    compute_fb_occlusion_mask,
    compute_jacobian_det,
    compute_stage2_continuity_loss,
    warp_grid_units,
)
from trainers.stage2_continuity import IMAGENET_MEAN, IMAGENET_STD


def load_cached_tensor(cache_path: Path) -> torch.Tensor:
    bgr = cv2.imread(str(cache_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read {cache_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    norm = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()


def feature_diversity_stats(feat: torch.Tensor, zero_var_eps: float = 1e-4, cos_tol: float = 0.999) -> dict[str, Any]:
    f = feat.detach().float().squeeze(0)
    c, h, w = f.shape
    flat = f.reshape(c, h * w)
    spatial_var_per_ch = flat.var(dim=1, unbiased=False)
    near_const_frac = float((spatial_var_per_ch < zero_var_eps).float().mean().item())
    norms = torch.norm(flat, dim=0)
    rng = torch.Generator().manual_seed(42)
    idx_a = torch.randint(0, h * w, (512,), generator=rng)
    idx_b = torch.randint(0, h * w, (512,), generator=rng)
    va = F.normalize(flat[:, idx_a], dim=0, eps=1e-8)
    vb = F.normalize(flat[:, idx_b], dim=0, eps=1e-8)
    pair_cos = (va * vb).sum(dim=0)
    distinct_est = int((pair_cos < cos_tol).sum().item())
    return {
        "shape": [1, c, h, w],
        "mean": round(float(f.mean().item()), 6),
        "std": round(float(f.std(unbiased=False).item()), 6),
        "spatial_var_mean": round(float(spatial_var_per_ch.mean().item()), 6),
        "spatial_var_median": round(float(spatial_var_per_ch.median().item()), 6),
        "near_constant_channel_frac": round(near_const_frac, 4),
        "vec_norm_mean": round(float(norms.mean().item()), 6),
        "vec_norm_std": round(float(norms.std(unbiased=False).item()), 6),
        "random_pair_cos_mean": round(float(pair_cos.mean().item()), 6),
        "random_pair_cos_p90": round(float(torch.quantile(pair_cos, 0.90).item()), 6),
        "distinct_pairs_below_tol_of_512": distinct_est,
    }


def flow_and_mask_stats(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    near_zero_thresh: float = 0.05,
    fg_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    ff = flow_fwd.detach().float()
    fb = flow_bwd.detach().float()
    mag_fwd = torch.norm(ff, dim=1, keepdim=True)
    mag_bwd = torch.norm(fb, dim=1, keepdim=True)
    fb_warped, in_bounds = warp_grid_units(fb, ff, flow_is_pixels=True)
    fb_err = torch.norm(ff + fb_warped, dim=1, keepdim=True)
    valid_mask = in_bounds * (fb_err <= 1.5).float()
    det_j = compute_jacobian_det(ff)

    res: dict[str, Any] = {
        "flow_shape": list(ff.shape),
        "flow_fwd_mag_mean": round(float(mag_fwd.mean().item()), 6),
        "flow_fwd_mag_median": round(float(mag_fwd.median().item()), 6),
        "flow_fwd_mag_p90": round(float(torch.quantile(mag_fwd, 0.90).item()), 6),
        "flow_fwd_mag_p99": round(float(torch.quantile(mag_fwd, 0.99).item()), 6),
        "flow_fwd_near_zero_frac": round(float((mag_fwd < near_zero_thresh).float().mean().item()), 4),
        "flow_fwd_u_mean": round(float(ff[:, 0].mean().item()), 6),
        "flow_fwd_v_mean": round(float(ff[:, 1].mean().item()), 6),
        "flow_bwd_mag_mean": round(float(mag_bwd.mean().item()), 6),
        "valid_mask_ratio": round(float(valid_mask.mean().item()), 4),
        "in_bounds_ratio": round(float(in_bounds.mean().item()), 4),
        "fb_err_mean": round(float(fb_err.mean().item()), 6),
        "det_j_mean": round(float(det_j.mean().item()), 6),
        "det_j_min": round(float(det_j.min().item()), 6),
        "det_j_max": round(float(det_j.max().item()), 6),
    }
    if fg_mask is not None and fg_mask.sum() > 0:
        bg_mask = 1.0 - fg_mask
        res["fg_valid_mask_ratio"] = round(float((valid_mask * fg_mask).sum().item() / fg_mask.sum().item()), 4)
        res["bg_valid_mask_ratio"] = round(float((valid_mask * bg_mask).sum().item() / max(bg_mask.sum().item(), 1.0)), 4)
        res["fg_flow_mag_mean"] = round(float((mag_fwd * fg_mask).sum().item() / fg_mask.sum().item()), 6)
        res["bg_flow_mag_mean"] = round(float((mag_fwd * bg_mask).sum().item() / max(bg_mask.sum().item(), 1.0)), 6)
    return res


def make_synthetic_pair(img_t: torch.Tensor, mode: str) -> tuple[torch.Tensor, str]:
    _, _, h, w = img_t.shape
    if mode == "static":
        return img_t.clone(), "dx=0, dy=0"
    if mode == "translate_x12":
        shifted = torch.roll(img_t, shifts=12, dims=-1)
        shifted[..., :12] = img_t[..., :1]
        return shifted, "dx=+12px (+3.0 stride-4 cells)"
    if mode == "expand":
        crop_h, crop_w = int(h * 0.94), int(w * 0.94)
        y0, x0 = (h - crop_h) // 2, (w - crop_w) // 2
        zoom = F.interpolate(img_t[:, :, y0 : y0 + crop_h, x0 : x0 + crop_w], size=(h, w), mode="bilinear", align_corners=False)
        return zoom, "1.06x center expansion"
    if mode == "compress":
        small_h, small_w = int(h * 0.94), int(w * 0.94)
        shrunk = F.interpolate(img_t, size=(small_h, small_w), mode="bilinear", align_corners=False)
        pad_y, pad_x = (h - small_h) // 2, (w - small_w) // 2
        out = F.pad(shrunk, (pad_x, w - small_w - pad_x, pad_y, h - small_h - pad_y), mode="replicate")
        return out, "0.94x center compression"
    raise ValueError(f"Unknown synthetic mode: {mode}")


def build_fg_mask_from_tracks(tracks: list[dict[str, Any]], orig_w: int, orig_h: int, fh: int, fw: int) -> torch.Tensor:
    mask = torch.zeros((1, 1, fh, fw), dtype=torch.float32)
    sx = fw / float(orig_w)
    sy = fh / float(orig_h)
    for t in tracks:
        x, y, bw, bh = t["bbox"]
        x0 = max(0, min(fw - 1, int(np.floor(x * sx))))
        y0 = max(0, min(fh - 1, int(np.floor(y * sy))))
        x1 = max(x0 + 1, min(fw, int(np.ceil((x + bw) * sx))))
        y1 = max(y0 + 1, min(fh, int(np.ceil((y + bh) * sy))))
        mask[:, :, y0:y1, x0:x1] = 1.0
    return mask


@torch.no_grad()
def run_audit(stage2_ckpt_path: Path, stage1_ckpt_path: Path, device_str: str = "cpu") -> dict[str, Any]:
    device = torch.device(device_str)
    s1 = torch.load(stage1_ckpt_path, map_location=device, weights_only=False)
    s2 = torch.load(stage2_ckpt_path, map_location=device, weights_only=False)

    s1_spatial = CrowdFluxBackboneFPN(backbone_name=s1["backbone"], pretrained=False, fpn_dim=int(s1.get("fpn_dim", 128))).to(device)
    s1_spatial.load_state_dict(s1["model_state"], strict=True)
    s1_spatial.eval()

    s2_spatial = CrowdFluxBackboneFPN(backbone_name=s1["backbone"], pretrained=False, fpn_dim=int(s1.get("fpn_dim", 128))).to(device)
    s2_spatial.load_state_dict(s2["spatial_state"], strict=True)
    s2_spatial.eval()

    s2_corr = CoarseToFineCorrelationContinuity(in_channels=int(s1.get("fpn_dim", 128)), max_displacement=3).to(device)
    s2_corr.load_state_dict(s2["corr_state"], strict=True)
    s2_corr.eval()

    # Check FPN parameter norm delta between Stage 1 (pre-Epoch 6) and Stage 2 checkpoint
    fpn_deltas: dict[str, float] = {}
    s1_sd = s1["model_state"]
    s2_sd = s2["spatial_state"]
    for k in s2_sd:
        if k.startswith(("lat", "smooth")) and s2_sd[k].is_floating_point():
            diff = (s2_sd[k].float() - s1_sd[k].float()).norm().item()
            base = max(s1_sd[k].float().norm().item(), 1e-8)
            fpn_deltas[k] = round(diff / base, 6)

    cache_dir = PROJECT_ROOT / "data" / "cache" / "crohd_576x1024"
    parsed = parse_crohd(PROJECT_ROOT / "data" / "raw" / "crohd", "train")
    by_seq: dict[str, dict[int, Any]] = {}
    for samp in parsed["samples"]:
        by_seq.setdefault(samp.sequence_id, {})[samp.frame_id] = samp

    real_pairs = []
    for seq in ["HT21-01", "HT21-04"]:
        for stride in [1, 3]:
            s_t = by_seq[seq][10]
            s_t1 = by_seq[seq][10 + stride]
            img_t = load_cached_tensor(cache_dir / seq / f"{Path(s_t.frame_path).stem}.png").to(device)
            img_t1 = load_cached_tensor(cache_dir / seq / f"{Path(s_t1.frame_path).stem}.png").to(device)

            out_s1_t = s1_spatial(img_t)
            out_s1_t1 = s1_spatial(img_t1)
            out_s2_t = s2_spatial(img_t)
            out_s2_t1 = s2_spatial(img_t1)
            flows_s2 = s2_corr(out_s2_t["p2"], out_s2_t1["p2"])
            flows_s1_feat = s2_corr(out_s1_t["p2"], out_s1_t1["p2"])

            fg_mask = build_fg_mask_from_tracks(
                s_t.tracks,
                int(s_t.metadata["width"]),
                int(s_t.metadata["height"]),
                out_s2_t["p2"].shape[-2],
                out_s2_t["p2"].shape[-1],
            ).to(device)

            rho_hat, _ = warp_grid_units(out_s2_t1["density"], flows_s2["flow_fwd"], flow_is_pixels=True)
            losses = compute_stage2_continuity_loss(
                out_s2_t["density"], rho_hat, out_s2_t["p2"], out_s2_t1["p2"], flows_s2["flow_fwd"], flows_s2["flow_bwd"]
            )

            real_pairs.append(
                {
                    "scene": seq,
                    "stride": stride,
                    "s1_p2_t_stats": feature_diversity_stats(out_s1_t["p2"]),
                    "s2_p2_t_stats": feature_diversity_stats(out_s2_t["p2"]),
                    "s2_p2_t1_stats": feature_diversity_stats(out_s2_t1["p2"]),
                    "s2_density_mean": round(float(out_s2_t["density"].mean().item()), 6),
                    "s2_density_std": round(float(out_s2_t["density"].std().item()), 6),
                    "s1_density_mean": round(float(out_s1_t["density"].mean().item()), 6),
                    "s1_density_std": round(float(out_s1_t["density"].std().item()), 6),
                    "s2_flow_mask_stats": flow_and_mask_stats(flows_s2["flow_fwd"], flows_s2["flow_bwd"], fg_mask=fg_mask),
                    "s1_feat_with_s2_corr_flow_stats": flow_and_mask_stats(flows_s1_feat["flow_fwd"], flows_s1_feat["flow_bwd"], fg_mask=fg_mask),
                    "losses": {k: round(float(v.item()), 6) for k, v in losses.items()},
                }
            )

    base_img = load_cached_tensor(cache_dir / "HT21-01" / "000010.png").to(device)
    out_base = s2_spatial(base_img)
    synth_results = {}
    for mode in ["static", "translate_x12", "expand", "compress"]:
        img2, desc = make_synthetic_pair(base_img, mode)
        out2 = s2_spatial(img2)
        fl = s2_corr(out_base["p2"], out2["p2"])
        synth_results[mode] = {"expected": desc, **flow_and_mask_stats(fl["flow_fwd"], fl["flow_bwd"])}

    return {
        "stage2_checkpoint_epoch": int(s2["epoch"]),
        "fpn_rel_weight_delta_from_stage1": fpn_deltas,
        "real_validation_pairs": real_pairs,
        "synthetic_motion_sanity": synth_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2 Motion Sanity & Collapse Audit")
    parser.add_argument("--stage2-ckpt", default=str(PROJECT_ROOT / "runs" / "stage2_continuity" / "checkpoints" / "last_model.pt"))
    parser.add_argument("--stage1-ckpt", default=str(PROJECT_ROOT / "runs" / "stage1_spatial" / "checkpoints" / "best_model.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    res = run_audit(Path(args.stage2_ckpt), Path(args.stage1_ckpt), device_str=args.device)
    txt = json.dumps(res, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
