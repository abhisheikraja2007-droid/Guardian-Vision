from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class CorrelationContinuity(nn.Module):
    """Local cosine-correlation continuity module between consecutive spatial feature maps."""

    def __init__(self, in_channels: int, max_displacement: int = 2):
        super().__init__()
        self.max_displacement = max_displacement
        k = 2 * max_displacement + 1
        self.proj = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.out_channels = k * k

    def forward(self, f_prev: torch.Tensor, f_curr: torch.Tensor) -> torch.Tensor:
        if f_prev.shape != f_curr.shape:
            raise ValueError(f"Shape mismatch: {f_prev.shape} vs {f_curr.shape}")
        q = F.normalize(self.proj(f_curr), dim=1, eps=1e-6)
        k = F.normalize(self.proj(f_prev), dim=1, eps=1e-6)
        d = self.max_displacement
        k_pad = F.pad(k, (d, d, d, d), mode="constant", value=0.0)
        _, _, h, w = q.shape
        corrs = []
        for dy in range(2 * d + 1):
            for dx in range(2 * d + 1):
                shifted = k_pad[:, :, dy : dy + h, dx : dx + w]
                corrs.append((q * shifted).sum(dim=1, keepdim=True))
        return torch.cat(corrs, dim=1)


class CoarseToFineCorrelationContinuity(nn.Module):
    """Coarse-to-fine correlation flow head predicting forward and backward displacement fields."""

    def __init__(self, in_channels: int = 128, max_displacement: int = 3):
        super().__init__()
        self.corr = CorrelationContinuity(in_channels=in_channels, max_displacement=max_displacement)
        c_corr = self.corr.out_channels
        self.coarse_proj = nn.Sequential(
            nn.Conv2d(c_corr * 2, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.flow_fwd_head = nn.Conv2d(32, 2, 3, padding=1)
        self.flow_bwd_head = nn.Conv2d(32, 2, 3, padding=1)
        nn.init.zeros_(self.flow_fwd_head.weight)
        nn.init.zeros_(self.flow_fwd_head.bias)
        nn.init.zeros_(self.flow_bwd_head.weight)
        nn.init.zeros_(self.flow_bwd_head.bias)

    def forward(self, f_t: torch.Tensor, f_t1: torch.Tensor) -> dict[str, torch.Tensor]:
        c_fwd = self.corr(f_t1, f_t)
        c_bwd = self.corr(f_t, f_t1)
        feat = self.coarse_proj(torch.cat([c_fwd, c_bwd], dim=1))
        flow_fwd = self.flow_fwd_head(feat)
        flow_bwd = self.flow_bwd_head(feat)
        return {"flow_fwd": flow_fwd, "flow_bwd": flow_bwd}


def _base_grid(b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(b, h, w, 2)


def warp_grid_units(
    tensor: torch.Tensor,
    flow_uv: torch.Tensor,
    flow_is_pixels: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp tensor (B, C, H_t, W_t) using flow_uv (B, 2, H_f, W_f) with resolution-aware rescaling."""
    b, _, ht, wt = tensor.shape
    _, _, hf, wf = flow_uv.shape
    flow = flow_uv.float()
    if (hf, wf) != (ht, wt):
        flow = F.interpolate(flow, size=(ht, wt), mode="bilinear", align_corners=True)
        if flow_is_pixels:
            flow = torch.stack(
                [flow[:, 0] * (float(wt) / float(wf)), flow[:, 1] * (float(ht) / float(hf))],
                dim=1,
            )

    if flow_is_pixels:
        du = flow[:, 0] * (2.0 / max(wt - 1, 1))
        dv = flow[:, 1] * (2.0 / max(ht - 1, 1))
    else:
        du = flow[:, 0]
        dv = flow[:, 1]

    grid = _base_grid(b, ht, wt, tensor.device, torch.float32)
    sample_grid = torch.stack([grid[..., 0] + du, grid[..., 1] + dv], dim=-1)
    in_bounds = (
        (sample_grid[..., 0] >= -1.0)
        & (sample_grid[..., 0] <= 1.0)
        & (sample_grid[..., 1] >= -1.0)
        & (sample_grid[..., 1] <= 1.0)
    ).unsqueeze(1).float()
    warped = F.grid_sample(tensor.float(), sample_grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return warped, in_bounds


def compute_jacobian_det(flow_uv: torch.Tensor) -> torch.Tensor:
    u = flow_uv[:, 0:1].float()
    v = flow_uv[:, 1:2].float()
    du_dx = F.pad(u[:, :, :, 1:] - u[:, :, :, :-1], (0, 1, 0, 0))
    du_dy = F.pad(u[:, :, 1:, :] - u[:, :, :-1, :], (0, 0, 0, 1))
    dv_dx = F.pad(v[:, :, :, 1:] - v[:, :, :, :-1], (0, 1, 0, 0))
    dv_dy = F.pad(v[:, :, 1:, :] - v[:, :, :-1, :], (0, 0, 0, 1))
    return (1.0 + du_dx) * (1.0 + dv_dy) - du_dy * dv_dx


def compute_fb_occlusion_mask(
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    fb_thresh: float = 1.5,
) -> torch.Tensor:
    flow_bwd_warped, in_bounds = warp_grid_units(flow_bwd, flow_fwd, flow_is_pixels=True)
    fb_err = torch.norm(flow_fwd.float() + flow_bwd_warped, dim=1, keepdim=True)
    return in_bounds * (fb_err <= fb_thresh).float()


def compute_stage2_continuity_loss(
    rho_t: torch.Tensor,
    rho_t_hat: torch.Tensor,
    feat_t: torch.Tensor,
    feat_t1: torch.Tensor,
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    continuity_weight: float = 1.0,
    feature_cosine_weight: float = 0.5,
    fold_weight: float = 1.0,
    smoothness_weight: float = 0.1,
    fold_tau: float = 0.1,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    if valid_mask is None:
        mask = compute_fb_occlusion_mask(flow_fwd, flow_bwd)
    else:
        mask = valid_mask.float()

    if mask.shape[-2:] != rho_t.shape[-2:]:
        mask_rho = F.interpolate(mask, size=rho_t.shape[-2:], mode="nearest")
    else:
        mask_rho = mask

    rho_diff = (rho_t_hat.float() - rho_t.float()).abs()
    continuity_loss = (mask_rho * rho_diff).sum() / (mask_rho.sum() + eps)

    feat_t1_warped, feat_in_bounds = warp_grid_units(feat_t1, flow_fwd, flow_is_pixels=True)
    mask_feat = F.interpolate(mask, size=feat_t.shape[-2:], mode="nearest") * feat_in_bounds
    cos_sim = F.cosine_similarity(feat_t.float(), feat_t1_warped.float(), dim=1, eps=eps).unsqueeze(1)
    feat_loss = (mask_feat * (1.0 - cos_sim)).sum() / (mask_feat.sum() + eps)

    det_j = compute_jacobian_det(flow_fwd)
    fold_loss = F.relu(fold_tau - det_j).mean()

    flow_f = flow_fwd.float()
    smooth_loss = (
        (flow_f[:, :, :, 1:] - flow_f[:, :, :, :-1]).abs().mean()
        + (flow_f[:, :, 1:, :] - flow_f[:, :, :-1, :]).abs().mean()
    )

    total_loss = (
        continuity_weight * continuity_loss
        + feature_cosine_weight * feat_loss
        + fold_weight * fold_loss
        + smoothness_weight * smooth_loss
    )
    return {
        "total_loss": total_loss,
        "continuity_loss": continuity_loss,
        "feature_cosine_loss": feat_loss,
        "fold_loss": fold_loss,
        "smoothness_loss": smooth_loss,
        "det_j_min": det_j.min(),
    }


def prepare_photometric_rgb(
    img_norm: torch.Tensor,
    target_hw: tuple[int, int],
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """Denormalize ImageNet-normalized RGB tensor to [0, 1] and downsample to flow resolution."""
    m = img_norm.new_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = img_norm.new_tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    rgb_01 = torch.clamp(img_norm.float() * s + m, 0.0, 1.0)
    if rgb_01.shape[-2:] != target_hw:
        rgb_01 = F.interpolate(rgb_01, size=target_hw, mode="bilinear", align_corners=False, antialias=True)
    return rgb_01


def masked_ssim_charbonnier_loss(
    img_target: torch.Tensor,
    img_warped: torch.Tensor,
    valid_mask: torch.Tensor,
    charb_eps: float = 1e-3,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Masked 0.85 * DSSIM (3x3 box window) + 0.15 * Charbonnier photometric loss."""
    x = img_target.float()
    y = img_warped.float()
    c1 = 0.01**2
    c2 = 0.03**2
    mu_x = F.avg_pool2d(x, 3, stride=1, padding=1)
    mu_y = F.avg_pool2d(y, 3, stride=1, padding=1)
    sigma_x = torch.clamp(F.avg_pool2d(x * x, 3, stride=1, padding=1) - mu_x * mu_x, min=0.0)
    sigma_y = torch.clamp(F.avg_pool2d(y * y, 3, stride=1, padding=1) - mu_y * mu_y, min=0.0)
    sigma_xy = F.avg_pool2d(x * y, 3, stride=1, padding=1) - mu_x * mu_y
    ssim_n = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    ssim_d = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_map = torch.clamp(ssim_n / torch.clamp(ssim_d, min=1e-12), -1.0, 1.0).mean(dim=1, keepdim=True)
    dssim = (1.0 - ssim_map) * 0.5
    charb = torch.sqrt((x - y) ** 2 + charb_eps**2).mean(dim=1, keepdim=True)
    per_px = 0.85 * dssim + 0.15 * charb
    m = valid_mask.float()
    denom = m.sum()
    if denom.item() <= 0.0:
        return per_px.sum() * 0.0
    return (m * per_px).sum() / (denom + eps)


def _directional_losses(
    img_src: torch.Tensor,
    img_dst: torch.Tensor,
    rho_src: torch.Tensor,
    rho_dst: torch.Tensor,
    feat_src: torch.Tensor,
    feat_dst: torch.Tensor,
    flow: torch.Tensor,
    flow_opp: torch.Tensor,
    fold_tau: float = 0.1,
    fb_thresh: float = 1.5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    mask_fb = compute_fb_occlusion_mask(flow, flow_opp, fb_thresh=fb_thresh).detach()

    img_dst_w, inb_img = warp_grid_units(img_dst, flow, flow_is_pixels=True)
    mask_photo = mask_fb * inb_img
    photo_loss = masked_ssim_charbonnier_loss(img_src, img_dst_w, mask_photo, eps=eps)

    feat_dst_w, inb_feat = warp_grid_units(feat_dst, flow, flow_is_pixels=True)
    mask_feat = mask_fb * inb_feat
    cos_sim = F.cosine_similarity(feat_src.float(), feat_dst_w.float(), dim=1, eps=eps).unsqueeze(1)
    feat_loss = (mask_feat * (1.0 - cos_sim)).sum() / (mask_feat.sum() + eps)

    rho_dst_w, inb_rho = warp_grid_units(rho_dst, flow, flow_is_pixels=True)
    mask_rho = F.interpolate(mask_fb, size=rho_src.shape[-2:], mode="nearest") * inb_rho
    rho_diff = (rho_dst_w.float() - rho_src.float()).abs()
    cont_loss = (mask_rho * rho_diff).sum() / (mask_rho.sum() + eps)

    det_j = compute_jacobian_det(flow)
    fold_loss = F.relu(fold_tau - det_j).mean()
    flow_f = flow.float()
    smooth_loss = (
        (flow_f[:, :, :, 1:] - flow_f[:, :, :, :-1]).abs().mean()
        + (flow_f[:, :, 1:, :] - flow_f[:, :, :-1, :]).abs().mean()
    )
    return {
        "photo_loss": photo_loss,
        "feat_loss": feat_loss,
        "continuity_loss": cont_loss,
        "fold_loss": fold_loss,
        "smooth_loss": smooth_loss,
        "valid_mask": mask_photo,
        "in_bounds": inb_img,
        "det_j": det_j,
    }


def compute_stage2_exp1_loss(
    img_rgb_t: torch.Tensor,
    img_rgb_t1: torch.Tensor,
    rho_t: torch.Tensor,
    rho_t1: torch.Tensor,
    feat_t: torch.Tensor,
    feat_t1: torch.Tensor,
    flow_fwd: torch.Tensor,
    flow_bwd: torch.Tensor,
    photo_weight: float = 1.0,
    feature_cosine_weight: float = 0.5,
    continuity_weight: float = 0.5,
    fold_weight: float = 1.0,
    smoothness_weight: float = 0.1,
    fold_tau: float = 0.1,
    fb_thresh: float = 1.5,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Symmetric bidirectional photometric + feature + continuity + fold + smoothness loss."""
    fwd = _directional_losses(
        img_rgb_t, img_rgb_t1, rho_t, rho_t1, feat_t, feat_t1, flow_fwd, flow_bwd, fold_tau, fb_thresh, eps
    )
    bwd = _directional_losses(
        img_rgb_t1, img_rgb_t, rho_t1, rho_t, feat_t1, feat_t, flow_bwd, flow_fwd, fold_tau, fb_thresh, eps
    )

    photo_sym = 0.5 * (fwd["photo_loss"] + bwd["photo_loss"])
    feat_sym = 0.5 * (fwd["feat_loss"] + bwd["feat_loss"])
    cont_sym = 0.5 * (fwd["continuity_loss"] + bwd["continuity_loss"])
    fold_sym = 0.5 * (fwd["fold_loss"] + bwd["fold_loss"])
    smooth_sym = 0.5 * (fwd["smooth_loss"] + bwd["smooth_loss"])

    total_loss = (
        photo_weight * photo_sym
        + feature_cosine_weight * feat_sym
        + continuity_weight * cont_sym
        + fold_weight * fold_sym
        + smoothness_weight * smooth_sym
    )
    return {
        "total_loss": total_loss,
        "photo_loss": photo_sym,
        "feature_cosine_loss": feat_sym,
        "continuity_loss": cont_sym,
        "fold_loss": fold_sym,
        "smoothness_loss": smooth_sym,
        "photo_loss_fwd": fwd["photo_loss"],
        "photo_loss_bwd": bwd["photo_loss"],
        "valid_ratio_fwd": fwd["valid_mask"].mean(),
        "valid_ratio_bwd": bwd["valid_mask"].mean(),
        "in_bounds_ratio_fwd": fwd["in_bounds"].mean(),
        "det_j_min": torch.minimum(fwd["det_j"].min(), bwd["det_j"].min()),
        "det_j_mean": 0.5 * (fwd["det_j"].mean() + bwd["det_j"].mean()),
    }
