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
