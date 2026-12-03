import torch

from models.correlation_continuity import (
    compute_fb_occlusion_mask,
    compute_jacobian_det,
    compute_stage2_continuity_loss,
    warp_grid_units,
)


def test_warp_known_translation_and_resolution_mismatch():
    feat_t = torch.zeros(1, 4, 16, 16)
    feat_t[:, :, 6:10, 6:10] = 1.0
    feat_t1 = torch.zeros(1, 4, 16, 16)
    feat_t1[:, :, 6:10, 8:12] = 1.0  # shifted +2 pixels in x at feat res (16x16)

    # Flow at 64x64 (4x resolution): +8 pixels in x corresponds to +2 pixels at 16x16
    flow_fwd = torch.zeros(1, 2, 64, 64)
    flow_fwd[:, 0] = 8.0
    warped, in_bounds = warp_grid_units(feat_t1, flow_fwd, flow_is_pixels=True)
    assert warped.shape == feat_t.shape
    diff = (warped[:, :, 6:10, 6:10] - feat_t[:, :, 6:10, 6:10]).abs().max()
    assert float(diff.item()) < 1e-4
    assert in_bounds.shape == (1, 1, 16, 16)


def test_stage2_continuity_loss_identical_mismatched_and_empty_mask():
    rho = torch.rand(1, 1, 64, 64)
    feat = torch.randn(1, 32, 16, 16, requires_grad=True)
    flow_fwd = torch.zeros(1, 2, 64, 64, requires_grad=True)
    flow_bwd = torch.zeros(1, 2, 64, 64)

    l_id = compute_stage2_continuity_loss(rho, rho, feat, feat, flow_fwd, flow_bwd)
    assert float(l_id["feature_cosine_loss"].item()) < 1e-4

    l_mis = compute_stage2_continuity_loss(rho, rho, feat, -feat, flow_fwd, flow_bwd)
    assert float(l_mis["feature_cosine_loss"].item()) > 1.5

    empty_mask = torch.zeros(1, 1, 64, 64)
    l_empty = compute_stage2_continuity_loss(rho, rho, feat, -feat, flow_fwd, flow_bwd, valid_mask=empty_mask)
    assert torch.isfinite(l_empty["total_loss"])
    assert float(l_empty["feature_cosine_loss"].item()) == 0.0
    l_mis["total_loss"].backward()
    assert feat.grad is not None and torch.isfinite(feat.grad).all()


def test_fb_mask_and_jacobian_fold_penalty():
    flow_fwd = torch.zeros(1, 2, 32, 32)
    flow_fwd[:, 0] = 2.0
    flow_bwd = torch.zeros(1, 2, 32, 32)
    flow_bwd[:, 0] = -2.0
    mask = compute_fb_occlusion_mask(flow_fwd, flow_bwd, fb_thresh=0.5)
    assert mask.shape == (1, 1, 32, 32)
    assert float(mask[:, :, 4:28, 4:26].mean()) > 0.99
    det = compute_jacobian_det(flow_fwd)
    assert det.shape == (1, 1, 32, 32)
    assert abs(float(det.mean()) - 1.0) < 1e-4
