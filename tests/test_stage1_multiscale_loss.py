import pytest
import torch

from models.backbone_fpn import (
    CrowdFluxBackboneFPN,
    compute_stage1_losses,
    exact_patch_sums,
    resize_density_preserve_mass,
)


def test_exact_patch_sums_non_divisible_and_smaller_error():
    x = torch.ones(1, 1, 53, 61)
    p8 = exact_patch_sums(x, 8)
    assert p8.shape == (1, 1, 8, 8)
    assert abs(float(p8.sum()) - 53 * 61) < 1e-3
    with pytest.raises(ValueError):
        exact_patch_sums(torch.ones(1, 1, 16, 16), 32)


def test_resize_density_preserve_mass():
    d = torch.zeros(1, 1, 100, 120)
    d[0, 0, 20:40, 30:50] = 0.05
    orig = float(d.sum())
    r = resize_density_preserve_mass(d, (64, 64))
    assert r.shape == (1, 1, 64, 64)
    assert abs(float(r.sum()) - orig) < 1e-3


def test_zero_collapse_penalty_and_gradients():
    gt = torch.zeros(2, 1, 64, 64)
    gt[0, 0, 10:20, 10:20] = 0.5
    gt[1, 0, 30:40, 30:40] = 0.5
    pred = torch.zeros_like(gt, requires_grad=True)
    losses = compute_stage1_losses(pred, gt)
    assert torch.isfinite(losses["total_loss"])
    assert float(losses["count_loss"].item()) > 0.5
    assert float(losses["patch_loss"].item()) > 0.0
    assert float(losses["total_loss"].item()) > 0.5
    losses["total_loss"].backward()
    assert pred.grad is not None and float(pred.grad.abs().sum()) > 0.0


def test_scale_supervision_valid_and_invalid_masks():
    gt_d = torch.full((1, 1, 64, 64), 0.01)
    pred_d = torch.full((1, 1, 64, 64), 0.01, requires_grad=True)
    pred_s = torch.full((1, 1, 64, 64), 0.02, requires_grad=True)
    gt_s = torch.full((1, 1, 64, 64), 0.04)

    mask_zero = torch.zeros(1, 1, 64, 64)
    l_zero = compute_stage1_losses(pred_d, gt_d, pred_s, gt_s, mask_zero)
    assert float(l_zero["scale_loss"].item()) == 0.0

    mask_valid = torch.ones(1, 1, 64, 64)
    l_valid = compute_stage1_losses(pred_d, gt_d, pred_s, gt_s, mask_valid)
    assert float(l_valid["scale_loss"].item()) > 0.5
    assert float(l_valid["smooth_loss"].item()) >= 0.0


def test_crowdflux_backbone_fpn_bf16_smoke():
    model = CrowdFluxBackboneFPN(backbone_name="custom_cnn", fpn_dim=128)
    x = torch.randn(2, 3, 128, 128)
    gt_d = torch.full((2, 1, 128, 128), 0.005)
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        model = model.cuda()
        x = x.cuda()
        gt_d = gt_d.cuda()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        losses = compute_stage1_losses(out["density"], gt_d)
        losses["total_loss"].backward()
        assert (out["scale_map"] > 0).all()
        assert torch.isfinite(losses["total_loss"])
    else:
        out = model(x)
        losses = compute_stage1_losses(out["density"], gt_d)
        losses["total_loss"].backward()
        assert (out["scale_map"] > 0).all()
