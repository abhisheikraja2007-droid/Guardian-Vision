import torch

from models.backbone_fpn import CrowdFluxBackboneFPN
from models.correlation_continuity import (
    CoarseToFineCorrelationContinuity,
    compute_stage2_exp1_loss,
    masked_ssim_charbonnier_loss,
    prepare_photometric_rgb,
    warp_grid_units,
)
from trainers.stage2_exp1 import freeze_spatial_completely


def test_frozen_spatial_backbone_no_grad_and_bitwise_invariance():
    spatial = CrowdFluxBackboneFPN(backbone_name="custom_cnn", pretrained=False, fpn_dim=128)
    freeze_spatial_completely(spatial)
    assert not spatial.training
    assert all(not p.requires_grad for p in spatial.parameters())

    corr = CoarseToFineCorrelationContinuity(in_channels=128, max_displacement=3)
    opt = torch.optim.AdamW([{"params": list(corr.parameters()), "lr": 1e-3}])
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    assert all(id(p) not in opt_param_ids for p in spatial.parameters())

    snap = {k: v.clone() for k, v in spatial.state_dict().items()}
    img_t = torch.randn(1, 3, 64, 128)
    img_t1 = torch.roll(img_t, shifts=8, dims=-1)
    with torch.no_grad():
        out_t = spatial(img_t)
        out_t1 = spatial(img_t1)
    p2_t, p2_t1 = out_t["p2"].detach(), out_t1["p2"].detach()
    rho_t, rho_t1 = out_t["density"].detach(), out_t1["density"].detach()
    assert not p2_t.requires_grad and not rho_t.requires_grad

    rgb_t = prepare_photometric_rgb(img_t, p2_t.shape[-2:])
    rgb_t1 = prepare_photometric_rgb(img_t1, p2_t1.shape[-2:])
    flows = corr(p2_t, p2_t1)
    losses = compute_stage2_exp1_loss(rgb_t, rgb_t1, rho_t, rho_t1, p2_t, p2_t1, flows["flow_fwd"], flows["flow_bwd"])
    losses["total_loss"].backward()

    assert all(p.grad is None for p in spatial.parameters())
    assert corr.flow_fwd_head.weight.grad is not None and corr.flow_fwd_head.weight.grad.abs().sum() > 0
    assert corr.flow_bwd_head.weight.grad is not None and corr.flow_bwd_head.weight.grad.abs().sum() > 0
    opt.step()

    for k, v in spatial.state_dict().items():
        assert torch.equal(v, snap[k])


def test_flow_sign_convention_and_photometric_warping():
    # Create smooth horizontal gradient + Gaussian blob at x=40 in 64x128
    yy, xx = torch.meshgrid(torch.arange(64, dtype=torch.float32), torch.arange(128, dtype=torch.float32), indexing="ij")
    img_t = torch.exp(-((xx - 40.0) ** 2 + (yy - 32.0) ** 2) / 30.0).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
    # Shift right by +12 px (+3.0 stride-4 cells)
    img_t1 = torch.exp(-((xx - 52.0) ** 2 + (yy - 32.0) ** 2) / 30.0).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

    rgb_t = prepare_photometric_rgb(img_t, (16, 32), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    rgb_t1 = prepare_photometric_rgb(img_t1, (16, 32), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    assert rgb_t.min() >= 0.0 and rgb_t.max() <= 1.0

    flow_pos3 = torch.zeros(1, 2, 16, 32)
    flow_pos3[:, 0] = 3.0
    flow_neg3 = torch.zeros(1, 2, 16, 32)
    flow_neg3[:, 0] = -3.0

    w_fwd, inb_fwd = warp_grid_units(rgb_t1, flow_pos3, flow_is_pixels=True)
    w_wrong, _ = warp_grid_units(rgb_t1, flow_neg3, flow_is_pixels=True)
    w_bwd, inb_bwd = warp_grid_units(rgb_t, flow_neg3, flow_is_pixels=True)

    loss_aligned_fwd = masked_ssim_charbonnier_loss(rgb_t, w_fwd, inb_fwd)
    loss_wrong_fwd = masked_ssim_charbonnier_loss(rgb_t, w_wrong, inb_fwd)
    loss_aligned_bwd = masked_ssim_charbonnier_loss(rgb_t1, w_bwd, inb_bwd)
    assert loss_aligned_fwd < loss_wrong_fwd * 0.2
    assert loss_aligned_bwd < loss_wrong_fwd * 0.2

    empty_loss = masked_ssim_charbonnier_loss(rgb_t, w_fwd, torch.zeros_like(inb_fwd))
    assert torch.isfinite(empty_loss) and empty_loss.item() == 0.0
