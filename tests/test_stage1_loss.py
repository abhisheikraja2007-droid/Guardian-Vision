import torch

from models.backbone_fpn import compute_stage1_losses


def test_stage1_loss_nonzero_for_zero_prediction():
    gt = torch.zeros(2, 1, 64, 64)
    gt[0, 0, 10, 10] = 50.0
    gt[1, 0, 20, 20] = 100.0
    pred = torch.zeros_like(gt, requires_grad=True)

    losses = compute_stage1_losses(pred, gt)
    assert torch.isfinite(losses["total_loss"])
    assert float(losses["patch_loss"].item()) > 0.0
    assert float(losses["count_loss"].item()) > 0.5
    losses["total_loss"].backward()
    assert pred.grad is not None
    assert float(pred.grad.abs().sum().item()) > 0.0


def test_stage1_loss_responds_to_perturbation():
    gt = torch.full((1, 1, 32, 32), 0.01)
    pred_exact = gt.clone().detach().requires_grad_(True)
    pred_off = (gt * 2.0).detach().requires_grad_(True)
    l1 = compute_stage1_losses(pred_exact, gt)
    l2 = compute_stage1_losses(pred_off, gt)
    assert float(l2["count_loss"].item()) > float(l1["count_loss"].item())
    assert float(l2["total_loss"].item()) > float(l1["total_loss"].item())
