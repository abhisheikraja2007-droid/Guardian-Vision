import torch

from trainers.stage1_spatial import compute_stage1_loss


def test_stage1_loss_nonzero_for_zero_prediction():
    gt = torch.zeros(2, 1, 64, 64)
    gt[0, 0, 10, 10] = 50.0
    gt[1, 0, 20, 20] = 100.0
    pred = torch.zeros_like(gt, requires_grad=True)

    total, pix, cnt = compute_stage1_loss(pred, gt)
    assert torch.isfinite(total)
    assert float(pix.item()) > 0.0
    assert float(cnt.item()) > 0.5
    total.backward()
    assert pred.grad is not None
    assert float(pred.grad.abs().sum().item()) > 0.0


def test_stage1_loss_responds_to_perturbation():
    gt = torch.full((1, 1, 32, 32), 0.01)
    pred_exact = gt.clone().detach().requires_grad_(True)
    pred_off = (gt * 2.0).detach().requires_grad_(True)
    t1, _, c1 = compute_stage1_loss(pred_exact, gt)
    t2, _, c2 = compute_stage1_loss(pred_off, gt)
    assert float(c2.item()) > float(c1.item())
    assert float(t2.item()) > float(t1.item())
