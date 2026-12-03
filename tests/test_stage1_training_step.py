import torch

from models.backbone_fpn import CrowdFluxBackboneFPN, compute_stage1_losses


def test_stage1_training_step_updates_params():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CrowdFluxBackboneFPN(backbone_name="custom_cnn", fpn_dim=32, dropout2d=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 3, 128, 128, device=device)
    gt = torch.full((2, 1, 128, 128), 0.005, device=device)

    before = [p.detach().clone() for p in model.parameters() if p.requires_grad]
    out = model(x)
    assert (out["density"] >= 0).all()
    losses = compute_stage1_losses(out["density"], gt)
    opt.zero_grad()
    losses["total_loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)
    opt.step()
    delta = sum(float((p.detach() - b).pow(2).sum()) for p, b in zip((p for p in model.parameters() if p.requires_grad), before))
    assert delta > 0.0
