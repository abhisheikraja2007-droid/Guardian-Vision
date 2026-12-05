import torch

from models.correlation_continuity import (
    CoarseToFineCorrelationContinuity,
    compute_jacobian_det,
    warp_grid_units,
)


def test_jacobian_identity_translation_expansion_compression():
    id_flow = torch.zeros(1, 2, 16, 16)
    det_id = compute_jacobian_det(id_flow)
    assert abs(float(det_id.mean()) - 1.0) < 1e-4

    tr_flow = torch.ones(1, 2, 16, 16) * 3.0
    det_tr = compute_jacobian_det(tr_flow)
    assert abs(float(det_tr[:, :, :-1, :-1].mean()) - 1.0) < 1e-4

    ys, xs = torch.meshgrid(torch.arange(16.0), torch.arange(16.0), indexing="ij")
    exp_flow = torch.stack([0.2 * xs, 0.2 * ys], dim=0).unsqueeze(0)
    det_exp = compute_jacobian_det(exp_flow)
    assert float(det_exp[:, :, :-1, :-1].mean()) > 1.3

    cmp_flow = torch.stack([-0.2 * xs, -0.2 * ys], dim=0).unsqueeze(0)
    det_cmp = compute_jacobian_det(cmp_flow)
    assert float(det_cmp[:, :, :-1, :-1].mean()) < 0.7


def test_coarse_to_fine_flow_head_shapes_and_grad():
    mod = CoarseToFineCorrelationContinuity(in_channels=32, max_displacement=2)
    f1 = torch.randn(1, 32, 16, 16, requires_grad=True)
    f2 = torch.randn(1, 32, 16, 16, requires_grad=True)
    out = mod(f1, f2)
    assert out["flow_fwd"].shape == (1, 2, 16, 16)
    assert out["flow_bwd"].shape == (1, 2, 16, 16)
    (out["flow_fwd"].sum() + out["flow_bwd"].sum()).backward()
    assert f1.grad is not None and f2.grad is not None
