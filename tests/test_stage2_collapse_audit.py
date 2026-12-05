import torch

from models.correlation_continuity import compute_jacobian_det
from scripts.audit_stage2_motion_sanity import (
    feature_diversity_stats,
    flow_and_mask_stats,
    make_synthetic_pair,
)


def test_jacobian_all_six_synthetic_cases():
    b, h, w = 1, 32, 32
    # 1. Identity
    id_flow = torch.zeros(b, 2, h, w)
    det_id = compute_jacobian_det(id_flow)
    assert torch.allclose(det_id, torch.ones_like(det_id), atol=1e-5)

    # 2. Horizontal translation (constant u=+3.0, v=0) -> det_J == 1 interior
    tx_flow = torch.zeros(b, 2, h, w)
    tx_flow[:, 0] = 3.0
    det_tx = compute_jacobian_det(tx_flow)
    assert torch.allclose(det_tx[:, :, 1:-1, 1:-1], torch.ones(b, 1, h - 2, w - 2), atol=1e-5)

    # 3. Vertical translation (constant u=0, v=-2.5) -> det_J == 1 interior
    ty_flow = torch.zeros(b, 2, h, w)
    ty_flow[:, 1] = -2.5
    det_ty = compute_jacobian_det(ty_flow)
    assert torch.allclose(det_ty[:, :, 1:-1, 1:-1], torch.ones(b, 1, h - 2, w - 2), atol=1e-5)

    # 4. Expansion (u = 0.2*x, v = 0.2*y) -> det_J = 1.44 > 1
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    exp_flow = torch.stack([0.2 * xx, 0.2 * yy], dim=0).unsqueeze(0)
    det_exp = compute_jacobian_det(exp_flow)[:, :, 1:-1, 1:-1]
    assert torch.allclose(det_exp, torch.full_like(det_exp, 1.44), atol=1e-4)

    # 5. Compression (u = -0.2*x, v = -0.2*y) -> det_J = 0.64 < 1
    cmp_flow = torch.stack([-0.2 * xx, -0.2 * yy], dim=0).unsqueeze(0)
    det_cmp = compute_jacobian_det(cmp_flow)[:, :, 1:-1, 1:-1]
    assert torch.allclose(det_cmp, torch.full_like(det_cmp, 0.64), atol=1e-4)

    # 6. Folding (u = -1.5*x, v = 0) -> du/dx = -1.5 => det_J = -0.5 < 0
    fold_flow = torch.zeros(b, 2, h, w)
    fold_flow[:, 0] = -1.5 * xx
    det_fold = compute_jacobian_det(fold_flow)[:, :, 1:-1, 1:-1]
    assert (det_fold < 0.0).all()
    assert torch.allclose(det_fold, torch.full_like(det_fold, -0.5), atol=1e-4)


def test_feature_diversity_stats_detects_collapse_vs_diverse():
    collapsed = torch.ones(1, 32, 16, 16) * 0.5
    diverse = torch.randn(1, 32, 16, 16)
    c_stats = feature_diversity_stats(collapsed)
    d_stats = feature_diversity_stats(diverse)
    assert c_stats["spatial_var_mean"] == 0.0
    assert c_stats["near_constant_channel_frac"] == 1.0
    assert c_stats["distinct_pairs_below_tol_of_512"] == 0
    assert d_stats["spatial_var_mean"] > 0.5
    assert d_stats["distinct_pairs_below_tol_of_512"] > 500


def test_synthetic_pair_generators_and_flow_mask_stats():
    img = torch.randn(1, 3, 64, 128)
    for mode in ["static", "translate_x12", "expand", "compress"]:
        out, desc = make_synthetic_pair(img, mode)
        assert out.shape == img.shape
        assert isinstance(desc, str)
    ff = torch.zeros(1, 2, 16, 32)
    fb = torch.zeros(1, 2, 16, 32)
    stats = flow_and_mask_stats(ff, fb)
    assert stats["valid_mask_ratio"] == 1.0
    assert stats["det_j_mean"] == 1.0
