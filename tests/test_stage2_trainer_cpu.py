from pathlib import Path

import torch
import yaml

from models.correlation_continuity import compute_stage2_continuity_loss
from trainers.stage2_continuity import build_stage2_models, validate_stage2_readiness

ROOT_DIR = Path(__file__).resolve().parents[1]


def test_stage2_readiness_report_structure():
    cfg = yaml.safe_load((ROOT_DIR / "configs" / "stage2_continuity.yaml").read_text(encoding="utf-8"))
    rep = validate_stage2_readiness(cfg)
    assert rep["stage1_checkpoint"] in {"EXISTS", "MISSING"}
    assert rep["dataset_split"] in {"VERIFIED", "UNVERIFIED"}
    assert rep["stage2_readiness"] in {"READY", "BLOCKED"}


def test_stage2_cpu_models_and_loss_step():
    backbone, corr = build_stage2_models(fpn_dim=64, backbone_name="custom_cnn", pretrained=False)
    x_t = torch.randn(1, 3, 64, 64)
    x_t1 = torch.randn(1, 3, 64, 64)
    f_t = backbone.forward_features(x_t)["p2"]
    f_t1 = backbone.forward_features(x_t1)["p2"]
    c_out = corr(f_t, f_t1)
    assert c_out.shape[1] == 25

    rho_t = torch.rand(1, 1, 64, 64)
    rho_hat = torch.rand(1, 1, 64, 64, requires_grad=True)
    flow_fwd = torch.zeros(1, 2, 64, 64, requires_grad=True)
    flow_bwd = torch.zeros(1, 2, 64, 64)
    losses = compute_stage2_continuity_loss(rho_t, rho_hat, f_t, f_t1, flow_fwd, flow_bwd)
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()
    assert rho_hat.grad is not None and flow_fwd.grad is not None
