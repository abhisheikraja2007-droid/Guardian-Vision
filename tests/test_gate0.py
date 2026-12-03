import torch

from models.backbone_fpn import BackboneFPN
from models.correlation_continuity import CorrelationContinuity
from models.temporal_gru import TemporalGRU


def test_backbone_fpn_shapes_and_grad():
    model = BackboneFPN(in_channels=3, base_channels=32, fpn_channels=128)
    x = torch.randn(2, 3, 255, 257, requires_grad=True)
    feats = model(x)
    assert set(feats.keys()) == {"p2", "p3", "p4"}
    assert feats["p2"].shape[0] == 2 and feats["p2"].shape[1] == 128
    loss = feats["p2"].sum() + feats["p3"].sum() + feats["p4"].sum()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_correlation_continuity_stability_and_grad():
    mod = CorrelationContinuity(in_channels=128, max_displacement=2)
    f1 = torch.randn(2, 128, 16, 16, requires_grad=True)
    f2 = torch.randn(2, 128, 16, 16, requires_grad=True)
    out = mod(f1, f2)
    assert out.shape == (2, 25, 16, 16)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert f1.grad is not None and f2.grad is not None


def test_temporal_gru_shapes_and_grad():
    gru = TemporalGRU(input_dim=128, hidden_dim=64, num_layers=2)
    x = torch.randn(2, 5, 128, requires_grad=True)
    out, hn = gru(x)
    assert out.shape == (2, 5, 64)
    assert hn.shape == (2, 2, 64)
    out.sum().backward()
    assert x.grad is not None


def test_gate0_cuda_amp_smoke():
    if not torch.cuda.is_available():
        return
    model = BackboneFPN(3, 32, 128).cuda()
    x = torch.randn(1, 3, 256, 256, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16):
        feats = model(x)
        loss = feats["p2"].mean()
    assert torch.isfinite(loss)
