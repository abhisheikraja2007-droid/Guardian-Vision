from models.backbone_fpn import CrowdFluxBackboneFPN
from trainers.stage2_continuity import apply_freeze_schedule


def test_stage2_freeze_and_unfreeze_schedule():
    m = CrowdFluxBackboneFPN(backbone_name="convnext_tiny", pretrained=False, fpn_dim=128)
    unfrozen_ep1 = apply_freeze_schedule(m, epoch=1, unfreeze_fpn_epoch=6)
    assert len(unfrozen_ep1) == 0
    assert not any(p.requires_grad for p in m.parameters())

    unfrozen_ep6 = apply_freeze_schedule(m, epoch=6, unfreeze_fpn_epoch=6)
    assert len(unfrozen_ep6) > 0
    for name, p in m.named_parameters():
        if name.startswith(("features.", "density_head.", "scale_head.")):
            assert not p.requires_grad
        elif name.startswith(("lat", "smooth")):
            assert p.requires_grad
