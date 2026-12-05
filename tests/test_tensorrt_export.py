import torch

from eval.export_tensorrt import Stage1ExportWrapper
from models.backbone_fpn import CrowdFluxBackboneFPN


def test_export_wrapper_static_shape_cpu():
    model = CrowdFluxBackboneFPN(backbone_name="custom_cnn", pretrained=False, fpn_dim=128).eval()
    wrapper = Stage1ExportWrapper(model).eval()
    x = torch.randn(1, 3, 128, 256)
    with torch.no_grad():
        d, s = wrapper(x)
    assert d.shape == (1, 1, 128, 256)
    assert s.shape == (1, 1, 128, 256)
