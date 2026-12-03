import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BackboneFPN(nn.Module):
    """Lightweight Conv+FPN backbone for 8GB VRAM (strides 4, 8, 16, 32)."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32, fpn_channels: int = 128):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = nn.Sequential(
            ConvBNReLU(in_channels, c1, 3, stride=2, padding=1),
            ConvBNReLU(c1, c1, 3, stride=1, padding=1),
        )
        self.stage2 = nn.Sequential(ConvBNReLU(c1, c2, 3, stride=2, padding=1), ConvBNReLU(c2, c2))
        self.stage3 = nn.Sequential(ConvBNReLU(c2, c3, 3, stride=2, padding=1), ConvBNReLU(c3, c3))
        self.stage4 = nn.Sequential(ConvBNReLU(c3, c4, 3, stride=2, padding=1), ConvBNReLU(c4, c4))

        self.lat4 = nn.Conv2d(c4, fpn_channels, 1)
        self.lat3 = nn.Conv2d(c3, fpn_channels, 1)
        self.lat2 = nn.Conv2d(c2, fpn_channels, 1)

        self.smooth3 = ConvBNReLU(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth2 = ConvBNReLU(fpn_channels, fpn_channels, 3, padding=1)
        self.fpn_channels = fpn_channels

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p4 = self.lat4(c4)
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))
        return {"p2": p2, "p3": p3, "p4": p4}
