import torch
import torch.nn as nn
import torch.nn.functional as F


class CorrelationContinuity(nn.Module):
    """Local cosine-correlation continuity module between consecutive spatial feature maps."""

    def __init__(self, in_channels: int, max_displacement: int = 2):
        super().__init__()
        self.max_displacement = max_displacement
        k = 2 * max_displacement + 1
        self.proj = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.out_channels = k * k

    def forward(self, f_prev: torch.Tensor, f_curr: torch.Tensor) -> torch.Tensor:
        if f_prev.shape != f_curr.shape:
            raise ValueError(f"Shape mismatch: {f_prev.shape} vs {f_curr.shape}")
        q = F.normalize(self.proj(f_curr), dim=1, eps=1e-6)
        k = F.normalize(self.proj(f_prev), dim=1, eps=1e-6)
        d = self.max_displacement
        k_pad = F.pad(k, (d, d, d, d), mode="constant", value=0.0)
        _, _, h, w = q.shape
        corrs = []
        for dy in range(2 * d + 1):
            for dx in range(2 * d + 1):
                shifted = k_pad[:, :, dy : dy + h, dx : dx + w]
                corrs.append((q * shifted).sum(dim=1, keepdim=True))
        return torch.cat(corrs, dim=1)
