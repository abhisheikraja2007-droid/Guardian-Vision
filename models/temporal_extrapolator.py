import torch
import torch.nn as nn
import torch.nn.functional as F

from models.temporal_gru import TemporalGRU

NONNEG_CHANNELS = (0, 3, 4)


class CrowdTemporalExtrapolator(nn.Module):
    """Spatio-temporal GRU forecasting 8-channel 16x16 physical-state grids at multiple horizons."""

    def __init__(
        self,
        in_channels: int = 8,
        grid_size: int = 16,
        hidden_dim: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
        num_horizons: int = 3,
        noise_std: float = 0.02,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        self.num_horizons = num_horizons
        self.noise_std = noise_std

        self.spatial_enc = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(inplace=True),
        )
        # Per-cell temporal GRU shares weights across the 16x16 grid for spatial equivariance
        self.gru = TemporalGRU(input_dim=hidden_dim, hidden_dim=hidden_dim, num_layers=num_layers)
        self.drop = nn.Dropout(p=dropout)
        self.delta_head = nn.Conv2d(hidden_dim, num_horizons * in_channels, kernel_size=1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_seq: (B, T, C, H, W) physical-state sequence (default C=8, H=W=16)
        Returns:
            preds: (B, K, C, H, W) multi-horizon physical-state forecasts
        """
        if x_seq.ndim != 5:
            raise ValueError(f"Expected 5D tensor (B, T, C, H, W), got {x_seq.shape}")
        b, t, c, h, w = x_seq.shape
        x = x_seq
        if self.training and self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std

        enc = self.spatial_enc(x.reshape(b * t, c, h, w))
        # (B, T, D, H, W) -> (B*H*W, T, D)
        seq_cells = enc.view(b, t, self.hidden_dim, h, w).permute(0, 3, 4, 1, 2).reshape(b * h * w, t, self.hidden_dim)
        gru_out, _ = self.gru(seq_cells)
        last = self.drop(gru_out[:, -1, :])
        last_grid = last.view(b, h, w, self.hidden_dim).permute(0, 3, 1, 2).contiguous()
        deltas = self.delta_head(last_grid).view(b, self.num_horizons, c, h, w)

        base = x_seq[:, -1:, :, :, :].expand(b, self.num_horizons, c, h, w)
        raw = base + deltas
        out_channels = []
        for ch in range(c):
            if ch in NONNEG_CHANNELS:
                out_channels.append(F.relu(raw[:, :, ch]))
            else:
                out_channels.append(raw[:, :, ch])
        return torch.stack(out_channels, dim=2)
