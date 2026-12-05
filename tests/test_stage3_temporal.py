import numpy as np
import torch

from trainers.stage3_temporal import (
    Stage3TemporalForecaster,
    compute_horizon_frame_offsets,
    maybe_apply_synthetic_socialforce_surge,
)


def test_stage3_forecaster_shapes_and_horizons():
    offsets = compute_horizon_frame_offsets([2.0, 3.5, 5.0], fps=25.0, frame_stride=6)
    assert offsets == [8, 15, 21]
    model = Stage3TemporalForecaster(in_channels=128, grid_size=16, hidden_dim=64, num_layers=2, num_horizons=3)
    x = torch.randn(2, 32, 128, 16, 16)
    y = model(x)
    assert y.shape == (2, 3, 16, 16)
    assert (y >= 0).all()


def test_synthetic_socialforce_surge_labeling():
    arr = np.ones((10, 1, 16, 16), dtype=np.float32)
    out, meta = maybe_apply_synthetic_socialforce_surge(arr, prob=1.0, seed=42)
    assert meta["synthetic_surge"] is True
    assert meta["source"] == "synthetic_surge_augmentation"
    assert float(out.sum()) > float(arr.sum())
