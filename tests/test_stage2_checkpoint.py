from pathlib import Path

import torch

from trainers.stage2_continuity import save_stage2_checkpoint_atomic


def test_stage2_checkpoint_save_and_load(tmp_path):
    ckpt = {
        "epoch": 5,
        "best_val_loss": 0.42,
        "stage1_sha256": "abc123",
        "spatial_state": {"w": torch.ones(2, 2)},
        "corr_state": {"c": torch.zeros(2, 2)},
    }
    p = tmp_path / "best_model.pt"
    save_stage2_checkpoint_atomic(ckpt, p)
    assert p.is_file()
    loaded = torch.load(p, map_location="cpu", weights_only=False)
    assert loaded["epoch"] == 5
    assert loaded["stage1_sha256"] == "abc123"
