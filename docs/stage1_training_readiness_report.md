# Stage 1 Training Readiness Report (ConvNeXt-Tiny)

- **Git Milestone Commit:** `b5c3a23` (`Phase 2: Advanced architecture integration and Stage 1 pilot pass`)
- **Backbone:** `convnext_tiny` (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`) + FPN (`fpn_dim=128`)
- **Selected Config:** `batch_size=4`, `grad_accum_steps=4` (`B_effective=16`), `bfloat16`, `512x512`, `num_workers=2`
- **Tests (`pytest -q`):** `37 passed in 41.93s`
- **1-Epoch Readiness Gate:**
  - `train_loss`: `6.0518` (`count=0.8883`, `patch=0.7279`, `scale=1.6283`)
  - `train_MAE`: `115.58`
  - `val_loss`: `4.4202` | `val_MAE`: `263.82` | `val_RMSE`: `715.94`
  - `peak_vram_mb`: `1953.4` MB
  - `duration_s`: `485.68` s (~8.09 min/epoch; 60-epoch estimate ~8.1 hours)
- **Status:** `READY`
