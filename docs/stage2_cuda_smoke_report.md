# Stage 2 CUDA Smoke Report

- **Config:** [configs/stage2_smoke.yaml](file:///E:/GRD/configs/stage2_smoke.yaml) (`576 x 1024`, `batch_size=1`, `bfloat16`)
- **Result:** `PASS`
  - `train_loss`: `0.0337` (`continuity=0.0001`, `feat=0.0673`, `fold=0.0`, `smooth=0.0004`)
  - `valid_mask_ratio`: `0.9913`
  - `det_j_min`: `0.9863` | `det_j_mean`: `1.0`
  - `val_loss`: `0.0109`
  - `peak_vram_mb`: `813.0` MB
  - `duration_s`: `15.32` s
