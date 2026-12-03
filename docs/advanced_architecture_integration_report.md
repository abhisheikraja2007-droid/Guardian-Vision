# Advanced Architecture Integration Report

- **Final Status:** `ADVANCED INTEGRATION PASS — STAGE 1 PILOT APPROVED`
- **Full Regression Suite (`pytest -q`):** `37 passed in 46.63s`

## Stage 1 Multi-Scale Spatial Learning
- **Model & Loss:** `CrowdFluxBackboneFPN` (`custom_cnn`, `fpn_dim=128`, `dropout2d=0.15`), `exact_patch_sums` at `{8, 16, 32}`, `compute_stage1_losses` (count + multi-scale patch + masked log-space scale + scale smoothness) in [models/backbone_fpn.py](file:///E:/GRD/models/backbone_fpn.py).
- **8-Iter Sanity Run:** `15.08s`, `peak_vram_mb=185.8`, `nonzero_pred_frac=1.0`, `train_loss=9.7978`.
- **1-Epoch Pilot (`runs/advanced_architecture_integration/`):** `train_loss=3.1849`, `train_count_loss=0.7747`, `train_patch_loss=0.6222`, `train_scale_loss=0.5907`, `train_MAE=97.88`, `val_loss=4.6349`, `val_MAE=243.1`, `val_RMSE=700.02`, `peak_vram_mb=187.6`, `duration_s=501.68`.

## Stage 2 & Stage 3 (Inactive Future Stages)
- **Stage 2:** `warp_grid_units`, `compute_fb_occlusion_mask`, `compute_jacobian_det`, `compute_stage2_continuity_loss` in [models/correlation_continuity.py](file:///E:/GRD/models/correlation_continuity.py); [configs/stage2_continuity.yaml](file:///E:/GRD/configs/stage2_continuity.yaml) (`train_scenes=[HT21-02, HT21-03]`, `val_scenes=[HT21-01, HT21-04]`, `25` fps).
- **Stage 3:** [configs/stage3_temporal.yaml](file:///E:/GRD/configs/stage3_temporal.yaml) (`TemporalGRU`, `grid_size=16`, `hidden_dim=64`, `num_layers=2`, `seq_len=32`, `frame_stride=6`, `effective_window_sec=7.68`, `zero_shot_eval=pets2009_s3`).
