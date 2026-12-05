# Stage 2 & Stage 3 Milestone Report

## A. Stage 1 Preservation
- **Commit:** `699f977` (`Phase 2 complete: Stage 1 ConvNeXt-Tiny training and locked JHU test eval`) pushed to `origin/main`.
- **Stage 1 Checkpoint SHA-256:** `49da927d6a09579501d9c7e934fae279a2e247cc039a59abd19b15fba458a3d9`
- **Locked JHU Test Metrics (1,600 images):** `MAE=142.14`, `Median AE=24.00`, `RMSE=565.19`, `Mean Signed Error=-103.44`, `P90 AE=230.93`, `Max AE=8941.35`.

## B. Stage 2
- **Scene Split (HT21, 25 FPS, 1920x1080):** `train=[HT21-02 (3,315), HT21-03 (1,000)]` (`4,315` frames); `val=[HT21-01 (429), HT21-04 (997)]` (`1,426` frames).
- **CUDA Smoke Gate (`576x1024`, `bfloat16`):** `PASS` (`train_loss=0.0337`, `valid_mask_ratio=0.9913`, `det_j_min=0.9863`, `det_j_mean=1.0`, `peak_vram_mb=813.0`, `duration_s=15.32`).
- **Full 35-Epoch Training (`task-497`):** `RUNNING` in background (`runs/stage2_continuity/`).

## C. Stage 3, PETS & TensorRT (CPU-Only Preparation Complete)
- **Stage 3 (`trainers/stage3_temporal.py`):** `CPU_OK` (`output_shape=[1, 3, 16, 16]`, `horizon_step_offsets=[8, 15, 21]`).
- **PETS 2009 (`eval/evaluate_pets_zero_shot.py`):** `roc_auc_available=false` (`5,565` samples, no binary anomaly labels; unsupervised spatial dispersion implemented).
- **TensorRT (`eval/export_tensorrt.py`):** Export wrapper validated on CPU; GPU engine build & benchmark pending Stage 2 completion.

## Final Status
`STAGE 2 SMOKE PASS — FULL TRAINING RUNNING; STAGE 3 / PETS / TENSORRT CPU PREPARATION COMPLETE`
