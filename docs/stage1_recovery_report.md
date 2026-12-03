# Stage 1 Recovery Report

- **Status:** `STAGE 1 RECOVERY PASS — PILOT APPROVED`
- **Experiment Directory:** `runs/stage1_spatial_recovery/` (original `runs/stage1_spatial/` preserved)

## Summary of Fixes & Measured Results
1. **Zero-Collapse Fix:** Replaced sparse `F.mse_loss(..., reduction="mean")` + final `ReLU` with spatial sum-squared pixel loss + normalized count error (`|sum(pred) - N_gt| / (N_gt + 10.0)`) in `float32`, and `Softplus` output activation + `Dropout2d(0.15)`.
2. **Density Cache:** Precomputed `3,460` `.npz` entries (`0` failed) in `365.64s` (`54.06 GB`).
3. **AMP & DataLoader:** Verified native `bfloat16` on RTX 5050 (`BF16 supported: True`); selected `num_workers=2` (`0.354s/batch`).
4. **8-Iter Sanity Run:** `14.84s` (vs `1,536.4s` baseline), `nonzero_pred_frac=1.0`, `train_loss=2.7766`, `peak_vram_mb=335.1`.
5. **2-Epoch Pilot:**
   - **Epoch 1:** `train_loss=1.9583`, `train_MAE=96.27`, `val_loss=17.3337`, `val_MAE=226.0`, `val_RMSE=666.69`, `duration=176.31s`, `peak_vram_mb=336.3`
   - **Epoch 2:** `train_loss=1.9163`, `train_MAE=86.01`, `val_loss=16.9902`, `val_MAE=228.25`, `val_RMSE=664.52`, `duration=158.73s`, `peak_vram_mb=336.3`
   - **Checkpoints:** `runs/stage1_spatial_recovery/checkpoints/best_model.pt`, `runs/stage1_spatial_recovery/checkpoints/last_model.pt`
