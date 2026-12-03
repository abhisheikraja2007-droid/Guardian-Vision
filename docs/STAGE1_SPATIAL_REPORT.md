# Stage 1 Spatial Training Report

- **Config:** [stage1_spatial.yaml](file:///E:/GRD/configs/stage1_spatial.yaml)
- **Trainer:** [stage1_spatial.py](file:///E:/GRD/trainers/stage1_spatial.py)
- **Precision:** FP16 (`torch.amp.autocast` + `GradScaler`)
- **Batch Size / Grad Accum:** `1` / `8` (`num_workers=0`)
- **Smoke Test:** `SMOKE_OK loss=0.333133 peak_vram_mb=79.7`
- **Mini-Training (8 train iters, 20 val samples):**
  - `train_loss`: `0.000001`
  - `val_loss`: `0.000001`
  - `MAE`: `535.05`
  - `RMSE`: `1254.85`
  - `peak_vram_mb`: `2573.6` MB
  - `time`: `1536.4s`
- **Checkpoints:**
  - `runs/stage1_spatial/checkpoints/best_model.pt`
  - `runs/stage1_spatial/checkpoints/last_model.pt`
