# Stage 1 Full Training Report (ConvNeXt-Tiny)

- **Status:** `COMPLETE` (early stopping triggered at Epoch 13, `patience=8`)
- **Backbone:** `convnext_tiny` (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, `fpn_dim=128`)
- **Config:** `batch_size=4`, `grad_accum_steps=4` (`B_effective=16`), `bfloat16`, `512x512`
- **Best Checkpoint (Epoch 5):** `runs/stage1_spatial/checkpoints/best_model.pt` (`val_MAE=123.45`, `val_RMSE=473.97`)
- **Final Epoch (Epoch 13):** `train_loss=1.58`, `train_MAE=30.59`, `val_loss=2.5421`, `val_MAE=138.02`, `val_RMSE=518.55`, `peak_vram_mb=1953.6`
- **Logs:** `runs/stage1_spatial/logs/metrics.jsonl`
