# Stage 3 Temporal Forecasting Configuration Specification

- **Config:** [configs/stage3_temporal.yaml](file:///E:/GRD/configs/stage3_temporal.yaml) (`status: INACTIVE_FUTURE_STAGE`)
- **Model:** `TemporalGRU` (`grid_size=16`, `hidden_dim=64`, `num_layers=2`, `dropout=0.2`, `pooled_feature_noise_std=0.05`)
- **Temporal Sampling:** CroHD source is `25` fps. With `frame_stride=6` (`0.24s/step`), `seq_len=32` covers `7.68s`.
- **Horizons:** `2.0s`, `3.5s`, `5.0s`.
- **Zero-Shot Isolation:** `pets2009_s3` is strictly excluded from training and validation-based tuning.
