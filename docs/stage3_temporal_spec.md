# Stage 3 Temporal Forecasting Specification

- **Trainer:** [trainers/stage3_temporal.py](file:///E:/GRD/trainers/stage3_temporal.py) (`Stage3TemporalForecaster`)
- **Input:** `(B, T=32, C=128, G=16, G=16)` pooled spatial features
- **Output:** `(B, 3, 16, 16)` nonnegative future density grids for horizons `[2.0, 3.5, 5.0]` s
- **Temporal Offsets (25 FPS, `frame_stride=6`, `0.24s/step`):** `[8, 15, 21]` steps
- **Synthetic Augmentation:** `maybe_apply_synthetic_socialforce_surge` (`prob=0.20`, explicitly labeled `source="synthetic_surge_augmentation"`).
- **Status:** `CPU_READY` (`trainers/stage3_temporal.py --validate-cpu` passed).
