# Stage 3 Gate 4 — Unseen-Scene Forecasting Evaluation

**Gate 4 Status:** **`PASS`**  
**Checkpoint:** `E:\GRD\runs\stage3_temporal\checkpoints\best_model.pt` (Epoch `6`)  
**Unseen Scenes:** `HT21-01, HT21-04` (`960` windows, `32` steps @ stride `6` = `7.44 s` at `25` FPS)  

## Aggregate Normalized L1 Comparison (Lower is Better)

| Model | Aggregate Norm L1 | 2.0s Norm L1 (`rho_norm` MAE) | 3.5s Norm L1 (`rho_norm` MAE) | 5.0s Norm L1 (`rho_norm` MAE) |
|---|---:|---:|---:|---:|
| Constant-State Persistence | `0.49000` | `0.45970` (`0.02578`) | `0.50653` (`0.02941`) | `0.50781` (`0.03170`) |
| Constant-Velocity Advection | `0.49387` | `0.46021` (`0.02601`) | `0.51025` (`0.03107`) | `0.51586` (`0.03528`) |
| CrowdTemporalExtrapolator (GRU) | `0.44477` | `0.41694` (`0.02841`) | `0.45706` (`0.03328`) | `0.46430` (`0.03541`) |
