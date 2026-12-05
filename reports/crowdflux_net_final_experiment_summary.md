# CrowdFlux-Net — Final Experiment Summary

**Project Root:** `E:\GRD`  
**Git Base Milestone:** `46a2b72` on `origin/main` (`https://github.com/abhisheikraja2007-droid/Guardian-Vision.git`)

---

## 1. Environment & Provenance Manifest

- **Python / PyTorch:** `3.11.9` / `2.11.0+cu128`
- **CUDA / Driver / GPU:** CUDA `12.8` / Driver `621.40` / `NVIDIA GeForce RTX 5050 Laptop GPU` (8,151 MiB VRAM)
- **ONNX / ONNX Runtime:** `onnx==1.23.2` (exported opset `18` / converted target `17`), `onnxruntime==1.20.2` (`TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`)
- **Simulator:** `pysocialforce==1.1.2`
- **Dataset Manifest (`data/manifests/dataset_manifest.json`):** `0A22D27355707C06A453B90718D31B7EC9427E05FD23A87561B65DB5605E7856`
- **Checkpoints:**
  - Stage 1 `runs/stage1_spatial/checkpoints/best_model.pt` (`epoch=5`): `49DA927D6A09579501D9C7E934FAE279A2E247CC039A59ABD19B15FBA458A3D9`
  - Stage 2 Exp0 `runs/stage2_continuity/checkpoints/last_model.pt` (`epoch=15`): `97E808E6A09B8A004C1598EEC849AE7C2FDBD9ED991C983B1B6E15A57FA60BFC`
  - Stage 2 Exp1 `runs/stage2_exp1/checkpoints/best_model.pt` (`epoch=18`): `2521D5AB2EE8F25CC8640385430F74988025CFBC1BC7456895B101A7BACD86DF`
  - Stage 3 `runs/stage3_temporal/checkpoints/best_model.pt` (`epoch=6`): `7779A52C063F6DE7CF176F7388B9F341570B9590E31D3E0E6D5834945F2324D4`
- **Configurations:**
  - `configs/stage2_exp1_final.yaml`: `4B23D57FD50A4FD7BD44564DF3F22E121421A60FE5146F58CE4882747DA1E1C8`
  - `configs/stage3_temporal.yaml`: `0F97B48BE03E11C9CF6B78890E31B78887B283EBE496D3AF788AAB36406A9D98`
  - `configs/stage3_state_channels.yaml`: `5D23048A14142D00820766227B606F6FB99210242D680E325E7A3DF54CCD543F`

---

## 2. Stage 1 — Spatial Density & Scale (`ConvNeXt-Tiny` + FPN)
- **Status:** **`PASS`** (Locked; [evaluate_jhu_test.py](file:///E:/GRD/scripts/evaluate_jhu_test.py), [evaluation_metadata.json](file:///E:/GRD/runs/jhu_test_evaluation/evaluation_metadata.json))
- **Dataset:** Official JHU-CROWD++ test split (`1,600` unseen images, `516,344` point annotations, `0` failed, `512×512` bilinear + ImageNet norm, zero train/val overlap).
- **Metrics:** `MAE = 142.14`, `Median AE = 24.00`, `RMSE = 565.19`, `Mean Signed Error = -103.44`, `P90 AE = 230.93`.

---

## 3. Stage 2 — Collapse Prevention Ablation (Exp0 vs. Exp1)
- **Status:** **`PASS`** ([stage2_exp0_vs_exp1_ablation.md](file:///E:/GRD/reports/stage2_exp0_vs_exp1_ablation.md), [stage2_exp1_final_report.md](file:///E:/GRD/reports/stage2_exp1_final_report.md))
- **Train / Val Split:** CroHD/HT21 (`5,741` frames @ `25` FPS, `576×1024` lossless PNG cache); train `HT21-02, HT21-03` (`4,313` base samples, random stride `[1,2,3,6]`); val `HT21-01, HT21-04` (`2,844` deterministic pairs, strides `[1,3]`).
- **Exp0 (`stage2_continuity`, Ep 15):** Unfrozen FPN at Epoch 6 caused `15.1×` `spatial_var_mean` collapse (`0.322776 -> 0.021345`, `cos_p90=0.99998`); `flow_bwd_head` received `0.0000` gradients; `FG/BG = 1.00×`.
- **Exp1 (`stage2_exp1`, Ep 18):** Frozen spatial backbone/FPN preserved `spatial_var_mean = 0.322769`; symmetric SSIM+Charbonnier + feature + continuity loss kept `grad_norm_flow_bwd_head = 0.02152`; synthetic `translate_x12` (`+3.0` cells) achieved `+2.3193 / -2.3342` median flow and `-76%` photometric warp error (`0.2488 -> 0.0617`); unseen `HT21-01` `FG/BG = 2.83×` (`0.5215 / 0.1845`), `HT21-04` `1.54×`, `val_loss = 0.05580`.

---

## 4. Stage 3 — Cached Physical-State Forecasting (`CrowdTemporalExtrapolator`)
- **Status:** **`PASS`** (Gate 4 **`PASS`**; [stage3_gate4_forecasting.md](file:///E:/GRD/reports/stage3_gate4_forecasting.md), [gate4_results.json](file:///E:/GRD/runs/stage3_temporal/reports/gate4_results.json))
- **Grid Cache:** `5,741` causal 8-channel `16×16` grids (`rho_norm, vx, vy, speed, r_crush, div_v, z_rho, dt`) extracted once via [extract_stage3_physical_grids.py](file:///E:/GRD/scripts/extract_stage3_physical_grids.py) (`581.48s`, `1,650.3 MB` peak VRAM, `100%` finite).
- **Training:** Exclusively `HT21-02, HT21-03` (`2,872` train / `577` internal temporal-tail val windows, `32` steps @ stride `6` = `7.44 s` at `25` FPS, `socialforce_surge_prob=0.20` train-only, early stopped Ep 16, best Ep 6).
- **Gate 4 Unseen-Scene Evaluation (`HT21-01, HT21-04`, `960` windows, identical masks & normalization):**
  - Constant-State Persistence: `0.49000` norm L1 (`2.0s: 0.45970`, `3.5s: 0.50653`, `5.0s: 0.50781`)
  - Constant-Velocity Advection: `0.49387` norm L1 (`2.0s: 0.46021`, `3.5s: 0.51025`, `5.0s: 0.51586`)
  - **`CrowdTemporalExtrapolator` (GRU):** **`0.44477`** norm L1 (`2.0s: 0.41694`, `3.5s: 0.45706`, `5.0s: 0.46430`)

---

## 5. Simulated Physical Crush Validation
- **Status:** **`PASS`** ([validate_physics_pressure.py](file:///E:/GRD/eval/validate_physics_pressure.py), [physics_pressure_validation.md](file:///E:/GRD/reports/physics_pressure_validation.md))
- **Methodology:** `pysocialforce==1.1.2` bottleneck scenarios (`15, 35, 60, 85` agents), rasterized onto `16×16` grids (`r_crush = rho * relu(-div_v)`) vs simulator `ObstacleForce.get_force()` wall repulsion (`F_wall`) across `16` non-overlapping 10-step windows.
- **Result:** `Pearson r = 0.5782` (95% block-bootstrap CI: `[0.2110, 0.8875]`).

---

## 6. ONNX Export & Edge Latency Baseline
- **Status:** ONNX Export **`PASS`** | TensorRT Engine **`BLOCKED`** ([export_tensorrt.py](file:///E:/GRD/eval/export_tensorrt.py), [tensorrt_edge_benchmark.md](file:///E:/GRD/reports/tensorrt_edge_benchmark.md))
- **ONNX Export:** `stage1_convnext.onnx` (`1×3×576×1024`, `float32`, ORT `density_max_abs_diff = 0.0`, `mass_diff = 0.0`) and `stage2_corr.onnx` (`2 × 1×128×144×256`).
- **PyTorch Synchronized Pair Latency (`1×3×576×1024`, 20 warmup / 80 iters, `warp_grid_units` & `compute_jacobian_det` kept in `float32`):**
  - FP32: `83.096 ms` (`12.03 FPS`), `314.5 MB` peak VRAM
  - AMP FP16 (`float32` geometry): **`53.555 ms` (`18.67 FPS`)**, `314.5 MB` peak VRAM (`density_max_abs_diff=0.0`, `flow_max_abs_diff=0.000625`)

---

## 7. PETS 2009 — Qualitative Zero-Shot Cross-Camera Check
- **Status:** **`QUALITATIVE ONLY`** (`ROC-AUC: NOT_COMPUTABLE_NO_REFERENCE_LABELS`; [evaluate_pets_zero_shot.py](file:///E:/GRD/eval/evaluate_pets_zero_shot.py), [pets_s3_zero_shot_evaluation.md](file:///E:/GRD/reports/pets_s3_zero_shot_evaluation.md))
- **Provenance:** Excluded from Stage 1, Stage 2, and Stage 3 training, validation, tuning, and checkpointing.
- **Qualitative Observation:**
  > We additionally conducted a qualitative zero-shot cross-camera stability check on PETS 2009, using `S2/L1/View_001` (`120` frames). The sequence produced a mean estimated count of `4.0` and a 90th-percentile divergence value of `1.4613`. Since independently verified binary anomaly labels were unavailable (and `S3` is absent on disk), we do not report ROC-AUC or quantitative anomaly-detection accuracy for this sequence.

---

## 8. Reproducibility Commands
```powershell
Set-Location E:\GRD
python scripts/evaluate_jhu_test.py --device cuda
python scripts/audit_stage2_motion_sanity.py --stage2-ckpt runs/stage2_exp1/checkpoints/best_model.pt --device cuda
python scripts/extract_stage3_physical_grids.py --batch-size 8
python trainers/stage3_temporal.py --config configs/stage3_temporal.yaml --run-dir runs/stage3_temporal
python eval/evaluate_stage3_forecasting.py
python eval/evaluate_pets_zero_shot.py --max-frames 120
python eval/validate_physics_pressure.py
python eval/export_tensorrt.py --benchmark
```

## 9. Known Limitations
- PETS 2009 `S3` and binary anomaly ground-truth labels are absent locally; ROC-AUC is `NOT_COMPUTABLE_NO_REFERENCE_LABELS`.
- `pysocialforce` `ObstacleForce` is exponential particle repulsion, not real-world calibrated crowd pressure (kPa).
- Qualitative cross-camera stability on PETS `S2/L1/View_001` does not establish generalization across all CCTV domains.
- Native TensorRT engine build (`trtexec` / `tensorrt` Python API) is not installed on this host.
