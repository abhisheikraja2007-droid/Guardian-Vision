# CrowdFlux-Net — Final Release Verification Report

**Project Root:** `E:\GRD`  
**Final Status:** **`RELEASED_WITH_LIMITATIONS`**

---

## A. Git Release

- **Branch:** `main`
- **Remote:** `origin` (`https://github.com/abhisheikraja2007-droid/Guardian-Vision.git`)
- **Previous Milestone Commit:** `46a2b72` (verified ancestor of `HEAD`)
- **Final Release Commit:** `5332bcd` (`release: finalize CrowdFlux-Net experimental suite`)
- **Push Status:** `PASS` (`46a2b72..5332bcd main -> main`, verified via `git ls-remote origin refs/heads/main`)
- **Files Committed (`21` files):** Stage 3 model (`models/temporal_extrapolator.py`), trainer (`trainers/stage3_temporal.py`), grid extractor (`scripts/extract_stage3_physical_grids.py`), Stage 3 configs (`configs/stage3_temporal.yaml`, `configs/stage3_state_channels.yaml`), evaluation & export scripts (`eval/evaluate_stage3_forecasting.py`, `eval/evaluate_pets_zero_shot.py`, `eval/validate_physics_pressure.py`, `eval/export_tensorrt.py`), unit tests (`tests/test_pets_zero_shot.py`, `tests/test_stage3_temporal.py`, `tests/test_tensorrt_export.py`), and final reports (`reports/crowdflux_net_final_experiment_summary.md`, `reports/stage3_gate4_forecasting.md`, `reports/pets_s3_zero_shot_evaluation.md`, `reports/physics_pressure_validation.md`, `reports/tensorrt_edge_benchmark.md`, plus `docs/`).
- **Excluded Artifacts:** `data/`, `data/cache/`, `runs/` (checkpoints, `.npz` grids, ONNX binaries, logs), and credentials.
- **CPU-Safe Tests Executed Before Commit:** `11 passed in 3.76s` (`test_stage3_temporal.py`, `test_pets_zero_shot.py`, `test_tensorrt_export.py`, `test_stage2_exp1.py`, `test_stage2_collapse_audit.py`, `test_stage2_geometry.py`).

---

## B. Scientific Evidence

| Stage | Result | Evidence Status |
|---|---|---|
| **Stage 1** | JHU-CROWD++ (`1,600` test images): `MAE=142.14`, `Median AE=24.00`, `RMSE=565.19` (`49DA927D...`) | **`PASS`** |
| **Stage 2** | Exp0 (`15.1×` var collapse, `0.0` bwd grad) vs Exp1 (`0.32277` preserved, `2.83×` FG/BG, `val_loss=0.05580`, `-76%` warp err) | **`PASS`** |
| **Stage 3** | `CrowdTemporalExtrapolator` (`0.44477` norm L1) beats Persistence (`0.49000`) & Constant-Velocity (`0.49387`) across `960` unseen `HT21-01/04` windows (`2.0s/3.5s/5.0s`) | **`PASS`** |
| **Physical validation** | `pysocialforce==1.1.2` `ObstacleForce` vs `R_crush`: `r = 0.5782` (95% CI `[0.2110, 0.8875]`, `16` independent windows) | **`PASS`** |
| **ONNX export** | `stage1_convnext.onnx` (`85515CAF...`) ORT `density_max_abs_diff = 0.0`, `mass_diff = 0.0`; PyTorch AMP FP16 (`float32` geom) pair `53.555 ms` (`18.67 FPS`, `314.5 MB`) | **`PASS`** |
| **PETS 2009** | `S2/L1/View_001` (`120` frames): `mean_count = 4.0`, `p90_div_v = 1.4613`; `ROC-AUC = NOT_COMPUTABLE_NO_REFERENCE_LABELS` | **`QUALITATIVE ONLY`** |

---

## C. ONNX Runtime Optimization (`runs/onnxruntime_benchmark/ort_benchmark_results.json`)

- **Scope:** Single-frame Stage 1 spatial inference (`stage1_convnext.onnx`, `1×3×576×1024`, `float32` I/O). *(Separate scope from the `53.555 ms / 18.67 FPS` PyTorch AMP FP16 end-to-end **pair** benchmark `spatial(t-1)+spatial(t)+corr+warp+det_J` in `tensorrt_edge_benchmark.md`.)*
- **CUDA Execution Provider:** Active (`cuda_active=true`, `onnxruntime==1.20.2`, `CUDAExecutionProvider`; `CPUExecutionProvider` listed as fallback only, CUDA active for inference).
- **ORT FP32 (`50` warmup / `200` iters, `NVIDIA GeForce RTX 5050 Laptop GPU`):** `init=593.29 ms`, `mean=40.360 ms`, `median=40.406 ms`, `p90=41.048 ms`, **`24.78 FPS`** (`1000 / mean_ms`).
- **ORT FP16 (`stage1_convnext_fp16.onnx`, `keep_io_types=True`, SHA-256 `b6c0b816...`):**
  - `init=124.14 ms`, `mean=20.566 ms`, `median=20.713 ms`, `p90=21.606 ms`, **`48.62 FPS`** (`1000 / mean_ms = 1000 / 20.566`; median-implied throughput is `48.28 FPS`).
  - Numerical deviation vs ORT FP32 reference: `density_max_abs_diff = 0.000025` (`2.5e-05`), `density_mean_abs_diff = 3.5e-07`, `mass_diff = 0.209106`, `nan_count = 0`, `inf_count = 0`.
- **Native TensorRT Engine (`trtexec` / `tensorrt`):** **`BLOCKED`** (not installed on host).

---

## D. Limitations & Threats to Validity

1. **PETS 2009:** Qualitative zero-shot cross-camera stability check only (`S2/L1/View_001`). No independently verified binary anomaly labels (and `S3` is absent on disk); therefore no ROC-AUC or quantitative anomaly-detection accuracy claim is made.
2. **PySocialForce:** `ObstacleForce` is a simulator-derived particle repulsion proxy. The correlation `r = 0.5782` (95% CI `[0.2110, 0.8875]`) supports a simulation-level relationship, not calibrated real-world physical crowd pressure (`N/m` or `kPa`) ground truth.
3. **Runtime Scope Distinction:** ONNX Runtime FP16 (`48.62 FPS` from `20.566 ms` mean / `20.713 ms` median) is a single-frame Stage 1 spatial inference benchmark (`1×3×576×1024`), whereas the `53.555 ms / 18.67 FPS` PyTorch AMP FP16 result in `tensorrt_edge_benchmark.md` measures a wider two-frame pair pipeline (`spatial(t-1) + spatial(t) + corr + float32 warp + det_J`). They are distinct runtime scopes and must not be conflated.
4. **Deployment:** Native TensorRT FP16 engine compilation remains `BLOCKED` until `tensorrt`/`trtexec` is installed.

---

## E. Final Status

**`RELEASED_WITH_LIMITATIONS`** — Git release (`5332bcd` on `origin/main`) and all Stage 1–3, physics, and ONNX Runtime CUDA FP32/FP16 verification gates passed, with PETS binary ROC-AUC (`NOT_COMPUTABLE`) and native TensorRT engine build (`BLOCKED`) explicitly documented.
