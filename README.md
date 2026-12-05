# CrowdFlux-Net

**Physics-Grounded Spatio-Temporal Crowd Density Estimation, Bidirectional Continuity Flow & Multi-Horizon Forecasting**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0%2Bcu128-EE4C2C.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.20.2%20CUDA-005CED.svg)](https://onnxruntime.ai/)
[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB.svg)](https://www.python.org/)
[![Status](https://img.shields.io/badge/Release-RELEASED__WITH__LIMITATIONS-success.svg)](reports/CROWDFLUX_NET_FINAL_RELEASE_REPORT.md)

CrowdFlux-Net is a three-stage computer vision and physical-state forecasting pipeline for dense crowd monitoring. It pairs a **ConvNeXt-Tiny + FPN** spatial density/scale estimator (Stage 1), a **symmetric bidirectional correlation flow network** with photometric and diffeomorphic Jacobian regularization (Stage 2 Exp1), and a **causal 8-channel `16×16` spatio-temporal GRU extrapolator** for 2.0s–5.0s multi-horizon forecasting (Stage 3).

---

## Architecture Overview

```mermaid
flowchart LR
    I["Input Frame(s) 576x1024 RGB"] --> S1["Stage 1: ConvNeXt-Tiny + FPN (Frozen)"]
    S1 -->|"p2 (128x144x256)"| S2["Stage 2: CoarseToFineCorrelationContinuity"]
    S1 -->|"density + scale_map"| G["Causal 8-Ch 16x16 Physical Grid"]
    S2 -->|"flow_bwd -> -flow_bwd / dt"| G
    G -->|"32 steps @ 7.44s"| S3["Stage 3: CrowdTemporalExtrapolator (GRU)"]
    S3 -->|"2.0s / 3.5s / 5.0s"| OUT["Multi-Horizon Density, Velocity & R_crush"]
```

### Key Design Decisions
- **Stage 1 (`models/backbone_fpn.py`):** Pretrained `ConvNeXt-Tiny` (`IMAGENET1K_V1`) + 128-d FPN trained with count loss, multi-scale exact patch sums (`8, 16, 32`), and masked log-space scale supervision.
- **Stage 2 Exp1 (`models/correlation_continuity.py`, `trainers/stage2_exp1.py`):** Fixes Stage 2 Exp0's FPN representation collapse (`15.1×` variance drop) and dead backward-flow head (`0.0` gradients) by keeping Stage 1 spatial weights frozen in `.eval()` and applying symmetric forward/backward warping with masked `0.85 * DSSIM + 0.15 * Charbonnier` photometric supervision + Jacobian folding regularization (`det_J`).
- **Stage 3 (`models/temporal_extrapolator.py`, `trainers/stage3_temporal.py`):** Extracts causal 8-channel `16×16` physical-state grids (`rho_norm, vx, vy, speed, r_crush, div_v, z_rho, dt`) once using `(t-1, t)` pairs (zero future-frame leakage) and trains a per-cell residual `TemporalGRU` across `2.0s`, `3.5s`, and `5.0s` horizons.

---

## Verified Benchmark Results

### 1. Stage 1 — JHU-CROWD++ Locked Test Evaluation (`1,600` unseen images)
| Metric | Value | Artifact |
|---|---:|---|
| **MAE** | `142.14` | [evaluation_metadata.json](runs/jhu_test_evaluation/evaluation_metadata.json) |
| **Median AE** | `24.00` | [CONFERENCE_RESULTS_LOCK.md](docs/CONFERENCE_RESULTS_LOCK.md) |
| **RMSE** | `565.19` | `49DA927D...` (`convnext_tiny`) |

### 2. Stage 2 — Collapse-Prevention Ablation (HT21 Scene-Disjoint Split)
*Train: `HT21-02, HT21-03` (`4,313` base samples, random stride `[1,2,3,6]`) | Val: `HT21-01, HT21-04` (`2,844` pairs, strides `[1,3]`)*

| Metric | Stage 2 Exp0 (Collapsed) | Stage 2 Exp1 (Final Ep 18) |
|---|---:|---:|
| Spatial `p2` variance (`HT21-01`) | `0.3228 → 0.0213` (`15.1×` drop) | `0.322776 → 0.322769` (preserved) |
| Backward-flow head `grad_norm` | `0.0000` (dead head) | `0.02152` (symmetric) |
| Synthetic `translate_x12` (`+3.0` cells) | `+0.1386 / 0.0000` | **`+2.3193 / -2.3342`** (`-76%` warp error) |
| `HT21-01` FG / BG flow ratio | `1.00×` (`0.1386 / 0.1390`) | **`2.83×`** (`0.5215 / 0.1845`) |
| Unseen `val_loss` | `0.0026` (degenerate) | **`0.05580`** |

### 3. Stage 3 — Gate 4 Multi-Horizon Forecasting (`960` unseen `HT21-01/04` windows)
| Model | Aggregate Norm L1 | 2.0s Norm L1 | 3.5s Norm L1 | 5.0s Norm L1 |
|---|---:|---:|---:|---:|
| Constant-State Persistence | `0.49000` | `0.45970` | `0.50653` | `0.50781` |
| Constant-Velocity Advection | `0.49387` | `0.46021` | `0.51025` | `0.51586` |
| **`CrowdTemporalExtrapolator` (GRU)** | **`0.44477`** | **`0.41694`** | **`0.45706`** | **`0.46430`** |

### 4. Simulated Physical Consistency & Qualitative Cross-Camera Check
- **PySocialForce Bottleneck Validation (`pysocialforce==1.1.2`):** `Pearson r(R_crush, F_wall) = 0.5782` (95% block-bootstrap CI `[0.2110, 0.8875]` across `16` non-overlapping windows; [physics_pressure_validation.md](reports/physics_pressure_validation.md)).
- **PETS 2009 Qualitative Check (`S2/L1/View_001`, `120` frames):** `mean_count = 4.0`, `p90_div_v = 1.4613`. Independent binary anomaly labels and `S3` are absent on disk; `ROC-AUC` is `NOT_COMPUTABLE_NO_REFERENCE_LABELS`.

### 5. Edge Runtime Benchmarks (`NVIDIA GeForce RTX 5050 Laptop GPU`, `1×3×576×1024`)
| Runtime & Precision | Scope | Mean / Median Latency | Throughput | Max Diff vs FP32 |
|---|---|---:|---:|---:|
| **ONNX Runtime FP32** (`CUDAExecutionProvider`) | Single-frame Stage 1 | `40.360 ms` / `40.406 ms` | `24.78 FPS` | Reference (`0.0`) |
| **ONNX Runtime FP16** (`keep_io_types=True`) | Single-frame Stage 1 | **`20.566 ms` / `20.713 ms`** | **`48.62 FPS`** (`1000/mean`) | `2.5e-05` (`0` NaN/Inf) |
| **PyTorch AMP FP16** (`float32` warp & `det_J`) | Two-frame Stage 1+2 pair | `53.555 ms` mean | `18.67 FPS` | `0.0` (density), `6.25e-4` (flow) |
| **Native TensorRT Engine** (`trtexec`) | — | — | `BLOCKED` | Not installed on host |

---

## Repository Structure

```text
E:\GRD
├── configs/                 # Stage 1, Stage 2 Exp1 locked, Stage 3 channel & training configs
├── datasets/                # Parsers (JHU-CROWD++, ShanghaiTech, CroHD/HT21, PETS2009) & loaders
├── deploy/                  # Production ONNX Runtime inference CLI, Dockerfile & serving guide
├── docs/                    # Architecture audits, specs & locked results
├── eval/                    # Gate 4, PETS zero-shot, PySocialForce & ORT/ONNX benchmarks
├── models/                  # CrowdFluxBackboneFPN, CoarseToFineCorrelationContinuity, CrowdTemporalExtrapolator
├── physics/                 # Social force & crush-risk modeling utilities
├── reports/                 # Final release report, Exp0/Exp1 ablation & gate evaluations
├── scripts/                 # Frame cache builder, Stage 3 grid extractor, JHU test evaluator
├── tests/                   # Unit tests for geometry, cache, sampling, Stage 2 Exp1 & Stage 3
└── trainers/                # Stage 1, Stage 2 Exp0/Exp1 & Stage 3 trainers
```

---

## Quickstart

### Environment Setup
```powershell
pip install -r requirements.txt
python -m pytest tests/test_stage3_temporal.py tests/test_pets_zero_shot.py tests/test_tensorrt_export.py tests/test_stage2_exp1.py tests/test_stage2_collapse_audit.py tests/test_stage2_geometry.py -v
```

### Training & Evaluation Pipeline
```powershell
# 1. Build 576x1024 lossless PNG cache for HT21/CroHD
python scripts/build_crowd_frame_cache.py --workers 8

# 2. Train Stage 2 Exp1 (frozen Stage 1 + symmetric bidirectional photometric flow)
python trainers/stage2_exp1.py --config configs/stage2_exp1_final.yaml --run-dir runs/stage2_exp1

# 3. Extract causal 8-channel 16x16 Stage 3 grids once
python scripts/extract_stage3_physical_grids.py --batch-size 8

# 4. Train Stage 3 CrowdTemporalExtrapolator & run Gate 4 evaluation
python trainers/stage3_temporal.py --config configs/stage3_temporal.yaml --run-dir runs/stage3_temporal
python eval/evaluate_stage3_forecasting.py
```

### Edge Deployment (ONNX Runtime CUDA FP16)
See [deploy/README.md](deploy/README.md) for container and CLI serving details:
```powershell
python eval/export_tensorrt.py --benchmark
python eval/benchmark_onnxruntime_gpu.py --warmup 50 --iters 200
python deploy/infer_onnx.py --model runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx --image path/to/frame.jpg
```

---

## Limitations & Threats to Validity
1. **PETS 2009:** Qualitative zero-shot cross-camera check only (`S2/L1/View_001`); no binary anomaly labels (`ROC-AUC` not computable).
2. **PySocialForce:** `ObstacleForce` (`r = 0.5782`) is a simulator-derived repulsion proxy, not calibrated real-world physical pressure (`N/m` or `kPa`).
3. **Runtime Scopes:** ORT FP16 (`48.62 FPS` / `20.713 ms` median) measures single-frame Stage 1 spatial inference, whereas the `53.555 ms` / `18.67 FPS` PyTorch AMP FP16 result measures a two-frame pair pipeline (`spatial(t-1)+spatial(t)+corr+warp+det_J`). Native TensorRT engine compilation is `BLOCKED` until `tensorrt`/`trtexec` is installed.
