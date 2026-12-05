# ONNX & TensorRT Edge Benchmark Report

**ONNX Export & Equivalence:** **`PASS`**  
**TensorRT FP16 Engine:** **`BLOCKED`** (neither `tensorrt` Python module nor `trtexec` CLI is installed in this environment)  
**GPU:** `NVIDIA GeForce RTX 5050 Laptop GPU` (PyTorch `2.11.0+cu128`, CUDA `12.8`, Driver `621.40`)  

## Exported Scope & Numerical Validation
- **Stage 1 ONNX (`1x3x576x1024`):** `0.07 MB`, ORT `density_max_abs_diff = 0.0`, `mass_diff = 0.0`
- **Stage 2 Correlation ONNX (`2x 1x128x144x256`):** `0.36 MB`
- **Mixed-Precision Policy (`float32` kept for `warp_grid_units` & `compute_jacobian_det`):** `density_max_abs_diff = 0.0`, `flow_max_abs_diff = 0.000625`, `det_j_finite = True`

## Synchronized PyTorch End-to-End Pair Latency (`1x3x576x1024`, 20 warmup, 80 iters)

| Precision | Mean (ms) | Median (ms) | P90 (ms) | Throughput (FPS) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| PyTorch FP32 | `83.096` | `84.825` | `87.594` | `12.03` | `314.5` |
| PyTorch AMP FP16 (`float32` geom) | `53.555` | `55.313` | `56.014` | `18.67` | `314.5` |
