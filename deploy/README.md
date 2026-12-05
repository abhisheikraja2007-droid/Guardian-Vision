# CrowdFlux-Net Deployment Guide

Production inference uses **ONNX Runtime** with `CUDAExecutionProvider` (FP16 or FP32) at `1×3×576×1024`.

## 1. Export & Convert ONNX Models

```powershell
Set-Location E:\GRD
python eval/export_tensorrt.py --benchmark
python eval/benchmark_onnxruntime_gpu.py --warmup 50 --iters 200
```

Outputs:
- `runs/tensorrt/stage1_convnext.onnx` (validated FP32 export)
- `runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx` (FP16 graph with `float32` I/O, `48.62 FPS` mean / `20.713 ms` median on RTX 5050)

## 2. Single-Frame CLI Inference

```powershell
python deploy/infer_onnx.py `
  --model runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx `
  --image data/cache/crohd_576x1024/HT21-01/000010.png
```

## 3. Docker Container

```bash
docker build -f deploy/Dockerfile -t crowdflux-net:ort-cuda .
docker run --rm --gpus all -v $(pwd)/runs:/app/runs -v $(pwd)/data:/app/data \
  crowdflux-net:ort-cuda \
  --model /app/runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx \
  --image /app/data/cache/crohd_576x1024/HT21-01/000010.png
```

## Notes
- Native TensorRT engine compilation (`trtexec` / `tensorrt`) is currently `BLOCKED` on the local Windows host because `tensorrt` is not installed.
- For two-frame temporal flow + continuity warping (`warp_grid_units`, `compute_jacobian_det`), keep geometry ops in `float32` as implemented in `eval/export_tensorrt.py`.
