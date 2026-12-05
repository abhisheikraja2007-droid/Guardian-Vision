import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bench_ort_session(sess: ort.InferenceSession, feeds: dict[str, np.ndarray], warmup: int = 50, iters: int = 200) -> dict[str, Any]:
    for _ in range(warmup):
        sess.run(None, feeds)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lats, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "warmup": warmup,
        "iters": iters,
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "fps": round(1000.0 / mean_ms, 2),
        "active_providers": sess.get_providers(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ONNX Runtime GPU FP32/FP16 Benchmark")
    parser.add_argument("--src-onnx", default=str(PROJECT_ROOT / "runs" / "tensorrt" / "stage1_convnext.onnx"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "runs" / "onnxruntime_benchmark"))
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_onnx = Path(args.src_onnx)
    fp32_copy = out_dir / src_onnx.name
    shutil.copy2(src_onnx, fp32_copy)

    # Check if external .data file exists next to src_onnx
    src_data = Path(str(src_onnx) + ".data")
    if src_data.is_file():
        shutil.copy2(src_data, out_dir / src_data.name)

    orig_sha = sha256_file(src_onnx)
    model_proto = onnx.load(str(fp32_copy))
    opsets = [o.version for o in model_proto.opset_import]

    report: dict[str, Any] = {
        "original_onnx_path": str(src_onnx),
        "original_onnx_sha256": orig_sha,
        "opset": opsets,
        "ort_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "input_shape": [1, 3, 576, 1024],
        "input_dtype": "float32",
    }

    rng = np.random.default_rng(42)
    x = rng.standard_normal((1, 3, 576, 1024), dtype=np.float32)
    feeds = {"image": x}

    # Preload PyTorch CUDA DLLs so ONNX Runtime CUDAExecutionProvider finds cudart/cublas/cudnn on Windows
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass

    t_init0 = time.perf_counter()
    try:
        sess_fp32 = ort.InferenceSession(str(fp32_copy), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        init_ms_fp32 = round((time.perf_counter() - t_init0) * 1000.0, 2)
        cuda_active = "CUDAExecutionProvider" in sess_fp32.get_providers()
        ref_d, ref_s = sess_fp32.run(None, feeds)
        bench_fp32 = _bench_ort_session(sess_fp32, feeds, warmup=args.warmup, iters=args.iters)
        report["ort_fp32"] = {
            "status": "PASS" if cuda_active else "WARNING_CPU_FALLBACK",
            "cuda_active": cuda_active,
            "init_ms": init_ms_fp32,
            **bench_fp32,
        }
    except Exception as exc:
        report["ort_fp32"] = {"status": "BLOCKED", "error": str(exc)}
        (out_dir / "ort_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    # Optional FP16 conversion
    fp16_onnx = out_dir / "stage1_convnext_fp16.onnx"
    try:
        from onnxruntime.transformers import float16 as ort_fp16
        fp16_proto = ort_fp16.convert_float_to_float16(model_proto, keep_io_types=True)
        onnx.save(fp16_proto, str(fp16_onnx))
        t_init1 = time.perf_counter()
        sess_fp16 = ort.InferenceSession(str(fp16_onnx), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        init_ms_fp16 = round((time.perf_counter() - t_init1) * 1000.0, 2)
        out16_d, out16_s = sess_fp16.run(None, feeds)
        diff = np.abs(ref_d - out16_d)
        bench_fp16 = _bench_ort_session(sess_fp16, feeds, warmup=args.warmup, iters=args.iters)
        report["ort_fp16"] = {
            "status": "PASS" if "CUDAExecutionProvider" in sess_fp16.get_providers() else "WARNING_CPU_FALLBACK",
            "fp16_onnx_sha256": sha256_file(fp16_onnx),
            "init_ms": init_ms_fp16,
            "density_max_abs_diff": round(float(diff.max()), 6),
            "density_mean_abs_diff": round(float(diff.mean()), 8),
            "mass_diff": round(float(abs(ref_d.sum() - out16_d.sum())), 6),
            "nan_count": int(np.isnan(out16_d).sum()),
            "inf_count": int(np.isinf(out16_d).sum()),
            **bench_fp16,
        }
    except Exception as exc:
        report["ort_fp16"] = {"status": "BLOCKED", "error": str(exc)}

    (out_dir / "ort_benchmark_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
