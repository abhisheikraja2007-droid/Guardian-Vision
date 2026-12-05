import base64
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

app = FastAPI(title="CrowdFlux-Net Inference API", version="1.0.0")

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_SESSION: ort.InferenceSession | None = None
_MODEL_ERROR: str | None = None


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url)
    token = os.getenv("MODEL_AUTH_TOKEN", "").strip()
    if token:
        req.add_header("Authorization", f"Bearer {token}")
        req.add_header("Accept", "application/octet-stream")
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)


def _ensure_model_downloaded(model_path: Path) -> None:
    model_url = os.getenv("MODEL_URL", "").strip()
    data_url = os.getenv("MODEL_DATA_URL", "").strip()
    if not model_path.is_file() and model_url:
        _download_file(model_url, model_path)
    data_path = Path(str(model_path) + ".data")
    if not data_path.is_file() and data_url:
        _download_file(data_url, data_path)


def _get_session() -> ort.InferenceSession:
    global _SESSION, _MODEL_ERROR
    if _SESSION is not None:
        return _SESSION

    default_fp16 = Path("runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx")
    default_fp32 = Path("runs/tensorrt/stage1_convnext.onnx")
    env_path = os.getenv("MODEL_PATH", "").strip()
    model_path = Path(env_path) if env_path else (default_fp16 if default_fp16.is_file() else default_fp32)

    try:
        _ensure_model_downloaded(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at {model_path}. Set MODEL_PATH or MODEL_URL.")
        try:
            import torch  # noqa: F401
        except Exception:
            pass
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        _SESSION = ort.InferenceSession(str(model_path), providers=providers)
        _MODEL_ERROR = None
        return _SESSION
    except Exception as exc:
        _MODEL_ERROR = str(exc)
        raise


@app.on_event("startup")
def _startup() -> None:
    try:
        _get_session()
    except Exception:
        pass


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = _SESSION is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "providers": _SESSION.get_providers() if _SESSION is not None else [],
        "error": _MODEL_ERROR,
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return {
        "stage1_jhu_test": {"images": 1600, "mae": 142.14, "median_ae": 24.0, "rmse": 565.19},
        "stage2_exp1": {"ht21_val_loss": 0.0558, "ht21_01_fg_bg_ratio": 2.83, "spatial_var": 0.32277},
        "stage3_gate4": {"gru_norm_l1": 0.44477, "persistence_norm_l1": 0.49, "const_vel_norm_l1": 0.49387},
        "physics_validation": {"pearson_r": 0.5782, "ci_95": [0.211, 0.8875]},
        "runtime": {
            "ort_fp16_single_frame": {"fps": 48.62, "median_ms": 20.713, "mean_ms": 20.566},
            "pytorch_amp_pair": {"fps": 18.67, "mean_ms": 53.555},
        },
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> dict[str, Any]:
    try:
        sess = _get_session()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc

    raw = await image.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (1024, 576), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    input_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    density, scale_map = sess.run(None, {input_name: tensor})
    latency_ms = (time.perf_counter() - t0) * 1000.0

    d2d = np.maximum(density[0, 0], 0.0)
    d_max = float(d2d.max())
    d_u8 = np.clip((d2d / max(d_max, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    blended = cv2.addWeighted(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR), 0.55, heat, 0.45, 0)
    ok, png_buf = cv2.imencode(".png", blended)
    heatmap_b64 = base64.b64encode(png_buf.tobytes()).decode("ascii") if ok else ""

    return {
        "predicted_count": round(float(d2d.sum()), 2),
        "density_max": round(d_max, 6),
        "scale_mean": round(float(scale_map.mean()), 6),
        "latency_ms": round(latency_ms, 2),
        "providers": sess.get_providers(),
        "heatmap_png_base64": heatmap_b64,
    }
