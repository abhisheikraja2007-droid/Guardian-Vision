import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image_path: Path, height: int = 576, width: int = 1024) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not decode image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)


def create_session(model_path: Path, use_cuda: bool = True) -> ort.InferenceSession:
    if use_cuda:
        try:
            import torch  # noqa: F401
        except Exception:
            pass
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), providers=providers)


def infer_frame(sess: ort.InferenceSession, tensor: np.ndarray) -> dict[str, Any]:
    input_name = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    density, scale_map = sess.run(None, {input_name: tensor})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "predicted_count": round(float(np.maximum(density, 0.0).sum()), 3),
        "density_max": round(float(density.max()), 6),
        "scale_mean": round(float(scale_map.mean()), 6),
        "latency_ms": round(dt_ms, 3),
        "providers": sess.get_providers(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net ONNX Runtime Inference CLI")
    parser.add_argument("--model", required=True, help="Path to stage1_convnext.onnx or stage1_convnext_fp16.onnx")
    parser.add_argument("--image", required=True, help="Path to input RGB/JPEG/PNG frame")
    parser.add_argument("--cpu", action="store_true", help="Force CPUExecutionProvider")
    args = parser.parse_args()

    sess = create_session(Path(args.model), use_cuda=not args.cpu)
    x = preprocess_image(Path(args.image))
    res = infer_frame(sess, x)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
