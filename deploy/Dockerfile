FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN python3.11 -m pip install --upgrade pip && \
    python3.11 -m pip install onnxruntime-gpu==1.20.2 opencv-python-headless numpy

COPY deploy/infer_onnx.py /app/deploy/infer_onnx.py

ENTRYPOINT ["python3.11", "/app/deploy/infer_onnx.py"]
