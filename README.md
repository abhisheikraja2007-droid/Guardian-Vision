# 🛡️ Guardian Vision — Real-Time AI Threat & Safety Surveillance System

![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-Python-009688?style=for-the-badge&logo=fastapi)
![React](https://img.shields.io/badge/React-Vite-61DAFB?style=for-the-badge&logo=react)
![Tailwind CSS](https://img.shields.io/badge/Tailwind-CSS-38B2AC?style=for-the-badge&logo=tailwind-css)

Guardian Vision is an enterprise-grade, edge-deployable AI computer vision platform engineered for real-time safety surveillance, PPE compliance, intruder detection, and hazardous zone monitoring.

---

## 📌 Core Features
- **Next-Gen YOLO Inference**: Leverages custom-tuned YOLO11 and YOLOv8 models (`yolo11n.pt`, `yolov8n.pt`) with OpenCV video stream decoders.
- **Multi-Object Tracking**: Custom DeepSORT / ByteTrack tracking profile (`custom_tracker.yaml`) for zero-flicker entity tracking across occlusions.
- **Incident Logging & Alert Dispatch**: Automated snapshot capture, PDF evidence compilation (`evidence_news.pdf`), and webhook alert notifications.
- **High-Performance Command Center**: Modern React + Vite dashboard displaying multi-camera feeds, live telemetry, and threat severity tiers.
- **Containerized Edge Deployment**: Complete Docker Compose setup with GPU pass-through support.

---

## 📂 Project Structure
```text
GRD/
├── detector.py             # Core real-time video detection and inference engine
├── custom_tracker.yaml     # Custom entity tracker configuration
├── docker-compose.yml      # Multi-service edge deployment stack
├── yolo11n.pt              # YOLO11 model weights
├── yolov8n.pt              # YOLOv8 model weights
├── server/                 # Express backend API & telemetry store
├── src/                    # React + Vite frontend command center
├── benchmarks/             # Latency & throughput benchmarking suite
├── deployment/             # Cloud and edge container manifests
└── README.md               # Project documentation
```

---

## 🚀 Getting Started

### 1. Detector Pipeline
```bash
pip install ultralytics opencv-python numpy pyyaml python-dotenv
python detector.py
```

### 2. Frontend Command Dashboard
```bash
npm install
npm run dev
```

### 3. Docker Deployment
```bash
docker-compose up --build
```
