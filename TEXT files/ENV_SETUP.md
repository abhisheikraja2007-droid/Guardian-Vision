# 🛠️ Guardian Vision Setup Guide

## 1. Backend Integration (MongoDB + Node)

- Ensure **MongoDB** is running (local on port 27017 or remote).
- Configuration is handled in `server/.env`:
  ```bash
  MONGO_URI=mongodb://localhost:27017/guardian-vision
  ```
- **Run:** `cd server && npm start`

## 2. Dashboard UI (React + Vite)

- Navigate to the project root.
- **Install:** `npm install`
- **Run:** `npm run dev` (Dashboard will be available at `http://localhost:5173`)

## 3. Edge AI Node (Python 3.11+)

The `detector.py` script requires the following dependencies:
```bash
pip install ultralytics opencv-python paho-mqtt scipy requests
```

### Configuration (Environment Variables)
Guardian Vision utilizes environment variables for professional-grade configuration:

| Variable | Description | Default |
| :--- | :--- | :--- |
| `GUARDIAN_API_URL` | Destination for crowd logs | `http://localhost:5000/api/crowd/log` |
| `GUARDIAN_VIDEO_SOURCE` | `0` for webcam, or URL/RTSP path | `0` |
| `GUARDIAN_CAMERA_ID` | Identifier for this node | `CCTV-MAIN` |
| `GUARDIAN_MQTT_BROKER` | Address of the MQTT broker | `test.mosquitto.org` |
| `GUARDIAN_MQTT_TOPIC` | Topic for real-time broadcasts | `guardian/{CAMERA_ID}/alerts` |
| `GUARDIAN_AREA_SIZE` | Coverage area in square meters | `50` |
| `GUARDIAN_HEADLESS` | Run without GUI window (`1` / `0`) | `0` |

### Running the Detector
**Windows PowerShell Example:**
```powershell
$env:GUARDIAN_CAMERA_ID="ENTRANCE-A1"
$env:GUARDIAN_VIDEO_SOURCE="0"
python detector.py
```

## 4. MQTT Alert Monitoring
To listen for the AI's broadcasted alerts during the pitch, you can use any MQTT client (like MQTT.fx, or a mobile app) subscribed to the topic defined in your environment.
- **Public Broker:** `test.mosquitto.org`
- **Default Topic:** `guardian/CCTV-MAIN/alerts`
