# CrowdFlux-Net Deployment Guide (Render + Vercel)

- **Backend (Render):** FastAPI + ONNX Runtime (`deploy/api.py`, `render.yaml`, `deploy/requirements-render.txt`)
- **Frontend (Vercel):** Next.js 15 App Router + TypeScript + Tailwind CSS (`web/`)

---

## 1. Deploy Backend on Render

1. Connect `abhisheikraja2007-droid/Guardian-Vision` on **Render** → **New Blueprint** (reads root `render.yaml`).
2. Because `runs/` is gitignored, upload `runs/tensorrt/stage1_convnext.onnx` and `runs/tensorrt/stage1_convnext.onnx.data` (or `stage1_convnext_fp16.onnx`) to a GitHub Release / object storage and set Render environment variables:
   - `MODEL_URL=<direct URL to stage1_convnext.onnx>`
   - `MODEL_DATA_URL=<direct URL to stage1_convnext.onnx.data>` (if using external `.data`)
3. Render builds with `pip install -r deploy/requirements-render.txt` and starts `uvicorn deploy.api:app --host 0.0.0.0 --port $PORT`.

### Local Backend Test
```powershell
Set-Location E:\GRD
uvicorn deploy.api:app --host 0.0.0.0 --port 8000
```

---

## 2. Deploy Frontend on Vercel

1. Import `abhisheikraja2007-droid/Guardian-Vision` on **Vercel**.
2. Set **Root Directory** to `web`.
3. Add Environment Variable:
   - `NEXT_PUBLIC_API_URL=https://<your-render-service>.onrender.com`
4. Deploy. Users can also override the Render backend URL directly in the dashboard header.

---

## 3. Local CLI Inference (RTX 5050)
```powershell
python deploy/infer_onnx.py --model runs/onnxruntime_benchmark/stage1_convnext_fp16.onnx --image data/cache/crohd_576x1024/HT21-01/000010.png
```
