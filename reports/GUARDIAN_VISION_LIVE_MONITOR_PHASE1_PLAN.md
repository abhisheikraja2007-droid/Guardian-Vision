# Guardian Vision — Phase 1 Live Monitor Architecture & Implementation Plan

## 1. Repository & Baseline Architecture
- **Active Repository:** `E:\GRD` (`main` branch, clean baseline)
- **Frontend Stack:** Next.js `15.5.29` (App Router), React `19.0.0`, TypeScript (strict), Tailwind CSS v4 (`E:\GRD\web`).
- **Authentication:** Server-side HMAC-SHA256 `HttpOnly` cookie session (`gv_session` via `web/src/lib/auth.ts`, `/api/auth/login`, `/api/auth/session`, `/api/auth/logout`).
- **API Proxying:** Client requests stay relative (`/api/health`, `/api/predict`) so `INFERENCE_API_URL` (e.g. Render host) is never leaked into client bundles or DOM.

## 2. Backend Inference Contract (`deploy/api.py`)
- `GET /health` -> `{ status: string, ... }`
- `POST /predict` (`multipart/form-data` with field `image`) ->
  ```json
  {
    "predicted_count": 0.0,
    "density_max": 0.0,
    "scale_mean": 0.0,
    "latency_ms": 0.0,
    "providers": ["..."],
    "heatmap_png_base64": "<base64 PNG>"
  }
  ```
- **Identified Backend Limitations (Honest Capability Boundary):**
  1. `deploy/api.py` accepts single image frames only; there is no video upload endpoint or WebSocket stream. Video Upload & Live Camera will extract JPEG frames client-side onto an offscreen canvas at configurable `500–1000 ms` intervals (default `1000 ms`) with strict `max_in_flight = 1` backpressure.
  2. `deploy/api.py` returns a pre-blended `heatmap_png_base64` (`55%` original + `45%` turbo colormap) and **does not** return raw density float arrays or accept ROI coordinates. Therefore, `ROISelector` will compute accurate normalized coordinates `(x_min, y_min, x_max, y_max)` relative to natural source dimensions and explicitly display: `"ROI analysis unavailable for this inference response."` without fabricating zone counts.
  3. `deploy/api.py` does not classify `risk_level` or persist incidents. Safety Status remains `"Assessment unavailable"` until backend support exists, while the Operator Alert System evaluates operator-configured `Elevated` / `Critical` count thresholds (`Elevated < Critical`, unset by default).
  4. Server-side incident persistence in `web/src/app/api/incidents/route.ts` uses `/tmp/guardian_incidents.json` (with in-memory fallback) behind `gv_session` authentication. On Vercel serverless, `/tmp` is per-instance ephemeral storage rather than a durable cross-instance database; the API response and UI explicitly surface this storage scope.

## 3. Target Modular Architecture
- **Server API:**
  - `web/src/app/api/incidents/route.ts` — Authenticated `GET` & `POST` endpoints (`verifySessionToken` required; `operator` derived from session).
- **Hooks (`web/src/hooks/`):**
  - `useLiveClock.ts` — Isolated 1-second UTC + IST (`Asia/Kolkata`) clock updates.
  - `useFrameSampler.ts` — Shared `500–1000 ms` sampling scheduler with `max_in_flight = 1` backpressure, dropped-frame tracking, stale response guarding, and unmount cleanup.
  - `useAlertEngine.ts` — Threshold configuration (`elevated < critical`, initially `null`), state evaluation (`Normal` / `Elevated` / `Critical` / `Unavailable`), and single Web Audio API chime on escalation/transition after explicit user unmute.
- **Components (`web/src/components/`):**
  - `HeaderClockAndStatus.tsx` — Top header without duplicate nav links, live UTC/IST clock, active alert count badge, and real Engine Status pill.
  - `MonitoringModeSelector.tsx` — Three-mode switcher (`Single Frame` | `Video Upload` | `Live Camera`).
  - `ROISelector.tsx` — Click-and-drag rectangular selection, move/resize/clear, normalized `(x_min, y_min, x_max, y_max)` readout, and honest `"ROI analysis unavailable for this inference response."` state.
  - `HeatmapViewer.tsx` — `Original` | `Heatmap Overlay` (opacity slider `0–100%`) | `Side-by-Side` aligned with `ROISelector`.
  - `ThresholdConfiguration.tsx` & `LiveAlertBanner.tsx` — Threshold inputs, audio mute/unmute toggle, unobtrusive alert banner, and `Log Incident` modal/drawer.
  - `VideoAnalyzer.tsx` — `.mp4` validation, preview, play/pause/stop, `500–1000 ms` interval slider, sequential frame capture to `/api/predict`, progress & dropped-frame telemetry.
  - `LiveCameraAnalyzer.tsx` — Explicit `getUserMedia` start, permission/device error states, pause/resume/stop, and full `track.stop()` cleanup on stop/mode-switch/logout/unmount.
- **Dashboard Integration:**
  - `web/src/app/page.tsx` — Integrate Live Monitor workspace, Incident Ledger backed by `/api/incidents`, Response Protocol, and System Status while preserving auth gate, 4 KPI cards, and zero internal ML/hosting leaks.

## 4. Verification Plan
- `npm run build` across all routes (`web/`).
- `node --experimental-strip-types` unit tests covering `metricsAdapter`, alert engine threshold/chime logic, ROI normalization, and auth/incident helper validation.
- Client bundle / source leakage audit ensuring zero occurrences of `CrowdFlux-Net`, `onrender.com`, `ConvNeXt`, `Stage 1/2/3`, or `48.62 FPS`.
- Final report in `reports/GUARDIAN_VISION_LIVE_MONITOR_PHASE1_REPORT.md`.
