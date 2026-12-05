# Guardian Vision — Phase 1 Live Monitor Implementation Report

## 1. Summary of Changes
Transformed the Guardian Vision frontend (`E:\GRD\web`) from a single-frame tester into an operator-facing multi-mode monitoring console while preserving the existing `HttpOnly` HMAC authentication (`gv_session`), server-side API proxies (`/api/health`, `/api/predict`), and `deploy/api.py` inference contract.

### Created & Modified Files
- **Plans & Reports:**
  - `reports/GUARDIAN_VISION_LIVE_MONITOR_PHASE1_PLAN.md`
  - `reports/GUARDIAN_VISION_LIVE_MONITOR_PHASE1_REPORT.md`
- **Backend / API & Pure Logic (`web/src/lib/`, `web/src/app/api/`):**
  - `web/src/lib/incidents.ts` — Incident types, monitoring modes, and payload validation (`validateIncidentPayload`).
  - `web/src/lib/alertLogic.ts` — Threshold validation (`elevatedThreshold < criticalThreshold`), alert evaluation (`Normal` / `Elevated` / `Critical` / `Unavailable`), transition chime gating, and Web Audio API chime.
  - `web/src/lib/roiLogic.ts` — Normalized `(xMin, yMin, xMax, yMax)` ROI construction, move/resize clamping, and pixel projection.
  - `web/src/app/api/incidents/route.ts` — Authenticated `GET` & `POST` endpoints (`verifySessionToken` required; `operatorName`/`operatorEmail` derived from session).
- **Hooks (`web/src/hooks/`):**
  - `web/src/hooks/useLiveClock.ts` — Isolated 1s UTC + `Asia/Kolkata` (IST) clock hook.
  - `web/src/hooks/useFrameSampler.ts` — `500–1000 ms` sampler with `max_in_flight = 1` backpressure, dropped-frame tracking, and cleanup.
  - `web/src/hooks/useAlertEngine.ts` — Unset initial thresholds, state evaluation, escalation counter, and mute-aware audio chime.
- **Components & Dashboard (`web/src/components/`, `web/src/app/`):**
  - `web/src/components/HeaderClockAndStatus.tsx` — Top bar without duplicate navigation links, live UTC/IST clock, alert counter badge, and Engine Status pill.
  - `web/src/components/MonitoringModeSelector.tsx` — Mode switcher (`Single Frame` | `Video Upload` | `Live Camera`).
  - `web/src/components/ROISelector.tsx` — Interactive drag/move/resize ROI canvas + honest capability status bar.
  - `web/src/components/HeatmapViewer.tsx` — `Original` | `Heatmap Overlay` (opacity slider `0–100%`) | `Side-by-Side` viewer aligned with `ROIOverlay`.
  - `web/src/components/ThresholdConfiguration.tsx` & `web/src/components/LiveAlertBanner.tsx` — Threshold controls, mute toggle, alert banner, and `Log Incident` modal.
  - `web/src/components/VideoAnalyzer.tsx` — `.mp4` validation, preview, playback controls, `500–1000 ms` sampling interval, progress bar, and object-URL cleanup.
  - `web/src/components/LiveCameraAnalyzer.tsx` — Explicit `getUserMedia` start, permission/device error handling, pause/resume/stop, and `track.stop()` cleanup.
  - `web/src/app/page.tsx` — Integrated Phase 1 Live Monitor, Incident Ledger tab, Response Protocol, Threat Analytics, and System Status.
- **Tests:**
  - `web/tests/phase1.test.ts` — Automated unit tests for `metricsAdapter`, `alertLogic`, `roiLogic`, and `incidents`.

## 2. Capability & Verification Matrix

| Capability | Status | Notes & Evidence |
| --- | --- | --- |
| Single Frame Mode | PASS | Preserved `/api/predict` flow with stale-request guard, duplicate submit disable, and object URL cleanup. |
| Video Upload (`.mp4`) | PASS | Client-side canvas sampling (`500–1000 ms`, `max_in_flight = 1`), progress & dropped-frame counters, unmount/mode-switch cleanup. |
| Live Camera (`getUserMedia`) | PARTIAL | Implemented with explicit user start, error handling, and `track.stop()` cleanup; live browser hardware camera stream not exercised in headless CLI. |
| Heatmap Visualization | PASS | `Original`, `Heatmap Overlay` with opacity slider (`0–100%`), and `Side-by-Side` using backend `heatmap_png_base64`. |
| ROI Selection & Analysis | PARTIAL | Interactive normalized `(xMin, yMin, xMax, yMax)` draw/move/resize/clear works; regional crowd count honestly reports `"ROI analysis unavailable for this inference response."` because `deploy/api.py` returns neither raw density arrays nor an ROI endpoint. |
| Operator Alert System | PASS | Unset initial thresholds, `Elevated < Critical` validation, `Normal`/`Elevated`/`Critical`/`Unavailable` states, mute/unmute Web Audio chime on escalation. Verified by `tests/phase1.test.ts`. |
| Incident Ledger (`/api/incidents`) | PARTIAL | Authenticated `GET`/`POST` with session-derived operator identity; uses per-instance `/tmp/guardian_vision_incidents.json` (ephemeral on serverless Vercel rather than durable external DB). |
| Header & Visual Cleanup | PASS | Removed duplicate header nav links, kept sidebar + mobile nav bar, added isolated UTC/IST clock, alert counter, and Engine Status pill. |
| TypeScript & Next.js Build | PASS | `npm run build` in `E:\GRD\web` exited `0` across all 8 routes (`/` + 6 API routes + `/_not-found`). |
| Unit Tests (`phase1.test.ts`) | PASS | `node --experimental-strip-types tests/phase1.test.ts` printed `PHASE1_TESTS_PASSED` and exited `0`. |
| Forbidden Term Leakage Audit | PASS | `Select-String` across `E:\GRD\web\src\**\*.ts,*.tsx` returned 0 matches for internal ML/hosting identifiers. |

## 3. Verification Commands Executed After Final Edit
1. `Set-Location E:\GRD\web; node --experimental-strip-types tests/phase1.test.ts` -> Exit code `0` (`PHASE1_TESTS_PASSED`).
2. `Set-Location E:\GRD\web; npm run build` -> Exit code `0` (10/10 static pages generated, 0 lint/type errors).
3. `Select-String -Path E:\GRD\web\src\**\*.ts,E:\GRD\web\src\**\*.tsx -Pattern "CrowdFlux-Net|crowdflux-net|onrender\.com|ConvNeXt|STAGE 1|STAGE 2|STAGE 3|48\.62 FPS" -SimpleMatch:$false` -> Exit code `0` (0 matches).
