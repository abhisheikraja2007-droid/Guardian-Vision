# Guardian Vision — Operator-Facing UI Restoration Report

**Status:** **`PARTIAL`** (All UI, branding, KPI adapter, Next.js server-side session auth routes, and production build **`PASS`**; live Vercel operator login requires `GUARDIAN_AUTH_SECRET`, `GUARDIAN_OPERATOR_EMAIL`, and `GUARDIAN_OPERATOR_PASSWORD` environment variables because the legacy Express+MongoDB `/api/auth/login` server no longer runs on Render)

---

## 1. Files Modified / Created
- [layout.tsx](file:///E:/GRD/web/src/app/layout.tsx) — Updated `<title>` to `Guardian Vision | Crowd Safety Operations`
- [page.tsx](file:///E:/GRD/web/src/app/page.tsx) — Enforced authentication gate, restored operator identity, replaced 4 research KPI cards with 4 operational KPI cards, removed raw Render URL & ML jargon, added `Sign Out`
- [LoginView.tsx](file:///E:/GRD/web/src/components/LoginView.tsx) — Restored original Guardian Vision login screen (`SIGN IN TO GUARDIAN VISION`, `Personnel ID`, `Access Key`, `Authorize Access`)
- [metricsAdapter.ts](file:///E:/GRD/web/src/lib/metricsAdapter.ts) — Centralized operational KPI adapter (`INITIAL_OPERATIONAL_METRICS`, `mapPredictToOperationalMetrics`)
- [auth.ts](file:///E:/GRD/web/src/lib/auth.ts) & [login/route.ts](file:///E:/GRD/web/src/app/api/auth/login/route.ts), [session/route.ts](file:///E:/GRD/web/src/app/api/auth/session/route.ts), [logout/route.ts](file:///E:/GRD/web/src/app/api/auth/logout/route.ts) — HMAC-SHA256 `HttpOnly` cookie session authentication

## 2. Original Login & Auth Recovery
- Recovered layout and styling from `git show c31a5e0:src/components/Hero.jsx` (`#050505` + `#e99b63` glass card, typewriter heading, `Personnel ID` + `Access Key` + show/hide toggle).
- Replaced obsolete `localStorage` + `mock-jwt-token` pattern with signed `HttpOnly` cookie sessions (`gv_session`) verified via `GET /api/auth/session` and invalidated via `POST /api/auth/logout`.
- **Blocker noted:** Original Express+MongoDB `server/index.js` is not part of the live Render Python FastAPI backend (`deploy/api.py`), so server-side operator credentials must be configured via `GUARDIAN_AUTH_SECRET` and `GUARDIAN_OPERATOR_EMAIL`/`GUARDIAN_OPERATOR_PASSWORD` (or `GUARDIAN_AUTH_USERS`) on Vercel.

## 3. Authentication Flow & Operator Identity
- `GET /api/auth/session` blocks dashboard rendering until a valid signed session exists (`Auth Required` -> `<LoginView />`).
- Operator identity renders `user.name || "Operator"` and `user.role` (when present) from the verified session; `Cmdr. Abhisheik Raja` was removed.
- `Sign Out` in the bottom-left sidebar calls `POST /api/auth/logout`, clears client state/metrics, and returns to `<LoginView />`.

## 4. Operational KPI Response Mapping (`metricsAdapter.ts`)
| Operational Card | Backend Field | Unit / Display | Missing / Initial Behavior |
|---|---|---|---|
| **Estimated Crowd Count** | `predicted_count` | `people` | `—` / `Awaiting camera frame` |
| **Peak Zone Density** | `density_max` | `pixel density (uncalibrated)` *(never mislabeled `people/m²`)* | `—` / `Awaiting analysis` |
| **Safety Status** | `risk_level` *(optional)* | `Normal` / `Elevated` / `Critical` | `Standby` → `Analyzing` → `Assessment unavailable` |
| **Engine Status** | `latency_ms` / HTTP | `Online` + `Inference time: <ms> ms` | `Standby` → `Warming Up` → `Unavailable` |

## 5. Backend API Preservation
- `deploy/api.py` was **not modified**; `/health` and `/predict` (`FormData` `image` field) and `NEXT_PUBLIC_API_URL` remain unchanged.

## 6. Branding & Jargon Removal
- Removed `CrowdFlux-Net`, `CROWDFLUX-NET`, `GLOBAL NEXUS` (`Live Monitor`), `AI EDGE NODE` (`System Status`), `RENDER INFERENCE NODE`, `onrender.com` from DOM, `Stage 1/2/3`, `ConvNeXt`, `ORT CUDA`, `576×1024`, and `48.62 FPS`.

## 7. Tests & Build Results
- **Next.js Production Build (`npm run build`):** **`PASS`** (`Compiled successfully in 2.1s`, all 7 routes built).
- **Auth & KPI Adapter Tests (`node --experimental-strip-types`):** **`PASS`** (`ALL_AUTH_AND_KPI_TESTS_PASSED` — unconfigured rejection, valid/invalid login, HMAC tampering, 8h expiry, KPI mapping & fallback).
- **Branding/DOM Source Audit:** **`PASS`** (`BRANDING_AUDIT_PASS: 0 forbidden strings`).
- **Browser End-to-End Smoke Test:** **`NOT_RUN`** (changes are local and uncommitted per safety rules).
