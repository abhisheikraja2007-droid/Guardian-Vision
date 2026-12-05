# Guardian Vision — Production Release & UI Restoration Report

**Final Release Status:** **`DEPLOYED_WITH_LIMITATIONS`**  
*(Production deployment is `READY` and unauthenticated/invalid-login/proxy gates are verified `PASS`; interactive browser sign-in, live dashboard upload, and sign-out in Chrome remain `NOT RUN` because operator credentials are kept private and Chrome remote debugging was not enabled.)*

---

## Git
- **Branch:** `main`
- **Release Commit:** `c9fb499` (`c9fb499a0c2acc8b60324c9fe7032a527b57de55`)
- **Push Verification:** `PASS` (`origin/main` -> `https://github.com/abhisheikraja2007-droid/Guardian-Vision.git`)
- **Working-Tree Status:** Clean (`## main...origin/main`)

## Vercel
- **Project:** `crowdflux-net` (`prj_wHM3iFAhog2RvfKRuCtabZ15eQlr`, team `team_wWggmFMQBZ162Pa9Xo5asFsQ`)
- **Production Deployment:** `dpl_BmdUpAPNh5couDkB8FantaBmgUmt` (`READY`, commit `c9fb499`)
- **Production URL:** https://crowdflux-net.vercel.app
- **Environment Variables Configured (Names Only):** `GUARDIAN_AUTH_SECRET`, `GUARDIAN_OPERATOR_EMAIL`, `GUARDIAN_OPERATOR_PASSWORD`, `INFERENCE_API_URL`, `NEXT_PUBLIC_API_URL`

## Authentication
- **HMAC Session Validation & HttpOnly Cookie (`gv_session`):** `PASS` (unit tests + live production `401` on `/api/auth/session`, `/api/health`, `/api/predict`, and `401 {"error":"Invalid credentials."}` on invalid `/api/auth/login`)
- **Interactive Browser Login / Persistence / Logout:** `NOT RUN` (private operator credentials withheld from agent; Chrome remote debugging timed out)

## Operational Dashboard & Backend
- **Operational KPI Adapter (`metricsAdapter.ts`):** `PASS` — maps `predicted_count` (`people`), `density_max` (`pixel density (uncalibrated)`), `risk_level` (`Standby`/`Analyzing`/`Assessment unavailable`), and `latency_ms` (`Inference time` / `Response time`).
- **Backend Proxy Preservation:** `PASS` — server-side `/api/health` and `/api/predict` proxy to `INFERENCE_API_URL` without modifying `deploy/api.py` or exposing the Render URL in client components/HTML (`0` forbidden strings).

## Tests Summary
| Check | Status |
|---|---|
| Production `next build` (all 9 routes) | **`PASS`** |
| Auth & KPI unit tests (`node --experimental-strip-types`) | **`PASS`** |
| Client/HTML branding & URL leakage audit | **`PASS`** (`0` leaks) |
| Live production unauthenticated `/api/*` & invalid login `401` | **`PASS`** |
| Live Chrome browser login, KPI upload & sign-out | **`NOT RUN`** (private credentials + Chrome remote debugging not enabled) |
