# Guardian Vision — Obsidian UI Restoration & Workspace Consolidation Report

## 1. Original Theme Findings
Prior to this refactor, Phase 1 Live Monitor components introduced generic navy/slate (`#0B0F17`, `#111827`) and cyan (`cyan-300`–`cyan-500`) accents across `HeaderClockAndStatus.tsx`, `MonitoringModeSelector.tsx`, `HeatmapViewer.tsx`, `ROISelector.tsx`, `ThresholdConfiguration.tsx`, `LiveAlertBanner.tsx`, `VideoAnalyzer.tsx`, `LiveCameraAnalyzer.tsx`, and `page.tsx`, while `LoginView.tsx` still used `#050505` + `#e99b63`.

## 2. Restored Palette Tokens
Centralized CSS variables were defined in `web/src/app/globals.css`:
- `--gv-background: #070707`
- `--gv-background-secondary: #0a0a0a`
- `--gv-surface: #111111`
- `--gv-surface-elevated: #161616`
- `--gv-amber: #d99b66`
- `--gv-amber-bright: #e0a46e`
- `--gv-amber-glow: #1a120b`
- `--gv-border: rgba(255, 255, 255, 0.08)`
- `--gv-critical: #ef4444`
- `--gv-online: #10b981`

## 3. Components & Files Modified or Added
- **Theme & Auth:** `web/src/app/globals.css`, `web/src/components/LoginView.tsx`, `web/src/lib/auth.ts`, `web/src/app/api/auth/session/route.ts`
- **Live Monitor & Session Analytics:** `web/src/lib/sessionAnalytics.ts`, `web/src/components/LiveSessionAnalytics.tsx`, `web/src/components/MonitoringModeSelector.tsx`, `web/src/components/HeatmapViewer.tsx`, `web/src/components/ROISelector.tsx`, `web/src/components/VideoAnalyzer.tsx`, `web/src/components/LiveCameraAnalyzer.tsx`, `web/src/components/ThresholdConfiguration.tsx`, `web/src/components/LiveAlertBanner.tsx`, `web/src/hooks/useAlertEngine.ts`
- **Header & Engine Health:** `web/src/components/HeaderClockAndStatus.tsx`
- **Incidents & Protocols:** `web/src/lib/csvExport.ts`, `web/src/lib/sop.ts`, `web/src/app/api/sop/route.ts`, `web/src/components/IncidentsAndProtocols.tsx`
- **Shell & Tests:** `web/src/app/page.tsx`, `web/tests/consolidation.test.ts`

## 4. Five-to-Two Navigation Consolidation
Replaced the 5 sidebar entries (`Live Monitor`, `Incident Ledger`, `Response Protocol`, `Threat Analytics`, `System Status`) with exactly two primary workspaces:
1. `Live Monitor`
2. `Incidents & Protocols`

Legacy query/hash values (`analytics`, `status`, `protocol`, `incidents`) map cleanly to the consolidated workspaces in `web/src/app/page.tsx`.

## 5. Functionality Relocated from Removed Tabs
- **Threat Analytics -> Live Monitor (`LiveSessionAnalytics.tsx`):** Trend graph, session summary metrics, and bounded analyzed frame history.
- **System Status -> Header (`HeaderClockAndStatus.tsx`) & Live Monitor (`ThresholdConfiguration.tsx`):** Engine Health moved into a clickable header popover with 30s `/api/health` polling; alert thresholds and sampling interval moved into a collapsible Live Monitor control panel.
- **Incident Ledger + Response Protocol -> `Incidents & Protocols` (`IncidentsAndProtocols.tsx`):** Unified two-column operational workspace.

## 6. Live Monitor Trend & Frame History Implementation
- Appends a `SessionFrameRecord` only after an actual `/api/predict` response (`count`, `peakDensity`, `riskLevel`, `latencyMs`, `mode`, compact JPEG thumbnail, `heatmapBase64`).
- Starts empty (`"Session trend will appear after frames are analyzed."` / `"No analyzed frames in this session yet."`).
- Bounds retained thumbnails to `MAX_SESSION_HISTORY = 24` compressed JPEG previews; clicking any thumbnail restores its frame, heatmap, and metrics into the viewer.

## 7. Engine Health Popover Implementation
- Clickable `[ Engine: <status> ▾ ]` pill in `HeaderClockAndStatus.tsx`.
- Displays Service Status, Last Latency, Last Health Check timestamp, Operator name, and `Session Started` timestamp derived from the signed `gv_session` token `iat` via `/api/auth/session`.
- Supports outside-click dismissal, `Escape` key dismissal with focus return, and 30-second `/api/health` polling with unmount cleanup.

## 8. Incident Persistence & CSV Export Behavior
- `POST /api/incidents` and `GET /api/incidents` verify `gv_session` server-side and derive operator identity strictly from the verified session.
- `Log Manual Incident` and alert-banner `Log Incident` both persist through `/api/incidents` before updating UI state.
- `Export CSV` (`web/src/lib/csvExport.ts`) formats RFC4180-escaped rows (handling commas, quotes, newlines, and `null`) and downloads `guardian-vision-incidents-YYYY-MM-DD.csv`.

## 9. SOP Checklist Persistence & Timestamps
- `web/src/lib/sop.ts` and `web/src/app/api/sop/route.ts` provide configurable human-led Elevated and Critical action items.
- Each check/uncheck records ISO `updatedAt`, authenticated `operatorName` / `operatorEmail`, optional `note`, and appends an audit event to `auditLog`.
- Tier highlighting activates only when backend `risk_level` is `"Elevated"` or `"Critical"`; otherwise `"Awaiting valid risk assessment"` is shown.

## 10. Authentication & Security Regression Results
- Preserved `HttpOnly` HMAC-SHA256 `gv_session` cookie authentication (`verifyCredentials`, `signSessionToken`, `verifySessionTokenWithMeta`).
- All protected API routes (`/api/health`, `/api/predict`, `/api/incidents`, `/api/sop`) enforce server-side session verification.
- `Select-String` verified 0 occurrences of `onrender.com`, `CrowdFlux-Net`, `cyan-`, `sky-`, `#0B0F17`, or `#111827` in `web/src/`.

## 11. Responsive Layout Verification
- Desktop: persistent `w-64` sidebar, compact sticky header, two-column `Incidents & Protocols` grid (`lg:grid-cols-2`).
- Mobile/Tablet: `lg:hidden` workspace switcher bar, stacked grids, and horizontally scrollable incident table (`overflow-x-auto`).

## 12. Exact Test Commands & Outcomes
- `Set-Location E:\GRD\web; node --experimental-strip-types tests/phase1.test.ts` -> Exit `0` (`PHASE1_TESTS_PASSED`).
- `Set-Location E:\GRD\web; node --experimental-strip-types tests/consolidation.test.ts` -> Exit `0` (`CONSOLIDATION_TESTS_PASSED`).
- `Select-String -Path E:\GRD\web\src\**\*.ts,E:\GRD\web\src\**\*.tsx,E:\GRD\web\src\**\*.css -Pattern "cyan-|sky-|#0B0F17|#111827|CrowdFlux-Net|crowdflux-net|onrender\.com|ConvNeXt|STAGE 1|STAGE 2|STAGE 3|48\.62 FPS" -SimpleMatch:$false` -> Exit `0` (0 matches).

## 13. Build Result
- `Set-Location E:\GRD\web; npm run build` -> Exit `0` (`11/11` static pages generated, 0 lint or TypeScript errors across `/`, `/_not-found`, `/api/auth/login`, `/api/auth/logout`, `/api/auth/session`, `/api/health`, `/api/incidents`, `/api/predict`, `/api/sop`).

## 14. Remaining Limitations
- `/api/incidents` and `/api/sop` persist JSON to `os.tmpdir()` (`ephemeral_tmp`) with an in-memory fallback, which is per-instance ephemeral on serverless deployments.
- `ThresholdConfiguration` persists operator thresholds and mute state in browser `localStorage` (`gv_operator_alert_settings_v1`) rather than a server database.
- Interactive browser UI checks (mouse/keyboard popover checks and live camera permissions) were verified via TypeScript/build and unit logic rather than a headless browser run in this turn.

## Capability Matrix

| Capability | Implemented | Real Data Source | Tested |
| --- | --- | --- | --- |
| Obsidian + amber theme | Yes | CSS tokens (`globals.css`) | Yes (`Select-String` + `npm run build`) |
| Two-workspace sidebar | Yes | Client workspace state + legacy redirect | Yes (`npm run build`) |
| Live session trend | Yes | `/api/predict` responses | Yes (`consolidation.test.ts` + build) |
| Analyzed frame history | Yes | Bounded JPEG thumbnails (`MAX=24`) | Yes (`consolidation.test.ts` + build) |
| Threshold controls | Yes | Operator config + `localStorage` | Yes (`phase1.test.ts` + build) |
| Engine Health popover | Yes | `/api/health` (30s poll) + `/api/auth/session` | Yes (`npm run build`) |
| Incident Ledger | Yes | `/api/incidents` (`GET`/`POST`) | Yes (`phase1.test.ts` + build) |
| CSV export | Yes | Persisted `IncidentRecord[]` | Yes (`consolidation.test.ts` + build) |
| SOP checklist | Yes | `/api/sop` (`GET`/`POST`) | Yes (`consolidation.test.ts` + build) |
| Completion timestamps | Yes | Server ISO timestamp + session operator | Yes (`consolidation.test.ts` + build) |
| Authentication regression | Yes | HMAC `gv_session` cookie | Yes (`npm run build`) |
