# Guardian Vision — 3D Spline Login Robot Restoration Report

## 1. Recovered Original Spline Scene
- **Exact Scene URL:** `https://prod.spline.design/vQhTGITgeIC8RZBy/scene.splinecode`
- **Evidence Source:** Git commit `abcd05b4e40472baf95671dcf62979111c08ec7e` (`src/components/Hero.jsx`, removed in `8c4e256`).
- **Original Integration Package:** `@splinetool/react-spline`

## 2. Files Modified & Dependency Changes
- `web/package.json` & `web/package-lock.json`: Added `@splinetool/react-spline` (`^4.2.0`).
- `web/next.config.ts`: Added webpack `resolve.alias` for `@splinetool/react-spline` -> `node_modules/@splinetool/react-spline/dist/react-spline.js` to resolve Next.js 15 webpack ESM `exports` resolution.
- `web/src/components/LoginView.tsx`: Restored responsive two-column login + 3D Spline robot layout in the Obsidian + Amber palette.
- `reports/GUARDIAN_VISION_SPLINE_RESTORATION_REPORT.md`: This report.

## 3. Next.js SSR Handling & Canvas Sizing
- Used `next/dynamic(() => import("@splinetool/react-spline"), { ssr: false })` inside `web/src/components/LoginView.tsx` so WebGL/Spline never executes during SSR.
- Guarded mounting with a client-side `hasWebGLSupport()` check and `SplineErrorBoundary` + `onError` fallback so unavailable WebGL or CDN failures degrade gracefully without blocking operator login.
- Container uses `grid-cols-1 lg:grid-cols-2`, with the right-side Spline region styled with `relative flex h-full min-h-[500px] w-full items-center justify-center overflow-hidden rounded-3xl`.

## 4. CSP & Security Headers
- Inspected `web/next.config.ts` and `web/vercel.json`: no restrictive CSP header was configured blocking `https://prod.spline.design`. No CSP weakening or `unsafe-eval` was introduced, and HMAC `HttpOnly` cookie authentication (`gv_session`) remains untouched.

## 5. Desktop, Mobile & Auth Verification (`http://127.0.0.1:3010`)
- **Build (`npm run build` in `E:\GRD\web`):** Exit code `0` (`11/11` static pages generated, 0 TypeScript/lint errors).
- **Desktop (`~1280x800`):** Two-column layout confirmed; `<canvas>` rendered at `512x512` (`width=768, height=768`); `GET https://prod.spline.design/vQhTGITgeIC8RZBy/scene.splinecode` returned HTTP `200` (`process.wasm`, `draco_wasm_wrapper.js`, `draco_decoder.wasm` all HTTP `200`); `0` SSR hydration/WebGL/CSP errors; `scrollWidth` (`1271`) <= `innerWidth` (`1281`).
- **Mobile (`390x844`):** Vertical stacking confirmed; Spline container `342x500`; `scrollWidth` (`390`) <= `innerWidth` (`390`).
- **Auth Negative Check:** Submitting `test@guardian.vision` / `wrongpass` displayed an error alert and kept the user on the login gate without bypass (local server returned `503` because local `.env` auth secrets are configured in Vercel rather than local env).

## 6. Remaining Limitations
- Vercel production deployment of this commit should be verified after `git push origin main` on `https://crowdflux-net.vercel.app`.
