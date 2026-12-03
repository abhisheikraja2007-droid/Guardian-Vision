# Legacy Guardian Vision Cleanup Report

- **Generated:** 2026-12-03T14:47:57.067709+00:00
- **Project Root:** `E:\GRD`
- **Mode:** `execute-archive`

## Identified Legacy Artifacts

| Path | Type | Reason | Archived | Deleted |
| :--- | :--- | :--- | :---: | :---: |
| `dist` | directory | Vite/React production build output from legacy Guardian Vision frontend | Yes | No |
| `node_modules` | directory | Node.js dependencies for legacy Guardian Vision frontend | Yes | No |
| `public` | directory | Static assets for legacy Guardian Vision React frontend | Yes | No |
| `server` | directory | Legacy Node.js/Express backend server for Guardian Vision | Yes | No |
| `src` | directory | Legacy React/Vite frontend source code for Guardian Vision | Yes | No |
| `.env` | file | Legacy environment file for Guardian Vision | Yes | No |
| `custom_tracker.yaml` | file | Legacy ByteTrack/YOLO tracker configuration | Yes | No |
| `detector.env` | file | Legacy Guardian Vision YOLO detector environment config | Yes | No |
| `detector.py` | file | Legacy Guardian Vision YOLO + ByteTrack + MQTT detector script | Yes | No |
| `eslint.config.js` | file | Legacy ESLint config for React frontend | Yes | No |
| `file.log` | file | Legacy empty log file | Yes | No |
| `index.html` | file | Legacy Vite/React entry HTML | Yes | No |
| `package.json` | file | Legacy Node.js package manifest for Guardian Vision | Yes | No |
| `package-lock.json` | file | Legacy Node.js lockfile for Guardian Vision | Yes | No |
| `postcss.config.js` | file | Legacy PostCSS config for Tailwind CSS | Yes | No |
| `tailwind.config.js` | file | Legacy Tailwind CSS config for Guardian Vision UI | Yes | No |
| `vite.config.js` | file | Legacy Vite bundler config for Guardian Vision UI | Yes | No |
| `yolo11n.pt` | file | Legacy YOLO11n weights used by detector.py | Yes | No |

## Verification Results

- **Overall Status:** PASS
- **Protected Dirs:** `{"configs": true, "datasets": true, "physics": true, "scripts": true, "tests": true, "docs": true, "data": true}`
- **Protected Files:** `{".gitignore": true, "requirements.txt": true, "pytest.ini": true}`
- **Imports:** `{"datasets.parsers": "ok", "datasets.spatial_loader": "ok", "datasets.video_loader": "ok", "physics.social_force": "ok"}`
