# PhaseSight Hosted Demo Deployment Guide

PhaseSight splits cleanly into a **static/SSR Next.js 16 frontend** (Vercel) and a **containerized Python FastAPI + OpenCV compute engine** (Railway or Render, `>= 512 MB` RAM), with automatic WebSocket upgrade (`https://` -> `wss://`) and bundled real-hardware fallback clips under `data/hosted_samples/`.

---

## Architecture Overview

| Layer | Host | Build File | Key Requirements |
|---|---|---|---|
| **Backend API + WS** | Railway or Render (`>= 512 MB` RAM) | [`Dockerfile.render`](../Dockerfile.render) (or [`Dockerfile.backend`](../Dockerfile.backend)) | Bundles `phasesight/`, `backend/`, `models/`, `data/portable/`, and `data/hosted_samples/` (`~5.4 MB`). Listens on `0.0.0.0:${PORT:-8000}` and health-checks `/api/v1/health`. |
| **Frontend UI** | Vercel | Root Directory `frontend` | Next.js 16 + Tailwind v4. Connects via `NEXT_PUBLIC_API_BASE_URL` and shows a non-intrusive *"Connecting to analysis engine..."* wake-up banner while cold containers start. |

---

## 1. Deploy the Backend (Railway or Render)

### Option A — Railway (Recommended: Zero Sleep / Fast Docker Builds)

1. Push this repository to GitHub.
2. Create a new project in Railway -> **Deploy from GitHub repo**.
3. Set **Builder** to Dockerfile and point **Dockerfile Path** to `Dockerfile.render`.
4. Add environment variables:
   ```env
   PHASESIGHT_HOSTED_DEMO=1
   PHASESIGHT_CORS_ORIGINS=https://your-app.vercel.app,https://*.vercel.app
   PHASESIGHT_STORAGE_ROOT=/app/data/db
   ```
5. Enable **Healthcheck Path** `/api/v1/health` and copy the public HTTPS domain (for example, `https://phasesight-api.up.railway.app`).

### Option B — Render (`render.yaml` Blueprint)

1. Click **New + -> Blueprint** in Render and select this repository (`render.yaml` is already configured with `dockerfilePath: ./Dockerfile.render` and `healthCheckPath: /api/v1/health`).
2. Once deployed, update `PHASESIGHT_ALLOWED_ORIGINS` (or `PHASESIGHT_CORS_ORIGINS`) from `*` to your exact Vercel domain once live:
   ```env
   PHASESIGHT_HOSTED_DEMO=1
   PHASESIGHT_CORS_ORIGINS=https://your-app.vercel.app,https://*.vercel.app
   ```

> **Note on Hosted Sample Clips (`data/hosted_samples/`):**
> Because full multi-GB high-speed datasets (`data/rotor_dataset/`, `data/polito_camelot/`, `data/ladisk_printer_bed/`) are gitignored, `backend/presets.py` automatically falls back to two compact real-hardware clips tracked in `data/hosted_samples/` (`kang_1000rpm_demo.mp4` at `1.76 MB` and `kang_4s_rampup_demo.mp4` at `3.68 MB`, `~5.43 MB` total) alongside `data/portable/` (`~2.0 MB`).

---

## 2. Deploy the Frontend (Vercel)

1. Import the same GitHub repository in **Vercel -> Add New Project**.
2. Set **Root Directory** to `frontend`.
3. Add environment variable (no trailing slash):
   ```env
   NEXT_PUBLIC_API_BASE_URL=https://phasesight-api.up.railway.app
   ```
   *(All REST fetches automatically hit `${NEXT_PUBLIC_API_BASE_URL}/api/...` and live telemetry sockets automatically upgrade to `wss://.../ws/v1/sessions/mesh/{id}` via `frontend/src/lib/config.ts`.)*
4. Deploy and open the live URL.

---

## 3. Environment Variable Reference

| Variable | Where Set | Purpose |
|---|---|---|
| `PHASESIGHT_HOSTED_DEMO=1` | Backend (Railway / Render) | Enables conservative memory bounds (bounded magnification frames and `hosted_demo_mode: true` in `/api/v1/health`). |
| `PHASESIGHT_CORS_ORIGINS` | Backend (Railway / Render) | Comma-separated allowed origins (supports wildcards such as `https://*.vercel.app`; `*.vercel.app` and `localhost` are also permitted by regex). |
| `PHASESIGHT_STORAGE_ROOT` | Backend (optional) | Writable storage path for assets, calibrations, SpatialBaselines, and run bundles (defaults to `/app/data/db` in Docker). |
| `NEXT_PUBLIC_API_BASE_URL` | Frontend (Vercel) | Public HTTPS URL of the backend service (auto-upgrades `https://` -> `wss://` for live WebSockets). |

---

## 4. Hosted vs. Local Workstation Capabilities

| Capability | Local Workstation (`localhost`) | Hosted Cloud (`*.vercel.app`) |
|---|---|---|
| **Inspect (AutoMesh, ODS, VibeField, Band-Selective Magnification)** | Full datasets + uploads | Bundled `data/portable/` + `data/hosted_samples/` + uploads |
| **Run-Up Campbell Spectrogram** | Full `500 FPS` `4s-Unb1.avi` (`7.44 s`) | Compact `250 FPS` `kang_4s_rampup_demo.mp4` (`4.4 s`, crosses `35.56 Hz` resonance) |
| **Live Replay (`wss://`)** | Enabled | Enabled (`kang_1000rpm_demo.mp4` & `portable_*`) |
| **Live Browser Webcam (`getUserMedia`)** | Uncapped resolution & FPS | Automatically capped to **`480p · 15 FPS`** to stay comfortably within `512 MB` container RAM |
| **Live RTSP Camera Ingest** | Enabled (`rtsp://...`) | Disabled (**"Local workstation only"** — private LAN RTSP cameras are unreachable from cloud containers) |
