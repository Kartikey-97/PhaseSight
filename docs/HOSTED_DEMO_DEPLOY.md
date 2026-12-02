# PhaseSight Public Hosted Demo Deployment Guide (3 Minutes)

Deploy the full PhaseSight workstation live for free in ~3 minutes using **Render Free Web Service** (`Dockerfile.render`, `render.yaml`) + **Vercel** (`frontend/vercel.json`), or **Hugging Face Spaces (16 GB RAM)**.

---

## Option A · Render Free Tier (3-Minute Backend) + Vercel Frontend

### 1. Deploy Backend on Render (`512 MB RAM`, Free)
1. Push branch `feat/ml-diagnostics` (or merge to `main`).
2. In **Render**, choose **New → Blueprint** (or **New → Web Service** pointing at `Kartikey-97/PhaseSight`), select [`render.yaml`](../render.yaml) (uses [`Dockerfile.render`](../Dockerfile.render)).
3. Preconfigured settings in `render.yaml` & `Dockerfile.render`:
   - Headless `opencv-python-headless` + `SoftVotingEnsemble` (`scikit-learn` + `lightgbm`)
   - Single-worker Uvicorn (`--workers 1 --port ${PORT:-8000}`), `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
   - `PHASESIGHT_DB_PATH=/tmp/phasesight_demo.db` & `PHASESIGHT_STORAGE_ROOT=/tmp/phasesight_storage`
   - `PHASESIGHT_ALLOWED_ORIGINS=*`
   - `PHASESIGHT_HOSTED_DEMO=true` (caps motion magnification to `90` frames × `192 px` + `gc.collect()`, keeping peak RAM cleanly under `512 MB`)
   - Health check path: `/api/v1/health`
4. Verify `https://<your-render-service>.onrender.com/api/v1/health` returns:
   ```json
   {
     "status": "ok",
     "model_loaded": true,
     "architecture": "SoftVotingEnsemble",
     "hosted_demo_mode": true
   }
   ```

### 2. Deploy Next.js 16 Frontend on Vercel
1. Import `Kartikey-97/PhaseSight` into **Vercel** (`frontend/vercel.json`).
2. Set **Root Directory** = `frontend`.
3. Add Environment Variables:
   - `NEXT_PUBLIC_API_BASE` = `https://<your-render-service>.onrender.com`
   - `NEXT_PUBLIC_DEMO_MODE` = `true` (opens directly on **Batch Inspect** with **Guided screening demos** and shows a calm `"Waking hosted analysis engine (~30s on free tier)..."` status pill during Render cold starts)
4. Click **Deploy**.

---

## Option B · Hugging Face Spaces (`16 GB RAM`, Free) + Vercel

For heavy concurrent traffic or higher-resolution magnification without the 512 MB limit:
1. Create a Space (**SDK = Docker (Blank)**, **CPU basic · 16 GB RAM Free**).
2. Copy [`deploy/hf_space/Dockerfile`](../deploy/hf_space/Dockerfile) to `Dockerfile`, merge [`deploy/hf_space/README.md`](../deploy/hf_space/README.md) YAML header, and push (`pyproject.toml`, `phasesight/`, `backend/`, `models/`, `data/portable/`, `reports/`).
3. Point `NEXT_PUBLIC_API_BASE` in Vercel to `https://<your-hf-space>.hf.space`.

---

## 10-Second Smoke Check
1. Open your Vercel URL → lands on **Guided screening demos**.
2. Click **Case 1: Shaft Misalignment Fault** → confirms `Shaft Misalignment` verdict, 2D Rotor Orbit, and auto-rendered `20x` animated `2X` WebP loop.
3. Click **Case 2: Camera-Shake Refusal** → confirms `Safe Refusal` (`Measurement rejected — Camera shake detected`).
