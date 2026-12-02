# PhaseSight Public Hosted Demo Deployment Guide (< 5 Minutes)

Deploy the full PhaseSight workstation with **16 GB RAM** backend compute on **Hugging Face Spaces (Docker)** and edge-cached **Next.js 16** frontend hosting on **Vercel**—zero 512 MB OOM limits.

---

## Step 1 · Deploy FastAPI + ML Backend to Hugging Face Spaces

1. Create a new Space on Hugging Face: **SDK = Docker (Blank)**, **Hardware = CPU basic (2 vCPU · 16 GB RAM, Free)**.
2. Copy `deploy/hf_space/Dockerfile` to `Dockerfile` and merge `deploy/hf_space/README.md` YAML frontmatter at the top of the Space's `README.md`, then push the repository directories (`pyproject.toml`, `phasesight/`, `backend/`, `models/`, `data/portable/`, `reports/`).
   - Non-root `uid=1000` runs `uvicorn backend.main:app --host 0.0.0.0 --port 7860`.
   - Preconfigured env vars in [`deploy/hf_space/Dockerfile`](../deploy/hf_space/Dockerfile):
     - `PHASESIGHT_DB_PATH=/tmp/phasesight_demo.db`
     - `PHASESIGHT_STORAGE_ROOT=/tmp/phasesight_storage`
     - `PHASESIGHT_ALLOWED_ORIGINS=*`
     - `PHASESIGHT_DEMO_MODE=true`
3. Once running, verify `https://<your-hf-space>.hf.space/api/v1/health`:
   ```json
   {
     "status": "ok",
     "model_loaded": true,
     "architecture": "SoftVotingEnsemble",
     "hosted_demo_mode": true
   }
   ```

---

## Step 2 · Deploy Next.js 16 Workstation to Vercel

1. Import `Kartikey-97/PhaseSight` into **Vercel** (uses [`frontend/vercel.json`](../frontend/vercel.json)).
2. Set **Root Directory** = `frontend`.
3. Add two **Environment Variables**:
   - `NEXT_PUBLIC_API_BASE` = `https://<your-hf-space>.hf.space`
   - `NEXT_PUBLIC_DEMO_MODE` = `true` (lands visitors directly on **Batch Inspect** with **1-Click Guided Screening Demos** ready)
4. Click **Deploy**. Vercel builds Next.js and connects WebSockets (`wss://`) + REST calls directly to Hugging Face Spaces.

---

## Step 3 · 10-Second Smoke Check

1. Open your Vercel URL → lands on **1-Click Guided Screening Demos**.
2. Click **Case 1: Shaft Misalignment Fault** → confirms `SHAFT MISALIGNMENT` Executive Verdict, 2D OrbitPlot, and auto-rendered `20x` animated `2X` WebP loop.
3. Click **Case 2: Camera-Shake Refusal** → confirms `SAFE REFUSAL` (`MEASUREMENT REJECTED — CAMERA SHAKE / ANCHOR CONTAMINATED`).
