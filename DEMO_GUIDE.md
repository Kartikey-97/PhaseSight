# PhaseSight Live Evaluation & Demonstration Guide

> **Zero-contact optical vibration screening, baseline-relative local AI fault ranking, and quarantined motion magnification — running 100% locally on CPU.**

## 1. Architecture Overview

```mermaid
flowchart LR
    V["Camera / RTSP / Recorded MP4·AVI"] --> T["Guizar-Sicairos upsampled_zncc\n+ Anchor Subtraction"]
    T --> S["Welch PSD & Nyquist Gate\n(0.45 × FPS)"]
    S --> B["Median ± MAD Statistical Baseline\n(N ≥ 3 Healthy Runs)"]
    B --> ML["Baseline-Relative ΔOrder SoftVotingEnsemble\n+ kNN OOD Abstention (phasesight/ml/)"]
    T -. "Quarantined Visual Loop Only\n(Never touches PSD / Z-scores)" .-> M["Band-Selective Laplacian Magnifier\n(phasesight/magnifier.py)"]
    ML --> UI["Next.js 16 Spectral Observatory\n& Printable Engineering Report"]
    M --> UI
```

PhaseSight separates **measurement physics** (`phasesight/tracker.py`, `phasesight/analysis.py`, `phasesight/baseline.py`), **abstain-first AI inference** (`phasesight/ml/`), and **band-selective mode-shape visualization** (`phasesight/magnifier.py`) behind a FastAPI REST/WebSocket backend and a Next.js 16 frontend.

---

## 2. Launching the Workstation

### Option A: One-Command Docker Stack
```bash
docker compose up --build
```
- Workstation UI: `http://localhost:3000`
- FastAPI API & Swagger Docs: `http://localhost:8000/docs`

### Option B: Local Python + Next.js Dev Server
```bash
source .venv/bin/activate
./scripts/dev.sh
```
This starts Uvicorn (`http://localhost:8000`) and Next.js (`http://localhost:3000`) cleanly.

---

## 3. 1-Click Guided Flagship Demos (`Batch Inspect` Tab)

Open `http://localhost:3000` and switch to **Batch Inspect**. At the top of the workspace, the **1-Click Guided Screening Demos** bar provisions clean demo assets, healthy baselines, tracking runs, and AI diagnostics automatically:

1. **Case 1 · Shaft Misalignment Fault (`misalignment_fault`)**
   - Uses `data/portable/baseline.mp4` (`510 RPM`, `60 FPS`, `8.5 Hz` fundamental) to auto-provision the asset's healthy reference baseline, then analyzes `data/portable/changed.mp4`.
   - **Observe:**
     - **Executive Verdict Hero Card** flags **`SHAFT MISALIGNMENT — 63.3% PROBABILITY`** (`TIER_2X`), explaining the **`+15.7 dB` 2X jump** relative to healthy baseline vs `+5.0 dB` at 1X.
     - **Oscilloscope, Welch PSD & 2D Rotor Orbit (`ΔX` vs `ΔY`)** render side-by-side.
     - **AI-Guided Band-Selective Motion Magnifier** auto-renders a **20x magnified `2X` (`17.0 Hz`)** anchor-stabilized animated WebP loop alongside the unmagnified original — while enforcing the **`0.43 × FPS`** Nyquist ceiling (disabling `3X` at `25.5 Hz` / allowing up to `25.8 Hz` only when within margin) and carrying the explicit **Visualization Only · Quarantined From Measurement Math** disclosure.
2. **Case 2 · Camera-Shake Refusal (`camera_shake_refusal`)**
   - Runs `data/portable/camera_only.mp4` (camera tripod shake coupled into both anchor and target) against the same 510 RPM rig baseline.
   - **Observe:** The Anchor Contamination Physics Gate intercepts the clip and emits **`MEASUREMENT REJECTED — CAMERA SHAKE / ANCHOR CONTAMINATED`** with an empty candidate list — refusing to hallucinate a rotor fault.
3. **Case 3 · 500 FPS Industrial Rotor (`industrial_rotor_1000`, when local dataset present)**
   - Uses `data/rotor_dataset/Raw videos/1000rpm-Unb1.avi` and `1000rpm-Unb3.avi` (`1000 RPM`, `500 FPS` override, `TIER_4X` usable up to `225 Hz`).
   - **Observe:** Clean `16.67 Hz` horizontal optical spectrum alongside honest non-forced uncertainty abstention (`no_positive_order_elevation`) where unbalance changes on the horizontal plane sit at/below baseline.

---

## 4. Custom Video, Live Webcam / RTSP, Scale Calibration & Printable Reports

- **Live Monitor Tab:** Connect a browser webcam (`getUserMedia`) or server-side RTSP/USB stream, draw Target & Anchor ROIs interactively on live preview frames, inspect real-time rolling Welch PSDs + 2D drift guard, and stop sessions into immutable SQLite/NPZ history.
- **Co-Planar Scale Calibration (`/target`):** Print or display the high-contrast optical calibration pattern, pick two pixel points along a known `mm` reference, and unlock physical `mm` / `µm` RMS & Peak Velocity (`mm/s`) readouts.
- **Model Card & Printable Engineering Report:** Click **Model Card & Benchmarks** inside `DiagnosticPanel` to inspect real cross-rig ablations (`0.999` MAFAULDA->Brito F1, `1.000` Brito installation LOOCV F1, and all-tier `30.3% -> 38.6% -> 47.2%` OOD boundary disclosures) or print a light-theme PDF audit sheet from `Assets & History`.

---

## 5. Headless CLI Verification (`phasesight.cli`)

Run single-command optical inspection + ΔOrder ML screening without launching the web UI:

```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --rpm 510 \
  --mm-per-px 0.05 \
  --out output/inspect_report.json
```

Synthetic physics validation matrix (`T1–T6`):
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli validate-matrix --json reports/validation_matrix.json
```

---

## 6. Automated Test Suite & End-to-End Browser Verification

Run the full backend & scientific `pytest` suite (`171` tests across 13 modules) and Next.js production build:
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m pytest tests/ -q
cd frontend && npm run build
```

Run the headless Chromium E2E test (captures updated UI screenshots under `reports/e2e_screenshots/` and verifies zero console/page/HTTP 500 errors):
```bash
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_browser_ui.py
```
