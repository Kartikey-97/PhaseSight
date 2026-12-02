# Contributing to PhaseSight

Thank you for contributing to **PhaseSight**! Please review these architectural boundaries and local verification steps before opening a pull request.

## Core Architectural & Scientific Boundaries

1. **Framework-Independent Core (`phasesight/`)**
   - Keep `phasesight/` strictly decoupled from FastAPI, Starlette, Pydantic HTTP schemas, or Next.js UI assumptions.
   - All sub-pixel tracking (`phasesight/tracker.py`), spectral estimation (`phasesight/analysis.py`), capture timing audits (`phasesight/capture.py`), baseline statistics (`phasesight/baseline.py`), persistence (`phasesight/storage.py`), ML observability & triage (`phasesight/ml/`), and continuous rolling buffers (`phasesight/monitoring/`) must remain importable and runnable headless via Python and `phasesight.cli`.

2. **Pixel-Domain Honesty (No Uncalibrated Physical Units)**
   - Primary measurements are computed and reported in native image pixels (`px`) via two-stage Guizar-Sicairos DFT-upsampled Zero-Mean Normalized Cross-Correlation (`upsampled_zncc`) subtracted against an independent static anchor ROI.
   - Never fabricate or infer physical units (`mm`, `µm`, `mm/s`, or `g`) without an explicit co-planar 2-point fiducial calibration (`scale_calibration` / `--mm-per-px`).
   - Physical sinusoidal peak velocity estimates (`2π · f · √2 · RMS_mm`) may only be surfaced when `signal_quality == "VALID"` and a valid dominant peak is resolved; otherwise they must remain `None`.

3. **Strict Decoupling of Motion Magnification (`phasesight/magnifier.py`)**
   - Band-selective Laplacian motion magnification overlays (`phasesight/magnifier.py`) must remain **strictly isolated as visualization-only render paths** (`max_freq <= 0.43 * fps`).
   - Never feed magnified, sharpened, or non-linearly enhanced video frames back into `PhaseCorrelationTracker`, Welch PSD spectral analysis, baseline statistical models, or ML feature extraction.

---

## Local Development & Verification

### 1. Backend & Core Scientific Test Suite
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m pytest tests/ -q
```

### 2. Headless CLI Inspection
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --fps 60 \
  --grid-size 1 \
  --mm-per-px 0.05 \
  --out /tmp/inspect_report.json
```

### 3. Next.js Frontend Production Build
```bash
cd frontend
npm ci
npm run build
```

### 4. Full Workstation Stack & Browser E2E Suite
Start the FastAPI backend (`:8000`) and Next.js frontend (`:3000`):
```bash
./scripts/dev.sh
```
In another terminal, run the Playwright live UI verification suite:
```bash
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_browser_ui.py
```
