# PhaseSight — Sub-Pixel Optical Vibration & Local AI Screening Workstation

[![PhaseSight CI](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml/badge.svg)](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Inference: 100% Local CPU](https://img.shields.io/badge/AI%20Inference-100%25%20Local%20CPU-22D3EE.svg)](phasesight/ml/inference.py)
[![Tests: 171 Passing](https://img.shields.io/badge/tests-171%20passing-10B981.svg)](tests/)

> **Zero-contact optical vibration screening & abstain-first fault hypothesis ranking from ordinary video cameras — running 100% offline on local CPU.**

![PhaseSight Flagship AI Diagnostics and Motion Magnification](reports/e2e_screenshots/10_flagship_demo_magnifier.png)

---

## The Problem

Rotating machinery maintenance still splits into two broken extremes: expensive contact piezoelectric/eddy-current instrumentation (unsuitable for spinning housings, hot surfaces, tight guards, or rapid field triage) versus naïve vision wrappers whose sub-pixel noise, camera shake, and rig-specific amplitude scaling trigger constant false alarms.

PhaseSight solves both the **optical physics problem** and the **cross-machine AI generalization problem** with three empirically audited engineering contributions:

---

## Three Core Engineering Contributions

### 1. Eliminating 8-Bit Sub-Pixel Harmonic Distortion (`upsampled_zncc`)

Standard `cv2.phaseCorrelate` whitens all DFT frequencies equally, amplifying 8-bit quantization noise into **fake 2X/3X pixel-locking harmonics** (up to `21.2%`–`23.4%` distortion at `0.10 px`, passing only `16/30` Experiment 0A gates and failing `8/10` realistic `uint8 + σ=0.5` tests).

Upgrading `PhaseCorrelationTracker` ([phasesight/tracker.py](phasesight/tracker.py)) to **two-stage Guizar-Sicairos DFT-upsampled Zero-Mean Normalized Cross-Correlation (`upsample_factor=100`)**:
- Achieves **`30/30` Experiment 0A pass** (`10/10` on `uint8 + σ=0.5`) with **`23.6x–41.5x` lower displacement RMSE** (`0.0029 px` at `0.10 px`, `0.0045 px` at `1.00 px`) and spurious 2X harmonics staying **`<= 1.23%`** for all `A >= 0.10 px`.
- Recovers **`0.993–1.000`** (`1000 RPM: 0.9931`, `2000 RPM: 0.9996`) and **`0.859`** (`3000 RPM`, up from `0.637`; `Unb3 Target_C: 0.342 -> 0.998`) Velocity PSD cosine similarity against paired **1,000 Hz eddy-current probes** in the Kang 500 FPS industrial rotor benchmark ([reports/ml_audit/EXPERIMENT0_REPORT.md](reports/ml_audit/EXPERIMENT0_REPORT.md)).

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Experiment 0A Sub-Pixel Tracking RMSE and Spurious Harmonic Reduction" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Experiment 0B/0C Optical vs 1000 Hz Eddy-Current Probe Agreement" width="84%" />
</p>

### 2. Transfer-Function-Canceling Baseline-Relative `ΔOrder` ML (`phasesight/ml/`)

Raw vibration spectra encode sensor gain, camera stand-off, lens focal length, and mounting stiffness—causing standalone ML classifiers trained on one rig to collapse to **`0.316` Macro-F1** zero-shot on a second machine.

By normalizing each run's noise-floor-clamped harmonic energy (`1X–4X`, sub-synchronous, half-orders `0.5X+1.5X`, broadband floor) relative to the same asset's healthy baseline in [`phasesight/ml/features.py`](phasesight/ml/features.py):
- Unifies accelerometer training benchmarks (`MAFAULDA` 50 kHz SpectraQuest + `Brito et al. V3` 25 kHz bench rig) across `TIER_2X`/`TIER_3X`/`TIER_4X` in Velocity PSD space and transfers **zero-shot from `0.336 -> 0.999` Macro-F1** (`MAFAULDA -> Brito`).
- **Cold 3rd-Machine Transfer (`Qasim & Almubarak 2026`, ZERO Retraining/Retuning):** Evaluated frozen across all `3,545` files (`9,504` channel-windows, `600/900/1200 RPM`), achieving **`0.963` (`TIER_2X`) / `0.983` (`TIER_3X`) / `0.987` (`TIER_4X`) Macro-F1** and **`1.000` acquisition-run F1** vs. `0.956` `5-Line Physics Rule` and `0.630` `Standalone Ratio Rule` ([reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md)).
- Reaches **`1.000` installation-level LOOCV Macro-F1** (`0.855` channel Macro-F1 across Brito's `n=5` physical installations/class) and beats the 5-line Physics Rule across all 6 splits (`ShallowLightGBM` peaks at `0.776` on reverse `Brito -> MAFAULDA`; `SoftVotingEnsemble` achieves `0.774`).
- Ships as a portable **`5096.51 KB` local `SoftVotingEnsemble` (`RBF-SVM` + `ShallowLightGBM`) artifact** ([models/phasesight_fault_ranker.joblib](models/phasesight_fault_ranker.joblib)) running in **`4.6–8.5 ms` per spectrum on CPU** with **zero cloud APIs**.

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation" width="90%" />
</p>

### 3. Abstain-First Responsible AI & Optical Honesty Gates

PhaseSight enforces strict physical separation between **what was measured** (`ΔOrder`, `1X` prominence, anchor status, Nyquist tier) and **what the ML model ranks** ([phasesight/ml/inference.py](phasesight/ml/inference.py)):
- **6 Explicit Verdict States:** `MEASUREMENT_REJECTED`, `OUTSIDE_ENVELOPE`, `WITHIN_BASELINE`, `UNKNOWN_FAULT_PATTERN`, `MECHANISM_UNCERTAIN`, `CANDIDATE_MECHANISMS`.
- **DEF-01 Anchor Contamination Rejection (`100%` Gate):** Rejects `9/9` bedplate-coupled Kang rotor conditions and `portable/camera_only.mp4` camera-shake clips in `< 0.4 ms` before classification ([reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md](reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md)).
- **Positive-Elevation & Broadband Guardrails:** Blocks forced evaluation from extrapolating negative/sub-noise shifts (`no_positive_order_elevation`), relaxes false broadband OOD false-positives on `+16 dB` 2X faults (`+6.0 dB` dominance margin), and resolves LightGBM tree step cliffs transparently via continuous `RBF-SVM` consensus.
- **In-Distribution Retention & All-Tier Limits Disclosure:** Retains **`99.6%`** of in-distribution faults (`100.0%` retained accuracy) while exposing explicit all-tier bearing OOD progression (**`30.3%`** TIER_2X → **`38.6%`** TIER_3X → **`47.2%`** TIER_4X) in the **`Model Card & Benchmarks`** modal.

![PhaseSight Model Card and Validation Benchmarks Modal](reports/e2e_screenshots/09_model_card_modal.png)

---

## Honest Scope: PhaseSight vs. Contact Piezoelectric Accelerometers

PhaseSight complements—**never silently replaces**—contact accelerometers:

| Dimension | **PhaseSight (Optical Camera + Local AI)** | **Industrial Accelerometer (ISO 20816-3)** |
|---|---|---|
| **Frequency Bandwidth** | `0.5 Hz` up to **`0.45 × FPS`** (`27 Hz` @ 60 FPS, `225 Hz` @ 500 FPS) | `10 Hz – 10,000+ Hz` (high-rate IEPE/MEMS) |
| **Low-Frequency Motion (`0.5–10 Hz`)** | **High SNR** — measures sub-pixel displacement directly (`0.0029 px` RMSE) | Piezoelectric charge rolls off; double integration amplifies noise |
| **Access & Safety** | **Zero contact** — safe across guards, hot casings, fragile/light structures | Requires stud, epoxy, or magnetic mounting on housing |
| **Target Faults Covered** | **1X–4X shaft faults** (`unbalance`, `misalignment`, `looseness` under `TIER_3X/4X`) | Full ISO severity + high-frequency **bearing spalling & gear mesh** |
| **Rolling-Element Bearings** | **Explicitly excluded** — guarded via `UNKNOWN_FAULT_PATTERN` OOD gate | Primary diagnostic instrument (envelope/ultrasonic spectrum) |
| **Units & Compliance** | Native relative pixels (`px`) or co-planar fiducial `mm` / `mm/s` screening | Certified absolute RMS velocity (`mm/s`) / acceleration (`g`) |

---

## Quickstart

### Option 1: One-Command Docker Stack (Recommended)
Runs the FastAPI scientific backend (`:8000` with persistent SQLite + NPZ volume `phasesight_data`) and Next.js production workstation (`:3000`):
```bash
git clone https://github.com/Kartikey-97/PhaseSight.git
cd PhaseSight
git checkout feat/ml-diagnostics
docker compose up --build
```
Open **[http://localhost:3000](http://localhost:3000)** (API docs at **[http://localhost:8000/docs](http://localhost:8000/docs)**).

### Option 2: Local Python + Next.js Workstation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,backend]"

cd frontend && npm install && cd ..
./scripts/dev.sh
```

### Option 3: Headless CLI Inspection + AI Screening
Compare a suspect video against a healthy reference video or saved JSON summary (`--rpm` enables observability gating and ΔOrder ML screening):
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --rpm 510 \
  --mm-per-px 0.05 \
  --out output/inspect_report.json
```
Prints X/Y Welch spectral peaks, calibrated `mm`/`mm/s` estimates, and `AI MECHANISM SCREENING` (`TIER_2X`, `Δ1X/Δ2X`, candidate rankings, and inspection recommendations), while embedding `"diagnostic"`, `"order_band_summary"`, and `"spectra"` inside `--out`.

---

## Additional Workstation Capabilities
- **Quarantined AI-Guided Motion Magnification ([`phasesight/magnifier.py`](phasesight/magnifier.py)):** Renders anchor-stabilized Y-channel 3-level Laplacian-pyramid bandpass comparisons (`1X`–`4X`, soft `tanh` clamping, side-by-side animated WebP) inside `Batch Inspect` with strict `0.43 × FPS` Nyquist gating and complete isolation from displacement/PSD computation.
- **1-Click Guided Demos, Executive Verdict & 2D Rotor Orbit ([`BatchInspectView.tsx`](frontend/src/components/BatchInspectView.tsx)):** Auto-provisions healthy reference baselines and evaluates Shaft Misalignment, Camera-Shake Refusal, and optional 500 FPS Kang Industrial Rotor scenarios with a live `ΔX` vs `ΔY` rotor orbit canvas.
- **Co-Planar Optical Calibrator & Scale Calibration ([`/target`](frontend/src/app/target/page.tsx)):** Built-in high-contrast fiducial target generator + 2-point pixel-to-mm scale calibrator converting relative pixels into `mm` (`µm`) and Peak Velocity (`mm/s`).
- **RTSP IP Camera Support & Adaptive Keyframing:** Connects live RTSP streams or USB webcams (`getUserMedia`) alongside optional Drift-Guard keyframing.
- **Light-Theme Printable Inspection Reports ([`frontend/src/lib/printReport.ts`](frontend/src/lib/printReport.ts)):** Exports audit-ready PDF/print engineering sheets containing timebase integrity, spectral metrics, statistical baseline Z-scores, and `Local AI Mechanism Screening`.
- **Optional Local LLM Copilot ([`phasesight/ml/ollama_triage.py`](phasesight/ml/ollama_triage.py)):** Connects to local Ollama when running (degrades gracefully to deterministic triage when offline).

---

## Project Provenance & SLAY HACKS 2026 Development Timeline

PhaseSight began as a deterministic optical vibration toolkit for an earlier engineering competition round (Prasunex Innovathon 2026, Nov 2026 — establishing ZNCC optical tracking, Welch PSD estimation, median/MAD statistical baselines, FastAPI persistence, and the initial Next.js workstation; historical benchmark records under `docs/ROUND3_SUBMISSION_REPORT.md` and `docs/PHASESIGHT_TECHNICAL_SPEC.md` preserve that earlier milestone).

For **SLAY HACKS 2026 (Nov 29 – Dec 2, 2026)**, we architected and empirically audited the **AI fault-mechanism screening and visual diagnostics platform** on top of that measurement core:
- **Nov 29–30 (Experiment 0A/0B/0C):** Uncovered and eliminated `cv2.phaseCorrelate` 8-bit spurious harmonic distortion by benchmarking and deploying two-stage Guizar-Sicairos `upsampled_zncc` (`30/30` pass, `0.993–1.000` Kang 1000–2000 RPM probe agreement).
- **Nov 30–Dec 1 (Phase 2 & Experiment 1–3A):** Built `phasesight/ml/` baseline-relative `ΔOrder` engine, ran leak-free multi-dataset training (`MAFAULDA` + `Brito V3`) in Google Colab Pro (`0.999` cross-rig transfer F1), deployed local `RBF-SVM` diagnostics API + `DiagnosticPanel`, and enforced positive-elevation / 2X / kNN OOD abstention guardrails across real optical videos.
- **Dec 1–2 (Sprint 2 & Sprint 3 — Cold 3rd-Machine Qasim 2026 + Executive SaaS Redesign + Render Free Pack):** Added `phasesight/magnifier.py` streaming mode-shape visualizer (`419.7 MB` peak RSS under `PHASESIGHT_HOSTED_DEMO=true`), **Cold 3rd-Machine Experiment 2C** (`0.963`/`0.987` Macro-F1, `1.000` run-level F1 across `n=9,504` Qasim windows with 0 tuning), clean Zinc/Sky executive SaaS UI redesign (`Inter` + `JetBrains Mono`), Render Free (`Dockerfile.render`, `render.yaml`) + Hugging Face Spaces + Vercel deployment pack ([docs/HOSTED_DEMO_DEPLOY.md](docs/HOSTED_DEMO_DEPLOY.md)), and **`171` automated tests** across 13 modules.

---

## Automated Verification & Benchmarks

Run the full **171-test suite** across 13 modules and regenerate benchmark charts:
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m pytest tests/ -q
cd frontend && npm run build

# Regenerate dark-theme publication figures from verified audit JSONs
MPLCONFIGDIR=/tmp .venv/bin/python tools/ml_audit/generate_charts.py
```

| Artifact / Script | Description |
|---|---|
| [`tools/ml_audit/experiment0_audit.py`](tools/ml_audit/experiment0_audit.py) | Experiment 0A/0B sub-pixel harmonic & Kang 500 FPS eddy-current probe audit |
| [`tools/ml_audit/benchmark_subpixel_estimators.py`](tools/ml_audit/benchmark_subpixel_estimators.py) | 3-way comparison (`phase_correlate` vs `upsampled_zncc` vs `ic_lucas_kanade`) |
| [`tools/ml_audit/experiment2c_qasim_cold_eval.py`](tools/ml_audit/experiment2c_qasim_cold_eval.py) | Frozen cold 3rd-machine Qasim 2026 validation (`600/900/1200 RPM`, `9,504` windows) |
| [`tools/ml_audit/train_fault_ranker.py`](tools/ml_audit/train_fault_ranker.py) | Leakage-free Exp 1/2/2B pipeline (`MAFAULDA` + `Brito V3`) |
| [`tools/ml_audit/experiment3_optical_ml_audit.py`](tools/ml_audit/experiment3_optical_ml_audit.py) | Real optical video ML audit on Kang 500 FPS & portable clips |
| [`notebooks/train_phasesight_ml.ipynb`](notebooks/train_phasesight_ml.ipynb) | Reproducible Google Colab Pro notebook using `phasesight/ml/features.py` |
| [`docs/DEVPOST_SUBMISSION.md`](docs/DEVPOST_SUBMISSION.md) | SLAY HACKS 2026 project overview, ablations, limits, and engineering challenges |
| [`docs/DEMO_VIDEO_SCRIPT.md`](docs/DEMO_VIDEO_SCRIPT.md) | 3-minute timestamped live/batch demo & research walkthrough script |
| [`docs/HOSTED_DEMO_DEPLOY.md`](docs/HOSTED_DEMO_DEPLOY.md) | 3-minute Render Free (`512 MB`) / Hugging Face Spaces + Vercel public demo setup |

---

## License

MIT License — see [LICENSE](LICENSE).
