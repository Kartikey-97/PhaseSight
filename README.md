# PhaseSight — Optical Vibration Screening & Local AI Fault Diagnostics

[![PhaseSight CI](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml/badge.svg)](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![AI Inference: 100% Local CPU](https://img.shields.io/badge/AI%20Inference-100%25%20Local%20CPU-38BDF8.svg)](phasesight/ml/inference.py)
[![Tests: 231 Passing](https://img.shields.io/badge/tests-231%20passing-10B981.svg)](tests/)

**Built for** reliability engineers, millwrights, and plant diagnostic teams screening guarded, hot, high-voltage, or fragile rotating machines without mounting contact sensors.  
**Solves** 8-bit sub-pixel quantization harmonics, camera/tripod shake coupling, uncalibrated perspective projection, aperture-problem false 2D vectors, and machine-specific gain shift across rigs.  
**Verified (V1 + V2 Horizon A)** **`0.0029 px`** (`upsampled_zncc`) and fixed-reference **IC-GN 2D / Directional 1D DIC** tracking, **`<= 0.13 Hz`** Kang 500 FPS eddy-current `1X` agreement (`Unb1`/`Unb3`), **`106.96 FPS`** end-to-end 1080p MP4 decode + tracking at `M=16` (`31×31`, Apple M1 8 GB), **`0.999`** cross-rig transfer F1 (`MAFAULDA → Brito`), **`0.963–0.987`** cold zero-shot Macro-F1 on `Qasim 2026`, and **`100%`** camera-shake / parallax refusal before Layer 2 ML. All analytical Type A/B uncertainty estimates carry explicit **`MODEL_ESTIMATED_UNVALIDATED`** disclosure pending Horizon B empirical hardware trials.

<p align="center">
  <img src="reports/e2e_screenshots/12_landing_guided_demos_orbit.png" alt="PhaseSight Workstation Guided Screening Demos, Oscilloscope, Welch PSD, and 2D Rotor Orbit" width="49%" />
  <img src="reports/e2e_screenshots/10_flagship_demo_magnifier.png" alt="PhaseSight Shaft Misalignment Executive Verdict and Quarantined 20x Mode-Shape Loop" width="49%" />
</p>

---

## System Architecture & Codebase Map

PhaseSight strictly separates **measurement physics** (`phasesight/`), **abstain-first local AI** (`phasesight/ml/`), and **quarantined visual mode-shape rendering** (`phasesight/magnifier.py`) behind a FastAPI REST/WebSocket API (`backend/`) and a Next.js 16 TypeScript workstation (`frontend/`).

```mermaid
flowchart LR
    V["Camera / RTSP / Recorded Video"] --> T["Guizar-Sicairos upsampled_zncc\n+ Static Anchor Subtraction"]
    T --> G["Texture + Anchor Contamination Gate\n(Contaminated Axes Blocked Before AI)"]
    G --> S["Welch PSD & Nyquist Gate\n(Usable Band ≤ 0.45 × FPS)"]
    S --> B["Median ± MAD Statistical Baseline\n(N ≥ 3 Healthy Runs)"]
    B --> ML["Baseline-Relative ΔOrder SoftVotingEnsemble\n+ kNN OOD / Positive-Elevation Gates"]
    T -. "Quarantined Visual Loop Only\n(≤ 0.43 × FPS · Never Alters Metrics)" .-> M["Laplacian Bandpass Magnifier\n(phasesight/magnifier.py)"]
    ML --> UI["Next.js 16 Spectral Observatory\n& Printable PDF Audit Sheet"]
    M --> UI
```

| Layer | Key Modules & Responsibility |
|---|---|
| **Optical & Signal Core** | [`phasesight/tracker.py`](phasesight/tracker.py) (V1 `PhaseCorrelationTracker`), [`phasesight/virtual_sensors/`](phasesight/virtual_sensors/) (V2 structure-tensor selector, fixed-reference cubic B-spline `ICGNDICTracker` & `Directional1DDICTracker`, streaming `VirtualSensorMeshTracker`), [`phasesight/calibration/`](phasesight/calibration/) (chessboard/ChArUco intrinsics, planar homography, local `J_geom(u0)`), [`phasesight/ego_motion/`](phasesight/ego_motion/) (TIER1–TIER3 RANSAC/Huber compensation & `R^2`/depth parallax gate), [`phasesight/modal/`](phasesight/modal/) (Hermitian `average="mean"` CSD, coherence, ODS, MAC, Basic FDD), [`phasesight/metrology/`](phasesight/metrology/) (`MeasurementValidity` + `MODEL_ESTIMATED_UNVALIDATED` uncertainty budgets), [`phasesight/baseline.py`](phasesight/baseline.py), [`phasesight/storage.py`](phasesight/storage.py) (SQLite WAL + `.npz` v1/v2), [`phasesight/cli.py`](phasesight/cli.py). |
| **Diagnostics & Local ML** | [`phasesight/diagnostics/`](phasesight/diagnostics/) (`evaluate_spatial_physics` Layer 1 ODS phase/spatial rules + gated `run_two_layer_diagnostics`), [`phasesight/ml/features.py`](phasesight/ml/features.py) (`check_ml_observability`, transfer-invariant `ΔOrder`), [`phasesight/ml/inference.py`](phasesight/ml/inference.py) (`SoftVotingEnsemble` lazy CPU loader, strictly abstains when `ML_DIAGNOSTICS` blocked), [`phasesight/ml/ollama_triage.py`](phasesight/ml/ollama_triage.py). |
| **Quarantined Magnifier** | [`phasesight/magnifier.py`](phasesight/magnifier.py) (streaming anchor-stabilized Y-channel 3-level Laplacian bandpass magnifier, soft `tanh` clamp, side-by-side WebP output; strictly isolated from tracking/PSD/ML arrays; caps `max_frames=90`, `max_dim=192` under hosted `PHASESIGHT_HOSTED_DEMO=true`). |
| **Live Stream Engine** | [`phasesight/capture.py`](phasesight/capture.py) (`perf_counter` jitter/drop monitor & per-acquisition `FrequencyEnvelope`), [`phasesight/monitoring/`](phasesight/monitoring/) (`ring_buffer.py`, `rolling_analysis.py`, `replay_adapter.py`, `rtsp_adapter.py`, `session.py`). |
| **FastAPI Backend** | [`backend/main.py`](backend/main.py), [`backend/routes/`](backend/routes/) (V1 `assets.py`, `baselines.py`, `runs.py`, `diagnostics.py`, `sessions.py`, `videos.py`, `health.py`; V2 [`calibrations.py`](backend/routes/calibrations.py) & [`mesh.py`](backend/routes/mesh.py)), [`backend/ws.py`](backend/ws.py) (live V1 & `/ws/v2/mesh-runs/{run_id}` progress WebSockets). |
| **Next.js 16 Workstation** | [`frontend/src/app/page.tsx`](frontend/src/app/page.tsx) (V1 `Batch Inspect` + V2 **`Mesh Inspect`** via [`V2MeshInspectWorkspace.tsx`](frontend/src/components/V2MeshInspectWorkspace.tsx), `CalibrationWizard.tsx`, `SpatialOdsView.tsx`, `TwoLayerDiagnosticSection.tsx`, `UncertaintyBadge.tsx`; `Live Monitor`; `Assets & History` with V2 mesh history; `Optical Target` at `/target`). |
| **Audits & Training** | [`tools/ml_audit/`](tools/ml_audit/) (`experiment0_optical_honesty.py`, `benchmark_subpixel_estimators.py`, `train_fault_ranker.py`, `experiment2c_qasim_cold_eval.py`, `experiment3_optical_ml_audit.py`, `generate_charts.py`) and [`notebooks/train_phasesight_ml.ipynb`](notebooks/train_phasesight_ml.ipynb). |

---

## Core Engineering Contributions & Empirical Benchmarks

### 1. Eliminating 8-Bit Sub-Pixel Harmonic Distortion (`upsampled_zncc`)

Standard DFT phase-whitening (`subpixel_method="phase_correlate"`) weights high-frequency 8-bit quantization noise equally with signal texture, injecting **10%–23% fake 2X/3X pixel-locking harmonics** at small displacements (`16/30` Experiment 0A pass; `2/10` on realistic `uint8 + σ=0.5`).

Upgrading `PhaseCorrelationTracker` ([`phasesight/tracker.py`](phasesight/tracker.py)) to **two-stage Guizar-Sicairos DFT-upsampled Zero-Mean Normalized Cross-Correlation (`upsample_factor=100`)** alongside a `min_rms_px=0.015` codec-ripple floor ([`phasesight/analysis.py`](phasesight/analysis.py)):
- Achieves **`30/30` Experiment 0A pass** (`10/10` on `uint8 + σ=0.5`), cutting RMSE **`23.6×–41.5×`** (`0.0029 px` @ `0.10 px`, `0.0045 px` @ `1.00 px`) and holding spurious 2X/3X harmonics **`<= 1.26%`** for all `A >= 0.10 px`.
- Recovers **`0.993–1.000`** (`1000 RPM: 0.9931`, `2000 RPM: 0.9996`) and **`0.859`** (`3000 RPM`, up from `0.637`; `Unb3 Target_C: 0.342 → 0.998`) Velocity PSD cosine similarity against paired **1,000 Hz eddy-current probes** in the Kang 500 FPS industrial rotor benchmark ([reports/ml_audit/SUBPIXEL_UPGRADE_COMPARISON.md](reports/ml_audit/SUBPIXEL_UPGRADE_COMPARISON.md)).

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Experiment 0A Sub-Pixel Tracking RMSE and Spurious Harmonic Reduction" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Experiment 0B/0C Optical vs 1000 Hz Eddy-Current Probe Agreement" width="84%" />
</p>

### 2. Three-Machine Transfer-Invariant Baseline-Relative `ΔOrder` ML (`phasesight/ml/`)

Raw spectra encode rig gain, lens focal length, and bearing stiffness—causing standalone models trained on one rig to collapse when transferred zero-shot. [`phasesight/ml/features.py`](phasesight/ml/features.py) computes noise-floor-clamped harmonic changes (`Δ1X`, `Δ2X`, `Δ2X − Δ1X`, `ΔSub`, `ΔHalf`, `ΔBroadband`, plus `Δ3X`, `elevated_harmonic_count`, `Δ4X` as Nyquist bandwidth unlocks) relative to the same machine's healthy reference spectrum, paired with a **`5096.51 KB` local `SoftVotingEnsemble` (`RBF-SVM` + `ShallowLightGBM`)** ([models/phasesight_fault_ranker.joblib](models/phasesight_fault_ranker.joblib), `4.6–8.5 ms`/sample CPU).

#### Headline Cross-Machine Benchmark (All 3 Independent Physical Rigs)

| Machine & Dataset | Transfer / Split Setting | Sample Scope | `SoftVotingEnsemble` (`ΔOrder`) | Deterministic `PhysicsRule` (`ΔOrder`) | Standalone Baseline (No Baseline) | Notes & Source |
|---|---|---|---|---|---|---|
| **Machine 1: MAFAULDA** (`50 kHz`, SpectraQuest) | Within-rig Speed CV & Severity CV (49 speeds) | `n = 4,986` (`831` runs) | **0.813 / 0.812 Macro-F1** | `0.676 Macro-F1` | `0.764 / 0.773` (within-rig) | [model_card.json](models/model_card.json) |
| **Machine 2: Brito et al. V3** (`25 kHz`, 5 rigs/class) | Zero-shot `MAFAULDA → Brito` (unbalance / misalignment) | `n = 4,200` | **0.999 Macro-F1** | `0.989 Macro-F1` | **0.336 Macro-F1** (`Ensemble`) | [model_card.json](models/model_card.json) |
| **Machine 2 → Machine 1** (`Brito → MAFAULDA`) | Reverse zero-shot transfer | `n = 4,986` | **0.774 Macro-F1** (`0.776 LightGBM`) | `0.676 Macro-F1` | **0.513 Macro-F1** (`Ensemble`) | [model_card.json](models/model_card.json) |
| **Machine 2: Brito V3 LOOCV** (`n = 5` rigs/class) | Leave-one-installation-out (unbal. / misalign. / loose.) | `6,300` ch · `15` rigs | **1.000 Inst F1** (`0.855 ch`) | `0.556 Inst F1` (`0.618 ch`) | **1.000 Inst F1** (`0.853 ch`) | [model_card.json](models/model_card.json) |
| **Machine 3: Qasim & Almubarak 2026** (`25.6 kHz`, KFUPM) — **`TIER_2X`** | **Cold external test** (`600/900/1200 RPM`, **0 tuning**) | `9,504` windows (`3,545` files) | **0.963 Macro-F1** (**1.000** run F1) | `0.956 Macro-F1` | **0.630 Macro-F1** (`Ratio Rule`*) | [EXPERIMENT2C](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md) |
| **Machine 3: Qasim 2026** — **`TIER_3X`** | **Cold external test** (`600/900/1200 RPM`, **0 tuning**) | `9,504` windows | **0.983 Macro-F1** (**1.000** run F1) | `0.951 Macro-F1` | **0.630 Macro-F1** (`Ratio Rule`*) | [EXPERIMENT2C](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md) |
| **Machine 3: Qasim 2026** — **`TIER_4X`** | **Cold external test** (`600/900/1200 RPM`, **0 tuning**) | `9,504` windows | **0.987 Macro-F1** (**1.000** run F1) | `0.955 Macro-F1` | **0.630 Macro-F1** (`Ratio Rule`*) | [EXPERIMENT2C](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md) |

> **Explicit Benchmark Disclosures:**
> 1. **`TIER_3X` Raw 3-Class Looseness Drift (`0.812` Raw 3-Class Acc):** On cold Qasim 2026 (`n = 9,504`), raw 3-class argmax at `TIER_3X` predicted `looseness` on `1,566 / 4,800` `900 RPM` unbalance windows because spectral leakage raised `elevated_harmonic_count` and `ΔHalf`. Both **`TIER_2X` (`0.963`)** and **`TIER_4X` (`0.948` 3-class / `0.987` 2-class)** resolve this cleanly once `Δ4X` is observable.
> 2. **Qasim Standalone Comparator:** Because full `MAFAULDA` and `Brito V3` parquets reside in Google Colab cache rather than the local checkout, the Qasim cold test evaluated the deterministic `Standalone Ratio Rule` (`0.630` Macro-F1, no baseline) locally instead of retraining a `Standalone SoftVotingEnsemble` (pending full Colab standalone ensemble evaluation; Colab `MAFAULDA → Brito` standalone ensemble transfer was `0.336`).

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation Across All 3 Physical Machines" width="90%" />
</p>

### 3. Abstain-First Responsible AI & Optical Honesty Gates

[`phasesight/ml/inference.py`](phasesight/ml/inference.py) strictly separates **optical measurement validity** from **hypothetical mechanism probabilities**, emitting six explicit terminal states:
- **`CANDIDATE_MECHANISMS`**, **`MECHANISM_UNCERTAIN`**, **`UNKNOWN_FAULT_PATTERN`**, **`WITHIN_BASELINE`**, **`OUTSIDE_ENVELOPE`**, and **`MEASUREMENT_REJECTED`**.
- **DEF-01 Anchor Contamination Gate (`100%` Rejection):** Blocks `9/9` bedplate-coupled Kang rotor conditions and `data/portable/camera_only.mp4` tripod-shake clips in `< 0.4 ms` before ML inference executes ([EXPERIMENT3_OPTICAL_ML_REPORT.md](reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md)).
- **Positive-Elevation & Domain Boundaries:** Rejects forced extrapolation on negative/sub-noise shifts (`no_positive_order_elevation`), prevents broadband false-abstention on dominant `+15.7 dB` 2X faults, retains **`99.6%`** of in-distribution faults (`100.0%` retained accuracy at `TIER_2X`), and surfaces honest all-tier bearing OOD limits (**`30.3%`** TIER_2X → **`38.6%`** TIER_3X → **`47.2%`** TIER_4X) inside the interactive **`Model Card & Benchmarks`** modal.

<p align="center">
  <img src="reports/e2e_screenshots/11_camera_shake_refusal.png" alt="PhaseSight Camera-Shake Safety Gate Refusal" width="49%" />
  <img src="reports/e2e_screenshots/09_model_card_modal.png" alt="PhaseSight Model Card and All-Tier OOD Benchmarks Modal" width="49%" />
</p>

---

## Honest Scope: PhaseSight vs. Contact Piezoelectric Accelerometers

| Dimension | **PhaseSight (Optical Camera + Local AI)** | **Industrial Accelerometer (ISO 20816-3)** |
|---|---|---|
| **Frequency Bandwidth** | `0.5 Hz` up to **`0.45 × FPS`** (`27 Hz` @ 60 FPS, `225 Hz` @ 500 FPS) | `10 Hz – 10,000+ Hz` (IEPE/MEMS) |
| **Low-Frequency Motion (`0.5–10 Hz`)** | **High SNR** — measures sub-pixel displacement directly (`0.0029 px` RMSE) | Piezoelectric roll-off; double integration amplifies noise |
| **Access & Safety** | **Zero contact** — works across safety guards, hot casings, or light structures | Requires stud, epoxy, or magnetic mounting |
| **Target Faults Covered** | **1X–4X shaft faults** (`unbalance`, `misalignment`, `looseness` at `TIER_3X`/`TIER_4X`) | Full ISO severity + high-frequency **bearing spalling & gear mesh** |
| **Rolling-Element Bearings** | **Explicitly excluded** — guarded via `UNKNOWN_FAULT_PATTERN` OOD gate | Primary diagnostic instrument (envelope/ultrasonic spectrum) |
| **Units & Calibration** | Native relative pixels (`px`), or calibrated planar homography `J_geom(u0)` / co-planar fiducial `mm` / `µm`; uncalibrated runs stay strictly `PIXEL_ONLY` | Certified absolute RMS velocity (`mm/s`) / acceleration (`g`) |
| **Uncertainty & Standards** | Explicit `MODEL_ESTIMATED_UNVALIDATED` analytical bounds; **no** ISO 20816 / 13373 or formal GUM compliance claim (empirical hardware trials deferred to Horizon B) | Accredited ISO 20816 severity thresholds & NIST/PTB traceable calibration |

---

## V2 Horizon A Multi-Sensor Capabilities & Verified Limits

- **Sparse Virtual Sensor Mesh & End-to-End Throughput ([`reports/v2_benchmark/V2_REAL_OPTICAL_BENCHMARK_REPORT.md`](reports/v2_benchmark/V2_REAL_OPTICAL_BENCHMARK_REPORT.md)):** Structure-tensor scoring automatically assigns `ICGN_2D`, `DIRECTIONAL_1D` (with `UNOBSERVABLE_APERTURE` masking orthogonal to edge normal $e_1$), or `REJECTED_LOW_TEXTURE` / `REJECTED_SATURATED`. On an Apple M1 (8 GB), end-to-end 1080p H.264 MP4 decode + tracking sustains **`228.95 FPS` (`M=4`)**, **`168.37 FPS` (`M=8`)**, and **`106.96 FPS` (`M=16`)** at `31×31` (`<= 176 MB` RSS; `57.53 FPS` at `M=32`).
- **Two-Layer Spatial Physics + Metrology-Gated ML:** Layer 1 ([`phasesight/diagnostics/`](phasesight/diagnostics/)) extracts Hermitian (`average="mean"`) CSD, coherence, Bendat-Piersol phase confidence intervals, and ODS phase/spatial hypotheses without ever interpolating smooth heatmaps across untracked gaps. Layer 2 order ML remains strictly abstained (`OUTSIDE_ENVELOPE` / `STATUS_MEASUREMENT_REJECTED`) whenever `MeasurementValidity` gates out `ML_DIAGNOSTICS`.
- **Real-Footage & Negative-Control Findings:** Across Kang 500 FPS recordings, V2 matches paired eddy-current `1X` frequencies within `<= 0.13 Hz` on textured rotor spans (`Unb1`/`Unb3`), automatically flags container `100 FPS` vs `500 FPS` metadata compression (`5.0x`), refuses uncalibrated mm units, blocks synchronous `UNKNOWN_DEPTH` base vibration (`2000rpm-Unb1`/`Unb3` `REJECTED_PARALLAX`), and rejects `data/portable/camera_only.mp4` (`INSUFFICIENT_COHERENCE`, zero false fault hypotheses).
- **Deferred to Horizon B:** Physical accelerometer/vibrometer reference trials (`>= 30` runs for `EMPIRICALLY_VALIDATED`), live RTSP streaming above `M=16`, encoder-synchronized stroboscopic PT-ETS, and optical multi-point ML retraining.

---

## Workstation Features & Quarantined Mode-Shape Visualization

- **Quarantined Motion Magnifier ([`phasesight/magnifier.py`](phasesight/magnifier.py)):** Renders anchor-stabilized Y-channel 3-level Laplacian-pyramid bandpass WebP comparisons (`1X`–`4X`, soft `tanh` clipping) bounded by `max_freq <= 0.43 * fps`. Under `PHASESIGHT_HOSTED_DEMO=true`, frame-by-frame crop streaming caps (`max_frames=90`, `max_dim=192`) keep sequential backend peak RSS at **`419.7 MB`** (`> 92 MB` below Render Free's `512 MB` limit). Never feeds into measurement arrays.
- **1-Click Guided Demos & 2D Rotor Orbit (`Batch Inspect`):** Provisions clean demo assets & baselines automatically for Case 1 (`Shaft Misalignment` `+15.7 dB` 2X + 20x WebP loop), Case 2 (`Camera-Shake Refusal`), and Case 3 (`500 FPS Industrial Rotor`), paired with a synchronized `ΔX` vs `ΔY` rotor orbit plot.
- **Live Webcam (`getUserMedia`) & RTSP Streams (`Live Monitor`):** Real-time WebSocket binary ingest (`/ws/v1/sessions/{id}/ingest` + `/telemetry`), interactive canvas ROI drawing, rolling Welch PSDs, and immutable session saving into SQLite/NPZ.
- **Co-Planar Optical Calibrator ([`/target`](frontend/src/app/target/page.tsx)) & Printable Audit Sheets:** Fiducial target generator + 2-point pixel-to-mm scale calibrator unlocking `mm` (`µm`) and `mm/s` estimates, plus print-ready light-theme inspection PDF sheets ([`printReport.ts`](frontend/src/lib/printReport.ts)).

---

## Quickstart & Deployment

### 1. One-Command Docker Stack (Recommended)
```bash
git clone https://github.com/Kartikey-97/PhaseSight.git
cd PhaseSight
docker compose up --build
```
- Workstation UI: **[http://localhost:3000](http://localhost:3000)**
- FastAPI Backend & OpenAPI Docs: **[http://localhost:8000/docs](http://localhost:8000/docs)**

### 2. Local Python (`>=3.11`) + Next.js Workstation (`Node >=20`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,backend]"

cd frontend && npm ci && cd ..
./scripts/dev.sh
```

### 3. Headless CLI Inspection + AI Mechanism Screening
```bash
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --rpm 510 \
  --mm-per-px 0.05 \
  --out output/inspect_report.json
```

### 4. Hosted Demo Deploy Pack (Render Free `512 MB` + Vercel / HF Spaces)
See [`docs/HOSTED_DEMO_DEPLOY.md`](docs/HOSTED_DEMO_DEPLOY.md), [`Dockerfile.render`](Dockerfile.render), [`render.yaml`](render.yaml), and [`deploy/hf_space/Dockerfile`](deploy/hf_space/Dockerfile).

---

## Verification & Reproducible Audit Scripts

```bash
# Full backend & scientific test suite (231 tests)
MPLCONFIGDIR=/tmp .venv/bin/pytest tests/ -q

# Next.js production build & Playwright Chromium E2E verification (V1 + V2 Mesh UI)
cd frontend && npm run build && cd ..
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_v2_mesh_ui_e2e.py
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_browser_ui.py

# Regenerate M1 hardware profile, Kang 500 FPS V2 real-optical benchmark, and ML figures
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/bench_virtual_mesh.py
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/benchmark_v2_real_optical.py
MPLCONFIGDIR=/tmp .venv/bin/python tools/ml_audit/generate_charts.py
```

| Script / Guide | Purpose |
|---|---|
| [`DEMO_GUIDE.md`](DEMO_GUIDE.md) | Step-by-step live workstation & CLI walkthrough |
| [`tools/ml_audit/experiment0_optical_honesty.py`](tools/ml_audit/experiment0_optical_honesty.py) | Exp 0A/0B synthetic sub-pixel harmonic & Kang 500 FPS probe audit |
| [`tools/ml_audit/benchmark_subpixel_estimators.py`](tools/ml_audit/benchmark_subpixel_estimators.py) | 3-way sub-pixel tracker comparison (`phase_correlate` vs `upsampled_zncc` vs `ic_lucas_kanade`) |
| [`tools/ml_audit/train_fault_ranker.py`](tools/ml_audit/train_fault_ranker.py) | Leakage-free Exp 1/2/2B training & OOD calibration (`MAFAULDA` + `Brito V3`) |
| [`tools/ml_audit/experiment2c_qasim_cold_eval.py`](tools/ml_audit/experiment2c_qasim_cold_eval.py) | Cold 3rd-machine Qasim 2026 validation (`600/900/1200 RPM`, `9,504` fault windows) |
| [`tools/ml_audit/experiment3_optical_ml_audit.py`](tools/ml_audit/experiment3_optical_ml_audit.py) | Real optical video ML audit on Kang 500 FPS & `data/portable/` clips |
| [`notebooks/train_phasesight_ml.ipynb`](notebooks/train_phasesight_ml.ipynb) | Reproducible Google Colab Pro training notebook using `phasesight/ml/features.py` |
| [`docs/DEVPOST_SUBMISSION.md`](docs/DEVPOST_SUBMISSION.md) | Technical project summary, ablations, limits, and engineering challenges |

---

## License

MIT License — see [LICENSE](LICENSE).
