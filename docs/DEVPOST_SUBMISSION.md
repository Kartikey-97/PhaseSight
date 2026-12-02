# PhaseSight — SLAY HACKS 2026 Devpost Submission Kit

## Project Overview

- **Project Name:** PhaseSight
- **Tagline:** Sub-pixel optical vibration monitoring and abstain-first local AI fault screening from ordinary cameras—with zero cloud APIs or contact sensors.
- **Repository:** `https://github.com/Kartikey-97/PhaseSight` (branch `feat/ml-diagnostics`)

---

## 1. Inspiration & Problem Statement

Unplanned downtime in pumps, motors, fans, and rotating shafts is routinely missed on equipment where mounting contact piezoelectric accelerometers is unsafe, impractical, or too costly (spinning guards, hot casings, sub-10 Hz low-speed rotors). Conversely, off-the-shelf computer-vision scripts fail in real industrial triage for two hidden reasons:

1. **8-Bit Optical Harmonic Hallucination:** Standard `cv2.phaseCorrelate` amplifies 8-bit camera quantization noise into fake `2X` and `3X` harmonics (`10%–23%` distortion), mimicking shaft misalignment on healthy machines.
2. **Domain Shift Between Machines:** A classifier trained on standalone order ratios from one rotor rig breaks completely on another rig whose housing resonance, lens distance, or sensor gain scales vibration amplitudes differently.

PhaseSight turns a webcam, recorded smartphone video, RTSP stream, or high-speed camera into a **physically grounded, abstain-first optical vibration workstation** running 100% locally on CPU.

---

## 2. What It Does

1. **Non-Contact Motion Extraction (`upsampled_zncc` + Stationary Anchor Subtraction):** Extracts sub-pixel X/Y translation trajectories from user-selected target and rigid background anchor ROIs ($\Delta d(t) = d_{\text{target}}(t) - d_{\text{anchor}}(t)$), rejecting bulk camera shake, lighting flicker, and low-texture targets before spectra are computed.
2. **Rolling & Batch Spectral Engine:** Computes container/wall-clock-audited Welch PSDs with quadratic `1X–4X` frequency refinement, Nyquist feasibility bounds (`0.45 × FPS`), optional 2-point co-planar `mm`/`mm/s` calibration, and light-theme printable PDF inspection reports.
3. **Abstain-First Local AI Mechanism Screening:** Evaluates baseline-relative order changes (`Δ1X`, `Δ2X`, `Δ3X`, `Δ4X`, `ΔHalf-Orders`, `ΔSub`, `ΔBroadband`) through hard observability pre-gates and a `5096.51 KB` local `SoftVotingEnsemble` (`RBF-SVM` + `ShallowLightGBM`) ranker (`4.6–8.5 ms` steady-state CPU latency) with **6 honest output verdicts**:
   - `MEASUREMENT_REJECTED` (coupled anchor motion or low signal)
   - `OUTSIDE_ENVELOPE` (`< 2.3 × f1` bandwidth, missing RPM, `< 6 dB` 1X prominence, or unlinked baseline)
   - `WITHIN_BASELINE` (normal baseline suppresses fault guessing)
   - `UNKNOWN_FAULT_PATTERN` (broadband/non-synchronous energy outside 1X–4X shaft manifold—e.g., bearing faults)
   - `MECHANISM_UNCERTAIN` (low confidence/margin, no positive order elevation, or unconfirmed 2X misalignment)
   - `CANDIDATE_MECHANISMS` (evidence-bounded ranking over `unbalance`, `misalignment`, and `looseness`)

---

## 3. AI Implementation & Verified Quantitative Ablations

All metrics below are directly measured on real open-access vibration benchmarks (`models/model_card.json`) and real 500 FPS camera + 1,000 Hz eddy-current probe data (`reports/ml_audit/estimator_benchmark.json`, `reports/ml_audit/experiment0_report.json`, `reports/ml_audit/experiment3_optical_ml.json`):

| Experiment / Benchmark | Baseline Method | PhaseSight Upgrade | Verified Result |
|---|---|---|---|
| **Exp 0A: 8-Bit Noisy Pixel Locking** (`uint8 + σ=0.5`, `64x64` & `128x128`) | `cv2.phaseCorrelate` (`16/30` pass, up to `21.2%` fake 2X) | `upsampled_zncc` (Guizar-Sicairos `k=100`) | **`30/30` pass**, `<= 1.23%` fake 2X, **`23.6x–41.5x` lower RMSE** (`0.0029`–`0.0045 px`) |
| **Exp 0B/0C: Kang 500 FPS Camera vs. 1,000 Hz Eddy-Current Probe** | `phase_correlate` (`0.637` mean cos @ 3000 RPM; `0.342` on `Unb3 Target_C`) | `upsampled_zncc` | **`0.993`** (1000 RPM), **`1.000`** (2000 RPM), **`0.859`** (3000 RPM; `Unb3 Target_C: 0.342 -> 0.998`) |
| **Exp 1A/1B: MAFAULDA Speed & Severity Holdout (`TIER_2X`)** | `Standalone Ensemble`: `0.764` / `0.773` · `PhysicsRule`: `0.676` | `Baseline-Relative ΔOrder SoftVotingEnsemble` | **`0.813`** (Speed) / **`0.812`** (Severity) Macro-F1 |
| **Exp 1C: Brito V3 Strict Physical-Rig LOOCV (`n=5` rigs/class, `TIER_3X`)** | `PhysicsRule`: `0.556` Inst-F1 (`0.618` ch F1) | `Baseline-Relative ΔOrder SoftVotingEnsemble` | **`1.000` Installation Macro-F1** (`0.855` channel Macro-F1) |
| **Exp 2A: Zero-Shot Cross-Rig Transfer (`MAFAULDA -> Brito`, `TIER_2X`)** | `Standalone Ensemble`: `0.336` Macro-F1 | `Baseline-Relative ΔOrder SoftVotingEnsemble` | **`0.999` Macro-F1** (`+0.663` jump zero-shot; `Brito -> MAFAULDA: 0.774` Ensemble / `0.776` LGBM) |
| **Exp 2B: OOD & ID Retention (`TIER_2X/3X/4X`)** | Always-emit classifier | Clipped `RobustScaler` + `kNN` + margin gate | **`99.6%` ID retention** (`100.0%` retained acc @ 2X); **`30.3% -> 38.6% -> 47.2%`** bearing OOD (`3.3%` looseness @ 2X) |
| **Exp 2C: Cold 3rd Machine (`Qasim 2026`, `n=9,504`)** | `Standalone Ratio Rule`: `0.630` · `PhysicsRule`: `0.956` | **Frozen** `SoftVotingEnsemble` (`0` tuning) | **`0.963` (`TIER_2X`) / `0.983` (`3X`) / `0.987` (`4X`) Macro-F1**; **`1.000` run-level F1** across `600/900/1200 RPM` |
| **Exp 3A: Real Optical Video Audit** (Kang 500 FPS + Portable MP4) | Un-gated forced prediction emitted `misalignment` on negative shifts | Pre-gates + positive-elevation + 2X check | **`9/9` `CONTAMINATED` rejected**, `portable/changed.mp4 -> misalignment (63.3%, 4.82 ms)`, `3000rpm-Unb3 Target_C -> unbalance (62.4%)` |

---

## 4. Responsible AI & Explicitly Disclosed Known Limits

- **No Silent Bearing-Fault Claims:** Rolling-element bearing raceway/ball spalling typically excites high-frequency resonances (`> 1 kHz`) beyond ordinary camera Nyquist (`0.45 × FPS`), so bearing faults are intentionally excluded from training classes and routed to `UNKNOWN_FAULT_PATTERN` when broadband/non-synchronous energy rises.
- **Bounded Bandwidth Honesty (`TIER_2X/3X/4X`):** Under `TIER_2X` (`2.3X <= f_usable < 3.3X`), structural looseness is withheld because `3X` and higher harmonics cannot be observed; only `TIER_3X` and `TIER_4X` rank `looseness` (and Exp 2B transparently discloses in the UI Model Card how kNN OOD bearing rejection scales across bandwidth tiers: `30.3%` at `TIER_2X` -> `38.6%` at `TIER_3X` -> `47.2%` at `TIER_4X`, with `3.3%` looseness OOD at `TIER_2X`).
- **Experimental Cross-Domain Scope:** Training datasets (`MAFAULDA` and `Brito V3`) are accelerometers converted to Velocity PSD (`n=5` Brito installations per fault class); camera displacement screening reports hypotheses—not certified ISO 20816-3 acceptance tests.

---

## 5. How We Built It

- **Scientific Core (`phasesight/`):** Pure Python + NumPy + SciPy + OpenCV (`Guizar-Sicairos upsampled ZNCC`, Welch PSD, median/MAD z-score baselining, `phasesight/ml/features.py` & `inference.py`, SQLite + compressed `.npz` storage, 10-subcommand CLI).
- **Training Pipeline (`tools/ml_audit/train_fault_ranker.py`, Google Colab Pro):** Deterministic shared feature extractor ingested full `MAFAULDA` (`50 kHz`) and `Brito V3` (`25 kHz` Mendeley `.npy` zip archives), exporting compressed `.joblib` + `model_card.json` under `models/`.
- **Workstation & Mode-Shape Visualization (`phasesight/magnifier.py`, `backend/`, `frontend/`):** FastAPI REST + binary `<dIHHHHI` WebSocket server and Next.js 16 + Tailwind CSS Spectral Observatory UI with **1-Click Guided Screening Demos**, **Executive Verdict Hero Cards**, real-time HTML5 oscilloscope, SVG Welch spectrum, **2D `ΔX`/`ΔY` Rotor Orbit (`OrbitPlot`)**, strictly **quarantined AI-Guided Motion Magnification** (anchor-stabilized Laplacian-pyramid WebP loops), Model Card modal, printable light-theme reports, and optional local Ollama triage Q&A.
- **DevOps & Verification:** Docker Compose (`Dockerfile.backend` + `Dockerfile.frontend`), Render Free (`Dockerfile.render`, `render.yaml`, `419.7 MB` peak RSS) + Hugging Face Spaces + Vercel hosted demo pack (`docs/HOSTED_DEMO_DEPLOY.md`), GitHub Actions CI (Python 3.12 & 3.13 + Node 20), and `171` automated `pytest` tests across 13 modules.

---

## Project Provenance & SLAY HACKS 2026 Development Timeline

PhaseSight originated as a deterministic optical displacement & Welch PSD screening toolkit for an earlier engineering round (Nov 2026). For **SLAY HACKS 2026 (Nov 29 – Dec 2, 2026)**, we built the entire AI diagnostics & visual mode-shape layer from the ground up:
1. **Optical Physics Hardening (Exp 0A–0C):** Diagnosed 8-bit `cv2.phaseCorrelate` spurious `2X/3X` pixel-locking harmonics and replaced it with Guizar-Sicairos `upsampled_zncc`.
2. **Transfer-Invariant ΔOrder ML (`phasesight/ml/`, Colab Pro + Cold Exp 2C):** Trained joint-tier `SoftVotingEnsemble` (`RBF-SVM` + `ShallowLightGBM`) across `MAFAULDA` + `Brito V3` (`0.999` cross-rig Macro-F1) and validated cold on `Qasim 2026` (`0.963` `TIER_2X` / `0.987` `TIER_4X` Macro-F1, `1.000` run-level F1, zero tuning).
3. **Executive SaaS Workstation & Mode-Shape Visualizer:** Built `phasesight/magnifier.py`, 1-Click Guided Demos, clean Zinc/Sky executive SaaS UI (`Inter` + `JetBrains Mono`), 2D rotor orbit plotting, and Render Free + Vercel hosting (`171` `pytest` tests + Chromium E2E).

---

## 6. Challenges We Ran Into (and Fixed Empirically)

1. **Discovering the 8-Bit `cv2.phaseCorrelate` Harmonic Bug Before Training:** Running a synthetic pre-flight audit (`Experiment 0A`) revealed that `cv2.phaseCorrelate` passed `10/10` in ideal `float32` tests but failed `8/10` in realistic `uint8 + σ=0.5` video—injecting up to `21.2%–23.4%` spurious `2X` harmonics at `0.10 px` and tanking real `3000 RPM` Kang camera-vs-sensor correlation to `0.342`. Benchmarking 3 estimators led us to adopt Guizar-Sicairos `upsampled_zncc`, fixing both Exp 0A (`30/30` pass) and `Unb3 Target_C` (`0.342 -> 0.998`).
2. **Preventing OOD Over-Rejection & Negative-Delta Extrapolation:** Severe fault tones (`+15 dB` `Δ1X`) initially triggered naive k-NN OOD distance rejection until we clipped synchronous order columns at `[p01, p99]` during distance checks—lifting `TIER_2X` in-distribution retention to `99.6%` (`SoftVotingEnsemble`, `100.0%` retained acc) while still catching bearing broadband anomalies. Real optical testing in Experiment 3A then exposed negative-delta `1000rpm Target_C` and quiescent-2X `3000rpm-Unb3 Target_C` predictions, which we fixed cleanly with positive-elevation (`no_positive_order_elevation`), `unconfirmed_2x_misalignment`, and calibrated `svm_manifold_consensus` tiebreaking.
3. **Fixing Brito V3 Real `.npy` Format Mismatch in Colab:** Real Colab execution uncovered that Mendeley Brito V3 ships `(25000, 4)` `.npy` files inside `Test 01..Test 20` zips rather than `.csv`/`.mat`, which we resolved with direct in-memory zip-stream `.npy` ingestion and canonical fold remapping.

---

## 7. What's Next

- Field validation pairing smartphone/machine-vision high-FPS video with a laser vibrometer on an active industrial pump train across deliberate imbalance, misalignment, and foundation looseness trials.
