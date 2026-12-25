# PhaseSight -- Optical Vibration Metrology & Mechanical Fault Diagnostics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Local Execution: 100% CPU](https://img.shields.io/badge/Runtime-100%25%20Local%20CPU-38BDF8.svg)](phasesight/ml/inference.py)
[![Python 3.11+ | Next.js 16](https://img.shields.io/badge/Stack-Python%203.11%2B%20%7C%20Next.js%2016-10B981.svg)](pyproject.toml)

**Turn any suitable industrial, high-speed, RTSP, or handheld camera into a multi-point optical vibration analyzer.**

PhaseSight screens uninstrumented pumps, fans, blowers, motors, and support structures without line shutdowns, sensor mounting, or `USD 30k+` optical rigs.

- **100% Local CPU Execution:** No GPU or cloud inference required (`168 FPS` at `8` sensors / `107 FPS` at `16` sensors on 1080p H.264 on an 8 GB M1 laptop; `< 226 MiB` peak RAM in a `512 MiB` Docker container).
- **Hard Metrology Self-Rejection:** When out-of-plane parallax, rolling-shutter skew, camera shake, blur, or vibrating anchors violate optical physics, PhaseSight automatically strips spatial phase and locks AI fault labels rather than fabricating machine health.

[Quickstart](#quickstart) | [Workstation Tour](#workstation-tour) | [Industry Comparison](#how-phasesight-compares-to-industrial-systems) | [Benchmarks](#benchmarks) | [Architecture](#architecture) | [Datasets](#datasets)

<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/phasesight_demo.gif" alt="PhaseSight Workstation Walkthrough: Multi-Point Calibrated VibeField, 1D Steel Rotor Mode Shape, Transient Run-Up Campbell Spectrogram, and Disturbance Lab Hard AI Interlock" width="96%" />
</p>

---

## How PhaseSight Compares to Industrial Systems

PhaseSight is built as a **non-contact vibration screening and maintenance-verification tool** — complementing (not replacing) stud-mounted accelerometers and certified laboratory optical systems.

| System / Approach | Typical Cost | Usable Frequency Band | Typical Accuracy / Noise Floor | Setup & Access | Failure-Mode Honesty |
|---|---|---|---|---|---|
| **PhaseSight** (Portable Camera + Laptop CPU) | `USD 0` software (`USD 100–2k` camera) | Up to `min(0.42 × FPS, 0.443 / T_exp)` for visible, textured surfaces moving above the `~0.01–0.02 px` optical noise floor (`10.5 Hz` @ `25 FPS`, `210 Hz` @ `500 FPS`, `420 Hz` @ `1,000 FPS`; global shutter required for high-freq phase) | **`0.0008–0.001 px`** synthetic RMSE; **`0.03–0.05 Hz`** vs eddy probes; **`0.948–0.995` ODS MAC** | **Non-contact (`~1 s` AutoMesh)**; no shutdown or wiring | **Hard AI interlock:** strips `ODS`/`CROSS_PHASE` and locks ML on parallax, shake, blur, or rolling-shutter violations |
| **Wired Piezo / IEPE Accelerometer + DAQ** | `USD 500–2,000+` per channel | `0.5 Hz` to `10–20+ kHz` (catches high-freq bearing spalls & gear mesh) | Accredited (`±1–5%` ISO 16063 calibration); `ug` resolution | Requires stud/magnet mounting, cables, and safe access | Detects open/short circuit; cannot image hot, energized, or thin surfaces without mass loading |
| **Wireless MEMS Condition Sensors** | `USD 150–600` per node + subscription | `2 Hz` to `1–6 kHz` (sampled periodically) | `±5–10%` broadband RMS; single-point only (no mode shapes) | Adhesive/stud install on housing | Basic battery/clipping flags; no spatial phase across machine |
| **RDI Iris M (Commercial Motion Amplification)** | `USD 25k–50k+` hardware + license | Up to `~50–1,400+ Hz` (camera dependent) | Sub-mil (`~0.01–0.025 mm`) displacement screening; patented visualization | Non-contact tripod setup | Vendor-locked ecosystem; proprietary processing |
| **Polytec Scanning LDV / ZEISS ARAMIS Stereo DIC** | `USD 100k–250k+` | LDV: `DC–MHz`; Stereo DIC: up to high-speed camera Nyquist | Nanometer/um certified 3D full-field metrology (VDI/VDE 2626) | Lab tripod, stereo calibration, or reflective tape | Certified optical calibration bounds; cost-prohibitive for SME floor screening |

---

## Workstation Tour

PhaseSight runs in a Next.js 16 workstation backed by FastAPI (`backend/`) and deterministic Python engines (`phasesight/`). It supports **Obsidian Glass** (dark) and **Ceramic Alabaster** (daylight) themes plus a built-in 4-stage **Guided Demo** (`1 AutoMesh & VibeField`, `2 Transient Run-Up`, `3 Evidence Diagnosis`, `4 Break the Measurement`).

<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/01_inspect_dark_vibefield.png" alt="PhaseSight Inspect Workspace showing AutoMesh virtual sensors, smooth thin-plate-spline Convex-Hull VibeField, Modal Resonance Profile, and Layer 1 optical physics" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/01b_inspect_real_rotor.png" alt="PhaseSight Inspect Workspace on 500 FPS Kang high-speed steel rotor with automated 1D_DIRECTIONAL aperture gating and flush 1D shaft mode shape" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/04_runup_campbell_dark.png" alt="PhaseSight Run-Up Workspace showing multi-point STFT Campbell spectrogram with 1X/2X/3X order rays and 35.6 Hz critical-speed crossing" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/06_disturbance_lab_rejected.png" alt="PhaseSight Disturbance Lab injecting physical camera shake, roll, and blur on the Steel Rotor until Hard AI Interlock engages" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/05_live_monitor_mesh.png" alt="PhaseSight Live Multi-Sensor Monitor streaming real-time 500 FPS global-shutter rotor replay with live Welch ODS" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/02_inspect_light_alabaster.png" alt="PhaseSight Ceramic Alabaster light theme preserving high-contrast inspection for sunlit factory bays" width="49%" />
</p>

### Five Integrated Workspaces

| Workspace | What It Does | Key Engineering Controls |
|---|---|---|
| **Inspect** | Single-run & baseline-compared multi-point optical vibration analysis | Frame-0 `AutoMesh`, `4x Loupe` planar calibration + `/target` fiducial sheet, flush 1D spine & 2D Convex-Hull **VibeField**, interactive Raw-vs-Magnified wipe slider, Camera Preflight, **`Engineer \| Operator`** views ([Operator screenshot](reports/e2e_screenshots/ui_audit/10_inspect_operator_repair_mode.png)), **Physics Model (`Zero ML`)** vs **3-Gate AI Diagnostics**, counterfactual **Model Sensitivity**, **Next-Inspection Decision Engine**, and Before/After **Repair Verification** (`%` delta, $E_n$, complex `MAC`). |
| **Run-Up** | Non-stationary speed sweeps & critical-speed crossing detection | Multi-point Hann STFT Campbell spectrogram (`75%` overlap), `1X`/`2X`/`3X` order rays, tachometer-assisted and tachometer-free ridge tracking, clickable `(t, f)` localized transient ODS slice. |
| **Live** | Continuous multi-sensor streaming & live spectral screening | Circular ring buffers (`MeshRingBuffer`), incremental Welch CSD/ODS, parabolic sub-bin peak estimation with inline `Pin Hz`, paced replay, browser webcam (`ROLLING` shutter gate), and RTSP reconnect streams. |
| **Disturbance** | Controlled fault-injection stress lab proving honest self-rejection | Lossless `HFYU` injection of camera shake, roll, defocus blur, flicker, frame drops, and rolling-shutter skew + automated `VALID -> DEGRADED -> REJECTED` Operating Boundary Sweep curves. |
| **Assets** | Fleet history, baselines, and reproducible audit exports | Machine asset CRUD, `Median +/- MAD` & complex ODS `SpatialBaseline` storage, validity-filtered run history, one-click `Pre-Repair Ref` pinning, and SHA-256 checksummed `.zip` audit bundles (`manifest.json` + `displacements.csv`). |

---

## Camera Compatibility & Preflight

PhaseSight evaluates exact Nyquist (`0.42 × FPS`), exposure aperture (`0.443 / T_exp`), and inter-row rolling-shutter phase limits (`5 deg` ceiling) before analysis. Verified empirically on downsampled real 500 FPS Kang footage in [`CAMERA_COMPATIBILITY_ENVELOPE.md`](reports/v2_benchmark/CAMERA_COMPATIBILITY_ENVELOPE.md):

| Camera Class | FPS | Exp (us) | Usable `f_max` (Hz) | Max `1X` (RPM) | Max `2X` (RPM) | `1,000 RPM` (`16.7 Hz`) | `3,000 RPM` (`50.0 Hz`) |
|---|---:|---:|---:|---:|---:|---|---|
| **15 FPS CCTV / Security** | 15 | 10,000 | **6.30** | 378 | 189 | Aliased (`3.34 Hz`) | Aliased (`4.98 Hz`) |
| **25 FPS PAL CCTV / DSLR** | 25 | 10,000 | **10.50** | 630 | 315 | Aliased (`8.34 Hz`) | Aliased (`1.04 Hz`) |
| **30 FPS USB Webcam** | 30 | 8,000 | **12.60** | 756 | 378 | Aliased (`3.34 Hz`) | Aliased (`10.01 Hz`) |
| **60 FPS Global Webcam** | 60 | 2,000 | **25.20** | 1,512 | 756 | `1X` Locked (**`16.64 Hz`**, `0.05 Hz` err) | Aliased (`9.98 Hz`) |
| **120 FPS Industrial Global** | 120 | 1,000 | **50.40** | 3,024 | 1,512 | `1X + 2X` Valid (`16.54 / 33.33 Hz`) | `1X` Locked (**`49.96 Hz`**, `0.04 Hz` err) |
| **250 FPS Machine Vision** | 250 | 500 | **105.00** | 6,300 | 3,150 | `1X + 2X` Valid (`16.64 / 33.34 Hz`) | `1X + 2X` Valid (**`49.97 Hz`**, `0.03 Hz` err) |
| **500 FPS High-Speed Camera** | 500 | 500 | **210.00** | 12,600 | 6,300 | `1X + 2X` Valid (**`16.82 Hz`**, `0.13 Hz` err) | `1X + 2X` Valid (**`49.98 Hz`**, `0.02 Hz` err) |

**Key empirical gate behaviors on degraded footage:**
- **Heavy CCTV compression (`JPEG q=20 + mp4v`):** `1X` tracks within `0.03–0.07 Hz` (`ZNCC 0.986+`), while macroblock drift on quiet base fixtures trips `CONTAMINATED_ANCHOR` / `EXCESSIVE_CAMERA_SHAKE`.
- **Low-light shot noise (`0.18x` gain):** Valid frames drop to `0.4–0.8%` (`ZNCC 0.48–0.50`), cleanly triggering `REJECTED` (`TRACKING_CORRELATION_LOW`, `CROSS_PHASE STRIPPED`).
- **Rolling shutter (`25 us/row`, `100 px` Y-span):** Tracks `1X` (`0.02–0.05 Hz` err) while deterministically enforcing `ROLLING_SHUTTER_PHASE_GATED` and stripping `CROSS_PHASE` / `ODS`.

---

## Architecture

Core physics, metrology, storage, and diagnostics live strictly inside `phasesight/` (`48` files). FastAPI (`backend/`, `50` OpenAPI paths + `4` WebSockets) and Next.js 16 (`frontend/src/`) stay decoupled from numerical computation.

```mermaid
flowchart LR
  subgraph S1["1. Acquisition & Geometry"]
    Ingest["Video / Stream<br/>(MP4 · AVI · MRAW · RTSP · Webcam)"]
    AutoMesh["Frame-0 AutoMesh<br/>& Texture Tensor Gate"]
    Calib["Planar Homography H<br/>+ K/D + Local J_geom"]
    Ingest --> AutoMesh
    Ingest --> Calib
  end

  subgraph S2["2. Optical Metrology Engine"]
    Trackers["Fixed-Ref Trackers<br/>(B-Spline ICGN_2D · 1D_DIR)"]
    EgoMotion["Tiered Multi-Anchor<br/>Ego-Motion + Parallax Gate"]
    Metrology["JCGM Uncertainty &<br/>Hard Validity Gate"]
    Trackers --> EgoMotion --> Metrology
  end

  subgraph S3["3. Spectral & Modal Suite"]
    Stationary["Welch PSD · CSD<br/>ODS · MAC · FDD"]
    Transient["STFT Campbell &<br/>Convex-Hull VibeField"]
    Disturbance["Disturbance Lab<br/>(Boundary Sweeps)"]
  end

  subgraph S4["4. Dual-Layer Diagnostics"]
    DiagL1["Layer 1: Direct Physics<br/>(Zero ML)"]
    HardGate["Hard AI Interlock<br/>(Locks on REJECTED)"]
    DiagL2["Layer 2: Baseline-Relative<br/>ML Ranker + Next-Step Engine"]
    HardGate --> DiagL2
  end

  subgraph S5["5. Persistence & UI"]
    Persist["SQLite WAL · NPZ<br/>SHA-256 Audit ZIP"]
    Surface["CLI (11 Cmds) &<br/>FastAPI + Next.js UI"]
    Persist --> Surface
  end

  AutoMesh --> Trackers
  Calib --> Metrology
  Metrology --> Stationary
  Metrology --> Transient
  Metrology --> Disturbance
  Stationary --> DiagL1
  Stationary --> DiagL2
  Metrology --> HardGate
  DiagL1 --> Persist
  DiagL2 --> Persist
  Trackers -. Anchor Shifts Only .-> Magnifier["Quarantined Y-Laplacian<br/>Motion Magnifier (Visual Only)"]
```

### Core Mathematical Pillars
- **Pre-Qualified B-Spline DIC (`selector.py`, `dic.py`, `automesh.py`):** Scharr structure tensors route patches to `ICGN_2D`, normal-constrained `DIRECTIONAL_1D` (preventing aperture slip on smooth shafts), or `REJECTED`. Fixed-reference cubic B-spline `ICGN_2D` eliminates cumulative drift and integer LUT quantization.
- **Planar Jacobians & LOAO Ego-Motion (`calibration/`, `ego_motion/`):** Coordinate-only intrinsics `(K, D)` + general-position planar homographies (`<= 1.5 px` RMSE) yield exact local scaling $J_{\text{geom}}(u_0)$. Hierarchical ego-motion (`TIER1_TRANSLATION` -> 4-DOF Huber `TIER2_SIMILARITY` -> LOAO-validated 8-DOF `TIER3_HOMOGRAPHY`) isolates vibrating anchors (`CONTAMINATED_ANCHOR`) and gates off-plane parallax (`REJECTED_PARALLAX`).
- **Hermitian CSD, Transient Campbell & Convex-Hull VibeField (`modal/`):** Ensemble-mean Welch CSD preserves Hermitian positive definiteness and Bendat-Piersol phase uncertainty ($\ge 4$ effective segments required). Thin-plate-spline `VibeField` interpolates $(\text{Re}(z), \text{Im}(z))$ strictly inside the `Delaunay` `ConvexHull` (`NaN` outside; zero extrapolation).
- **JCGM Uncertainty Propagation (`metrology/`):** Propagates correlated Type B calibration/ego/parallax bounds and Type A PSD noise floors ($u_c^2 = \nabla g^T \Sigma \nabla g \to U_{95}$). Keeps uncertainty tagged `MODEL_ESTIMATED_UNVALIDATED` until `>= 30` independent empirical reference trials meet coverage gates (`PICP in [0.90, 0.98]`, `E_n <= 1.0 >= 90%`, `slope in [0.95, 1.05]`).

---

## Benchmarks

All numbers below come directly from reproducible scripts and committed reports in `reports/` (`339` pytest checks across `30` modules: `339/339` passing locally, `336` passing and `3` optional raw-dataset skips in GitHub CI, plus Playwright Chromium & WebKit audits).

### 1. Synthetic Metrology & Invariance Matrix
Reports: [`v1_vs_v2_audit.json`](reports/v2_benchmark/v1_vs_v2_audit.json), [`PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md`](reports/PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md) *(earlier v2-core baseline snapshot archived in [`PHASESIGHT_BASELINE_AUDIT.md`](reports/PHASESIGHT_BASELINE_AUDIT.md))*

| Benchmark Scenario | Baseline Comparator | PhaseSight Measured Result | Outcome |
|---|---|---|---|
| **Sub-Pixel Fourier Shift** (`u8 + sigma=0.5`, `0.10–0.50 px`) | DFT `phase_correlate` (`0.069–0.186 px`); `uZNCC` (`0.0030–0.0058 px`, `2.07 ms/f`) | **`ICGN_2D`: `0.00083–0.00101 px` RMSE**, THD `1.05–1.15%`, **`0.49 ms/f`** | `3x–7x` lower error; zero 1,000-frame drift |
| **25-Deg Tilted Plane Recovery** | Center scalar `mm_per_px` (`15.70%` max error) | **Homography + `J_geom(u0)`:** **`0.0117%`** max quadrant RMSE | `1,340x` error reduction |
| **0.3-Deg Camera Roll + Projective Shake** | 1-anchor subtraction (`0.7691 px` residual) | **`TIER3_HOMOGRAPHY`** (5 anchors): **`0.066 px` LOAO** vs `0.668 px` Tier 2 / `1.308 px` Tier 1 | 4 anchors stay on validated Tier 2; `>= 5` unlock Tier 3 |
| **Off-Plane Parallax Trap** (`UNKNOWN_DEPTH`, `d=0.35`) | Naive subtraction (`0.65x` distortion) | **`REJECTED_PARALLAX`** (`u_parallax = 0.0771 px`, ML locked) | Strips spatial & physical claims cleanly |
| **Rolling-Shutter Phase Skew** (`400 px` span, `20 us/row`) | Unflagged phase error | **`DEGRADED`** (`ROLLING_SHUTTER_PHASE_GATED`, `ODS` stripped) | Enforces `<= 5 deg` skew limit |
| **Async Logger Alignment** (`60 Hz` video vs `200 Hz` CSV) | `+0.12 s` clock offset | Lag `< 0.02 s`, freq err `<= 0.0045 Hz`, **`ODS MAC = 0.999996`**, **`PICP = 0.912`** | Verified end-to-end in [`validate_against_reference.py`](tools/benchmarks/validate_against_reference.py) |

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Sub-Pixel Tracking RMSE and Harmonic Distortion Elimination" width="90%" />
</p>

### 2. Real Physical Hardware Benchmarks (3 Independent Datasets)

| Hardware Benchmark | Camera & Reference Sensors | Key Measured Agreement | Honest Disclosures |
|---|---|---|---|
| **Kang et al. Steel Rotor** ([`v2_real_optical_results.json`](reports/v2_benchmark/v2_real_optical_results.json), [`TRANSIENT_RESONANCE_BENCHMARK.md`](reports/v2_benchmark/TRANSIENT_RESONANCE_BENCHMARK.md)) | 500 FPS Phantom AVI vs `1,000 Hz` eddy probes (`1,000–3,000 RPM` + `4s/6s` run-ups) | **`0.030–0.050 Hz`** mean `1X` error (`37.1 dB` SNR); 4-span **`ODS MAC = 0.9477`**; transient resonance **`35.66 / 35.39 Hz`** vs `35.16 Hz` probe (ridge corr **`0.998 / 0.994`**); velocity PSD cosine **`0.993–0.9996`** | `2,000 RPM` bedplate resonance (`33.3 Hz`) vibrates anchor `A1`, triggering honest `CONTAMINATED_ANCHOR` + `MEASUREMENT_REJECTED`. Unaligned `Unb2` tripod shifts (`~83 px`) safely reject empty-background boxes. |
| **LADISK 2D Printer Bed** ([`LADISK_PRINTER_BED_VALIDATION.md`](reports/v2_benchmark/LADISK_PRINTER_BED_VALIDATION.md)) | 1,000 FPS MRAW (2 views) vs PCB `288D01` accelerometer (`60–300 Hz` sweep) | **`0.086 px`** checkerboard RMSE; `25`-pt `ICGN_2D` **`100.0%` valid** (`ZNCC 0.9987`); driving-point FRF **`0.0 Hz`** peak error (`0.921–0.996` cosine, `\|r\| = 0.87–0.96`); stereo DLT **`0.0012 px`** epipolar residual; cross-view **`MAC = 0.810–0.883`** | Oblique monocular `J_geom` under-scales pure out-of-plane `dZ` by `0.58–0.66x`; retains `MODEL_ESTIMATED_UNVALIDATED` (`PICP = 0.765` on `N=34`). |
| **PoliTo CAMELOT 3-Storey Frame** ([`POLITO_CAMELOT_VALIDATION.md`](reports/v2_benchmark/POLITO_CAMELOT_VALIDATION.md)) | **25 FPS Canon EOS 1100D consumer DSLR** vs `12` PCB `200 Hz` accelerometers | Mode 1 frequency match **`<= 0.049 Hz`**; multi-floor **`ODS MAC = 0.987–0.995`**; bracing-change detection **`+0.879 Hz`** (`+30.0%` vs `+29.5%` acc) & **`+1.172 Hz`** (`+40.0%` vs `+39.3%` acc) with **`0.000 Hz` shift error**; `N=126` amplitude **`R^2 = 0.985`** | Scoped strictly to low-frequency structural screening (`<= 10.5 Hz` Nyquist); DSLR rolling shutter honestly flags `ROLLING_SHUTTER_UNQUANTIFIED` (`~12–15 deg` top-to-bottom skew). |

<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Optical vs 1000 Hz Eddy-Current Probe Spectral and Frequency Agreement" width="84%" />
</p>

### 3. Disturbance Boundaries, Cross-Rig ML Transfer & Optical-to-Probe Consistency

- **Disturbance Lab Boundaries ([`DISTURBANCE_LAB_BOUNDARIES.md`](reports/v2_benchmark/DISTURBANCE_LAB_BOUNDARIES.md)):**
  - `blur_sigma_px`: `VALID` `0.0–1.0 px` (`RMSE <= 0.038 px`) -> flips **`REJECTED`** at `>= 2.0 px` (`ML = MEASUREMENT_REJECTED`).
  - `camera_shake_px`: coplanar remains `VALID` through `1.0 px` (`RMSE <= 0.0048 px`); `UNKNOWN_DEPTH` flips **`REJECTED`** at `>= 0.50 px` (`PARALLAX_EXCEEDS_SNR`).
  - Portable clips (`60 FPS`): `camera_only.mp4` self-rejects in `< 0.3 ms`; `changed.mp4` (`Δ2X = +15.65 dB`) ranks **`misalignment (63.3%)`** in `4.82 ms`.
- **Contact-Accelerometer ML Transfer ([`EXPERIMENT2C_QASIM_REPORT.md`](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md), `models/model_card.json`):**
  - *Scoped strictly to contact accelerometer training/evaluation.* Baseline-relative `SoftVotingEnsemble` (`ΔOrder`) reaches **`0.813` Macro-F1** on `MAFAULDA`, **`0.999` Macro-F1** zero-shot `MAFAULDA -> Brito et al.` (`0.336` without baseline normalization), and **`0.963–0.987` Macro-F1** (`1.000` run-level F1 across `TIER_2X/3X/4X`) across `9,504` windows on cold `Qasim & Almubarak (2026)` (with `30.3–47.2%` OOD rejection on unseen bearing faults).
- **Kang Optical-to-Eddy-Probe Consistency Audit ([`OPTICAL_REFERENCE_AUDIT.md`](reports/ml_audit/OPTICAL_REFERENCE_AUDIT.md)):**
  - Runs 500 FPS camera displacement PSDs (converted via $S_v(f) = (2\pi f)^2 S_x(f)$) and `1,000 Hz` eddy probes side by side through the exact same frozen ensemble (`N = 18` grouped pairs):
  - **`1X` Frequency Parity:** `0.013 Hz` mean (`0.048 Hz` max).
  - **Velocity-PSD Parity:** `0.892 dB` `Δ1X` MAE (`r = 0.5963`) across `15` unclipped, co-phased pairs (`1.413 dB` across all `17` finite pairs including a rail-clipped probe and supercritical nodal flip); `1.309 dB` `Δ2X` MAE at `1,000 RPM`.
  - **Mechanism & Gate Parity:** Ranked Top-1 agrees **`3/3` (`VALID`) / `7/7` (all spectral-bypass pairs)**; status + decision agrees **`6/12` (`VALID`) / `10/18` (all)**. Because Kang has no healthy zero-unbalance baseline (`Unb1` is already unbalanced), modest `+0.5–2.8 dB` shifts map both probe and camera into the same frozen `misalignment` region until `3000rpm-Unb3` (`+4.3–4.4 dB`) shifts to `unbalance (71%)` — proving both cross-modal parity and why PhaseSight requires a true healthy baseline.
- **M1 CPU & `512 MB` Docker Runtime Profile ([`m1_hardware_profile.json`](reports/v2_benchmark/m1_hardware_profile.json), [`PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md`](reports/PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md)):**
  - `31x31` `ICGN_2D` sustains **`775 FPS`** (`M=4`), **`383 FPS`** (`M=8`), **`191 FPS`** (`M=16`) in memory, and **`229 FPS`** (`M=4`, `173.8 MB` RSS) end-to-end on 1080p H.264.
  - Inside `Dockerfile.render` hard-capped at `--memory=512m --memory-swap=512m`, an 8-stage stress workload (including true `3840x2160` 4K upload, `90 deg` rotated `.mov`, and compressed MP4) peaked at **`225.9 MiB / 512 MiB (44.1%)`** with `OOMKilled=false`.

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation" width="49%" />
  <img src="reports/figures/fig4_optical_vs_eddy_ml_consistency.png" alt="Kang Optical Camera vs 1000 Hz Eddy Probe Velocity-PSD and Delta-1X Consistency" width="49%" />
</p>

---

## Honest Limitations & Boundaries

- **Camera Nyquist Ceiling:** Standard `15–60 FPS` cameras cannot observe high-frequency bearing spalling or gear-mesh impacts (`> 1 kHz`). High-frequency fault confirmation requires high-speed cameras or stud-mounted IEPE accelerometers.
- **Monocular Out-of-Plane Geometry:** Planar homography `J_geom(u0)` assumes in-plane (`z = 0`) motion; oblique monocular views under-scale pure out-of-plane `dZ` flexure (`0.58–0.66x` verified on LADISK) without stereo triangulation.
- **No Accredited Standard Claim:** PhaseSight does not claim ISO 20816, ISO 13373, or accredited GUM calibration. Uncertainty stays tagged `MODEL_ESTIMATED_UNVALIDATED` until `>= 30` co-planar hardware trials pass empirical coverage criteria.
- **ML Mechanism Scope:** Bundled Layer 2 ML is a baseline-relative prior transferred from contact accelerometers covering only `unbalance`, `misalignment`, and `looseness` (*optical vibration screening only — confirm candidate findings physically*).

---

## Datasets

External datasets are excluded from Git (`.gitignore`) and must be downloaded from their official sources under their respective licenses; synthetic/portable fixtures are bundled in Git.

| Dataset | Modality & Contents | Source / DOI | License | Bundled? | Reproduction Command |
|---|---|---|---|---|---|
| **Portable Fixtures** (`data/portable/`) | 3 synthetic 60 FPS MP4 clips (`baseline`, `changed`, `camera_only`) | [`data/portable/README.md`](data/portable/README.md) | MIT ([LICENSE](LICENSE)) | **Yes** | `.venv/bin/python -m phasesight.cli validate --test all` |
| **Kang et al. (2025)** | 15 Phantom 500 FPS AVIs (`1–3k RPM` + `4s/6s` sweeps) + `1,000 Hz` eddy probes | [`10.17632/47y7rwc2yg.1`](https://doi.org/10.17632/47y7rwc2yg.1) | Original paper citation | No (`data/rotor_dataset/`) | `.venv/bin/python tools/benchmarks/benchmark_v2_real_optical.py` |
| **LADISK Printer-Bed** (2026) | `29`-view checkerboard, ArUco plane, 2-view `1,000 FPS` MRAW + PCB `acc` | Zenodo [`21476609`](https://zenodo.org/records/21476609) | `CC-BY-4.0` | No (`data/ladisk_printer_bed/`) | `.venv/bin/python tools/benchmarks/validate_ladisk_printer_bed.py` |
| **PoliTo CAMELOT** (2025) | 3-storey frame `200 Hz` PCB `acc` + 25 FPS Canon `.MOV` | Zenodo [`10412857`](https://zenodo.org/records/10412857) | `CC-BY-4.0` | No (`data/polito_camelot/`) | `.venv/bin/python tools/benchmarks/validate_polito_camelot.py --dataset-dir data/polito_camelot/FOLDERS` |
| **Qasim & Almubarak** (2026) | `3,545` 4-ch `25.6 kHz` `.mat` vibration samples (`600–1200 RPM`) | Mendeley [`y8mv28hjwb`](https://data.mendeley.com/datasets/y8mv28hjwb) | `CC-BY-4.0` | No (`data/qasim_2026/`) | `.venv/bin/python tools/ml_audit/experiment2c_qasim_cold_eval.py` |
| **MAFAULDA** & **Brito et al.** | `50 kHz` / `25 kHz` machinery fault accelerometer databases | COPPE/UFRJ & Mendeley [`zx8pfhdtnb`](https://data.mendeley.com/datasets/zx8pfhdtnb) | Public academic datasets | No | `.venv/bin/python tools/ml_audit/train_fault_ranker.py` |

---

## Quickstart

### 1. Local Setup (`Python >= 3.11`, `Node >= 20`)
```bash
git clone https://github.com/Kartikey-97/PhaseSight.git
cd PhaseSight

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,backend]"

cd frontend && npm ci && cd ..
./scripts/dev.sh
```
- **Workstation UI:** `http://localhost:3000` (printable planar fiducial target at `/target`)
- **FastAPI OpenAPI Docs:** `http://localhost:8000/docs`
- **Docker Compose:** `docker compose up --build`
- *Low-memory hosted deployment (`PHASESIGHT_HOSTED_DEMO=true`, `< 512 MB` RAM): [`HOSTED_DEMO_DEPLOY.md`](docs/HOSTED_DEMO_DEPLOY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).*

### 2. Headless CLI (`phasesight.cli`)
Subcommands: `validate`, `generate-synthetic`, `inspect`, `compare`, `ui`, `build-baseline`, `assess`, `db-info`, `asset {create, list, show}`, `capture`, `inspect-mesh`.

```bash
# Multi-Point Mesh + Calibration + SHA-256 Audit Bundle
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect-mesh data/portable/changed.mp4 \
  --mesh-config path/to/sensors.json --calibration path/to/calibration.json \
  --rpm 510 --ods-freq 8.5 17.0 --export-bundle output/audit_bundle.zip --out output/mesh_report.json

# Deterministic Synthetic Invariance Matrix (T1-T6)
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli validate --test all
```

### 3. Repository Map & Verification

| Directory | Contents |
|---|---|
| **`phasesight/`** | Core library: `calibration/`, `diagnostics/`, `ego_motion/`, `metrology/` (incl. `disturbance_lab.py`), `ml/`, `modal/` (`csd.py`, `ods.py`, `fdd.py`, `transient.py`, `vibefield.py`), `monitoring/`, `virtual_sensors/` (`automesh.py`, `dic.py`), `analysis.py`, `capture.py`, `cli.py`, `magnifier.py`, `storage.py`, `tracker.py`, `video.py` |
| **`backend/`** | FastAPI server (`50` OpenAPI paths / `55` ops + `4` WebSockets) |
| **`frontend/src/`** | Next.js 16 + React 19 + Tailwind CSS 4 UI (`Inspect`, `Run-up`, `Live`, `Disturbance`, `Assets`) |
| **`tests/`, `reports/`, `tools/`** | `339` pytest tests across `30` modules (`339/339` local; `336` passed, `3` raw-dataset skips in CI); benchmark runners (`tools/benchmarks/`, `tools/ml_audit/`); Playwright UI audit (`scripts/capture_ui_audit.py`) |

```bash
MPLCONFIGDIR=/tmp .venv/bin/pytest -v
cd frontend && ./node_modules/.bin/tsc --noEmit && npm run build && cd ..
MPLCONFIGDIR=/tmp .venv/bin/python scripts/capture_ui_audit.py
```

---

## License

MIT License -- see [LICENSE](LICENSE).
