# PhaseSight -- Optical Vibration Metrology & Mechanical Fault Diagnostics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Local Execution: 100% CPU](https://img.shields.io/badge/Runtime-100%25%20Local%20CPU-38BDF8.svg)](phasesight/ml/inference.py)
[![Python 3.11+ | Next.js 16](https://img.shields.io/badge/Stack-Python%203.11%2B%20%7C%20Next.js%2016-10B981.svg)](pyproject.toml)

PhaseSight lets maintenance teams and vibration consultants inspect uninstrumented pumps, fans, blowers, and motors using ordinary industrial, high-speed, RTSP, or handheld camera video without line shutdowns or `USD 30k+` commercial optical rigs. Runs locally on CPU with no GPU or cloud inference required (up to `168 FPS` at `8` sensors / `107 FPS` at `16` sensors on 1080p H.264 decode on an 8 GB M1 laptop). Whenever out-of-plane depth parallax, rolling-shutter scanline skew, lighting drop, or vibrating camera mounts violate optical physics, PhaseSight automatically gates or refuses spatial phase and AI fault labels rather than fabricating machine health.

[Quickstart](#quickstart) | [Live Demo](#live-demo) | [Benchmarks](#benchmarks) | [Architecture](#architecture) | [Datasets](#datasets)

<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/phasesight_demo.gif" alt="PhaseSight Workstation Walkthrough: Multi-Point Calibrated VibeField, 1D Steel Rotor Mode Shape, Transient Run-Up Campbell Spectrogram, and Disturbance Lab Hard AI Interlock" width="96%" />
</p>

## Why This Matters

| Inspection Approach | Hardware Footprint & Cost | Physical & Spatial Measurement | Failure-Mode Honesty |
|---|---|---|---|
| **PhaseSight (One Portable Camera)** | Runs on laptop CPU (`USD 0` software license) over `MP4`/`AVI`/`MRAW`/Webcam/RTSP | Multi-point `ICGN_2D` + `1D_DIRECTIONAL` DIC, planar `J_geom(u0)`, Welch ODS, STFT Campbell & Convex-Hull VibeField | **Hard mathematical self-rejection:** strips `CROSS_PHASE`/`ODS` & locks AI (`MEASUREMENT_REJECTED`) under parallax, shake, blur, or rolling-shutter violations |
| **Permanent Per-Point Wired DAQ** | Multi-channel IEPE sensors + shielded cabling + 24-bit DAQ (`USD 500–2,000+` per channel) | Continuous high-frequency (`0.5 Hz–20+ kHz`) local contact acceleration along stud axis | Detects sensor open/short bias; requires shutdown access, rigid mounting, and cannot image thin/hot/energized surfaces |
| **Commercial Optical Rigs** (e.g., RDI Iris M, ZEISS ARAMIS) | Dedicated USB3 / dual-stereo camera + proprietary license (`USD 25k–200k+`) | Patented motion amplification or VDI/VDE-certified 3D full-field stereo strain | Proprietary workflows (`ARAMIS` enforces stereo calibration bounds); locked to vendor hardware |

---

## Live Demo

PhaseSight unifies single-ROI screening and multi-sensor sparse mesh metrology in a zero-math Next.js 16 workstation backed by FastAPI (`backend/`) and deterministic Python engines (`phasesight/`). Users can switch seamlessly between **Spatial Obsidian** (default dark instrument UI) and **Spatial Alabaster** (high-contrast daylight UI with calibrated viewfinder modes), or step through the built-in 4-stage **Guided Demo** ribbon (`1 AutoMesh & VibeField`, `2 Transient Run-Up`, `3 Evidence Diagnosis`, `4 Break the Measurement`).

<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/01_inspect_dark_vibefield.png" alt="PhaseSight Inspect Workspace showing AutoMesh virtual sensors, smooth thin-plate-spline Convex-Hull VibeField with iso-contours and deformed lattice wireframe, Harmonic Fingerprint, and Layer 1 optical physics" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/01b_inspect_real_rotor.png" alt="PhaseSight Inspect Workspace on 500 FPS Kang high-speed steel rotor with automated 1D_DIRECTIONAL aperture gating and 1D shaft mode-shape ribbon" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/04_runup_campbell_dark.png" alt="PhaseSight Run-Up Workspace showing multi-point STFT Campbell spectrogram with 1X/2X/3X order rays and 35.6 Hz critical-speed crossing synchronized to a localized VibeField slice" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/06_disturbance_lab_rejected.png" alt="PhaseSight Disturbance Lab injecting physical shake, defocus, and rolling-shutter skew until metrology gates engage REJECTED and Hard AI Interlock" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/05_live_monitor_mesh.png" alt="PhaseSight Live Multi-Sensor Monitor streaming real-time 500 FPS global-shutter rotor replay with circular ring buffer and live Welch ODS" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/02_inspect_light_alabaster.png" alt="PhaseSight Spatial Alabaster light theme preserving high-contrast inspection for sunlit factory bays" width="49%" />
</p>

### Core Workstation Modes
- **Inspect (`InspectWorkspace`):** Frame-0 integral-image `AutoMesh` placement (`21/31/45 px` CRLB selection, burst ZNCC check, mandatory static-anchor depth confirmation), interactive `4x Loupe` planar homography calibration modal + printable `/target` fiducial sheet, smooth thin-plate-spline `RBFInterpolator` Convex-Hull **VibeField** (`Phase`, `Amplitude`, `Δ Baseline`) with marching-squares iso-contours and animated deformed lattice wireframe (`6/9 coherent in hull` with dashed markers for coherence-excluded nodes, and `1D Spine` ribbon when sensors form a line), single-line **Camera Compatibility Preflight** (`Usable Band`, `Max 1X RPM`, `Max 2X RPM` + amber exceedance alert), Harmonic Fingerprint, quarantined 3-level Laplacian WebP Motion Magnifier (`<= 0.43 * FPS`), a sliding **`Engineer | Operator`** view switch (`Operator` shows a plain-language 3-step maintenance brief, `Where the Machine Is Moving Most` relative hotspots, and `Locate` focus in [`10_inspect_operator_repair_mode.png`](reports/e2e_screenshots/ui_audit/10_inspect_operator_repair_mode.png)), explicit **`Measurement Withheld`** interlock cards with highlighted `Vibrating Anchor` evidence when physics gates fail, **Before/After Repair Verification** (`%` peak delta, $U_{95}$ / $E_n$ statistical significance check, matched complex `MAC`, $\Delta 1X / \Delta 2X$ dB), and strict separation between **Physics Model (`Physics ZERO ML`)** and **AI Diagnostics**: a 3-Gate Responsible AI strip (`1. Physics -> 2. OOD & Band -> 3. Ensemble`), exact counterfactual baseline-zero **Model Sensitivity** (`Δ vs Base` + `Sensitivity pts`), explicit `Why ranked` / `Boundary` disclosures, and a deterministic **Next-Inspection Decision Engine** (`next_inspection_plan`) showing concrete remediation steps and what each step unlocks (`Save Baseline`, `Open Calibrate`, `Open Settings`).
- **Run-Up (`RunupWorkspace`):** Synchronized multi-point complex Hann STFT spectrograms (`75%` overlap, parabolic peak ridge refinement) with `TACHOMETER_ASSISTED` (`STFT_RPM_SLICED_ORDER_TRACKING`) and `TACHOMETER_LESS_RIDGE_ESTIMATE` Campbell modes, direct `1X`/`2X`/`3X` order rays, estimated RPM crosshair readout, and critical speed annotation (`Critical ~35.6 Hz`); clicking any `(t, f)` cursor slices coherent multi-frame transient ODS onto the localized VibeField preview.
- **Live (`LiveWorkspace`):** Single-row streaming workstation backed by real-time circular ring buffers (`MeshRingBuffer`, `M <= 8` live channels; `M = 4–64+` streaming batch), incremental Welch CSD/ODS, parabolic sub-bin live FFT peak estimation with inline frequency pinning (`Pin Hz`), paced replay (`GLOBAL` shutter default for high-speed/synthetic benchmarks), browser `getUserMedia` webcam (`ROLLING` shutter default enforcing cross-phase skew ceilings), and RTSP reconnect streams.
- **Disturbance (`DisturbanceWorkspace`):** In-pipeline physical camera shake, in-plane roll, defocus blur, illumination flicker, frame drops, and scanline rolling-shutter skew synthesized via lossless `HFYU` transport with 1-axis Operating Boundary Curves proving `VALID -> DEGRADED -> REJECTED` self-rejection.
- **Assets (`AssetsWorkspace`):** Machine asset CRUD, `Median +/- MAD` statistical baselines, persisted `SpatialBaseline` complex ODS records (`MAC` + L2 amplitude ratio), validity-filtered run histories with one-click `Pre-Repair Ref` pinning (`Compare as Pre-Repair Reference`), and SHA-256 checksummed `.zip` audit bundles (`manifest.json` + `displacements.csv`).

---

## Camera Compatibility & Preflight

Before running analysis, PhaseSight's `FrequencyEnvelope` (`phasesight/capture.py`) and Inspect preflight pill evaluate exact camera Nyquist (`0.42 * FPS`), exposure aperture (`0.443 / T_exp`), and inter-row rolling-shutter cross-phase limits (`5 deg` ceiling). Evaluated empirically across downsampled real 500 FPS Kang footage in [`CAMERA_COMPATIBILITY_ENVELOPE.md`](reports/v2_benchmark/CAMERA_COMPATIBILITY_ENVELOPE.md):

| Camera Class | FPS | Exp (us) | Usable `f_max` (Hz) | Max `1X` (RPM) | Max `2X` (RPM) | `1,000 RPM` (`16.7 Hz`) Observed | `3,000 RPM` (`50.0 Hz`) Observed |
|---|---:|---:|---:|---:|---:|---|---|
| **15 FPS CCTV / Security** | 15 | 10,000 | **6.30** | 378 | 189 | Aliased (`3.34 Hz`) | Aliased (`4.98 Hz`) |
| **25 FPS PAL CCTV / Webcam** | 25 | 10,000 | **10.50** | 630 | 315 | Aliased (`8.34 Hz`) | Aliased (`1.04 Hz`) |
| **30 FPS USB Webcam / NTSC** | 30 | 8,000 | **12.60** | 756 | 378 | Aliased (`3.34 Hz`) | Aliased (`10.01 Hz`) |
| **60 FPS Global Webcam / Action** | 60 | 2,000 | **25.20** | 1,512 | 756 | `1X` Locked (**`16.64 Hz`**, `0.05 Hz` err; `2X` out) | Aliased (**`9.98 Hz`**) |
| **120 FPS Industrial Global** | 120 | 1,000 | **50.40** | 3,024 | 1,512 | `1X + 2X` Valid (`16.54 / 33.33 Hz`) | `1X` Locked (**`49.96 Hz`**, `0.04 Hz` err; `2X` out) |
| **250 FPS Machine Vision** | 250 | 500 | **105.00** | 6,300 | 3,150 | `1X + 2X` Valid (`16.64 / 33.34 Hz`) | `1X + 2X` Valid (**`49.97 Hz`**, `0.03 Hz` err) |
| **500 FPS High-Speed Camera** | 500 | 500 | **210.00** | 12,600 | 6,300 | `1X + 2X` Valid (**`16.82 Hz`**, `0.13 Hz` err) | `1X + 2X` Valid (**`49.98 Hz`**, `0.02 Hz` err) |

- **Empirical Degradations at `60 / 120 FPS` (Real Kang Footage):**
  - **Global-Shutter Out-of-Band Harmonics (`30 / 60 FPS`) & Heavy CCTV Compression (`JPEG q=20 + mp4v`):** Global-shutter runs with harmonics above usable $f_{\max}$ strip `CROSS_PHASE` deterministically via `INSUFFICIENT_BANDWIDTH` (never false `ROLLING_SHUTTER_*` gates). Under `q=20 + mp4v`, `1X` still tracks cleanly (`0.03–0.07 Hz` err, `ZNCC 0.986–0.988`) while compression macroblock drift on quiet base fixtures triggers `CONTAMINATED_ANCHOR` / `EXCESSIVE_CAMERA_SHAKE`.
  - **Low-Light + Poisson Shot Noise (`0.18x` gain):** Valid tracking collapses to **`0.4%–0.8%`** (`ZNCC 0.480–0.500`), triggering clean **`REJECTED`** self-refusal (`TRACKING_CORRELATION_LOW`, `REJECTED_SATURATED`, `NO_VALID_SENSORS`, `CROSS_PHASE STRIPPED`).
  - **Rolling-Shutter Scanline Skew (`25 us/row`, `100 px` Y-span):** Tracks `1X` (`0.02–0.05 Hz` err) while deterministically enforcing **`ROLLING_SHUTTER_PHASE_GATED`** and stripping `CROSS_PHASE` and `ODS`.

---

## Architecture

Deterministic optical physics, signal processing, metrology, storage, and diagnostics reside inside `phasesight/` (`48` files, `24,381` LOC). FastAPI (`backend/`, `18` files, `5,410` LOC; `50` OpenAPI paths / `55` HTTP ops + `4` WebSocket channels) and Next.js 16 (`frontend/src/`, `24` files, `13,615` LOC) isolate validation and rendering from numerical computation.

```mermaid
flowchart TD
  Ingest["Video & Stream Ingest (MP4 / AVI / MRAW / Webcam / RTSP)"] --> AutoMesh["Frame-0 AutoMesh Proposal & Texture Tensor Gate"]
  Ingest --> Calib["Planar Homography H + K/D Coordinate Undistortion + Local Jacobian J_geom"]
  AutoMesh --> Trackers["Fixed-Reference Trackers (B-Spline ICGN_2D / DIRECTIONAL_1D / uZNCC / PYRLK)"]
  Trackers --> EgoMotion["Tiered Multi-Anchor Ego-Motion & LOAO + Parallax Bound Gate"]
  Calib --> Metrology
  EgoMotion --> Metrology["JCGM Uncertainty & Hard Metrology Gate (FrequencyEnvelope / VALID / DEGRADED / REJECTED)"]
  Metrology --> Stationary["Single-ROI Welch PSD & Multichannel CSD / ODS / MAC / Basic FDD"]
  Metrology --> Transient["Multi-Point STFT / Campbell Order Slicing & TPS Convex-Hull VibeField"]
  Metrology --> Disturbance["Physical Disturbance Lab (HFYU Shake / Roll / Blur / Drop / Rolling-Shutter Sweeps)"]
  Stationary --> DiagL1["Layer 1: Direct Optical Spatial Physics (Zero ML)"]
  Metrology --> HardGate["Hard AI Interlock (Blocks Layer 2 on REJECTED / ML_DIAGNOSTICS Strip)"]
  Stationary --> DiagL2["Layer 2: Candidate Fault Ranking (Delta-Order Ensemble Prior)"]
  HardGate --> DiagL2
  DiagL1 --> Persist["Persistence & Export (SQLite WAL / Compressed NPZ / SHA-256 Audit ZIP)"]
  DiagL2 --> Persist
  Persist --> Surface["Headless CLI (11 Commands) & FastAPI + Next.js Workstation"]
  Trackers -. Anchor Shifts Only .-> Magnifier["Band-Selective Y-Laplacian Motion Magnifier <= 0.43*FPS (Never Feeds DSP/ML)"]
```

### Key Mathematical Foundations
- **Structure-Tensor Pre-Qualification & B-Spline DIC (`selector.py`, `dic.py`, `tracker.py`, `automesh.py`):** Evaluates Scharr structure tensors $M_W = \sum \nabla I \nabla I^T$ (`eigenvalues` $\lambda_1 \ge \lambda_2$, $\text{SSSIG} = \lambda_1 + \lambda_2$) to route patches to `ICGN_2D`, `DIRECTIONAL_1D` (constraining updates strictly to edge normal $\mathbf{e}_1$ while flagging tangential aperture slip `UNOBSERVABLE_APERTURE`), or `REJECTED` (`<= 2` / `>= 253` clipping > 10% or insufficient gradient). Exact separable cubic B-spline `ICGN_2D` correlates against fixed $T_0$ (`min_zncc=0.75`, `max_iters=25`), eliminating $\sqrt{k}$ cumulative drift and OpenCV 5-bit LUT quantization attenuation, while `AutoMesh` selects the tightest `(21, 31, 45) px` subset meeting $\sigma_I / \sqrt{\text{SSSIG}_{\text{eff}}} \le e_{\text{CRLB}}$.
- **Planar Jacobians & LOAO Ego-Motion (`calibration/`, `ego_motion/`):** Coordinate-only intrinsics `(K, D)` and general-position $\ge 4$-point planar homographies (`<= 1.5 px` RMSE check; emitting `CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` when physical tolerance is omitted) drive exact local scaling $J_{\text{geom}}(u_0) = \partial \mathcal{H}/\partial (u,v)$. Hierarchical ego-motion compensation (`TIER1_TRANSLATION`, 4-DOF Huber `TIER2_SIMILARITY`, 8-DOF `TIER3_HOMOGRAPHY`) enforces `>= 5` valid non-collinear anchors for LOAO-validated homography promotion, isolates vibrating pedestals (`CONTAMINATED_ANCHOR`), and tags parallax bounds (`MEASURED_COPLANAR`, `KNOWN_DEPTH_BOUND`, `UNVERIFIED_HEURISTIC` -> stripping `ODS`/`CROSS_PHASE`/`PHYSICAL_*` under unverified shake and locking into `REJECTED_PARALLAX` when screening error exceeds SNR).
- **Hermitian CSD, Transient Campbell & Bounded TPS VibeField (`modal/`):** Ensemble-mean Welch CSD preserves Hermitian positive definiteness and Bendat-Piersol cross-phase standard error $\sigma_{\Delta\phi,ij}$. Non-stationary runs track synchronous `1X–4X` curves (`STFT_RPM_SLICED_ORDER_TRACKING`) or tachometer-less ridges and average coherent (`k >= 4`, $k_{\text{eff}} \ge 2.2$) STFT neighborhoods for localized ODS slices. Complex VibeFields fit separate thin-plate splines `RBFInterpolator(..., kernel="thin_plate_spline", smoothing=1e-3)` over $(\text{Re}(z), \text{Im}(z))$, deriving $|z|$ post-interpolation to preserve $180^\circ$ nodal lines while masking pixels outside `Delaunay` `ConvexHull` strictly to `NaN` (`COLLINEAR_1D_SUPPORT` ribbon when SVD span `< 10%` or hull ratio `< 0.06`).
- **JCGM Covariance & Coverage Gate (`metrology/`):** Propagates correlated Type B scale/ego-motion/parallax bounds and Type A PSD floors ($u_c^2 = \nabla g^T \Sigma \nabla g$, $\nu_{\text{eff}} \to U_{95}$), keeping uncertainty explicitly tagged `MODEL_ESTIMATED_UNVALIDATED` until `>= 30` independent empirical reference trials meet `PICP in [0.90, 0.98]`, `E_n <= 1.0 >= 90%`, and `slope in [0.95, 1.05]`.

---

## Benchmarks

All quantitative metrics below come directly from reproducible scripts and committed reports in `reports/` (`332/332` automated pytest checks across `29` test modules + full Playwright Chromium & WebKit cross-browser audits) — spanning `500/1,000 FPS` lab rigs down to an ordinary **25 FPS Canon EOS 1100D consumer DSLR** (`0.987–0.995` Hardware MAC and `0.000 Hz` bracing-change shift error).

### 1. Synthetic Stress & Metrology Invariance ([`PHASESIGHT_BASELINE_AUDIT.md`](reports/PHASESIGHT_BASELINE_AUDIT.md), [`v1_vs_v2_audit.json`](reports/v2_benchmark/v1_vs_v2_audit.json))

| Benchmark Scenario | Reference Baseline Comparator | PhaseSight Measured Result | Verdict |
|---|---|---|---|
| **Fourier Sub-Pixel Shift (`u8 + noise sigma=0.5`, `A=0.10–0.50 px`)** | Standard DFT `phase_correlate` (`0.0690–0.1863 px`); single-patch `UPSAMPLED_ZNCC` (`0.00297–0.00576 px`, `2.07 ms/f`) | **`ICGN_2D`: `0.00083–0.00101 px` RMSE**, gain `1.0013–1.0072`, THD `1.05–1.15%`, **`0.49 ms/f`** | `3x–7x` lower error; zero 1,000-frame drift |
| **25-Deg Tilted Plane Physical Recovery** | Center scalar `mm_per_px` (`15.70%` max quadrant RMSE) | **Homography + `J_geom(u0)`:** **`0.0117%`** max quadrant RMSE (`1,340x` reduction) | `< 1.0%` error across all 4 quadrants |
| **0.3-Deg Camera Roll + Projective Shake** | 1-anchor subtraction (`0.7691 px` residual, worse than uncompensated `0.7313 px`) | **`TIER3_HOMOGRAPHY`** (5 non-collinear anchors: **`0.066 px` LOAO** vs `0.668 px` Tier 2 / `1.308 px` Tier 1; coplanar 4-pt unconstrained `0.0074 px`) | `4` anchors remain on validated `TIER2_SIMILARITY`; `>= 5` unlock Tier 3 |
| **Off-Plane Parallax Trap (`UNKNOWN_DEPTH`, `d=0.35`)** | Unflagged naive subtraction (`0.65x` distortion) | **`REJECTED_PARALLAX`** (`u_parallax = 0.0771 px`, `UNVERIFIED_HEURISTIC`, ML locked) | Strips spatial & physical claims cleanly |
| **Rolling-Shutter Phase Skew (`400 px` span, `20 us/row`)** | Unflagged phase skew | **`DEGRADED`** (`ROLLING_SHUTTER_PHASE_GATED`, `CROSS_PHASE` & `ODS` stripped) | Enforces `<= 5 deg` skew limit |
| **Asynchronous Reference Alignment (`60 Hz` Video vs `200 Hz` CSV)** | `+0.12 s` logger clock offset | Lag aligned (`\|dt - 0.12s\| < 0.02s`), freq err `<= 0.0045 Hz`, **`ODS MAC = 0.999996`**, `N=34` **`PICP = 0.912`** | End-to-end verified in [`validate_against_reference.py`](tools/benchmarks/validate_against_reference.py) |

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Sub-Pixel Tracking RMSE and Harmonic Distortion Elimination" width="90%" />
</p>

### 2. High-Speed Kang Rotor Benchmark: Aligned vs. Unaligned Protocols ([`v2_real_optical_results.json`](reports/v2_benchmark/v2_real_optical_results.json), [`v1_vs_v2_audit.json`](reports/v2_benchmark/v1_vs_v2_audit.json), [`TRANSIENT_RESONANCE_BENCHMARK.md`](reports/v2_benchmark/TRANSIENT_RESONANCE_BENCHMARK.md))

Because the high-speed rotor recordings contain an `~83 px` vertical / `~19 px` horizontal tripod reframing shift on `Unb2` clips and bedplate structural resonance (`33.3 Hz`) at `2000 RPM`, PhaseSight reports both evaluation protocols explicitly side-by-side (`500 FPS` physical `--fps` override, `PIXEL_ONLY` unit disclosure):

| Evaluation Dimension | Protocol A: Template-Aligned Landmarks (`9/9` Steady Runs) | Protocol B: Fixed-Coordinate Stress Test (Unaligned Tripod Shifts + Resonance) |
|---|---|---|
| **1X Synchronous Frequency vs. Eddy Probes** | `T1 vs Eddy Ch2`: **`0.050 Hz`** mean `|Delta f|` (`37.07 dB` mean SNR); `T3 vs Eddy Ch4`: **`0.030 Hz`** mean `|Delta f|` (`max 0.071 Hz`); `100%` valid frames | `Unb1`/`Unb3` match within `0.00–0.13 Hz`; on reframed `Unb2` clips, fixed `T1` lands on stationary coupling (`7.73 Hz`, `8.93 Hz` err @ 1000 RPM; `18.64 Hz`, **`31.36 Hz`** err @ 3000 RPM) |
| **Texture & Aperture Gate Behavior** | Horizontal shaft edges activate `DIRECTIONAL_1D` (`0.026–0.031 px` axial floor), restoring `3000 RPM` **`Unb1 < Unb2 < Unb3`** monotonicity (`0.0640 -> 0.0772 -> 0.0926 px`) | Unaligned `T2`, `T3`, `A3` boxes falling on empty studio background on `Unb2` (**`9` channels**) are blocked pre-tracking as `REJECTED_LOW_TEXTURE` instead of fitting background noise |
| **Bedplate Resonance & Anchor Contamination** | 3-anchor mode automatically excludes vibrating pedestal `A2_pedestal1` on `1000/3000 RPM` and recovers `TIER1_TRANSLATION` (`0.014 / 0.011 px` anchor RMS) | At `2000 RPM` (`Unb1`/`Unb3`), `A1_base_center` resonates synchronously with the rotor (`0.08–0.09 px` @ `33.3 Hz`), tripping **`CONTAMINATED_ANCHOR`** + **`REJECTED_PARALLAX`** -> **`ML = MEASUREMENT_REJECTED`** |
| **ODS MAC, Transient Ramp-Ups & AutoMesh** | `1000rpm-Unb1` 4-span **`ODS MAC = 0.9477`** (`dt = -0.034 s`). Transient `4s-Unb1` (`3,719f`) & `6s-Unb1` (`3,761f`) vs Ch4 (`35.16 Hz`) achieve **`35.66 / 35.39 Hz`** (`|Delta f| = 0.51 / 0.23 Hz`, ridge corr **`0.9984 / 0.9935`**, `COLLINEAR_1D_SUPPORT`). `AutoMesh` (`0.75 s`) tracks `16.728 Hz` (`0.058 Hz` err) | Container `100 FPS` metadata trap caught cleanly (`5.0x` frequency error when `--fps 500` omitted); velocity PSD cosine vs unsaturated Ch1/Ch4 reaches `0.9931` (`1000 RPM`), `0.9996` (`2000 RPM`), and `0.8587` (`3000 RPM`) |

<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Optical vs 1000 Hz Eddy-Current Probe Spectral and Frequency Agreement" width="84%" />
</p>

### 3. Calibrated Printer-Bed, Disturbance Boundaries, Contact ML & Hardware Profile
- **LADISK Printer-Bed (`Zenodo 21476609`, `CC-BY-4.0`, `60–300 Hz` shaker sweep, [`LADISK_PRINTER_BED_VALIDATION.md`](reports/v2_benchmark/LADISK_PRINTER_BED_VALIDATION.md)):**
  - `29/29` checkerboard views (`6x4`, `20.0 mm`) give **`0.0861 px` RMSE** (`0.0431 px` at `384x384` `1,000 FPS` MRAW); ArUco planar homographies achieve **`0.0000 px`** (`view_0`, `35.25 deg` tilt, `t_z = 804.7 mm`) and **`0.1912 px`** (`view_1`, `27.86 deg` tilt, `t_z = 696.8 mm`); `25`-pt `ICGN_2D` x `2,000` frames achieve **`100.0%` valid frames** (`ZNCC 0.9987 / 0.9984`); Basic FDD (`60–320 Hz`) classifies 100% of swept peaks as `NATURAL_MODE_CANDIDATE` (`c3 <= 0.56`).
  - Sequential 2-view stereo DLT achieves **`0.00121 px` mean epipolar residual** (`max 0.00224 px`), confirming pure out-of-plane `dZ = 0.0233–0.0622 mm RMS` vs `0.00410 mm` in-plane; cross-view `25`-pt ODS achieves **`MAC = 0.8097`** (`77.5 Hz`), **`0.8830`** (`126.5 Hz`), **`0.6317`** (`214.5 Hz`); `50–350 Hz` driving-point FRFs match PCB `acc` with **`0.0 Hz` peak error**, **`0.9206–0.9955` spectral cosine**, and **`|r| = 0.87–0.96`** (`-0.8717` / `-0.9569`, negative sign from opposite camera-normal vs. accelerometer mounting polarity).
  - Explicitly discloses: `2–7 Hz` cord-pendulum sway masking unfiltered FFT peaks, oblique monocular `J_geom(u0)` scaling `dZ` by `0.66x / 0.58x`, and `[g]` vs `[m/s^2]` unit ambiguity (`[g]` yields `0.62x–1.51x` ratio and `N=34` **`PICP = 0.765`**, `OLS slope = 1.153`, `R^2 = 0.911`; literal `[m/s^2]` yields `PICP = 0.294`), retaining global `MODEL_ESTIMATED_UNVALIDATED` status.
- **PoliTo CAMELOT 3-Storey Aluminum Frame (`Zenodo 10412857`, `CC-BY-4.0`, `DOI 10.3390/data10040045`, `12` PCB `3701G2FA3G` `200 Hz` Accels + `25 FPS` Canon EOS 1100D consumer DSLR `.MOV`):** Measured directly across `C_Impulsive` (`WO`, `B10`, `B10B20`, `B10B20B30`, `B10B11`) and `D_Roving_hammer` (`WO_3Y`, `B10B11_3Y`) in [`POLITO_CAMELOT_VALIDATION.md`](reports/v2_benchmark/POLITO_CAMELOT_VALIDATION.md):
  - **Co-Located Multi-Floor Optical-vs-Hardware `MAC` & Frequency Match (`25 FPS` Consumer DSLR):** Matches Mode 1 within **`0.049 Hz` (`1.18%–1.64%`)** across `1_IMP_WO_Y` (`2.930` vs `2.979 Hz`, **`MAC = 0.9932`**), `2_IMP_B10_Y` (`3.809` vs `3.857 Hz`, **`MAC = 0.9928`**; Mode 2 **`MAC = 0.9619`**), `6_IMP_B10B11_Y` (`4.102` vs `4.150 Hz`, **`MAC = 0.9948`**), `21_RH_WO_3Y` (**`MAC = 0.9879`**), and `15_RH_B10B11_3Y` (**`MAC = 0.9865`**), plus `3_IMP_B10B20_Y` Mode 2 (**`MAC = 0.9778`**, `|Delta f| = 0.098 Hz`); all with `100.0%` valid target frames and `0.045–0.069 px` anchor RMS.
  - **Real Physical Structural-Modification Detection (`WO` Baseline -> Diagonal Bracing):** `SpatialBaseline` flags **`FREQUENCY_SHIFT`** (`|Delta f| / f_base >= 5%`) across all four bracing modifications (`MAC = 0.9471–0.9972`), measuring exact **`+0.879 Hz` (`+30.0%` opt vs `+29.5%` acc)** stiffening on `WO -> B10` (`0.000 Hz` shift error) and **`+1.172 Hz` (`+40.0%` opt vs `+39.3%` acc)** across both `C_Impulsive` `WO -> B10B11` and `D_Roving_hammer` `WO_3Y -> B10B11_3Y` (`0.000 Hz` shift error).
  - **Planar Calibration Coverage & Honest DSLR Gates:** Using documented `375.0 mm x 600.0 mm` column-center coordinates (`PLANAR_CALIBRATED`, `1.5%` fixture tolerance) and PCB `1.0 V/g` scaling over `N = 126` aligned `2.48 s` ringdown windows, optical amplitudes match hardware linearly (**`R^2 = 0.984–0.985`**, **`PICP = 1.000`**, **`E_n <= 1.0 = 1.000`**), while conservatively retaining `MODEL_ESTIMATED_UNVALIDATED` (`PICP = 1.000` above `[0.90, 0.98]`, OLS slope `0.879–0.884` below `[0.95, 1.05]`). Canon `EOS 1100D` rolling shutter honestly flags `ROLLING_SHUTTER_UNQUANTIFIED` (matching measured `~12–15 deg` top-to-bottom phase slope at `2.93 Hz`), excludes `> 10.5 Hz` modes (`11.7–33.2 Hz`), and documents heavily braced sub-noise-floor Mode 1 (`~0.012 px` on `3_IMP_B10B20_Y`; `~0.014 mm / 0.01 px` on `4_IMP_B10B20B30_Y`).
- **Disturbance Lab & Negative Controls ([`DISTURBANCE_LAB_BOUNDARIES.md`](reports/v2_benchmark/DISTURBANCE_LAB_BOUNDARIES.md), [`EXPERIMENT3_OPTICAL_ML_REPORT.md`](reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md)):**
  - `blur_sigma_px` (`9.13 s` sweep): `VALID` `0.0–1.0 px` (`100%` valid, `rms_err <= 0.038 px`), flips **`REJECTED`** at `>= 2.0 px` (`0.0%` valid, `ML = MEASUREMENT_REJECTED`).
  - `camera_shake_px` (`8.88 s` coplanar vs `10.59 s` `UNKNOWN_DEPTH`): coplanar remains `VALID` through `1.0 px` (`rms_err <= 0.0048 px`, `DEGRADED >= 2.0 px`), whereas `UNKNOWN_DEPTH` holds `DEGRADED` at `0.0–0.25 px` and flips **`REJECTED`** at `>= 0.50 px` (`PARALLAX_EXCEEDS_SNR`, `ML = MEASUREMENT_REJECTED`). Interactive 120-frame M1 latency is **`1.74 s`** (`5.34 s` full 600-frame clip).
  - Portable clips (`60 FPS`): `portable/camera_only.mp4` (`20.08 Hz` global shake) self-rejects **`MEASUREMENT_REJECTED`** (`< 0.3 ms`); `portable/changed.mp4` (`d2X = +15.65 dB`) excludes contaminated Y and ranks **`misalignment (63.3%)`** (`4.82 ms`).
- **Contact-Accelerometer ML Transfer (`models/model_card.json`, [`EXPERIMENT2C_QASIM_REPORT.md`](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md)):** *Scoped strictly to contact accelerometer velocity PSD training/evaluation.* Zero-shot `SoftVotingEnsemble` (`ΔOrder` relative to healthy baseline) achieves **`0.813 / 0.812` Macro-F1** on `MAFAULDA`, **`0.999` Macro-F1** zero-shot `MAFAULDA -> Brito et al.` (`0.336` without baseline normalization), **`1.000` installation F1** (`0.855` ch) LOOCV on `Brito et al.`, and **`0.963 / 0.983 / 0.987` Macro-F1** (`1.000` run-level F1 across `TIER_2X/3X/4X` vs `0.630` standalone rule) across `9,504` fault windows on cold `Qasim & Almubarak (2026)` (disclosing `TIER_3X` raw 3-class `0.812` dip at `900 RPM` harmonic leakage before `TIER_4X` recovers `0.948`, and `30.3%–47.2%` OOD rejection on unseen bearing faults).
- **Apple Silicon M1 (8 GB RAM) & Cloud `512 MB` Docker Hardening ([`m1_hardware_profile.json`](reports/v2_benchmark/m1_hardware_profile.json), [`PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md`](reports/PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md)):** `31x31` `ICGN_2D` sustains **`775.04 FPS`** (`M=4`), **`383.49 FPS`** (`M=8`), **`191.01 FPS`** (`M=16`), and **`47.27 FPS`** (`M=64`) in memory; end-to-end 1080p H.264 decode + track sustains **`228.95 FPS`** (`M=4`, `4.37 ms/f`, `173.8 MB` RSS). Inside the production **`Dockerfile.render` container capped strictly at `--memory=512m --memory-swap=512m`** (`MALLOC_ARENA_MAX=2`, single-threaded BLAS/`ffmpeg`), a full 8-stage sequential stress session (Rotor -> 2D Plate + AutoMesh + Magnifier -> Run-Up -> Disturbance Sweep -> Live Replay -> true 4K `3840x2160` upload + `206 Partial Content` stream -> rotated `display_rotation=90` `.mov` -> `-crf 38` compressed MP4) peaked at **`225.9 MiB / 512 MiB (44.1%)`** with `OOMKilled=false` and explicit CORS `Accept-Ranges` / `Content-Range` support for Safari/WebKit video scrubbing.

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation" width="88%" />
</p>

### 4. Kang Optical-to-Reference Diagnostic Consistency Audit ([`OPTICAL_REFERENCE_AUDIT.md`](reports/ml_audit/OPTICAL_REFERENCE_AUDIT.md), [`experiment4_optical_vs_reference.json`](reports/ml_audit/experiment4_optical_vs_reference.json))

To evaluate how the accelerometer-trained fault classifier transfers onto camera-derived spectra against co-located hardware references, [`experiment4_optical_vs_reference_consistency.py`](tools/ml_audit/experiment4_optical_vs_reference_consistency.py) runs **500 FPS Kang camera recordings** (`ICGN_2D`/`1D_DIRECTIONAL` displacement PSD -> velocity PSD $S_v(f) = (2\pi f)^2 S_x(f)$) and **1,000 Hz eddy-current proximity probes** (`Ch1/Ch2/Ch4`) side by side through the exact same frozen ensemble, strictly grouped by `(recording, RPM)` vs. `Unb1` (`N = 18` paired comparisons):

- **Frequency & Spectral Shift Parity:** Optical and probe `1X` peaks match within **`0.013 Hz` mean (`0.048 Hz` max)**. Across all `N = 17` finite pairs, `Δ1X` velocity-PSD parity is **`1.413 dB` MAE** (`r = 0.2552`) and `ΔBroadband` MAE is **`1.527 dB`** (`0.91` vs. `0.676` mean kNN distance, comfortably inside the `2.5+` ID gate). Auditing raw eddy waveforms isolates two reference probe outliers (`2000rpm-Unb3 Ch2` flat-topping at its positive rail across `46.6%` of samples and `3000rpm-Unb2 Ch4` undergoing a supercritical `149 deg` nodal phase inversion); across the remaining **`15` unclipped, co-phased pairs**, `Δ1X` parity tightens to **`0.892 dB` MAE** (**`r = 0.5963`**).
- **Order-SNR Regime & Gate Consistency:** Ranked Top-1 mechanism agrees **`3/3` (`VALID` runs)** / **`7/7` (all spectral-bypass pairs incl. 2,000 RPM `REJECTED`)**, and overall status + decision matches **`6/12` (`VALID`)** / **`10/18` (all spectral-bypass)**, including conservative `OUTSIDE_ENVELOPE` withholding on `1000rpm-Unb2 Span1_Left_Ch1` where `1X` prominence dips to `4.75 dB < 6.0 dB` (pre-gate raw `Δ1X = +0.84 dB` vs. probe `+0.34 dB`). Aggregate `Δ2X` MAE (`6.834 dB`, near-zero `-1.071 dB` signed bias) is driven by weak-SNR noise floors at `2,000/3,000 RPM` (`9.30 / 8.98 dB` MAE where `2X` lies `25–40 dB` below `1X`), whereas at `1,000 RPM` with clear `2X` energy, `Δ2X` parity reaches **`1.309 dB` MAE** (`2.362 dB` across strong-SNR `VALID` pairs). At `2,000 RPM` bedplate resonance (`33.3 Hz`), PhaseSight's anchor gate independently enforces `REJECTED` (`CONTAMINATED_ANCHOR`).
- **Scope & Baseline-Region Disclosure:** Because Kang steady recordings vary unbalance severity rather than misalignment or looseness fixtures, this experiment proves cross-modal velocity-PSD feature transfer rather than 3-class optical training. All `7/7` matched predictions label `misalignment` because Kang lacks a healthy zero-unbalance baseline (`Unb1` is already unbalanced, so modest `+0.5–2.8 dB` increments map both the eddy probe and camera into the same frozen decision region until `3000rpm-Unb3` at `+4.3–4.4 dB` shifts to `unbalance (71%)`), reinforcing why PhaseSight enforces a true healthy baseline.

<p align="center">
  <img src="reports/figures/fig4_optical_vs_eddy_ml_consistency.png" alt="Kang Optical Camera vs 1000 Hz Eddy Probe Velocity-PSD and Delta-1X Consistency" width="88%" />
</p>

---

## Industrial Deployment & SME Non-Contact Screening Impact

PhaseSight is designed as a **non-contact vibration screening and maintenance-verification workstation** for small and medium-sized manufacturing facilities that cannot afford permanent wired accelerometers (`USD 500–2,000+` per channel) or `USD 25k–200k` commercial laser/stereo rigs across every pump, fan, blower, motor, and support frame.

1. **6-Step Maintenance Screening Loop:** Register Asset -> Pin Healthy Baseline (`3+` normal runs) -> Non-Contact Screening Pass -> Evidence-Grounded AI Triage + Next-Inspection Action -> Targeted Physical Confirmation -> Before/After Repair Verification (`%` peak delta, $E_n$ significance, ODS `MAC`) -> SHA-256 Audit ZIP.
2. **Real-World Consumer-Camera Case Study (PoliTo CAMELOT 25 FPS DSLR):** Evaluated against `12` PCB `200 Hz` accelerometers on a 3-storey aluminum structure in [`POLITO_CAMELOT_VALIDATION.md`](reports/v2_benchmark/POLITO_CAMELOT_VALIDATION.md), ordinary `25 FPS` Canon EOS 1100D footage recovered real physical stiffening modifications (`+0.879 Hz` / `+30.0%` opt vs `+29.5%` acc on `WO -> B10`; `+1.172 Hz` / `+40.0%` opt vs `+39.3%` acc on `WO -> B10B11`, **`0.000 Hz` shift error** and **`0.987–0.995` Hardware MAC**). *(Scoped strictly to low-frequency structural modal screening — high-speed rotating harmonics require proportional camera frame rates.)*
3. **Measured Field Practicality:** Frame-0 `AutoMesh` finishes in **`0.75 s`** (`0` sensor stud mounting, zero machine shutdown per screening pass), full steady-state CPU analysis runs at up to `168–229 FPS` (`M=4..8` on 1080p H.264), and the production Docker backend survives a full 8-stage workload including 4K uploads inside **`225.9 MiB` of RAM (`< 45%` of a `512 MiB` Render container)**.

---

## Honest Limitations & Boundaries

1. **Camera Nyquist Ceiling:** Standard `15–60 FPS` cameras cannot observe high-frequency rolling-element bearing spalling or gear-mesh impact envelopes (`> 1 kHz`); high-frequency bearing fault confirmation requires high-speed cameras or stud-mounted IEPE accelerometers.
2. **Monocular Out-of-Plane Geometry:** Planar homography `J_geom(u0)` assumes in-plane (`z = 0`) motion; oblique monocular views under-scale pure out-of-plane `dZ` flexure (`0.58x–0.66x` verified on LADISK) unless paired with stereo triangulation or known depth pose vectors.
3. **No Accredited Standard Claim:** PhaseSight does not claim ISO 20816, ISO 13373, or accredited GUM calibration. Analytical `U95` uncertainty remains tagged `MODEL_ESTIMATED_UNVALIDATED` until `>= 30` co-planar hardware trials meet empirical coverage criteria.
4. **ML Mechanism Scope:** Bundled Layer 2 ML is a domain-transferred prior from contact accelerometers predicting only `unbalance`, `misalignment`, and `looseness` relative to a healthy baseline (`Optical vibration screening only — confirm candidate findings physically`).

---

## Datasets

All external datasets are excluded from version control (`.gitignore`) and must be downloaded from their official repositories under their respective licenses to re-run full external benchmarks; synthetic/portable fixtures are bundled directly in Git.

| Dataset | Modality & Contents | Source / DOI / ID | License | Bundled in Git? | Exact Reproduction Command |
|---|---|---|---|---|---|
| **Portable Fixtures** (`data/portable/`) | 3 synthetic 60 FPS MP4 clips (`baseline.mp4`, `changed.mp4`, `camera_only.mp4`) | Repository fixture [`data/portable/README.md`](data/portable/README.md) | MIT ([LICENSE](LICENSE)) | **Yes** | `.venv/bin/python -m phasesight.cli validate --test all` / `.venv/bin/python tools/benchmarks/benchmark_disturbance_lab.py` |
| **Kang et al. (2025)** (Xi'an Jiaotong Univ.) | 15 Phantom 500 FPS AVIs (`1000/2000/3000 RPM` + `4s/6s` sweeps) + 4-ch `1,000 Hz` eddy probes | Mendeley DOI [`10.17632/47y7rwc2yg.1`](https://doi.org/10.17632/47y7rwc2yg.1) | Original dataset citation (*J. Sound Vib.*, Vol. 608, 119047) | No (`data/rotor_dataset/`) | `.venv/bin/python tools/benchmarks/benchmark_v2_real_optical.py`, `benchmark_transient_kang.py`, `benchmark_camera_compatibility.py` |
| **LADISK Printer-Bed** (Gorjup, Zaletelj, Slavic 2026) | `29`-view checkerboard, ArUco plane, 2-view `1,000 FPS` MRAW + PCB 288D01 `acc` | Zenodo [`21476609`](https://zenodo.org/records/21476609) (`10.5281/zenodo.21476609`) | **`CC-BY-4.0`** | No (`data/ladisk_printer_bed/`) | `.venv/bin/python tools/benchmarks/validate_ladisk_printer_bed.py` |
| **PoliTo CAMELOT** (Miraglia, Civera, Dragonetti 2025) | 3-storey aluminum frame `200 Hz` PCB `acc` + Canon `.MOV` (*Data* 10(4), 45) | Zenodo [`10412857`](https://zenodo.org/records/10412857) (`10.5281/zenodo.10412857`) | **`CC-BY-4.0`** | No (`data/polito_camelot/`) | `.venv/bin/python tools/benchmarks/validate_polito_camelot.py --dataset-dir data/polito_camelot/FOLDERS` |
| **Qasim & Almubarak (2026)** (`SRO-Cross-Speed-Dataset`) | `3,545` 4-ch `25.6 kHz` `.mat` vibration samples (`600/900/1200 RPM`) | Mendeley ID [`y8mv28hjwb`](https://data.mendeley.com/datasets/y8mv28hjwb) | **`CC-BY-4.0`** | No (`data/qasim_2026/`) | `.venv/bin/python tools/ml_audit/experiment2c_qasim_cold_eval.py` |
| **MAFAULDA** (COPPE/UFRJ) | `50 kHz` machinery fault accelerometer database (49 speeds + OOD bearings) | COPPE/UFRJ Machinery Fault Database | Public academic dataset | No (upstream cache) | `.venv/bin/python tools/ml_audit/train_fault_ranker.py` |
| **Brito et al. (release 3)** | `25 kHz` installation-grouped fault accelerometer dataset (`normal/unbal/misalign/loose`) | Mendeley ID [`zx8pfhdtnb`](https://data.mendeley.com/datasets/zx8pfhdtnb) | Public Mendeley release 3 | No (upstream cache) | `.venv/bin/python tools/ml_audit/train_fault_ranker.py` |

---

## Quickstart

### 1. Local Installation (`Python >= 3.11`, `Node >= 20`)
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
- **Workstation UI:** `http://localhost:3000` (printable co-planar fiducial generator at `/target`)
- **FastAPI OpenAPI Swagger Docs:** `http://localhost:8000/docs`
- *Hosted low-memory deployment settings (`PHASESIGHT_HOSTED_DEMO=true` capping memory `< 512 MB`) are documented in [`HOSTED_DEMO_DEPLOY.md`](docs/HOSTED_DEMO_DEPLOY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).*

**Docker Compose:**
```bash
docker compose up --build
```

### 2. Headless CLI Workflows (`phasesight.cli`)
Subcommands: `validate`, `generate-synthetic`, `inspect`, `compare`, `ui`, `build-baseline`, `assess`, `db-info`, `asset {create, list, show}`, `capture`, `inspect-mesh`.

```bash
# Multi-Point Mesh + Calibration + SHA-256 Audit Bundle
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect-mesh data/portable/changed.mp4 \
  --mesh-config path/to/sensors.json --calibration path/to/calibration.json \
  --rpm 510 --ods-freq 8.5 17.0 --export-bundle output/audit_bundle.zip --out output/mesh_report.json

# Single-Point Baseline Screening CLI
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 --anchor 60,100,160,160 --rpm 510 --mm-per-px 0.05 --out output/inspect.json

# Deterministic Synthetic Invariance Matrix (T1-T6)
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli validate --test all
```

### 3. Repository Map & API Overview (`50` OpenAPI Paths / `55` Operations + `4` WebSockets)

| Package / Surface | Contents & Key Interfaces |
|---|---|
| **`phasesight/`** | Core scientific library: `calibration/`, `diagnostics/`, `ego_motion/`, `metrology/` (incl. `disturbance_lab.py`), `ml/`, `modal/` (`csd.py`, `ods.py`, `fdd.py`, `transient.py`, `vibefield.py`), `monitoring/`, `virtual_sensors/` (incl. `automesh.py`, `dic.py`), `analysis.py`, `baseline.py`, `capture.py`, `cli.py`, `magnifier.py`, `storage.py`, `synthetic.py`, `tracker.py`, `validation.py`, `video.py` |
| **`backend/` & REST/WS** | `GET /api/v1/health`, `/api/v1/assets*`, `/api/v1/videos*`, `POST /api/calibrations/{intrinsics,planar}`, `POST /api/automesh/propose`, `POST/GET /api/runs/mesh*`, `POST /api/runs/mesh/{id}/vibefield`, `POST /api/transient/{analyze,ods-slice}`, `POST /api/disturbance-lab/run`, `/api/baselines/spatial`, `/api/v1/runs*`, `/api/v1/diagnostics*`, `/api/v1/sessions/mesh*`, WS `/ws/v1/sessions/mesh/{id}`, `/ws/v1/mesh/{id}/progress`, `/ws/v1/sessions/{id}/{ingest,telemetry}` |
| **`frontend/src/`** | Next.js 16 + React 19 + Tailwind CSS 4 UI (`Inspect`, `Run-up`, `Live`, `Disturbance`, `Assets`, `CalibrationModal`, `VibeFieldCanvas`, `HarmonicFingerprint`, `StructuredDiagnosticLedger`, `repairComparison.ts`) |
| **`tests/`, `reports/`, `tools/`** | `332` pytest tests across `29` modules (incl. `test_cloud_survival_and_fuzz.py`, `test_evidence_intelligence.py`, `test_audit_bugfixes.py`); benchmark runners (`tools/benchmarks/`, `tools/ml_audit/`); Playwright UI audit (`scripts/capture_ui_audit.py`) |

### 4. Verification Commands
```bash
MPLCONFIGDIR=/tmp .venv/bin/pytest -v
cd frontend && ./node_modules/.bin/tsc --noEmit && npm run build && cd ..
MPLCONFIGDIR=/tmp .venv/bin/python scripts/capture_ui_audit.py
```

---

## License

MIT License -- see [LICENSE](LICENSE).
