# PhaseSight -- Optical Vibration Metrology & Mechanical Fault Diagnostics

[![PhaseSight CI](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml/badge.svg)](https://github.com/Kartikey-97/PhaseSight/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Local Execution: 100% CPU](https://img.shields.io/badge/Inference-100%25%20Local%20CPU-38BDF8.svg)](phasesight/ml/inference.py)

PhaseSight is a local-first, metrology-audited optical vibration measurement and mechanical diagnostics platform. It converts video streams from standard industrial cameras, high-speed cameras, live browser webcams, or RTSP feeds into synchronized multi-point structural displacements, cross-spectral coherence, Operational Deflection Shapes (ODS), JCGM-structured uncertainty budgets, and evidence-backed fault hypotheses without attaching contact sensors to the machine.

Designed for reliability engineers, millwrights, and test-cell teams working around safety-guarded, high-temperature, electrically energized, or ultra-lightweight structures, PhaseSight unifies **Single-Point Screening Mode** (rapid one-ROI vibrometry, baseline trending, and isolated visual mode-shape magnification) and **Multi-Point Virtual Sensor Mesh Mode** (calibrated sparse multi-sensor tracking, camera-motion compensation, spatial modal analysis, and two-layer diagnostics) behind one deterministic Python core (`phasesight/`), headless CLI, FastAPI/WebSocket backend (`backend/`), and Next.js workstation UI (`frontend/`).

<p align="center">
  <img src="reports/e2e_screenshots/v2_05_live_mesh.png" alt="PhaseSight Multi-Point Virtual Sensor Mesh Live Monitoring, Spatial ODS Overlay, Channel Uncertainty Table, and Two-Layer Diagnostics" width="49%" />
  <img src="reports/e2e_screenshots/12_landing_guided_demos_orbit.png" alt="PhaseSight Single-Point Screening Oscilloscope, Welch PSD Spectrum, and 2D Rotor Orbit" width="49%" />
</p>

---

## 1. Core Capabilities (Real-Time & Batch)

- **Multi-Point Virtual Sensor Mesh Mode:**
  - Tracks `M = 4` to `64+` independent virtual sensors in streaming batch passes using constant-memory decoding (one grayscale frame buffer shared across all subsets) and up to `M <= 8` real-time sensors over WebSocket (`MeshRingBuffer` circular arrays with bounded heap footprint).
  - Pre-qualifies every placement with a `2x2` structure-tensor texture and saturation gate, automatically routing between fixed-reference Inverse-Compositional Gauss-Newton 2D DIC (`ICGN_2D`), gradient-aligned Directional 1D DIC (`DIRECTIONAL_1D`), Guizar-Sicairos DFT-upsampled ZNCC (`UPSAMPLED_ZNCC`), and fixed-reference Pyramidal Lucas-Kanade (`PYRLK`).
- **Single-Point Screening & Quarantined Mode-Shape Visualization:**
  - Screens single target-vs-anchor ROIs with two-stage DFT-upsampled ZNCC (`upsample_factor=100`), computes `Median +/- MAD` statistical baselines across healthy runs, and performs 2D `dX vs dY` rotor orbit inspection.
  - Renders anchor-stabilized 3-level Laplacian-pyramid bandpass motion magnification loops (`phasesight/magnifier.py`, WebP output, hard `0.43 * FPS` bandpass ceiling and soft `tanh` clamp) strictly isolated from displacement arrays, Welch PSD estimation, and ML features.
- **Full Local Workstation & Auditable Exports:**
  - Executes 100% locally on CPU with SQLite WAL metadata persistence, compressed binary `.npz` time-series/CSD archives (`format_version = 2` coexisting seamlessly with legacy archives), interactive planar/checkerboard calibration wizards, and one-click `.zip` audit bundles (`manifest.json` + `displacements.csv`) plus print-ready engineering PDF sheets.

---

## 2. System Architecture & Codebase Map

PhaseSight isolates deterministic optical physics and diagnostic logic inside `phasesight/`, keeping HTTP transport (`backend/`) and interactive rendering (`frontend/`) free of scientific computation.

```text
  [Acquisition & Timebase Audit]  phasesight/capture.py, video.py, monitoring/
                 |  Streaming grayscale frames + timestamps + shutter/exposure metadata
                 v
  +-------------------------------+     +------------------------------------------+
  | Geometric Calibration         |     | Sparse Multi-Point & Single-ROI Tracker  |
  | phasesight/calibration/       |     | phasesight/tracker.py +                  |
  | (intrinsics K/D, planar H,    |     | phasesight/virtual_sensors/              |
  |  exact 2x2 J_geom(u0))        |     | (tensor gate, ICGN 2D, 1D DIC, uZNCC)    |
  +---------------+---------------+     +--------------------+---------------------+
                  | H_px_to_mm, J_geom, u_cal                | Raw (dx_i(t), dy_i(t)) + ZNCC_i(t)
                  |                                          v
                  |                     +------------------------------------------+
                  |                     | Multi-Anchor Ego-Motion & Parallax Gate  |
                  |                     | phasesight/ego_motion/                   |
                  |                     | (Tier 1-3 IRLS/RANSAC, LOAO, R^2 gate)   |
                  |                     +--------------------+---------------------+
                  |                                          | Compensated px + LOAO residual
                  +--------------------+---------------------+
                                       v
                  +--------------------------------------------------+
                  | Metrology & Uncertainty Engine                   |
                  | phasesight/metrology/                            |
                  | (FrequencyEnvelope, J*Sigma*J^T, Coverage Audit) |
                  +------------------------+-------------------------+
                                           |
                     +---------------------+---------------------+
                     v                                           v
  +-------------------------------------+     +--------------------------------------+
  | Single-Channel DSP & Baselines      |     | Multichannel Spatial Dynamics        |
  | phasesight/analysis.py              |     | phasesight/modal/                    |
  | phasesight/baseline.py              |     | (Hermitian CSD, MSC, Phase, ODS, FDD)|
  +------------------+------------------+     +------------------+-------------------+
                     +---------------------+---------------------+
                                           v
                  +--------------------------------------------------+
                  | Two-Layer Diagnostic Engine                      |
                  | Layer 1: phasesight/diagnostics/ (Spatial Rules) |
                  | Layer 2: phasesight/ml/ (Delta-Order Ensemble)   |
                  | [HARD GATE: REJECTED metrology blocks Layer 2]   |
                  +------------------------+-------------------------+
                                           v
                  +--------------------------------------------------+
                  | Persistence (SQLite WAL + Compressed NPZ)        |
                  | phasesight/storage.py                            |
                  +---------------+------------------+---------------+
                                  v                  v
                       phasesight/cli.py     backend/ (FastAPI + WS) -> frontend/ (Next.js 16)

  Parallel Quarantined Render Path (never feeds into tracking, DSP, or ML):
  [Tracker Anchor Shifts] -> [phasesight/magnifier.py (Y-Laplacian <= 0.43*FPS)] -> [UI WebP Loop]
```

### Repository Structure

```text
PhaseSight_Validation_Kit/
├── phasesight/                    # Framework-independent metrology, tracking, DSP & ML core
│   ├── calibration/               # Intrinsics (K, D), planar homography H, exact Jacobian J_geom
│   ├── diagnostics/               # Layer 1 spatial physics rules & two-layer gated orchestrator
│   ├── ego_motion/                # Tiered camera-motion compensation, anchor exclusion, parallax gate
│   ├── metrology/                 # FrequencyEnvelope, JCGM covariance propagation, E_n/PICP coverage
│   ├── ml/                        # Baseline-relative order features, SoftVotingEnsemble & OOD gates
│   ├── modal/                     # Hermitian CSD, MSC coherence, complex ODS, MAC, Basic FDD
│   ├── monitoring/                # Thread-safe rolling ring buffers, RTSP & replay stream adapters
│   ├── virtual_sensors/           # Structure-tensor selector, ICGN/1D DIC trackers, mesh runner
│   ├── analysis.py                # Single-axis Welch PSD, harmonic refinement & signal-quality gates
│   ├── baseline.py                # Median +/- MAD statistical baselines & SpatialBaseline MAC trending
│   ├── capture.py                 # Timestamp jitter/drop stability & acquisition frequency envelopes
│   ├── cli.py                     # Headless CLI (inspect, inspect-mesh, validate, capture, assets)
│   ├── magnifier.py               # Isolated anchor-stabilized Laplacian motion magnifier
│   ├── storage.py                 # Additive SQLite WAL + compressed binary NPZ persistence
│   ├── synthetic.py               # Analytical Fourier-shift, roll, tilted-plane, parallax & RS scenes
│   ├── tracker.py                 # Guizar-Sicairos upsampled_zncc single/pooled-patch tracker
│   ├── validation.py              # Automated physical invariance & negative-control test matrix
│   └── video.py                   # Constant-memory single-pass video & mesh stream processors
├── backend/                       # FastAPI REST & WebSocket server (stateless wrappers around core)
│   ├── routes/                    # assets, baselines, calibrations, diagnostics, health, mesh, runs, sessions, videos
│   ├── main.py                    # ASGI app, CORS & lifecycle model warm-up
│   ├── manager.py                 # Live ROI and live mesh monitoring session orchestration
│   ├── presets.py                 # Curated diagnostic presets and demo dataset resolver
│   ├── schemas.py                 # Pydantic request/response contracts with NaN/Inf sanitization
│   └── ws.py                      # Binary ingest & live telemetry/mesh WebSockets
├── frontend/src/                  # Next.js 16 + React 19 + Tailwind CSS 4 + TypeScript workstation
│   ├── app/                       # Main workstation tabs & /target optical fiducial generator
│   ├── components/                # Interactive canvas, calibration wizard, ODS SVG overlay, diagnostics UI
│   └── lib/                       # REST/WS clients, JPEG/binary webcam streamer, ZIP bundle & PDF print
├── models/                        # Pre-trained SoftVotingEnsemble joblib bundle & model_card.json
├── data/portable/                 # Tracked compact synthetic screening, fault & negative-control clips
├── notebooks/                     # Google Colab Pro fault-ranker training & cross-rig evaluation notebook
├── reports/                       # Verified audit reports, E2E screenshots, figures & JSON traces
├── scripts/                       # dev.sh launcher, demo DB reset & Playwright browser E2E suites
├── tests/                         # Comprehensive unit, integration, metrology & negative-control suite
├── tools/                         # ML training/audit scripts, hardware profilers & reference validators
├── Dockerfile.backend             # Containerized FastAPI engine
├── Dockerfile.frontend            # Containerized Next.js workstation
├── Dockerfile.render              # Memory-capped hosted deployment container
├── docker-compose.yml             # One-command full-stack container orchestration
├── pyproject.toml                 # Package metadata, console entry point & pytest configuration
├── CONTRIBUTING.md                # Architectural invariants & local contributor checks
└── LICENSE                        # MIT License
```

---

## 3. Algorithmic & Mathematical Foundations

### 3.1 Pre-Placement Structure-Tensor Gate & Fixed-Reference Optical Trackers
1. **Structure-Tensor Trackability Classification (`phasesight/virtual_sensors/selector.py`):**
   Over each candidate subset $W$ (default `31x31 px`, expanded automatically up to `61x61 px` when needed and bounded to $< 0.25\times$ inter-sensor separation; oversized boxes above `64 px` automatically select a high-gradient `<= 49 px` active tracking core), PhaseSight evaluates normalized Scharr spatial derivatives $(I_x, I_y)$ to construct the structure tensor:
   $$M_W = \sum_{(x,y) \in W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$
   with eigenvalues $\lambda_1 \ge \lambda_2 \ge 0$, condition ratio $\kappa = \lambda_1 / (\lambda_2 + 10^{-9})$, and $\text{SSSIG} = \lambda_1 + \lambda_2$:
   - **`2D_FULL` (`ICGN_2D`):** $\lambda_2 \ge \tau_{2\text{D}}$ and $\kappa \le 10$ (isotropic 2D speckle/corner texture).
   - **`1D_DIRECTIONAL` (`DIRECTIONAL_1D`):** $\lambda_1 \ge \tau_{1\text{D}}$ and ($\lambda_2 < \tau_{2\text{D}}$ or $\kappa > 10$) (straight structural edge). Motion updates are constrained strictly along the dominant gradient unit eigenvector $\mathbf{e}_1$, while the orthogonal aperture-ambiguous direction $\mathbf{e}_2$ is masked as `UNOBSERVABLE_APERTURE`.
   - **`REJECTED` (`REJECTED_LOW_TEXTURE` / `REJECTED_SATURATED`):** $\lambda_1 < \tau_{1\text{D}}$ or pixel clipping fraction ($\le 2$ or $\ge 253$ in 8-bit) exceeds `10%`.
2. **Fixed-Reference IC-GN 2D & Directional 1D DIC (`phasesight/virtual_sensors/dic.py`):**
   All frames correlate directly against the fixed initial reference template $T_0$ (never frame-to-frame $k-1 \to k$ chaining), preventing $\sqrt{k}$ cumulative drift. To eliminate OpenCV `cv2.remap(..., INTER_CUBIC)` 5-bit fixed-point LUT quantization bias and interpolation attenuation (~13-17% drop observed in benchmarks), PhaseSight uses a custom separable **exact cubic B-spline evaluator** over precomputed 2D spline coefficients and analytical B-spline template derivatives $(T_x, T_y)$:
   $$H_{\text{GN}} = \sum_{(x,y) \in W} \nabla \tilde{T}_0(x,y)^T \nabla \tilde{T}_0(x,y), \qquad \Delta\mathbf{p} = -H_{\text{GN}}^{-1} \sum_{(x,y) \in W} \nabla \tilde{T}_0^T \big(\tilde{I}_k(\mathbf{x}+\mathbf{p}) - \tilde{T}_0(\mathbf{x})\big)$$
   For `DIRECTIONAL_1D`, projection reduces to the scalar normal coordinate along $\mathbf{e}_1$: $g_1 = \nabla \tilde{T}_0 \cdot \mathbf{e}_1$ and $\Delta s = -(\sum g_1^2)^{-1} \sum g_1 (\tilde{I}_k - \tilde{T}_0)$. Frames falling below `min_zncc = 0.75` or failing convergence within `max_iters = 25` (`tol = 1e-4 px`) are flagged invalid (`NaN`) rather than masked by silent long-gap interpolation.
3. **Guizar-Sicairos DFT-Upsampled ZNCC (`phasesight/tracker.py`):**
   Standard DFT phase correlation whitens high-frequency 8-bit quantization noise equally with true texture, injecting **10%-23% fake 2X/3X harmonics** at small amplitudes (`A = 0.10-0.20 px`). Two-stage DFT-upsampled ZNCC (`upsample_factor=100` around the integer correlation peak using separable matrix-multiply DFT refinement over zero-mean unit-variance patches) eliminates spectral whitening and holds spurious 2X/3X harmonics to `<= 1.26%`.

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Sub-Pixel Tracking RMSE and Harmonic Distortion Elimination" width="96%" />
</p>

### 3.2 Geometric Calibration & Local Analytical Jacobians
PhaseSight supports an explicit calibration hierarchy (`phasesight/calibration/`): `PIXEL_ONLY` (uncalibrated relative pixels), `SCALAR_LEGACY` (isotropic `mm_per_px` with `UNQUANTIFIED_PERSPECTIVE` disclosure), and `PLANAR_CALIBRATED`:
- **Camera Intrinsics (`intrinsics.py`):** Estimates camera matrix $K$ and distortion vector $D = [k_1, k_2, p_1, p_2, k_3]$ from multi-view checkerboard or ChArUco frames (`<= 1.5 px` reprojection gate). Tracked pixel centers and displacement endpoints are undistorted strictly as coordinates via `cv2.undistortPoints(..., P=K)` with zero per-frame image warping or resampling blur.
- **Planar Homography (`planar.py`):** Solves $H_{\text{px}\to\text{mm}} \in \mathbb{R}^{3\times 3}$ from $\ge 4$ non-collinear co-planar correspondences after SVD covariance-rank, pairwise separation, and minimum triangle-height conditioning checks. Target scale tolerance (`physical_scale_rel_unc`) defaults to `None` rather than an arbitrary `1%` constant; only measured `reprojection_rmse_px` leverage propagates into uncertainty unless an explicit physical tolerance is supplied (emitting `CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` otherwise).
- **Exact Local Displacement Jacobian (`jacobian.py`):** Evaluates the analytical derivative of the projective map $\mathcal{H}(u,v) = (N_x(u,v)/W(u,v),\; N_y(u,v)/W(u,v))^T$ at each undistorted sensor center $u_0$:
  $$J_{\text{geom}}(u_0) = \frac{1}{W^2}\begin{bmatrix} h_{11}W - h_{31}N_x & h_{12}W - h_{32}N_x \\ h_{21}W - h_{31}N_y & h_{22}W - h_{32}N_y \end{bmatrix}, \qquad \delta \mathbf{X}(t) = J_{\text{geom}}(u_0)\,\delta \mathbf{u}(t)$$

### 3.3 Multi-Anchor Camera-Motion Compensation & Parallax Gating
- **Tiered Ego-Motion Models (`phasesight/ego_motion/compensator.py`):** Automatically selects `TIER1_TRANSLATION` (`1` valid anchor), `TIER2_SIMILARITY` (`2-4` anchors solved via 4-DOF Huber IRLS for translation + camera roll + isotropic scale), or `TIER3_HOMOGRAPHY` (`>= 5` non-collinear co-planar anchors required for true Leave-One-Anchor-Out homography cross-validation, skipping frames with `< 4` training anchors remaining after hold-out and enforcing 4-point general-position triangle geometry). With exactly `4` anchors, Leave-One-Anchor-Out cannot validate an 8-DOF homography (`0` residual DOF), so promotion beyond translation stays on validated `TIER2_SIMILARITY` unless `allow_unvalidated_4pt_homography=True` is explicitly requested.
- **Dynamic Self-Audit & Anchor Contamination Screening:** Computes dynamic demeaned `anchor_rms_px` (eliminating static offset bias), Leave-One-Anchor-Out cross-validation residuals ($r_{\text{ego}}$), and inter-anchor RMS/coherence anomaly checks ($n \ge 2$ active anchors) to isolate vibrating pedestals (`CONTAMINATED_ANCHOR`). Common-mode spectral overlap between predicted ego-motion and target PSDs flags single-anchor camera-shake leakage as `CONTAMINATED` prior to downstream diagnostics.
- **Parallax Uncertainty Gate (`phasesight/ego_motion/parallax.py`):** Under lateral camera translation $\Delta t_x$, subtracting anchors at unverified depth $Z_a$ from a target at depth $Z_t$ induces depth parallax $\Delta u_{\text{parallax}} = \Delta u_a (Z_a/Z_t - 1)$. Every parallax assessment explicitly records `parallax_bound_kind` (`"MEASURED_COPLANAR"`, `"KNOWN_DEPTH_BOUND"`, or `"UNVERIFIED_HEURISTIC"`). Whenever active `UNKNOWN_DEPTH` anchors experience material camera shake (`> 0.05 px` RMS, `DEGRADED_PARALLAX_UNVERIFIED`), PhaseSight refuses to treat heuristic bounds as valid spatial or physical evidence: `"CROSS_PHASE"`, `"ODS"`, `"PHYSICAL_DISPLACEMENT"`, and `"PHYSICAL_VELOCITY"` are stripped automatically from `MeasurementValidity.permitted_analyses` (retaining pixel-only spectral screening with warning), and measurements escalate to hard rejection (`REJECTED_PARALLAX`) whenever screening error exceeds half of compensated signal RMS or residual regression $R^2 \ge 0.35$.

### 3.4 Multichannel Spatial Dynamics (CSD, Coherence, ODS, MAC & Basic FDD)
- **Hermitian Welch CSD (`phasesight/modal/csd.py`):** Computes ensemble mean-averaged Welch Cross-Spectral Density matrices $G_{xx}(f_k) \in \mathbb{C}^{M \times M}$ (50% Hann overlap, interpolating only isolated `<= 3`-frame transient dropouts without inventing longer signals) so $G_{xx}(f_k)$ remains positive semi-definite with exact window ENBW and Bendat-Piersol effective segments $n_{d,\text{eff}}$.
- **Coherence & Phase Uncertainty:**
  $$\gamma^2_{ij}(f_k) = \frac{|G_{ij}(f_k)|^2}{G_{ii}(f_k)\,G_{jj}(f_k)}, \qquad \sigma_{\Delta\phi,ij}(f_k) \approx \frac{\sqrt{1 - \gamma^2_{ij}(f_k)}}{\sqrt{\gamma^2_{ij}(f_k)}\,\sqrt{2 n_{d,\text{eff}}}}\;\text{(rad)}$$
  Cross-channel phases with $\gamma^2_{ij} < 0.70$, $n_{d,\text{eff}} < 4$, or exceeding rolling-shutter limits are masked (`INCOHERENT_OR_PHASE_INVALID`).
- **Complex ODS & Spatial Baseline MAC (`ods.py`, `baseline.py`):** Extracts scaled complex Operational Deflection Shapes using signed cross-spectral phase $\arg(G_{i,r})$ (verified within `<= 1.5 deg` across `0 deg`, `+45 deg` lead, `-90 deg` lag, and `+/- 180 deg` offsets, Hermitian phase antisymmetry, and Bendat-Piersol noise scaling) referenced to the highest-SNR valid sensor and tracks structural deflection changes against a healthy baseline using Modal Assurance Criterion and L2 amplitude ratio:
  $$\text{MAC}(\boldsymbol{\psi}_{\text{cur}}, \boldsymbol{\psi}_{\text{base}}) = \frac{|\boldsymbol{\psi}_{\text{cur}}^H \boldsymbol{\psi}_{\text{base}}|^2}{(\boldsymbol{\psi}_{\text{cur}}^H \boldsymbol{\psi}_{\text{cur}})(\boldsymbol{\psi}_{\text{base}}^H \boldsymbol{\psi}_{\text{base}})}, \qquad R_{\text{amp}} = \frac{\|\boldsymbol{\psi}_{\text{cur}}\|_2}{\|\boldsymbol{\psi}_{\text{base}}\|_2}$$
- **Broadband-Gated Basic FDD (`fdd.py`, `[Experimental]`):** Performs batched SVD $G_{xx}(f_k) = U_k S_k U_k^H$ and evaluates 3-bin excess energy fraction ($C_3$) and peak-to-shoulder ratio ($\text{P2S}$). Deterministic rotating-machinery tones ($C_3 \ge 0.96$, or $C_3 \ge 0.93 \land \text{P2S} \ge 11\text{ dB}$) are labeled `FORCED_HARMONIC_ODS` rather than structural natural resonances (`NATURAL_MODE_CANDIDATE`), and all outputs carry `"experimental_candidate_only": True` to avoid conflating peak screening with full operational modal identification.

### 3.5 Metrology Validity Envelopes, JCGM Covariance Propagation & Hard Pre-Gate
- **Per-Acquisition `FrequencyEnvelope` (`phasesight/capture.py`):** Dynamically bounds usable frequency and cross-channel phase from measured timestamps $\{t_k\}$, exposure duration $T_{\text{exp}}$, vertical sensor span $|\Delta y|$, and row readout time $t_{\text{row}}$:
  $$f_{\min} = \frac{3}{T_{\text{win}}}, \qquad f_{\max} = \min\!\left(0.42 f_s,\; \frac{0.443}{T_{\text{exp}}}\right), \qquad f_{\text{phase},\max} = \frac{\phi_{\text{tol}}}{2\pi |\Delta y|\, t_{\text{row}}}\;\; (\phi_{\text{tol}} = 5^\circ)$$
  Degrades or strips `CROSS_PHASE` and `ODS` automatically whenever inter-row rolling-shutter skew exceeds `5 deg`, timing jitter IQR exceeds `5%` (hard rejection at `>= 15%`), or dropped frames exceed `2%`. Exposure $\operatorname{sinc}(f T_{\text{exp}})$ deconvolution is blocked strictly beyond its `-3 dB` ceiling ($0.443 / T_{\text{exp}}$).
- **JCGM 100/102 Covariance Uncertainty (`phasesight/metrology/uncertainty.py`):** Separates correlated shared errors (homography/scale uncertainty, LOAO ego-motion residual, Type B parallax, bounded exposure sinc scale) from per-channel independent errors (high-frequency PSD tracking floor bounded by Cramér-Rao $\sigma_I / \sqrt{\text{SSSIG}}$), propagating $u_c^2(y) = \nabla g^T \Sigma \nabla g$ and expanded coverage $U_{95}(y) = k(\nu_{\text{eff}})\,u_c(y)$. Shared calibration scale cancels identically in inter-sensor amplitude ratios $R_{ij} = A_i / A_j$.
- **Empirical Coverage Gate (`phasesight/metrology/coverage.py`):** Evaluates normalized errors $E_n = |y_{\text{opt}} - y_{\text{ref}}| / \sqrt{U_{95,\text{opt}}^2 + U_{95,\text{ref}}^2}$, 95% Prediction Interval Coverage Probability (`PICP`), and OLS calibration slope across paired trials. Unless `PICP in [0.90, 0.98]`, `E_n <= 1.0` on `>= 90%` of `>= 30` independent reference trials, and `slope in [0.95, 1.05]`, uncertainty status remains explicitly tagged `MODEL_ESTIMATED_UNVALIDATED`.
- **Hard Metrology Gate Over ML:** Whenever `MeasurementValidity.validity_state == "REJECTED"` or `"ML_DIAGNOSTICS"` is excluded from `permitted_analyses`, diagnostic orchestration unconditionally short-circuits Layer 2 ML into `MEASUREMENT_REJECTED`.

### 3.6 Two-Layer Diagnostic Architecture
1. **Layer 1 -- Interpretable Optical Spatial Physics (`phasesight/diagnostics/spatial_rules.py`):** Evaluates machine-agnostic optical evidence with zero learned ML parameters: synchronous `1X/2X/3X/0.5X` order elevations (reusing `extract_order_band_summary` from `phasesight/ml/features.py`), spatial `ODS MAC` deviation, baseline-relative amplitude surge, structural foot-vs-housing amplitude ratio / phase discontinuity (soft-foot indicator), and baseline-relative cross-bearing phase shift $\Delta(\Delta\phi_{12})$ (canceling unknown static camera viewing geometry).
2. **Layer 2 -- Local CPU Baseline-Relative `DeltaOrder` ML (`phasesight/ml/`):** Combines an ensemble of calibrated `RBF-SVM` + `ShallowLightGBM` (`5096.51 KB` `.joblib` artifact, `4.6-8.5 ms/sample` CPU latency) trained on noise-clamped harmonic changes ($\Delta 1X, \Delta 2X, \Delta 2X - \Delta 1X, \Delta\text{Sub}, \Delta\text{Half}, \Delta\text{Broadband}$, unlocking $\Delta 3X, \Delta 4X$ as `TIER_2X/3X/4X` frequency bandwidth expands) relative to healthy same-rig baselines. Enforces observability, positive-elevation (`no_positive_order_elevation`), and kNN out-of-distribution / margin gates, emitting six explicit states (`CANDIDATE_MECHANISMS`, `MECHANISM_UNCERTAIN`, `UNKNOWN_FAULT_PATTERN`, `WITHIN_BASELINE`, `OUTSIDE_ENVELOPE`, `MEASUREMENT_REJECTED`) and disclosing its training origin (*Accelerometer-Trained Order Classifier / Domain-Transferred Prior*).

---

## 4. Verified Benchmarks & Quantitative Results

All values below are extracted directly from reproducible scripts and committed audit artifacts under `reports/`.

### 4.1 Synthetic Ground-Truth Metrology Benchmarks
Measured across analytical test suites in `phasesight/synthetic.py`, `tests/`, and [Audit Scorecard Section 3C](reports/v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md):

| Benchmark Scenario | Reference Baseline Comparator | PhaseSight Multi-Point / Calibrated Metric | Verification Criterion & Verdict |
|---|---|---|---|
| **Fourier Sub-Pixel Shift (`u8 + noise sigma=0.5`, `A=0.10-0.50 px`)** | DFT `phase_correlate` (`0.0690-0.1863 px` RMSE, `2/10` pass); single-ROI `upsampled_zncc` (`0.00297-0.00576 px`, `2.07 ms/frame`) | **`ICGN_2D`:** **`0.00083-0.00101 px` RMSE**, gain `1.0013-1.0072`, THD `1.05-1.15%`, **`0.49 ms/frame`** (`upsampled_zncc`: `30/30` Exp 0A pass, `0.0024-0.0045 px`) | `3x-7x` lower error than single-ROI ZNCC; `1000`-frame zero drift (`<= 0.05 px`) |
| **25-Deg Tilted Plane Physical Recovery** | Isotropic center scalar `mm_per_px` (`15.70%` max quadrant RMSE) | **Planar Homography + `J_geom(u0)`:** **`0.0117%`** max quadrant RMSE (`1,340x` reduction) | Exact analytical Jacobian recovers all 4 quadrants `< 1.0%` |
| **0.3-Deg Camera Roll + Projective Shake** | 1-anchor subtraction (`0.7691 px` residual, `-0.44 dB` worse than raw `0.7313 px`) | **`TIER2_SIMILARITY`** (4 anchors, default LOAO guard); **`TIER3_HOMOGRAPHY`** (5 non-collinear anchors: **`0.066 px`** LOAO vs `0.668 px` Tier 2 / `1.308 px` Tier 1; coplanar 4-pt unconstrained `0.0074 px`) | 4 anchors remain on validated `TIER2_SIMILARITY`; `>= 5` anchors unlock LOAO-validated `TIER3_HOMOGRAPHY` |
| **Off-Plane Parallax Trap (`UNKNOWN_DEPTH`, `d=0.35`)** | Unflagged `0.65x` target distortion in naive subtraction | **`REJECTED_PARALLAX`** / **`DEGRADED_PARALLAX_UNVERIFIED`** (`parallax_bound_kind="UNVERIFIED_HEURISTIC"`, strips `ODS`, `CROSS_PHASE`, `PHYSICAL_*`) | Hard metrology gate prevents unverified depth assumptions from presenting as physical or spatial ODS results |
| **ODS Signed Phase & Basic FDD Markers** | Unsigned magnitude or unflagged spectral peaks | `<= 1.5 deg` signed error across `0 / +45 / -90 / +180 deg`; `experimental_candidate_only: True` on all `FddResult` & candidate dicts | Hermitian phase antisymmetry and Bendat-Piersol noise scaling verified in [tests/test_modal_ods.py](tests/test_modal_ods.py) |
| **Rolling-Shutter Phase Skew (`400 px` span, `20 us/row`)** | Unflagged phase distortion | **`DEGRADED`** (`ROLLING_SHUTTER_PHASE_GATED`, `CROSS_PHASE` & `ODS` stripped) | Enforces `<= 5 deg` inter-row skew ceiling (`phase_f_max_hz`) |
| **External Reference Runner (Synthetic 60 Hz Video vs 200 Hz Phyphox CSV)** | Fixed `+0.12 s` asynchronous logger skew | Lag aligned (`|dt - 0.12s| < 0.02s`), freq error `<= 0.0045 Hz`, **`ODS MAC = 0.999996`**, `N=34` windows **`PICP = 0.912`**, **`E_n <= 1.0 = 0.912`** | Verified end-to-end in [tests/test_metrology.py](tests/test_metrology.py) via [validate_against_reference.py](tools/benchmarks/validate_against_reference.py) |

### 4.2 High-Speed Optical Rotor Benchmark (`Kang et al. 2025`, 500 FPS vs. 1,000 Hz Eddy-Current Probes)
Dataset: 15 Phantom high-speed AVI clips (`1280 x 800`, 500 FPS physical / 100 FPS container PTS, 9 steady-speed + 6 ramp-ups) paired against 4-channel eddy-current displacement sensors (`1,000 Hz`, `mm`; `data/rotor_dataset/`), audited in [Rotor Comparative Scorecard](reports/v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md), [Real Optical Benchmark Report](reports/v2_benchmark/V2_REAL_OPTICAL_BENCHMARK_REPORT.md), [Reference Validation Report](reports/v2_benchmark/1000rpm_unb1_REFERENCE_VALIDATION.md), and [Sub-Pixel Comparison](reports/ml_audit/SUBPIXEL_UPGRADE_COMPARISON.md):

| Benchmark Dimension | Observed Measurement & Ground-Truth Comparison |
|---|---|
| **Tracking & Edge Aperture Selection** | **`100.0%`** valid frames across all 9 steady conditions (`1000/2000/3000 RPM x Unb1-3`, mean `ZNCC = 0.9859` on `T1`); horizontal shaft-edge sensors automatically engage `DIRECTIONAL_1D` (`UNOBSERVABLE_APERTURE` axial masking). |
| **1X Synchronous Frequency Agreement** | On template-aligned rotor targets with physical `--fps 500` override: **`T1 vs Eddy Ch2`** mean `|Delta f| = 0.050 Hz` (`ICGN_2D` sync 1X, `37.07 dB` mean SNR) and `0.042-0.043 Hz` (`upsampled_zncc`); **`T3 vs Eddy Ch4`** sync 1X achieves **`mean |Delta f| = 0.030 Hz`** (`max 0.071 Hz`). |
| **Velocity PSD Similarity (`upsampled_zncc`)** | Velocity PSD cosine similarity against unsaturated eddy Ch1/Ch4: **`0.9931` (`1000 RPM`)**, **`0.9996` (`2000 RPM`)**, and **`0.8587` (`3000 RPM`; `Unb3 Target_C: 0.9981`)**. |
| **Axial Glint Immunity & Severity Monotonicity** | Naive template correlation suffers `0.12-0.18 px` specular axial glint along the shaft, inverting `3000 RPM` unbalance RMS ordering (`0.177 -> 0.149 -> 0.129 px`). Fixed-reference `ICGN_2D` holds axial glint to `0.026-0.031 px` and restores strict **`Unb1 < Unb2 < Unb3`** monotonicity at `3000 RPM` (`0.0640 -> 0.0772 -> 0.0926 px`). |
| **Spatial ODS vs 4-Ch Eddy Array (`1000rpm-Unb1`)** | Running [validate_against_reference.py](tools/benchmarks/validate_against_reference.py) on 4 shaft spans vs 4 eddy probes (pixel-domain, `PIXEL_ONLY` disclosed): `dt = -0.0340 s (|r| = 0.675)`, spatial **`ODS MAC = 0.9477`** at `35.156 Hz`, `T4` vs `Ch1` `33.326 vs 33.318 Hz` (`0.03%`), `T1` vs `Ch2` `16.821 vs 16.728 Hz` (`0.55%`). |
| **Safety & Container Traps Intercepted** | Detects `100 FPS` container PTS compression (`5.0x` frequency error without `--fps 500`), maintains strict `PIXEL_ONLY` unit honesty (zero uncalibrated `mm` claims), flags synchronous `33.3 Hz` bedplate resonance at `2000 RPM` (`CONTAMINATED_ANCHOR`, `REJECTED_PARALLAX`), and isolates vibrating `A2` pedestal when 3 anchors are supplied (`1000/3000 RPM`). |

<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Optical vs 1000 Hz Eddy-Current Probe Spectral and Frequency Agreement" width="84%" />
</p>

### 4.3 Calibrated Optical-vs-Accelerometer Benchmark (`LADISK Printer-Bed`, Zenodo `21476609`)
Dataset: Suspended Prusa i3 MK3S printer bed (`254 x 240 mm`) excited out-of-plane (`60-300 Hz` 2 s logarithmic sine sweep), captured sequentially by two Photron FASTCAM SA-Z camera views (`1000 fps`, `384 x 384`, `100 us` shutter) and a hardware-triggered PCB 288D01 impedance head (`25,600 Hz`, DOI `10.5281/zenodo.21476609`). Validated via [validate_ladisk_printer_bed.py](tools/benchmarks/validate_ladisk_printer_bed.py) and logged in [LADISK Printer-Bed Validation Report](reports/v2_benchmark/LADISK_PRINTER_BED_VALIDATION.md):

| Verification Aspect | Quantitative Result & Technical Finding |
|---|---|
| **Intrinsic & Planar Calibration** | `29/29` checkerboard frames (`6x4` inner corners, `20.0 mm` squares at `768x768`): **`reprojection_rmse_px = 0.0861 px`** (`fx = 2144.23`, `fy = 2141.66 px`); scaled `384x384` `RMSE = 0.0431 px`. ArUco planar homographies: `0.0000 px` (`view_0`, 4 markers, tilt `35.25 deg`, `t_z = 804.7 mm`) and `0.1912 px` (`view_1`, 6 markers, tilt `27.86 deg`, `t_z = 696.8 mm`); `3D solvePnP` `RMSE = 0.1193 px` / `0.2034 px`. |
| **Tracking, Basic FDD & Stereo Sanity** | **`100.0%`** valid frames across all `25` grid points x `2,000` frames (`mean ZNCC = 0.9987` / `0.9984`). Basic FDD (`60-320 Hz`) classifies 100% of extracted swept peaks cleanly as `NATURAL_MODE_CANDIDATE` (`c3 <= 0.56`). Sequential 2-view stereo DLT across all `25` points achieves **`0.00121 px` mean epipolar residual** (`max 0.00224 px`), confirming pure out-of-plane `dZ = 0.0233-0.0622 mm RMS` vs negligible in-plane `0.00410 mm`. |
| **Cross-View 25-Pt ODS MAC** | Between independent `view_0` and `view_1` projections: **`MAC = 0.8097`** (`77.5 Hz`, coh `0.888/0.862`), **`MAC = 0.8830`** (`126.5 Hz`, coh `0.955/0.952`), **`MAC = 0.6317`** (`214.5 Hz`, coh `0.676/0.601`). |
| **FRF Resonance & Spectral Cosine (`50-350 Hz` Band)** | Driving region `(125.0, 166.7) mm` vs hardware `acc`: **`0.0 Hz`** FRF peak error across all 3 modes in both views (`76.5, 126.5, 221.0 Hz` in `view_0`; `77.0, 126.5, 215.5 Hz` in `view_1`), **`0.9206-0.9955` band spectral cosine**, and **`-0.8717` / `-0.957` waveform correlation**. |
| **Physical Gaps & Unit Disclosures** | (1) **Cord-suspension pendulum sway (`2-7 Hz`)** dominates unfiltered PSDs (`validate_against_reference` without `[50, 350] Hz` bandpass locks onto `1.95-2.01 Hz` sway). (2) **Monocular planar `J_geom(u0)` vs out-of-plane `dZ`:** assuming `z=0` under oblique `35.25 deg / 27.86 deg` views yields `0.66x / 0.58x` of true out-of-plane `dZ`, empirically demonstrating why monocular planar calibration requires known pose `du/dZ` vectors or stereo triangulation for `Z` flexure. (3) **Zenodo `21476609` unit ambiguity & coverage:** under `[g]` (`9.80665 m/s^2`), optical `dZ` agrees within `0.62x-1.51x` (`view_1` FRF `0.975x` at `126.5 Hz`, RMS `1.010x` at `215.5 Hz`) with `N=34` window `PICP = 0.765` / `E_n <= 1.0 = 0.765` (`OLS slope = 1.153, R^2 = 0.911`), whereas literal `[m/s^2]` produces a uniform `6.12x-14.80x` (`~9.8x`) offset (`PICP = 0.294`). Coverage state stays strictly `MODEL_ESTIMATED_UNVALIDATED`. |

### 4.4 PoliTo CAMELOT 3-Storey Multi-Accelerometer Benchmark Status (Zenodo `10412857`)
Dataset inspected: Politecnico di Torino EEDLab CAMELOT 3-storey aluminum benchmark frame (`0.9 m` height, `Z = 0.3, 0.6, 0.9 m`, `0.4 x 0.4 m` plan, `200 Hz` multi-floor PCB accelerometers synchronized with Canon `EOS 1100D` `.MOV` videos, `DOI 10.5281/zenodo.10412857`, `CC-BY-4.0`). Documentation files (`readme.txt`, `Dataset Description.pdf`, `aluminum.pdf` Metra EN AW-6060) and all `29` non-directory signal/video archive paths inside the `3.87 GB` `FOLDERS.zip` archive were indexed prior to an upstream Zenodo transfer restriction (`HTTP 504 Gateway Time-out` on byte-range seeks followed by `HTTP 403 Forbidden`, Reference `d40a7f771fefa71635f2c2806d184e34`). The validation harness [validate_polito_camelot.py](tools/benchmarks/validate_polito_camelot.py) and honest blocked-status report [PoliTo CAMELOT Validation Report](reports/v2_benchmark/POLITO_CAMELOT_VALIDATION.md) are ready to execute 3-floor Optical-vs-Hardware-Accelerometer `MAC` as soon as `C_Impulsive/` is placed locally under `data/polito_camelot/FOLDERS/`.

### 4.5 Negative Controls & Portable Benchmark (`data/portable/`)
Verified in [Real Optical Benchmark Report](reports/v2_benchmark/V2_REAL_OPTICAL_BENCHMARK_REPORT.md) and [Experiment 3 Optical ML Report](reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md):

| Clip (`640x360`, `60 FPS`, `600 frames`) | Multi-Point Mesh Mode | Single-Point Screening Mode |
|---|---|---|
| `baseline.mp4` (`8.5 Hz`) | `100.0%` valid (`ZNCC = 0.895`), `DEGRADED` (`UNQUANTIFIED`), `8.50 Hz`, `0.1357 px` RMS | `X`: `VALID`, `8.50 Hz`, `0.1682 px` RMS (`Y` orthogonal: `0` leakage) |
| `changed.mp4` (`+15.7 dB` 2X) | `100.0%` valid (`ZNCC = 0.889`), **`1.831x`** L2 surge (`2.03x` wide-box ODS ratio, `MAC = 0.9973`), Layer 1 `EVIDENCE_AVAILABLE` | `CANDIDATE_MECHANISMS` -> **`misalignment (63.3%)`** (`TIER_2X`, `4.82 ms`, `d2X = +15.65 dB`) |
| `camera_only.mp4` (`20.08 Hz` shake) | **`REJECTED`** (`CONTAMINATED_ANCHOR`, `EXCESSIVE_CAMERA_SHAKE`), `INSUFFICIENT_COHERENCE`, **Layer 2 ML = `MEASUREMENT_REJECTED` (`0` fault hypotheses)** | **`MEASUREMENT_REJECTED`** (`[]` candidates) blocked in `0.15 ms` |

### 4.6 Cross-Machine Contact Accelerometer ML Transfer (`DeltaOrder SoftVotingEnsemble`)
Evaluated offline in [model_card.json](models/model_card.json) and [Experiment 2C Qasim Report](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md) (**explicitly scoped to contact accelerometer spectra, distinct from optical validation**):

| Machine & Split Scope | Feature Mode | Sample Count | `SoftVotingEnsemble` Macro-F1 | Physics Rule Macro-F1 | Comparator Without Baseline |
|---|---|---:|---:|---:|---:|
| **Machine 1: `MAFAULDA` Speed / Severity CV (`50 kHz`, 49 speeds)** | Baseline-Relative `DeltaOrder` | `4,986` (`831` runs) | **0.813 / 0.812** | `0.676` | `0.764 / 0.773` (within-rig) |
| **Zero-Shot `MAFAULDA -> Brito V3` (`25 kHz`)** | Baseline-Relative `DeltaOrder` | `4,200` | **0.999** | `0.989` | **0.336** (`Ensemble`, standalone) |
| **Reverse Zero-Shot `Brito V3 -> MAFAULDA`** | Baseline-Relative `DeltaOrder` | `4,986` | **0.774** | `0.676` | **0.513** (`Ensemble`, standalone) |
| **`Brito V3` Installation LOOCV (unbal / misalign / loose)** | Baseline-Relative `DeltaOrder` | `6,300` ch (`15` rigs) | **1.000 Inst F1** (`0.855 ch`) | `0.556 Inst F1` | `1.000 Inst F1` (`0.853 ch`, standalone) |
| **Cold 3rd Machine: `Qasim & Almubarak 2026` (`600/900/1200 RPM`) -- `TIER_2X`** | Baseline-Relative `DeltaOrder` | `9,504` fault win (`3,545` files) | **0.963** (**1.000** run F1) | `0.956` | `0.630` (`Standalone Ratio Rule`) |
| **Cold 3rd Machine: `Qasim 2026` -- `TIER_3X` / `TIER_4X`** | Baseline-Relative `DeltaOrder` | `9,504` fault win | **0.983** / **0.987** (**1.000** run F1) | `0.951 / 0.955` | `0.630` (`Standalone Ratio Rule`) |

> **ML Audit Disclosures:** (1) On `Qasim 2026` `TIER_3X`, raw 3-class argmax predicted `looseness` on `1,566 / 4,800` `900 RPM` unbalance windows (`0.812` raw 3-class acc) due to harmonic leakage raising `DeltaHalf`; both `TIER_2X` (`0.963`) and `TIER_4X` (`0.948` 3-class / `0.987` 2-class) resolve this when `Delta4X` is observable. (2) Bearing fault spectra (`n = 360` MAFAULDA OOD channels) achieve **`30.3%` (`TIER_2X`) -> `38.6%` (`TIER_3X`) -> `47.2%` (`TIER_4X`)** rejection under the calibrated OOD gate while retaining `99.6%` of in-distribution faults at `TIER_2X`; rolling-element bearing diagnostics remain strictly out of scope.

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation" width="90%" />
</p>

### 4.7 Apple Silicon M1 (8 GB Unified RAM) Hardware Profile
Benchmarked on `macOS arm64` (Python 3.13.15, `120` timed 1080p frames) via [bench_virtual_mesh.py](tools/benchmarks/bench_virtual_mesh.py) and logged in [m1_hardware_profile.json](reports/v2_benchmark/m1_hardware_profile.json):

| Mode | Active Sensors `M` | Subset Size | Throughput (FPS) | Mean (ms/frame) | p95 (ms) | p99 (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory-Only Track | `4` | `31x31` | `775.04` | `1.290` | `1.334` | `1.407` | `118.05` |
| Memory-Only Track | `8` | `31x31` | `383.49` | `2.608` | `2.722` | `2.830` | `118.33` |
| Memory-Only Track | `16` | `31x31` | `191.01` | `5.235` | `5.362` | `5.459` | `118.73` |
| Memory-Only Track | `32` | `31x31` | `95.22` | `10.502` | `10.677` | `10.759` | `119.03` |
| Memory-Only Track | `64` | `31x31` | `47.27` | `21.154` | `21.441` | `21.505` | `120.56` |
| 1080p H.264 MP4 Decode + Track | `4` | `31x31` | `228.95` | `4.368` | `5.422` | `5.516` | `173.80` |
| 1080p H.264 MP4 Decode + Track | `8` | `31x31` | `168.37` | `5.939` | `6.564` | `6.676` | `175.30` |
| 1080p H.264 MP4 Decode + Track | `16` | `31x31` | `106.96` | `9.349` | `9.570` | `9.711` | `172.34` |
| 1080p H.264 MP4 Decode + Track | `32` | `31x31` | `57.53` | `17.381` | `17.736` | `17.853` | `173.08` |
| 1080p H.264 MP4 Decode + Track | `64` | `31x31` | `29.62` | `33.756` | `38.056` | `44.661` | `174.92` |
| 1080p H.264 MP4 Decode + Track | `4` / `8` / `16` / `32` / `64` | `45x45` | `241.90` / `153.87` / `92.22` / `50.39` / `26.50` | `4.134`–`37.739` | `4.416`–`38.319` | `4.551`–`38.455` | `172.53`–`180.08` |

*(Under `PHASESIGHT_HOSTED_DEMO=true`, frame-by-frame crop streaming in the motion magnifier limits memory so backend RSS remains within Render Free's 512 MB constraint; see [HOSTED_DEMO_DEPLOY.md](docs/HOSTED_DEMO_DEPLOY.md).)*

---

## 5. Quickstart, CLI Usage, API Overview & Testing

### Installation & Launching the Workstation

#### Option A: Local Python (`>= 3.11`) + Next.js Workstation (`Node >= 20`)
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
- Workstation UI: `http://localhost:3000` (includes Co-Planar Optical Calibrator at `/target`)
- FastAPI Backend & Swagger OpenAPI Docs: `http://localhost:8000/docs`

#### Option B: Docker Compose Stack
```bash
docker compose up --build
```

### Headless CLI Workflows (`phasesight.cli`)

```bash
# 1. Multi-Point Virtual Sensor Mesh inspection + export audit ZIP bundle
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect-mesh data/portable/changed.mp4 \
  --mesh-config path/to/sensors.json \
  --calibration path/to/calibration.json \
  --rpm 510 \
  --ods-freq 8.5 17.0 \
  --export-bundle output/audit_bundle.zip \
  --out output/mesh_report.json

# 2. Single-Point Screening Mode with baseline comparison
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --rpm 510 \
  --mm-per-px 0.05 \
  --out output/inspect_report.json

# 3. Deterministic physics & negative-control validation matrix
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli validate --test all

# 4. External reference validation runner (Phyphox / LADISK / PoliTo / Eddy-Current CSVs)
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_against_reference.py \
  --video <video_path> \
  --ref-csv <reference_csv> \
  --sensors-json <sensors_json> \
  --calibration-json <calibration_json> \
  --out-dir reports/v2_benchmark

# 5. Re-run LADISK Printer-Bed calibrated benchmark (requires dataset in data/ladisk_printer_bed/)
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_ladisk_printer_bed.py

# 6. Run PoliTo CAMELOT 3-storey multi-accelerometer benchmark (requires data/polito_camelot/FOLDERS/)
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_polito_camelot.py
```

### REST & WebSocket API Endpoints (`backend/`)

| Group | Method & Path | Summary |
|---|---|---|
| **Health & Assets** | `GET /api/v1/health`, `GET/POST /api/v1/assets`, `PATCH/DELETE /api/v1/assets/{id}` | Engine status, registered machine metadata & ROIs |
| **Video Helpers** | `GET /api/v1/videos/presets`, `POST /api/v1/videos/preview`, `POST /api/v1/videos/check-rois` | Preset clips, frame extraction, preview ROI texture check |
| **Calibrations** | `POST /api/calibrations/intrinsics`, `POST /api/calibrations/planar`, `GET /api/calibrations` | Checkerboard `K/D` estimation, planar homography & `J_geom` preview |
| **Multi-Point Mesh & ODS** | `POST /api/mesh/preview-texture`, `POST /api/runs/mesh`, `GET /api/runs/mesh/{id}/ods`, `GET /api/runs/mesh/{id}/export-bundle`, `GET/POST /api/baselines/spatial` | Texture pre-gate, background batch mesh run, interactive frequency ODS, `.zip` audit export & healthy `SpatialBaseline` |
| **Single-ROI Runs & Baselines** | `POST /api/v1/runs/analyze`, `POST /api/v1/runs/analyze-demo-preset`, `GET /api/v1/runs`, `GET/POST /api/v1/baselines/build` | Single-ROI batch inspection, 1-click demos & `Median +/- MAD` baseline |
| **Diagnostics & Magnifier** | `GET /api/v1/diagnostics/model-card`, `POST /api/v1/diagnostics/evaluate`, `POST /api/v1/diagnostics/evaluate-live`, `POST /api/v1/diagnostics/magnify` | Model disclosures, metrology-gated fault inference, Laplacian WebP magnification |
| **Live Sessions & WS** | `GET /api/v1/sessions/active`, `POST /api/v1/sessions`, `POST /api/v1/sessions/mesh/start`, `POST /api/v1/sessions/mesh/{id}/ods-freq`, `/ws/v1/sessions/{id}/{ingest,telemetry}`, `/ws/v1/sessions/mesh/{id}`, `/ws/v1/mesh/{id}/progress` | Real-time webcam, RTSP & paced replay streaming for single-ROI and `M <= 8` mesh telemetry |

### Automated Test & End-to-End Verification

```bash
# Full scientific, API, metrology, calibration, DIC & storage test suite
MPLCONFIGDIR=/tmp .venv/bin/pytest -v

# Frontend TypeScript check & production build
cd frontend && ./node_modules/.bin/tsc --noEmit && npm run build && cd ..

# Full Chromium Playwright E2E workflows (Multi-Sensor Mesh UI + Single-ROI Webcam/Batch)
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_v2_mesh_ui_e2e.py
MPLCONFIGDIR=/tmp .venv/bin/python scripts/test_browser_ui.py
```

---

## 6. Scientific Boundaries, Metrology Honesty & Roadmap

- **No Standards Compliance Claim:** PhaseSight does not claim ISO 20816, ISO 13373, or accredited formal GUM calibration compliance. Optical velocity indicators are non-certified band-limited estimates derived from tracked displacements inside the computed `FrequencyEnvelope`.
- **Optical Bandwidth vs. Contact Piezoelectric Accelerometers:** Standard camera framerates constrain usable frequency to `<= 0.42 * FPS` (`~25.2 Hz` @ 60 FPS; `~210 Hz` @ 500 FPS; `~420 Hz` @ 1,000 FPS). While cameras provide superior sub-pixel SNR at low structural frequencies (`0.5-10 Hz`) without mounting mass or double-integration noise, **high-frequency rolling-element bearing spalling and gear-mesh diagnostics (`> 1 kHz`) remain outside standard camera bandwidth** and require IEPE contact accelerometers.
- **Monocular Out-of-Plane Limitation:** Monocular planar homography calibration (`H_px_to_mm`, `J_geom`) measures motion strictly in the calibrated plane (`z = 0`). As demonstrated on the oblique LADISK printer-bed cameras (`35.25 deg / 27.86 deg`), monocular `J_geom` cannot substitute for stereo triangulation or calibrated out-of-plane `solvePnP` sensitivity vectors when pure normal flexure (`dZ`) dominates.
- **Rolling-Shutter Cross-Channel Phase Ceiling:** Uncompensated rolling-shutter cameras introduce cross-row temporal phase skew (`Delta_phi_RS = 2 * pi * f * |Delta y| * t_row`), causing automatic stripping of `CROSS_PHASE` and `ODS` when cross-row skew exceeds `5 deg`.
- **Uncertainty Validation Disclosure:** Analytical Type A/B JCGM bounds remain labeled `MODEL_ESTIMATED_UNVALIDATED` across UI, API, and audit reports until empirical coverage across `>= 30` independent unambiguously calibrated hardware trials satisfies `PICP in [0.90, 0.98]`, `E_n <= 1.0 >= 90%`, and `OLS slope in [0.95, 1.05]`.

### Future Work
1. **Empirical Multi-Axis Hardware Coverage Campaign:** Paired synchronized IEPE / ADXL355 reference campaigns (`>= 30` co-planar trials across global-shutter hardware) to qualify `EMPIRICALLY_VALIDATED` status cleanly.
2. **Encoder-Synchronized Stroboscopic Acquisition (PT-ETS):** Phase-triggered pulsed illumination for aliasing high-speed shaft harmonics onto modest-FPS global-shutter sensors.
3. **Hybrid Camera + Single IEPE Sensor Fusion & Stereo 3D DIC:** Combining full-field optical deflection shapes (`< 500 Hz`) with a single stud-mounted high-frequency IEPE channel (`1-15 kHz` bearing envelope), alongside calibrated stereo camera triangulation for true out-of-plane `dZ` dynamics.
4. **Recording-Disjoint Optical ML Training & Industrial Export:** Training dedicated multi-point optical classifiers once large labeled optical fault campaigns exist, plus optional OPC-UA / MQTT edge telemetry exporters.

---

## License

MIT License -- see [LICENSE](LICENSE).
