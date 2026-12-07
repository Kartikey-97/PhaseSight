# PhaseSight -- Optical Vibration Metrology & Mechanical Fault Diagnostics

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Local Execution: 100% CPU](https://img.shields.io/badge/Runtime-100%25%20Local%20CPU-38BDF8.svg)](phasesight/ml/inference.py)
[![Python 3.11+ | Next.js 16](https://img.shields.io/badge/Stack-Python%203.11%2B%20%7C%20Next.js%2016-10B981.svg)](pyproject.toml)

PhaseSight is a local-first, CPU-only optical vibration metrology workstation that turns industrial camera, high-speed, RTSP, or live webcam footage into calibrated multi-point displacement waveforms, cross-spectral deflection shapes, transient Campbell order maps, and JCGM-structured uncertainty bounds without mounting contact sensors on the machine. Conventional computer-vision motion tools routinely misreport vibrations under out-of-plane depth parallax, projective tilt, rolling-shutter scanline skew, cumulative frame-to-frame drift, or vibrating camera mounts. PhaseSight embeds automated structure-tensor texture qualification, Leave-One-Anchor-Out ego-motion auditing, and mathematical validity gates directly into its measurement pipeline, refusing compromised spatial phase or downstream AI fault hypotheses instead of hallucinating machine health.

<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/01_inspect_dark_vibefield.png" alt="PhaseSight Inspect Workspace showing AutoMesh virtual sensors, smooth thin-plate-spline Convex-Hull VibeField with iso-contours and deformed lattice wireframe, Harmonic Fingerprint, and Layer 1 optical physics" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/01b_inspect_real_rotor.png" alt="PhaseSight Inspect Workspace on 500 FPS Kang high-speed steel rotor with automated 1D_DIRECTIONAL aperture gating and 1D shaft mode-shape ribbon" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/04_runup_campbell_dark.png" alt="PhaseSight Run-Up Workspace showing multi-point STFT Campbell spectrogram synchronized at 34.3 Hz resonance crossing to a localized VibeField slice" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/06_disturbance_lab_rejected.png" alt="PhaseSight Disturbance Lab injecting physical shake, defocus, and rolling-shutter skew until metrology gates engage REJECTED and Hard AI Interlock" width="49%" />
</p>
<p align="center">
  <img src="reports/e2e_screenshots/ui_audit/05_live_monitor_mesh.png" alt="PhaseSight Live Multi-Sensor Monitor streaming real-time 500 FPS global-shutter rotor replay with circular ring buffer and live Welch ODS" width="49%" />
  <img src="reports/e2e_screenshots/ui_audit/02_inspect_light_alabaster.png" alt="PhaseSight Spatial Alabaster light theme preserving a deep obsidian optical viewfinder for high-contrast glare-free inspection" width="49%" />
</p>

## At a Glance

| Dimension | Specification & Verified Implementation |
|---|---|
| **Video & Stream Inputs** | `MP4`, `AVI`, `MOV`, Photron `MRAW`, live browser `getUserMedia` webcam (`WebSocket`), RTSP/IP camera streams, explicit `--fps` container override |
| **Optical Tracking & AutoMesh** | Integral-image `AutoMesh` (`21/31/45 px` CRLB selection), exact cubic B-spline `ICGN_2D` (`0.00083 px` RMSE), `DIRECTIONAL_1D`, Guizar-Sicairos `UPSAMPLED_ZNCC`, fixed-ref `PYRLK` |
| **Geometric Calibration** | Multi-view checkerboard `K/D` coordinate undistortion, `>= 4`-pt projective `H_px_to_mm` + `4x Loupe` modal, exact `2x2` Jacobian `J_geom(u0)` (`0.0117%` error at `25 deg` tilt) |
| **Spatial & Transient Engines** | Mean-averaged Hermitian Welch CSD, signed ODS, MAC, candidate Basic FDD, multi-point STFT & Campbell (`STFT_RPM_SLICED_ORDER_TRACKING`), TPS RBF `Convex-Hull VibeField` & 1D spine ribbon |
| **Integrity & Hard ML Interlock** | Per-acquisition `FrequencyEnvelope` (`0.42 * FPS` / `0.443 / T_exp` / `5 deg` rolling-shutter phase cap), LOAO tiering (`>= 5` anchors for homography), `PARALLAX_EXCEEDS_SNR`, `MEASUREMENT_REJECTED` |
| **Disturbance Lab & Audit Exports** | In-pipeline physical shake, roll, defocus, flicker, frame drop, and scanline rolling-shutter boundary sweeps; SQLite + `.npz` + SHA-256 `.zip` audit bundles (`manifest.json` + `displacements.csv`) |
| **Diagnostics & Compute Budget** | Zero-ML Layer 1 spatial physics rules + `5.10 MB` CPU `SoftVotingEnsemble` (`4.6-8.5 ms/sample`); sustains `228.95 FPS` (`M=4`) / `168.37 FPS` (`M=8`) 1080p H.264 decode+track on Apple M1 (8 GB) |

---

## 1. Workstation Capabilities

PhaseSight delivers single-point screening and sparse multi-sensor metrology inside one unified Next.js 16 precision workstation paired with a stateless FastAPI/WebSocket backend and headless Python CLI. Five primary task workspaces and one interactive evaluation walkthrough cover the full measurement lifecycle:

- **Inspect (`InspectWorkspace`):**
  - **AutoMesh Intelligence:** Scans Frame 0 with single-pass integral Scharr gradients, Laplacian sharpness, and saturation integrals to propose spatially distributed targets (`<= 12`) and candidate anchors (`<= 4`), selecting the tightest `(21, 31, 45) px` window satisfying the Cramér-Rao tracking floor, verifying burst trackability via ZNCC (`min_zncc=0.70`, `>= 80%` valid frames), and marking all proposed anchors `UNKNOWN_DEPTH` (`requires_user_confirmation=True`) until confirmed.
  - **Co-Planar Optical Calibration (`4x Loupe` Modal & `/target`):** Interactive sub-pixel crosshair loupe fitting checkerboard intrinsics (`K, D`) and projective planar homography (`H_px_to_mm`), enforcing `<= 1.5 px` reprojection RMSE and propagating operator `physical_scale_rel_unc` (emitting `CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` rather than fabricating a tolerance when omitted). Includes a standalone printable fiducial generator at `/target`.
  - **Bounded Convex-Hull VibeField & 1D Shaft Ribbon:** Renders smooth thin-plate-spline `RBFInterpolator` surfaces over `Re(z)` and `Im(z)` strictly clipped inside the measured sensor `ConvexHull` (`NaN` outside; zero extrapolation), layered with luminance-preserving `Phase`, `Amplitude`, and `Δ Baseline` overlays, marching-squares iso-contours (`±25%, ±50%, ±75%` + dashed `0` nodal line), and an animated sinusoidal deformed wireframe lattice (`Mesh` toggle). Collinear arrays (`COLLINEAR_1D_SUPPORT`) automatically switch to an ordered 1D shaft mode-shape ribbon.
  - **Harmonic Phase-Reticle Fingerprint & Quarantined Magnifier:** Displays `0.5X` through `4X` plus broadband (`BB`) harmonic bars annotated with relative ODS phase-polarity dots (`0 / 90 / 180 deg`) and hashed regions beyond `f_max`, alongside an isolated 3-level Laplacian WebP motion magnifier (`<= 0.43 * FPS`, never fed back into tracking, DSP, or ML).
  - **Two-Layer Diagnostics Ledger:** Presents **Layer 1 (`Physics ZERO ML`)** optical ratios and cross-bearing shifts in a separate tab from **Layer 2 (`AI Prior`)**, where the `Hard AI Interlock` physically locks fault ranking (`MEASUREMENT_REJECTED`) whenever metrology gates trip.
- **Run-Up (`RunupWorkspace`):**
  - Computes synchronized multi-point complex Hann STFT spectrograms (`75%` overlap, parabolic sub-bin ridge tracking) across transient speed sweeps.
  - Supports both `TACHOMETER_ASSISTED` mode (explicitly tagged `STFT_RPM_SLICED_ORDER_TRACKING`, extracting `1X–4X` curves and resonance crossings) and `TACHOMETER_LESS_RIDGE_ESTIMATE` mode (autonomous ridge + stationary structural-band detection with explicit RPM caveat).
  - Clicking any `(t, f)` spectrogram cursor or resonance crossing triggers coherent multi-slice transient ODS extraction onto the localized VibeField preview.
- **Live (`LiveWorkspace`):**
  - Streams up to `M <= 8` concurrent virtual sensors in real time using constant-memory circular ring buffers (`MeshRingBuffer`), incremental Welch CSD matrices, live multi-channel `|Δr|` oscilloscopes, and live unclipped `95% U95` readouts over WebSocket (`/ws/v1/sessions/mesh/{session_id}`).
  - Paced Replay mode defaults shutter handling to `"GLOBAL"` for verified global-shutter benchmarks (`rotor_*`, `portable_*`), whereas Browser Camera (`getUserMedia`) strictly defaults to `"ROLLING"` so inter-row cross-phase limits remain enforced automatically; also ingests RTSP/IP streams with exponential reconnect backoff.
- **Disturbance (`DisturbanceWorkspace`):**
  - Synthesizes true physical optical/timing degradations onto recorded clips using lossless `HFYU` intermediate transport—camera translation shake (`px`), in-plane camera roll (`deg`), Gaussian optical defocus (`sigma px`), sinusoidal illumination flicker, stochastic frame drops with propagated timestamps, and multi-frame rolling-shutter scanline skew (`us/row`)—and sweeps any parameter into a live `VALID -> DEGRADED -> REJECTED` Operating Boundary Curve proving honest self-rejection.
- **Assets & Guided Demo (`AssetsWorkspace`, `AppShell`):**
  - Manages machine assets, `Median +/- MAD` statistical baselines, persisted `SpatialBaseline` complex ODS records (`MAC` + L2 amplitude ratio), validity-filtered audit histories (`All`, `VALID`, `DEGRADED`, `REJECTED`), and one-click SHA-256 checksummed `.zip` audit bundle downloads (`manifest.json` + `displacements.csv`).
  - Features a 4-step interactive **Guided Demo** ribbon (`1 AutoMesh & VibeField`, `2 Transient Run-Up`, `3 Evidence Diagnosis`, `4 Break the Measurement`) and seamless toggling between **Spatial Obsidian** (default dark instrument theme) and **Spatial Alabaster** (high-contrast daylight UI with persistent dark optical viewfinder).

---

## 2. System Architecture & Repository Map

Deterministic optical physics, signal processing, metrology, storage, and diagnostics live strictly inside `phasesight/`. The FastAPI server (`backend/`) handles schema validation and asynchronous orchestration, while Next.js (`frontend/`) remains a zero-math rendering shell.

```text
  [Video / Stream Ingest]  phasesight/capture.py, video.py, monitoring/
                 |  Single-pass grayscale frames, timestamps, shutter/exposure envelope
                 +-----------------------------------------------+
                 v                                               v (Optional)
  +-------------------------------+               +---------------------------------+
  | Geometric Calibration         |               | Frame-0 AutoMesh Proposal       |
  | phasesight/calibration/       |               | phasesight/virtual_sensors/     |
  | (intrinsics K/D, planar H,    |               | (integral SSSIG/CRLB, ZNCC      |
  |  exact 2x2 J_geom(u0))        |               |  burst check, farthest coverage)|
  +---------------+---------------+               +----------------+----------------+
                  | H_px_to_mm, J_geom, u_cal                      | VirtualSensorSpec mesh
                  |                                                v
                  |                               +---------------------------------+
                  |                               | Multi-Point & Single-ROI DIC    |
                  |                               | phasesight/tracker.py +         |
                  |                               | phasesight/virtual_sensors/     |
                  |                               | (tensor gate, B-spline ICGN_2D, |
                  |                               |  1D_DIR, uZNCC, PYRLK)          |
                  |                               +----------------+----------------+
                  |                                                | Raw (dx_i(t), dy_i(t)) + ZNCC_i(t)
                  |                                                v
                  |                               +---------------------------------+
                  |                               | Multi-Anchor Ego-Motion & LOAO  |
                  |                               | phasesight/ego_motion/          |
                  |                               | (Tier 1/2/3 IRLS/RANSAC, LOAO   |
                  |                               |  >=5-pt gate, Parallax / Contam)|
                  |                               +----------------+----------------+
                  |                                                | Compensated px + LOAO residual
                  +----------------------+-------------------------+
                                         v
                  +-----------------------------------------------------------------+
                  | JCGM GUM Uncertainty & Hard Metrology Gate                      |
                  | phasesight/metrology/                                           |
                  | (FrequencyEnvelope, J*Sigma*J^T, nu_eff, U95, Coverage Audit,   |
                  |  VALID / DEGRADED / REJECTED -> permitted_analyses strip gate)  |
                  +----+------------------------------------+------------------+----+
                       |                                    |                  |
                       v                                    v                  v
  +-------------------------------+  +-------------------------------+  +---------------------------+
  | Single-ROI DSP & Baselines    |  | Stationary & Transient Modal  |  | Physical Disturbance Lab  |
  | phasesight/analysis.py        |  | phasesight/modal/             |  | phasesight/metrology/     |
  | phasesight/baseline.py        |  | (CSD, ODS, MAC, Basic FDD,    |  | disturbance_lab.py        |
  | (Welch PSD, Median+/-MAD)     |  |  STFT, Campbell, TPS VibeField)|  | (HFYU shake/blur/RS sweep)|
  +--------------+----------------+  +--------------+----------------+  +---------------------------+
                 +-----------------------+----------+
                                         v
                  +-----------------------------------------------------------------+
                  | Two-Layer Diagnostic Engine                                     |
                  | Layer 1: phasesight/diagnostics/spatial_rules.py (Zero ML)      |
                  | Layer 2: phasesight/ml/ (SoftVotingEnsemble ΔOrder + OOD Gate)  |
                  | [HARD INTERLOCK: REJECTED metrology locks Layer 2 cleanly]      |
                  +--------------------------------+--------------------------------+
                                                   v
                  +-----------------------------------------------------------------+
                  | Persistence (SQLite WAL + Compressed NPZ + Audit ZIP)           |
                  | phasesight/storage.py                                           |
                  +-----------------------+------------------------+----------------+
                                          v                        v
                               phasesight/cli.py         backend/ (FastAPI + WS) -> frontend/ (Next.js 16)

  Parallel Quarantined Render Path (never feeds tracking, DSP, or ML):
  [Tracker Anchor Shifts] -> [phasesight/magnifier.py (Y-Laplacian <= 0.43*FPS)] -> [UI WebP Loop]
```

### Repository Structure

```text
PhaseSight_Validation_Kit/
├── phasesight/                    # Core scientific package (48 files, 24,381 LOC)
│   ├── calibration/               # Intrinsics (K, D), planar homography H, exact Jacobian J_geom
│   ├── diagnostics/               # Layer 1 spatial physics rules & two-layer gated orchestrator
│   ├── ego_motion/                # Tiered camera-motion compensation, LOAO selection & parallax gate
│   ├── metrology/                 # FrequencyEnvelope, JCGM covariance, coverage audit & Disturbance Lab
│   ├── ml/                        # Baseline-relative order features, SoftVotingEnsemble & OOD gates
│   ├── modal/                     # Hermitian CSD, ODS, MAC, Basic FDD, STFT/Campbell & TPS VibeField
│   ├── monitoring/                # Thread-safe circular MeshRingBuffer, RTSP & paced replay adapters
│   ├── virtual_sensors/           # AutoMesh, structure-tensor gate, B-spline ICGN/1D DIC & mesh runner
│   ├── analysis.py                # Single-axis Welch PSD, parabolic peak refinement & quality gates
│   ├── baseline.py                # Median +/- MAD statistical baselines & SpatialBaseline MAC trending
│   ├── capture.py                 # Timestamp jitter/drop stability & acquisition frequency envelopes
│   ├── cli.py                     # Headless CLI (11 subcommands covering batch, capture & validation)
│   ├── magnifier.py               # Quarantined anchor-stabilized Laplacian WebP motion magnifier
│   ├── storage.py                 # SQLite WAL registry, compressed binary NPZ & SHA-256 ZIP bundles
│   ├── synthetic.py               # Analytical Fourier-shift, roll, tilted-plane, parallax & RS scenes
│   ├── tracker.py                 # Guizar-Sicairos DFT-upsampled ZNCC single/pooled-patch tracker
│   ├── validation.py              # Deterministic physical invariance & negative-control test matrix
│   └── video.py                   # Constant-memory single-pass single-ROI & multi-sensor video runners
├── backend/                       # FastAPI REST & WebSocket server (18 files, 5,410 LOC; 50 paths / 55 ops)
│   ├── routes/                    # Health, assets, videos, calibrations, mesh/ODS, transient, disturbance lab, sessions
│   ├── main.py                    # ASGI app, CORS & lifecycle model warm-up
│   ├── manager.py                 # Live single-ROI & live multi-sensor monitoring session orchestrator
│   ├── presets.py                 # Curated synthetic & high-speed rotor preset catalog
│   ├── schemas.py                 # Pydantic contracts with NaN/Inf sanitization
│   └── ws.py                      # Binary webcam ingest & live telemetry/mesh/progress WebSockets
├── frontend/src/                  # Next.js 16 + React 19 + Tailwind CSS 4 + TypeScript UI (24 files, 13,615 LOC)
│   ├── app/                       # Main workstation shell & printable /target optical fiducial page
│   ├── components/                # Inspect, Run-up, Live, Disturbance, Assets workspaces, VibeField, Calibration, Ledger
│   └── lib/                       # REST/WS clients, colormap compositor, webcam streamer & audit bundle helpers
├── models/                        # Calibrated CPU SoftVotingEnsemble joblib bundle & model_card.json
├── data/portable/                 # Tracked compact synthetic benchmark & negative-control MP4 clips
├── reports/                       # Verified technical audit, benchmark JSON/MD traces, figures & UI captures
├── scripts/                       # Unified dev launcher, demo DB initializer & Playwright E2E/audit suites
├── tests/                         # Automated verification suite (25 files, 11,029 LOC; 265 unit/API/metrology tests)
├── tools/                         # ML training/audit pipelines, hardware profilers & external dataset runners
├── docker-compose.yml             # One-command containerized FastAPI + Next.js deployment
├── pyproject.toml                 # Package metadata, console entry point & pytest configuration
└── LICENSE                        # MIT License
```

---

## 3. Mathematical & Metrology Foundations

### 3.1 AutoMesh Intelligence & Structure-Tensor Pre-Qualification
1. **Single-Pass Integral AutoMesh (`phasesight/virtual_sensors/automesh.py`):**
   On Frame 0, PhaseSight computes image-wide Scharr derivative products ($I_x^2, I_x I_y, I_y^2$), Laplacian variance sharpness, and pixel-saturation indicator integral images. Across candidate window sizes $s \in \{21, 31, 45\}\text{ px}$, each patch evaluates local structure-tensor eigenvalues $\lambda_1 \ge \lambda_2 \ge 0$ and $\text{SSSIG} = \lambda_1 + \lambda_2$, picking the smallest window achieving the Cramér-Rao tracking floor:
   $$\hat{\sigma}_{\text{CRLB}}(s) = \frac{\sigma_I}{\sqrt{\text{SSSIG}_{\text{eff}}(s)}} \le e_{\text{CRLB}}$$
   Before placement is finalized, top non-overlapping candidates undergo fast multi-frame template-correlation burst tracking (`cv2.matchTemplate(TM_CCOEFF_NORMED)`, retaining only $\text{ZNCC} \ge 0.70$ over $\ge 80\%$ of burst frames) and median ego-motion subtraction so targets prefer high-relative-motion structural points while anchors prefer quiet rigid background textures. Every automatically placed anchor is conservatively tagged `plane_relation="UNKNOWN_DEPTH"` with `requires_user_confirmation=True`.

2. **Structure-Tensor Texture Gate (`phasesight/virtual_sensors/selector.py`):**
   Every user-drawn or automated ROI constructs $M_W = \sum_{(x,y)\in W} \nabla I \nabla I^T$ and condition ratio $\kappa = \lambda_1 / (\lambda_2 + 10^{-9})$:
   - **`2D_FULL` (`ICGN_2D`):** $\lambda_2 \ge \tau_{2\text{D}}$ and $\kappa \le 10$ (isotropic 2D corner/speckle texture).
   - **`1D_DIRECTIONAL` (`DIRECTIONAL_1D`):** $\lambda_1 \ge \tau_{1\text{D}}$ and ($\lambda_2 < \tau_{2\text{D}}$ or $\kappa > 10$) (unidirectional edge such as a smooth horizontal shaft boundary). Displacement solves strictly along unit gradient normal $\mathbf{e}_1$, while tangential slip is flagged `UNOBSERVABLE_APERTURE`.
   - **`REJECTED` (`REJECTED_LOW_TEXTURE` / `REJECTED_SATURATED`):** $\lambda_1 < \tau_{1\text{D}}$ or pixel clipping fraction ($\le 2$ or $\ge 253$ in 8-bit) exceeds `10%`.

3. **Fixed-Reference Exact B-Spline IC-GN, 1D DIC & Upsampled ZNCC (`dic.py`, `tracker.py`):**
   Every frame tracks strictly against the initial reference template $T_0$ rather than chaining $k-1 \to k$, eliminating $\sqrt{k}$ cumulative drift. Using exact separable cubic B-spline interpolation and analytical B-spline derivatives removes OpenCV 5-bit LUT quantization error (~13–17% attenuation):
   $$H_{\text{GN}} = \sum_{(x,y) \in W} \nabla \tilde{T}_0^T \nabla \tilde{T}_0, \qquad \Delta \mathbf{p} = -H_{\text{GN}}^{-1} \sum_{(x,y) \in W} \nabla \tilde{T}_0^T \big(\tilde{I}_k(\mathbf{x}+\mathbf{p}) - \tilde{T}_0(\mathbf{x})\big)$$
   For `DIRECTIONAL_1D`, updates project onto scalar edge normal coordinate $s$: $g_1 = \nabla \tilde{T}_0 \cdot \mathbf{e}_1$ and $\Delta s = -(\sum g_1^2)^{-1}\sum g_1(\tilde{I}_k - \tilde{T}_0)$. For wide single-ROI screening, Guizar-Sicairos two-stage DFT-upsampled ZNCC (`upsample_factor=100`) eliminates spectral-whitening distortion that otherwise injects `10%–23%` fake `2X/3X` harmonics into standard DFT phase correlation at sub-0.2 px amplitudes.

<p align="center">
  <img src="reports/figures/fig1_subpixel_harmonic_fix.png" alt="Sub-Pixel Tracking RMSE and Harmonic Distortion Elimination" width="90%" />
</p>

### 3.2 Planar Calibration & Local Displacement Jacobians
PhaseSight distinguishes `PIXEL_ONLY`, `SCALAR_LEGACY` (isotropic `mm_per_px` flagged `UNQUANTIFIED_PERSPECTIVE`), and `PLANAR_CALIBRATED`:
- **Coordinate-Only Intrinsics (`phasesight/calibration/intrinsics.py`):** Fits $(K, D)$ from multi-view calibration images (`<= 1.5 px` reprojection check) and undistorts tracked centers and displacement endpoints analytically (`cv2.undistortPoints`) with zero full-frame resampling blur.
- **Planar Homography & Analytical Jacobian (`planar.py`, `jacobian.py`):** Fits $H_{\text{px}\to\text{mm}} \in \mathbb{R}^{3\times 3}$ from $\ge 4$ general-position co-planar correspondences after SVD covariance rank, pairwise distance, and minimum triangle-height conditioning (`<= 1.5 px` reprojection RMSE check). Omitting operator fiducial tolerance (`physical_scale_rel_unc`) emits `CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` and marks validity `DEGRADED`. Displacement increments transform via the exact projective Jacobian evaluated at each sensor center $u_0$:
  $$\mathcal{H}(u,v) = \begin{bmatrix} N_x / W \\ N_y / W \end{bmatrix}, \qquad J_{\text{geom}}(u_0) = \frac{1}{W^2}\begin{bmatrix} h_{11}W - h_{31}N_x & h_{12}W - h_{32}N_x \\ h_{21}W - h_{31}N_y & h_{22}W - h_{32}N_y \end{bmatrix}, \qquad \delta\mathbf{X}(t) = J_{\text{geom}}(u_0)\,\delta\mathbf{u}(t)$$

### 3.3 Multi-Anchor Ego-Motion & Parallax Gating
- **Strict Leave-One-Anchor-Out (LOAO) Model Selection (`phasesight/ego_motion/compensator.py`):** Compensates camera motion hierarchically across `TIER1_TRANSLATION` (median shift, $\ge 1$ anchor), `TIER2_SIMILARITY` (4-DOF Huber IRLS translation + roll + scale), and `TIER3_HOMOGRAPHY` (8-DOF RANSAC + LM). Because a 4-point planar homography has zero redundant degrees of freedom (LOAO leaves only 3 points), automatic promotion to `TIER3_HOMOGRAPHY` strictly requires **`>= 5` valid non-collinear anchors**; `4`-anchor sets validate against `TIER2_SIMILARITY` unless explicitly overridden (`allow_unvalidated_4pt_homography=True`).
- **Contaminated Anchor & Common-Mode Screening:** Evaluates dynamic demeaned `anchor_rms_px`, inter-anchor RMS/coherence outliers (`>= 3x` peer RMS ratio and cross-coherence `>= 0.50` across $n \ge 2$ anchors) to isolate vibrating pedestals (`CONTAMINATED_ANCHOR`), and single-anchor target/ego-motion PSD overlap to mark coupled camera shake axes `CONTAMINATED`.
- **Parallax Bounds (`phasesight/ego_motion/parallax.py`):** Every compensation run attaches `parallax_bound_kind` (`"MEASURED_COPLANAR"`, `"KNOWN_DEPTH_BOUND"`, or `"UNVERIFIED_HEURISTIC"`). Whenever `UNKNOWN_DEPTH` anchors undergo material camera motion (`> 0.05 px` RMS -> `DEGRADED_PARALLAX_UNVERIFIED`), PhaseSight strips `CROSS_PHASE`, `ODS`, `PHYSICAL_DISPLACEMENT`, and `PHYSICAL_VELOCITY` from `permitted_analyses`, escalating to hard rejection (`REJECTED_PARALLAX`) whenever screening error exceeds half of signal RMS or residual regression $R^2 \ge 0.35$.

### 3.4 Multichannel CSD, ODS, MAC, Candidate Basic FDD, STFT/Campbell & TPS VibeField
- **Mean-Averaged Hermitian Welch CSD (`phasesight/modal/csd.py`):** Estimates positive semi-definite $G_{xx}(f_k) \in \mathbb{C}^{M \times M}$ (50% Hann overlap, interpolating only isolated `<= 3`-frame gaps) alongside magnitude-squared coherence $\gamma^2_{ij}(f_k)$ and Bendat-Piersol cross-phase standard error:
  $$\gamma^2_{ij}(f_k) = \frac{|G_{ij}(f_k)|^2}{G_{ii}(f_k)\,G_{jj}(f_k)}, \qquad \sigma_{\Delta\phi,ij}(f_k) \approx \frac{\sqrt{1 - \gamma^2_{ij}(f_k)}}{\sqrt{\gamma^2_{ij}(f_k)}\,\sqrt{2 n_{d,\text{eff}}}}\;\text{(rad)}$$
  Channels violating $\gamma^2_{ij} < 0.70$, $n_{d,\text{eff}} < 4$, or rolling-shutter cross-phase limits are masked cleanly (`INCOHERENT_OR_PHASE_INVALID`).
- **Complex ODS, Spatial MAC & Candidate Basic FDD (`ods.py`, `fdd.py`):** Extracts signed complex deflection vectors $\boldsymbol{\psi}(f_k)$ relative to the highest-SNR valid channel and evaluates healthy baseline shifts via $\text{MAC}(\boldsymbol{\psi}_{\text{cur}}, \boldsymbol{\psi}_{\text{base}})$ and L2 amplitude ratio. SVD peak screening (`compute_basic_fdd`) tags deterministic harmonic peaks (`C_3 >= 0.96`, or `C_3 >= 0.93` and `P2S >= 11 dB`) as `FORCED_HARMONIC_ODS` vs `NATURAL_MODE_CANDIDATE`, explicitly marked `experimental_candidate_only=True`.
- **Non-Stationary STFT & Campbell Order Slicing (`transient.py`):** Evaluates synchronized complex Hann STFTs (`75%` overlap, sub-bin parabolic ridge tracking) and performs `TACHOMETER_ASSISTED` (`STFT_RPM_SLICED_ORDER_TRACKING`) or `TACHOMETER_LESS_RIDGE_ESTIMATE` analysis. Pointwise `(t, f)` cursor slices average a statistically valid multi-frame STFT neighborhood (`>= 9` target slices when available; hard-rejected if `< 4` slices or Hann effective averages $k_{\text{eff}} < 2.2$) so true multi-slice coherence (`>= 0.65`) rejects random noise prior to rendering localized transient ODS.
- **Bounded Thin-Plate-Spline VibeField (`vibefield.py`):** Interpolates $\text{Re}(z_i)$ and $\text{Im}(z_i)$ independently using `scipy.interpolate.RBFInterpolator(..., kernel="thin_plate_spline", smoothing=1e-3)` for $\ge 4$ non-collinear sensors (`LinearNDInterpolator` for `3` sensors) and sets all pixels outside the `Delaunay` `ConvexHull` strictly to `NaN` (`|z|` derived post-interpolation so opposing $180^\circ$ lobes preserve authentic zero nodal lines). Reports field-RMS normalized Leave-One-Node-Out CV error (`INTERIOR_RBF_LONO` / `BOUNDARY_LINEAR_PLANE_LONO`), enforces `BLOCKED_BY_METROLOGY_GATE` under stripped `ODS`/`CROSS_PHASE` or unverified parallax, and falls back to ordered `shaft_spine_nodes` (`COLLINEAR_1D_SUPPORT`) whenever SVD cross-axis span falls below `10%` or normalized hull area ratio falls below `0.06`.

### 3.5 Frequency Envelopes, JCGM Uncertainty & Hard AI Interlock
- **Acquisition Frequency Envelope (`phasesight/capture.py`, `validity.py`):** Computes usable spectral and cross-phase bandwidth directly from timestamps $\{t_k\}$, exposure $T_{\text{exp}}$, vertical span $|\Delta y|$, and rolling-shutter readout time $t_{\text{row}}$:
  $$f_{\min} = \frac{3}{T_{\text{win}}}, \qquad f_{\max} = \min\!\left(0.42 f_s,\; \frac{0.443}{T_{\text{exp}}}\right), \qquad f_{\text{phase},\max} = \frac{5^\circ}{360^\circ\, |\Delta y|\, t_{\text{row}}}$$
  Timing jitter IQR $\ge 5\%$ (`>= 15%` rejected), $> 2\%$ frame drops, or inter-row rolling-shutter phase skew $> 5^\circ$ trigger explicit `DEGRADED` or `REJECTED` transitions and strip `CROSS_PHASE`/`ODS`. Exposure $\operatorname{sinc}(f T_{\text{exp}})$ deconvolution stops strictly at the `-3 dB` ceiling ($0.443 / T_{\text{exp}}$).
- **JCGM 100/102 Covariance & Coverage Audit (`uncertainty.py`, `coverage.py`):** Separates shared Type B components (calibration scale leverage, LOAO ego-motion residual, parallax bound, bounded exposure scale) from per-channel Type A PSD tracking variance ($u_c^2 = \nabla g^T \Sigma \nabla g$, Welch-Satterthwaite $\nu_{\text{eff}} \to U_{95}$). Unless empirical pairing trials ($N \ge 30$) satisfy $\text{PICP} \in [0.90, 0.98]$, $E_n \le 1.0 \ge 90\%$, and OLS slope $\in [0.95, 1.05]$, outputs remain explicitly labeled `MODEL_ESTIMATED_UNVALIDATED`.
- **Two-Layer Diagnostics & Hard Pre-Gate (`diagnostics/fusion.py`, `phasesight/ml/`):** Layer 1 applies zero-ML optical rules (`1X/2X/3X/0.5X` prominence ratios, spatial ODS MAC deviation, baseline-relative cross-bearing phase shift $\Delta(\Delta\phi_{12})$ canceling static geometry). Layer 2 (`SoftVotingEnsemble`: calibrated `LogisticRegression + RBF-SVM + ShallowLightGBM`, `5,096.51 KB`, `4.62–8.50 ms` CPU) operates exclusively on noise-clamped dimensionless `ΔOrder` deltas relative to a healthy baseline (`TIER_2X/3X/4X`) guarded by kNN OOD distance, margin abstention, positive-elevation (`no_positive_order_elevation`), `WITHIN_BASELINE` suppression, and unconditional `MEASUREMENT_REJECTED` lockdown whenever optical metrology fails.

---

## 4. Verified Benchmarks & Quantitative Results

All metrics below come directly from reproducible evaluation scripts and committed artifacts in `reports/`.

### 4.1 Controlled Synthetic Ground-Truth & Cross-Check Suite
Logged in [`PHASESIGHT_BASELINE_AUDIT.md`](reports/PHASESIGHT_BASELINE_AUDIT.md) and [`v1_vs_v2_audit.json`](reports/v2_benchmark/v1_vs_v2_audit.json):

| Benchmark Scenario | Reference Baseline Comparator | PhaseSight Measured Result | Verification Verdict |
|---|---|---|---|
| **Fourier Sub-Pixel Shift (`u8 + noise sigma=0.5`, `A=0.10–0.50 px`)** | Standard DFT `phase_correlate` (`0.0690–0.1863 px` RMSE); `UPSAMPLED_ZNCC` (`0.00297–0.00576 px`, `2.07 ms/f`) | **`ICGN_2D`:** **`0.00083–0.00101 px` RMSE**, gain `1.0013–1.0072`, THD `1.05–1.15%`, **`0.49 ms/f`** (`UPSAMPLED_ZNCC`: `30/30` Exp 0A pass) | `3x–7x` lower error than single-patch ZNCC; zero drift over `1,000` frames (`<= 0.05 px`) |
| **25-Deg Tilted Plane Scale Recovery** | Center isotropic scalar `mm_per_px` (`15.70%` max quadrant RMSE) | **Homography + `J_geom(u0)`:** **`0.0117%`** max quadrant RMSE (`1,340x` error reduction) | Exact analytical Jacobian holds all 4 quadrants `< 1.0%` |
| **0.3-Deg Camera Roll + Projective Shake** | 1-anchor subtraction (`0.7691 px` residual, `-0.44 dB` worse than uncompensated `0.7313 px`) | **`TIER3_HOMOGRAPHY`** (5 non-collinear anchors: **`0.066 px` LOAO** vs `0.668 px` Tier 2 / `1.308 px` Tier 1; 4 coplanar unconstrained: `0.0074 px`) | `4` anchors remain on LOAO-validated `TIER2_SIMILARITY`; `>= 5` unlock `TIER3_HOMOGRAPHY` |
| **Off-Plane Parallax Trap (`UNKNOWN_DEPTH`, `d=0.35`)** | Naive unflagged subtraction (`0.65x` distorted target) | **`REJECTED_PARALLAX`** (`u_parallax = 0.0771 px`, `parallax_bound_kind="UNVERIFIED_HEURISTIC"`, ML locked) | Unverified depth geometry strips `ODS`/`CROSS_PHASE` and locks fault ML |
| **Rolling-Shutter Phase Skew (`400 px` span, `20 us/row`)** | Unflagged cross-channel phase distortion | **`DEGRADED`** (`ROLLING_SHUTTER_PHASE_GATED`, `CROSS_PHASE` & `ODS` stripped) | Enforces `<= 5 deg` inter-row cross-phase limit automatically |
| **External Reference Alignment (Synthetic 60 Hz vs 200 Hz CSV)** | Asynchronous `+0.12 s` logger skew | Lag aligned (`\|dt - 0.12s\| < 0.02s`), freq err `<= 0.0045 Hz`, **`ODS MAC = 0.999996`**, `N=34` windows **`PICP = 0.912`** | Verified end-to-end in [`validate_against_reference.py`](tools/benchmarks/validate_against_reference.py) |

### 4.2 High-Speed Optical Rotor & Transient Run-Up (`Kang et al. 2025`, 500 FPS vs. 1 kHz Eddy Probes)
Evaluated across 15 Phantom AVI clips (`1280 x 800`, 500 FPS physical / 100 FPS container PTS, `data/rotor_dataset/`) paired with 4 eddy-current displacement probes (`1,000 Hz`, `mm`) in [`ROTOR_DATASET_BENCHMARK_REPORT.md`](reports/rotor_dataset_benchmark/ROTOR_DATASET_BENCHMARK_REPORT.md), [`v2_real_optical_results.json`](reports/v2_benchmark/v2_real_optical_results.json), [`1000rpm_unb1_REFERENCE_VALIDATION.md`](reports/v2_benchmark/1000rpm_unb1_REFERENCE_VALIDATION.md), and [`TRANSIENT_RESONANCE_BENCHMARK.md`](reports/v2_benchmark/TRANSIENT_RESONANCE_BENCHMARK.md):

| Benchmark Dimension | Verified Measurement & Ground-Truth Comparison |
|---|---|
| **Tracking & Aperture Auto-Detection** | **`100.0%`** valid frames across all 9 steady runs (`1000/2000/3000 RPM x Unb1–3`, mean `ZNCC = 0.9859` on `T1`); horizontal shaft edges automatically engage `DIRECTIONAL_1D` (`UNOBSERVABLE_APERTURE` axial masking). |
| **1X Synchronous Frequency Agreement** | With physical `--fps 500` override on template-aligned targets: `T1 vs Eddy Ch2` `mean \|Delta f\| = 0.050 Hz` (`ICGN_2D` sync `1X`, `37.07 dB` mean SNR); `T3 vs Eddy Ch4` `mean \|Delta f\| = 0.030 Hz` (`max 0.071 Hz`). |
| **Velocity PSD Cosine & Axial Glint Immunity** | `UPSAMPLED_ZNCC` velocity PSD cosine vs unsaturated Ch1/Ch4: **`0.9931` (`1000 RPM`)**, **`0.9996` (`2000 RPM`)**, **`0.8587` (`3000 RPM`; `Unb3 Target_C: 0.9981`)**. Fixed-reference `ICGN_2D` suppresses `0.12–0.18 px` axial glint down to `0.026–0.031 px`, restoring strict `Unb1 < Unb2 < Unb3` monotonicity at `3000 RPM` (`0.0640 -> 0.0772 -> 0.0926 px`). |
| **4-Span Spatial ODS MAC (`1000rpm-Unb1`)** | 4 optical shaft spans vs 4 eddy probes (`PIXEL_ONLY` disclosed): `dt = -0.0340 s (\|r\| = 0.675)`, **`ODS MAC = 0.9477`** at `35.156 Hz`, `T4` vs `Ch1` `33.326 vs 33.318 Hz` (`0.03%`), `T1` vs `Ch2` `16.821 vs 16.728 Hz` (`0.55%`). |
| **Transient Speed Ramp-Ups (`4s-Unb1` & `6s-Unb1`)** | Synchronized STFT (`nperseg=256`, `75%` overlap) vs Ch4 eddy probe (`35.16 Hz` resonance): **`4s-Unb1`** (`3,719` frames) tracks **`35.66 Hz`** (`\|Delta f\| = 0.51 Hz`, ridge corr **`0.9984`**, MAE `0.67 Hz`, `5` coherent ODS slices, `COLLINEAR_1D_SUPPORT`); **`6s-Unb1`** (`3,761` frames) tracks **`35.39 Hz`** (`\|Delta f\| = 0.23 Hz`, ridge corr **`0.9935`**, MAE `0.77 Hz`). |
| **Unsupervised AutoMesh Placement** | Executes in **`0.75 s`** on `1000rpm-Unb1` (`[21..45] px` windows), recovering `100%` valid frames, shaft `16.728 Hz` (`0.058 Hz` err, `26.31 dB` SNR), and automatic `1D_DIRECTIONAL` shaft targets on `4s-Unb1`. On `portable/baseline.mp4`, runs in **`0.54 s`** recovering `8.500 Hz` (`0.00007 Hz` err). |
| **Container & Self-Rejection Traps Caught** | Flags `100 FPS` container PTS compression (`5.0x` error without `--fps 500`), maintains `PIXEL_ONLY` unit honesty, flags synchronous `33.3 Hz` bedplate resonance at `2000 RPM` (`CONTAMINATED_ANCHOR`, `REJECTED_PARALLAX`), and isolates vibrating `A2` pedestal under 3-anchor checks. |

<p align="center">
  <img src="reports/figures/fig3_optical_sensor_agreement.png" alt="Optical vs 1000 Hz Eddy-Current Probe Spectral and Frequency Agreement" width="84%" />
</p>

### 4.3 Calibrated Optical-vs-Accelerometer (`LADISK Printer-Bed`, Zenodo `21476609`) & PoliTo CAMELOT
- **LADISK Printer-Bed (`CC-BY-4.0`, `60–300 Hz` shaker sweep, `view_0` & `view_1` vs PCB 288D01 impedance head):** Logged in [`LADISK_PRINTER_BED_VALIDATION.md`](reports/v2_benchmark/LADISK_PRINTER_BED_VALIDATION.md):
  - **Calibration & Tracking:** `29/29` checkerboard frames (`6x4`, `20.0 mm`) give **`0.0861 px` RMSE** (`0.0431 px` scaled to `384x384` `1,000 FPS` MRAW); ArUco planar homographies achieve **`0.0000 px`** (`view_0`, tilt `35.25 deg`, `t_z = 804.7 mm`) and **`0.1912 px`** (`view_1`, tilt `27.86 deg`, `t_z = 696.8 mm`); `25` grid points x `2,000` frames achieve **`100.0%` valid frames** (`ZNCC 0.9987 / 0.9984`). Basic FDD (`60–320 Hz`) classifies 100% of extracted swept peaks as `NATURAL_MODE_CANDIDATE` (`c3 <= 0.56`).
  - **Cross-View ODS MAC & 2-View Stereo DLT Sanity Check:** Independent `view_0` vs `view_1` 25-point ODS yields **`MAC = 0.8097`** (`77.5 Hz`), **`0.8830`** (`126.5 Hz`), and **`0.6317`** (`214.5 Hz`); sequential 2-view stereo DLT across all `25` points achieves **`0.00121 px` mean epipolar residual** (`max 0.00224 px`), measuring pure out-of-plane flexure `dZ = 0.0233–0.0622 mm RMS` vs `0.00410 mm` in-plane.
  - **Band-Limited FRF Agreement & Honest Coverage Disclosures:** Within `50–350 Hz` at driving point `D_125_167`, optical FRFs match PCB `acc` with **`0.0 Hz` peak frequency error** (`76.5, 126.5, 221.0 Hz` in `view_0`; `77.0, 126.5, 215.5 Hz` in `view_1`) and **`0.9206–0.9955` band spectral cosine** (`-0.8717 / -0.957` waveform corr). PhaseSight explicitly discloses: (1) `2–7 Hz` elastic cord sway masking unfiltered FFT peaks; (2) oblique monocular planar `J_geom(u0)` scaling at `0.66x / 0.58x` of true out-of-plane `dZ`; and (3) Zenodo `21476609` unit ambiguity (`[g]` gives `0.62x–1.51x` opt/acc ratio and `N=34` window **`PICP = 0.765`**, `OLS slope = 1.153`, `R^2 = 0.911`, whereas literal `[m/s^2]` offsets by `6.12x–14.80x` with `PICP = 0.294`), retaining global `MODEL_ESTIMATED_UNVALIDATED` disclosure.
- **PoliTo CAMELOT 3-Storey Aluminum Frame (`Zenodo 10412857`, `CC-BY-4.0`, `DOI 10.3390/data10040045`):** Local documentation (`readme.txt`, `Dataset Description.pdf`, `aluminum.pdf`) and all `29` non-directory archive paths inside `FOLDERS.zip` (`3.87 GB`) were verified prior to upstream Zenodo rate-limiting (`HTTP 504` followed by `HTTP 403 Forbidden`); per zero-fabrication rules, [`POLITO_CAMELOT_VALIDATION.md`](reports/v2_benchmark/POLITO_CAMELOT_VALIDATION.md) records honest `BLOCKED_DATASET_DOWNLOAD` status while [`validate_polito_camelot.py`](tools/benchmarks/validate_polito_camelot.py) stands ready to compute 3-floor Optical-vs-PCB-Accelerometer `MAC` once `C_Impulsive/` is placed under `data/polito_camelot/FOLDERS/`.

### 4.4 Disturbance Lab Operating Boundaries & Portable Negative Controls
Evaluated via lossless `HFYU` synthesis on `data/portable/baseline.mp4` (`60 FPS`) in [`DISTURBANCE_LAB_BOUNDARIES.md`](reports/v2_benchmark/DISTURBANCE_LAB_BOUNDARIES.md) and [`EXPERIMENT3_OPTICAL_ML_REPORT.md`](reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md):

| Perturbation / Clip | Safe `VALID` Operating Regime | Exact Transition Threshold | Triggered Self-Rejection & Layer 2 ML State |
|---|---|---|---|
| **Optical Defocus (`blur_sigma_px`, `120f` = `9.13 s`)** | `0.0–1.0 px` (`100%` valid, `ZNCC 0.942–0.968`, `rms_err <= 0.038 px`, `freq_err <= 0.0074 Hz`) | **`>= 2.0 px` -> `REJECTED`** (`0.0%` valid frames through `4.0 px`) | `INSUFFICIENT_ANCHORS`, `REJECTED_LOW_TEXTURE`, **ML = `MEASUREMENT_REJECTED`** |
| **Camera Shake (Coplanar Anchor, `120f` = `8.88 s`)** | `0.0–1.0 px` (`100%` valid, `rms_err <= 0.0048 px`, `freq_err <= 0.0021 Hz`) | **`>= 2.0 px` -> `DEGRADED`** (`100%` valid, `freq_err <= 0.0008 Hz`) | Residual shake leakage detected cleanly (`CONTAMINATED_ANCHOR`) |
| **Camera Shake (`UNKNOWN_DEPTH` Anchor, `120f` = `10.59 s`)** | None (`0.0–0.25 px` strictly held `DEGRADED`) | **`>= 0.50 px` -> `REJECTED`** (through `3.0 px`) | `DEGRADED_PARALLAX_UNVERIFIED` -> `PARALLAX_EXCEEDS_SNR`, **ML = `MEASUREMENT_REJECTED`** |
| **Wall-Clock Disturbance Latency (M1 8 GB)** | Full clip (`600` frames, `nperseg=128`): **`5.34 s`** | Interactive preview (`120` frames, `nperseg=64`): **`1.74 s`** | Real-time interactive UI response under 2 seconds |
| **Negative Control (`portable/camera_only.mp4`)** | `20.08 Hz` global camera motion, zero structural vibration | Immediate pre-gate intercept | **`REJECTED`**, `CONTAMINATED_ANCHOR` + `EXCESSIVE_CAMERA_SHAKE`, **ML = `MEASUREMENT_REJECTED`** (`< 0.3 ms`) |
| **Real Optical ML Audit (`portable/changed.mp4`)** | `100%` valid (`ZNCC = 0.889`), `1.831x` surge (`2.03x` wide ODS, `MAC = 0.9973`) | Baseline-relative `ΔOrder` (`d2X = +15.65 dB`) | **`CANDIDATE_MECHANISMS`** -> **`misalignment (63.3%)`** (`TIER_2X`, `4.82 ms`; excludes contaminated Y axis) |

### 4.5 Contact-Accelerometer ML Transfer & Apple M1 Hardware Throughput
- **Contact-Accelerometer ML Transfer Prior (`models/model_card.json`, [`EXPERIMENT2C_QASIM_REPORT.md`](reports/ml_audit/EXPERIMENT2C_QASIM_REPORT.md)):** *Scoped strictly to contact accelerometer velocity PSD training/evaluation, distinct from optical validation.* Evaluated with zero retraining/retuning, the frozen `SoftVotingEnsemble` achieves **`0.813 / 0.812` Macro-F1** on `MAFAULDA` speed/severity CV (`0.676` physics rule), **`0.999` Macro-F1** zero-shot `MAFAULDA -> Brito et al.` (`0.336` without baseline normalization), **`0.774` Macro-F1** reverse `Brito et al. -> MAFAULDA`, **`1.000` installation F1** (`0.855` ch) LOOCV on `Brito et al.`, and **`0.963` (`TIER_2X`) / `0.983` (`TIER_3X`) / `0.987` (`TIER_4X`) Macro-F1** (`1.000` run-level F1; vs `0.630` standalone ratio rule) across `9,504` fault channel-windows (`3,545` files at `600/900/1200 RPM`) on cold third-machine `Qasim & Almubarak (2026)` (honestly noting `TIER_3X` raw 3-class accuracy drops to `0.812` on `900 RPM` harmonic leakage before `TIER_4X` recovers `0.948`; unseen MAFAULDA bearing faults escalate at `30.3% / 38.6% / 47.2%` OOD while remaining outside supported classes).
- **Apple Silicon M1 (8 GB RAM) Throughput ([`m1_hardware_profile.json`](reports/v2_benchmark/m1_hardware_profile.json)):** Over `120` timed 1080p frames with `31x31` `ICGN_2D` patches, pure memory tracking sustains **`775.04 FPS`** (`M=4`), **`383.49 FPS`** (`M=8`), **`191.01 FPS`** (`M=16`), and **`47.27 FPS`** (`M=64`); end-to-end 1080p H.264 MP4 decode + track sustains **`228.95 FPS`** (`M=4`, `4.37 ms/f`, `173.8 MB` RSS), **`168.37 FPS`** (`M=8`, `5.94 ms/f`, `175.3 MB` RSS), **`106.96 FPS`** (`M=16`), and **`29.62 FPS`** (`M=64`, `174.9 MB` RSS). At `45x45`, end-to-end H.264 throughput runs `241.90 FPS` (`M=4`) and `153.87 FPS` (`M=8`, `< 180.1 MB` RSS).

<p align="center">
  <img src="reports/figures/fig2_cross_rig_transfer_ablation.png" alt="Cross-Rig Zero-Shot Fault Transfer Ablation" width="88%" />
</p>

---

## 5. Target Applications, Positioning, Limitations & Dataset Attributions

### Target Industrial & Test-Cell Applications
- **Safety-Guarded Rotating Equipment:** Non-contact `1X/2X` synchronous orbit, shaft-line ODS ribbons (`DIRECTIONAL_1D`), and alignment vs unbalance trend screening on motors, fans, pumps, and couplings behind polycarbonate windows or mesh guards (with line-of-sight).
- **Lightweight, Hot, or Electrically Energized Structures:** Printed circuit assemblies, thin panels, turbine blades, and composite overhangs where physical accelerometer mass-loading alters natural frequencies or high voltage prohibits wired IEPE installation.
- **Transient Critical-Speed Run-Ups & Coast-Downs:** Multi-point STFT spectrogram & Campbell order-crossing extraction pinpointing exact critical frequencies (`±0.23–0.51 Hz` verified against proximity probes) in one camera setup.
- **Pre-Test Optics & Rig Audit:** Quantifying container PTS bugs, anchor frame resonance, rolling-shutter cross-phase limits, and out-of-plane parallax contamination before signing off modal deflection shapes.

### Industrial Positioning Summary

| Capability / Dimension | **PhaseSight** | **Commercial Optical Motion Amplification** (e.g., RDI Iris M) | **Dual-Camera 3D Stereo-DIC** (e.g., ZEISS ARAMIS / VIC-3D) | **Wired IEPE Accelerometers + DAQ** |
|---|---|---|---|---|
| **Primary Modality & Cost** | Local CPU software (`$0`, runs on laptop + MP4/AVI/MRAW/webcam/RTSP) | Turnkey ruggedized USB3 camera + proprietary soft (`$25k–$75k+`) | Turnkey hardware-synced dual stereo rig + VDI calibration (`$50k–$200k+`) | Wired piezo sensors + multi-ch 24-bit DAQ (`$500–$2,000+` / ch) |
| **Calibration & Spatial Scope** | Monocular planar `H_px_to_mm` + `J_geom(u0)` + offline 2-view stereo benchmark; flags `UNKNOWN_DEPTH` & `CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` | Monocular 2D pixel motion amplification (multi-camera add-ons available) | Native VDI/VDE-certified 3D `(X, Y, Z)` full-field & surface strain | Factory ISO-16063 `mV/g` mounted single/triaxial contact sensitivity |
| **Usable Bandwidth** | Camera-limited (`0.42 * FPS`: `25 Hz` @ `60 FPS`, `210 Hz` @ `500 FPS`, `420 Hz` @ `1000 FPS`) | Camera-limited (`180–1,300+ FPS`) | Camera-limited (`10 Hz–100+ kHz` cropped high-speed stereo) | **`0.5 Hz–20+ kHz`** continuous bearing/gear fault envelopes |
| **Automated Self-Rejection** | **First-class hard pipeline gates:** parallax bound, rolling-shutter phase cap, anchor resonance, 1D collinearity, Welch `n_eff`, & ML interlock | Operator-driven visual screening workflows | Strict speckle pattern & stereo residual checks in rig software | Open/short sensor bias fault checks; assumes rigid stud bond |

### Honest Limitations & Boundaries
1. **Optical Bandwidth Ceiling:** Frame rates govern Nyquist (`<= 0.42 * FPS`), placing `> 1 kHz` rolling-element bearing spalling and gear-mesh impact envelopes outside standard camera acquisition (`60–500 FPS`) unless paired with ultra-high-speed cameras or a single IEPE contact sensor.
2. **Monocular Out-of-Plane Geometry:** Planar calibration assumes target motion lies on `z = 0`. As demonstrated empirically on LADISK (`35.25 deg / 27.86 deg` oblique camera angles), monocular `J_geom(u0)` scales oblique `dZ` flexure by `0.58x–0.66x` unless paired with stereo triangulation or extrinsic `solvePnP` depth vectors.
3. **Uncertainty & Certification Claims:** PhaseSight does not claim ISO 20816, ISO 13373, or accredited GUM laboratory calibration. Analytical `U95` uncertainty remains tagged `MODEL_ESTIMATED_UNVALIDATED` across UI, API, and `.zip` audit exports until `>= 30` co-planar hardware trials pass empirical coverage.
4. **Rolling-Shutter Phase Ceiling:** Rolling-shutter sensors cannot measure spatial cross-phase or ODS above `5 deg` inter-row timing skew (`phase_f_max_hz`), automatically gating `CROSS_PHASE`/`ODS` while retaining valid per-channel PSD amplitudes.
5. **Diagnostic ML Domain Scope:** The bundled `SoftVotingEnsemble` was trained on baseline-relative contact accelerometer `ΔOrder` spectra (`MAFAULDA` + `Brito et al.`, cold-validated on `Qasim & Almubarak 2026`). Only `unbalance`, `misalignment`, and `looseness` are modeled; bearing/electrical faults remain strictly out of scope.

### External Dataset Attributions & Licenses

| Dataset / Reference | Modality & Scope Used | Access / Identifier | License & Disclosure |
|---|---|---|---|
| **Kang et al. (2025)** — Xi'an Jiaotong Univ. (*J. Sound Vib.*, Vol. 608, 119047) | 15 high-speed Phantom AVIs (`500 FPS`) + 4-ch `1,000 Hz` eddy probes (`1000/2000/3000 RPM` + `4s/6s` sweeps) | Mendeley DOI [`10.17632/47y7rwc2yg.1`](https://doi.org/10.17632/47y7rwc2yg.1) | Original author dataset citation preserved; optical + probe ground-truth benchmark |
| **LADISK Printer-Bed (Gorjup, Zaletelj, Slavic, 2026)** | Calibrated `29`-view checkerboard, ArUco plane, 2-view Photron `MRAW` (`1,000 FPS` decimated `384x384`) & PCB 288D01 `acc` | Zenodo [`21476609`](https://zenodo.org/records/21476609) (`10.5281/zenodo.21476609`) | **`CC-BY-4.0`** (superseded upstream by record `22770610`); unit ambiguity `[g]` vs `[m/s^2]` explicitly disclosed |
| **PoliTo CAMELOT (Miraglia, Civera, Dragonetti, 2025)** — *Data* 10(4), 45 | 3-storey aluminum frame benchmark (`200 Hz` multi-floor PCB `acc` + Canon `.MOV`) | Zenodo [`10412857`](https://zenodo.org/records/10412857) (`10.5281/zenodo.10412857` / `10.3390/data10040045`) | **`CC-BY-4.0`** (local download blocked by Zenodo `504/403`; zero metrics fabricated) |
| **MAFAULDA** | `50 kHz` machinery fault accelerometer corpus (`unbalance`, `misalignment`, OOD bearings) | COPPE/UFRJ public machinery fault database | Upstream contact-accelerometer training & OOD benchmark (`4,986` ch) |
| **Brito et al.** | `25 kHz` installation-grouped fault accelerometer corpus (`normal`, `unbalance`, `misalignment`, `looseness`) | Mendeley ID [`zx8pfhdtnb`](https://data.mendeley.com/datasets/zx8pfhdtnb) | Upstream installation-LOOCV contact-accelerometer benchmark (`n=5` rigs/class) |
| **Qasim & Almubarak (2026)** — *SRO-Cross-Speed-Dataset* (KFUPM) | `3,545` 4-ch `25.6 kHz` `.mat` vibration samples (`600/900/1200 RPM`, `9,504` eval windows) | Mendeley ID [`y8mv28hjwb`](https://data.mendeley.com/datasets/y8mv28hjwb) | **`CC-BY-4.0`** (Copyright 2026 Yakoop Qasim & Hassan Almubarak; cold zero-shot contact transfer evaluation) |

---

## 6. Quickstart, CLI, API & Verification

### Installation & Launching the Full Workstation

**Local Python (`>= 3.11`) + Next.js (`Node >= 20`):**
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
- **FastAPI Swagger OpenAPI Docs:** `http://localhost:8000/docs`
- *Hosted low-memory deployment settings (`PHASESIGHT_HOSTED_DEMO=true` capping memory under 512 MB) are documented in [`HOSTED_DEMO_DEPLOY.md`](docs/HOSTED_DEMO_DEPLOY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).*

**Docker Compose:**
```bash
docker compose up --build
```

### Headless CLI Workflows (`phasesight.cli`)
Subcommands: `validate`, `generate-synthetic`, `inspect`, `compare`, `ui`, `build-baseline`, `assess`, `db-info`, `asset {create, list, show}`, `capture`, and `inspect-mesh`.

```bash
# 1. Calibrated Multi-Point Mesh inspection + SHA-256 audit ZIP bundle
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect-mesh data/portable/changed.mp4 \
  --mesh-config path/to/sensors.json \
  --calibration path/to/calibration.json \
  --rpm 510 \
  --ods-freq 8.5 17.0 \
  --export-bundle output/audit_bundle.zip \
  --out output/mesh_report.json

# 2. Single-Point Screening Mode against healthy baseline video
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli inspect data/portable/changed.mp4 \
  --baseline-video data/portable/baseline.mp4 \
  --target 360,110,160,160 \
  --anchor 60,100,160,160 \
  --rpm 510 \
  --mm-per-px 0.05 \
  --out output/inspect_report.json

# 3. Deterministic physics & negative-control synthetic validation matrix (T1-T6)
MPLCONFIGDIR=/tmp .venv/bin/python -m phasesight.cli validate --test all

# 4. External reference sensor validation & LADISK / PoliTo benchmark runners
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_against_reference.py \
  --video <video_path> --ref-csv <reference_csv> \
  --sensors-json <sensors_json> --calibration-json <calibration_json>
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_ladisk_printer_bed.py
MPLCONFIGDIR=/tmp .venv/bin/python tools/benchmarks/validate_polito_camelot.py
```

### HTTP & WebSocket API Overview (`50` OpenAPI Paths / `55` Operations + `4` WebSockets)

| Surface | Key Endpoints & WebSocket Routes | Responsibility |
|---|---|---|
| **Health, Assets & Videos** | `GET /api/v1/health`, `GET/POST/PATCH/DELETE /api/v1/assets*`, `GET /api/v1/videos/presets`, `POST /api/v1/videos/{preview,check-rois,stream-snapshot}` | System readiness, asset ROI CRUD, curated presets, Frame-0 preview & texture checks |
| **Calibration & AutoMesh** | `POST /api/calibrations/{intrinsics,planar}`, `GET /api/calibrations*`, `POST /api/automesh/propose` | Checkerboard `K/D`, planar homography `J_geom(u0)`, Frame-0 adaptive mesh placement |
| **Mesh, ODS & VibeField** | `POST /api/mesh/preview-texture`, `POST/GET /api/runs/mesh*`, `GET /api/runs/mesh/{id}/{ods,export-bundle}`, `POST /api/runs/mesh/{id}/vibefield`, `GET/POST /api/baselines/spatial` | Multi-point tracking, interactive ODS, Convex-Hull TPS VibeField, spatial baselines, `.zip` bundles |
| **Transient & Disturbance** | `POST /api/transient/analyze`, `POST /api/transient/ods-slice`, `POST /api/disturbance-lab/run` | Multi-point STFT/Campbell curves, cached slice ODS extraction, physical perturbation sweeps |
| **Single-ROI & Diagnostics** | `POST/GET /api/v1/runs*`, `GET/POST /api/v1/baselines*`, `GET /api/v1/diagnostics/model-card`, `POST /api/v1/diagnostics/{evaluate,evaluate-live,copilot,magnify,magnify-preset}` | Single-ROI inspection, `Median +/- MAD` baselines, gated Layer 1/2 diagnostics, quarantined WebP magnifier |
| **Real-Time Sessions & WS** | `POST /api/v1/sessions/mesh/start`, `POST /api/v1/sessions/mesh/{id}/{recalibrate,ods-freq,snapshot,stop}`, `GET .../mjpeg`, `/ws/v1/sessions/mesh/{id}`, `/ws/v1/mesh/{id}/progress`, `/ws/v1/sessions/{id}/{ingest,telemetry}` | Paced replay, browser webcam binary ingest, RTSP streaming, live `M <= 8` telemetry & ODS updates |

### Automated Verification

```bash
# Full scientific, metrology, calibration, AutoMesh, transient, VibeField, Disturbance Lab & API suite (265 tests)
MPLCONFIGDIR=/tmp .venv/bin/pytest -v

# Frontend TypeScript check & Next.js production build
cd frontend && ./node_modules/.bin/tsc --noEmit && npm run build && cd ..

# Playwright Chromium 10-screen full-stack workstation UI audit
MPLCONFIGDIR=/tmp .venv/bin/python scripts/capture_ui_audit.py
```

---

## License

MIT License -- see [LICENSE](LICENSE).
