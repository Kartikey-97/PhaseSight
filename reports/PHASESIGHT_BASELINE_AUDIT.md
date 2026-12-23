# PhaseSight System Baseline & Technical Audit Document

> **Historical Snapshot Notice:** This document captures the December 6, 2026 v2 scientific-core baseline (`265` tests, prior to the 5-tab workstation UI & cloud hardening passes). For the current end-to-end production stress test, Docker `512 MB` memory audit, WebKit verification, and `332`-test status, see [`PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md`](PRODUCTION_HARDENING_AND_STRESS_TEST_REPORT.md) and [`README.md`](../README.md).

**Audit Date:** December 6, 2026  
**Environment:** `.venv` (`Python 3.13.15`) · Hardware Reference: `macOS-26.7.1-arm64` (Apple Silicon 8 GB CPU-Only)  
**Test Suite Status:** `265 passed, 0 failed, 0 skipped` (`tests/`, 25 test files)  
**Document Scope:** Unified baseline technical specification, empirical verification scorecard, current UI visual audit, commercial comparison, and pre-submission readiness checklist. No fabricated metrics; all figures are taken directly from local codebase analysis and committed benchmark reports.

---

## 1. Executive Baseline Snapshot

PhaseSight is a local-first, CPU-only non-contact optical vibration and operational modal metrology workstation built to extract sub-pixel displacement time series, cross-spectral deflection shapes, and physics-gated diagnostic indicators directly from standard and high-speed machine video (`MP4`, `AVI`, `Photron MRAW`, browser webcam `getUserMedia`, and RTSP/IP camera streams). Rather than operating as an unconstrained black-box computer vision tool, PhaseSight enforces explicit metrology, optical observability, parallax, rolling-shutter, and sample-sufficiency gates prior to reporting spatial cross-phase or probabilistic machine fault rankings.

### Codebase Scale & Interface Surface

| Codebase / Surface | Files | Lines of Code / Count | Implementation Stack |
|---|---:|---:|---|
| Core scientific package (`phasesight/`) | 48 `.py` files | 24,294 LOC | Python 3.13, NumPy, SciPy, OpenCV, scikit-learn, LightGBM |
| FastAPI server & routes (`backend/`) | 18 `.py` files | 5,399 LOC | FastAPI, Pydantic v2, Uvicorn, WebSockets |
| Automated test suite (`tests/`) | 25 `.py` files | 11,029 LOC (`265` tests) | pytest, Starlette TestClient |
| Browser workstation UI (`frontend/src/`) | 32 `.ts`/`.tsx`/`.css` files | 19,219 LOC (`20` components) | Next.js 16, React 19, Tailwind CSS 4, TypeScript |
| HTTP & WebSocket API surface | 50 OpenAPI paths | `55` HTTP ops + `4` WS channels | `54` REST `/api*` endpoints + `GET /` root + `4` `/ws/v1/*` sockets |
| Command-line interface (`phasesight/cli.py`) | 1 CLI entrypoint | `11` top-level commands (`14` actions) | Synthetic validation, batch CLI, live capture, DB & baseline ops |

### Target Hardware Envelope & Current Readiness Tier

- **Compute & Memory Budget:** Runs strictly on local CPU (`arm64` Apple Silicon M1, 8 GB RAM) with zero GPU, cloud, or external database dependency. Verified H.264 `1080p` end-to-end decode + IC-GN DIC tracking sustains `228.95 FPS` (`M = 4` sensors, `173.8 MB` peak RSS), `168.37 FPS` (`M = 8` sensors, `175.3 MB` peak RSS), and `29.62 FPS` (`M = 64` sensors, `174.9 MB` peak RSS).
- **Current Readiness Tier:**
  - **Scientific Core & Backend APIs:** Production-hardened across calibration, IC-GN/1D DIC, LOAO ego-motion & parallax gating, CSD/ODS/FDD, AutoMesh adaptive placement, Transient STFT/Campbell order slicing, Convex-Hull VibeField complex interpolation, physical Disturbance Lab perturbations, JCGM uncertainty propagation, SQLite+NPZ storage, and strict ML refusal gates (`265/265` tests passing).
  - **Frontend UI Workstation:** Functional single-ROI screening mode, multi-sensor calibrated mesh workstation, geometric calibration wizard, spatial ODS viewer, real-time multi-channel live mesh streaming, and assets/history inspector. Newly audited engines (`AutoMesh`, `Transient STFT/Campbell`, `VibeField`, `Disturbance Lab`) and dedicated Judge Mode views are operational on the backend REST API and await UI wiring.

---

## 2. End-to-End Architecture & Subsystem Specifications

```
  +------------------------+      +-----------------------+      +-----------------------------+
  | Video / Stream Ingest  | ---> | Timestamp & Exposure  | ---> | AutoMesh Proposal (Optional)|
  | MP4 / AVI / MRAW / WS  |      | Stability & Envelope  |      | Integral SSSIG/CRLB/ZNCC    |
  +------------------------+      +-----------------------+      +-----------------------------+
                                                                               |
                                                                               v
  +------------------------+      +-----------------------+      +-----------------------------+
  | Calibrated Projections | <--- | Ego-Motion & LOAO     | <--- | Multi-Point DIC Tracking    |
  | Homography H + J(u0)   |      | Tier 1/2/3 + Parallax |      | ICGN_2D / 1D_DIR / UZNCC    |
  +------------------------+      +-----------------------+      +-----------------------------+
             |                               |                                 |
             v                               v                                 v
  +------------------------+      +-----------------------+      +-----------------------------+
  | Spectral & Modal Suite |      | JCGM GUM Uncertainty  |      | Hard Metrology Gate         |
  | CSD / ODS / STFT /     | ---> | & Coverage Verification| ---> | VALID / DEGRADED / REJECTED |
  | Campbell / VibeField   |      | u_c, U95, nu_eff      |      | CROSS_PHASE & ML Strip Gate |
  +------------------------+      +-----------------------+      +-----------------------------+
                                                                               |
             +-----------------------------------------------------------------+
             v                                                                 v
  +------------------------+                                     +-----------------------------+
  | Layer 1: Optical Spatial|                                    | Layer 2: Gated Order-Band   |
  | Physics (Zero ML)      |                                     | SoftVotingEnsemble (Joblib) |
  +------------------------+                                     +-----------------------------+
```

### 2.1 Acquisition & Timebase Audit ([`capture.py`](../phasesight/capture.py), [`metrology/validity.py`](../phasesight/metrology/validity.py))
- Extracts per-frame decoded timestamps (`CAP_PROP_POS_MSEC`), flags container PTS metadata mismatches against explicit `--fps` overrides (`fps_override`), and checks monotonicity, interval jitter (`std(dt) / median(dt)`), and dropped frames (`max_gap_ratio`).
- Enforces dynamic frequency bounds via `AcquisitionMetadata` and `FrequencyEnvelope`: usable amplitude upper bound (`Nyquist * 0.84` / `sinc` exposure attenuation guard) and cross-channel phase limit `phase_f_max_hz` scaled from row readout timing `row_readout_us` across vertical sensor span `dy`. Unquantified shutter timing or excessive phase lag strips `CROSS_PHASE` and `ODS` while leaving PSD amplitude spectra intact where valid.

### 2.2 AutoMesh Intelligence ([`virtual_sensors/automesh.py`](../phasesight/virtual_sensors/automesh.py))
- Computes image-wide Scharr gradients (`Ix^2`, `Ix*Iy`, `Iy^2`), Laplacian variance sharpness, and pixel saturation integral images in a single pass on Frame 0.
- Evaluates candidate subsets across `(21, 31, 45)` px and selects the smallest window meeting the target Cramér-Rao lower bound tracking floor (`sigma_intensity / sqrt(sssig_eff) <= crlb_target_px`), naturally shrinking to `21x21` on crisp high-frequency speckle and expanding to `45x45` on gentler texture.
- Replaces brittle Lucas-Kanade point tracking with exact-subset local ZNCC (`cv2.matchTemplate(TM_CCOEFF_NORMED)`, `min_zncc = 0.70`, `>= 80%` valid burst frames), projecting `1D_DIRECTIONAL` edges strictly onto `e1` and subtracting median common-mode camera motion to compute relative vibration RMS (`rel_rms`) vs background shake.
- Places non-overlapping interior targets via greedy farthest-point coverage, excludes frame borders (`12 px` padding), rejects failed-tracking (`None`) patches from anchor eligibility, and assigns all `2D_FULL` static anchors `plane_relation="UNKNOWN_DEPTH"` with `requires_user_confirmation=True`.

### 2.3 Multi-Point DIC & Optical Tracking ([`virtual_sensors/dic.py`](../phasesight/virtual_sensors/dic.py), [`virtual_sensors/selector.py`](../phasesight/virtual_sensors/selector.py), [`tracker.py`](../phasesight/tracker.py))
- **Patch Classification (`score_patch_texture`):** Computes normalized 2x2 Sobel structure tensor `H = sum grad I * grad I^T`, eigenvalues `lambda_1 >= lambda_2`, condition ratio `kappa = lambda_1 / lambda_2`, `SSSIG = lambda_1 + lambda_2`, and saturation ratio:
  - `ICGN_2D` (`2D_FULL`): sufficient isotropic gradient (`lambda_2 >= tau_2d` and `kappa <= 10.0`).
  - `DIRECTIONAL_1D` (`1D_DIRECTIONAL`): unidirectional edge feature (`lambda_1 >= tau_1d`, `lambda_2 < tau_2d` or `kappa > 10.0`), outputting unit gradient normal `e1` with `unobservable_axis_reason="UNOBSERVABLE_APERTURE"`.
  - `REJECTED_LOW_TEXTURE` / `REJECTED_SATURATED`: hard-rejected (`dof_mode="REJECTED"`).
- **Sub-Pixel Trackers:**
  - `ICGNDICTracker`: First-order affine Inverse-Compositional Gauss-Newton DIC (B-spline/cubic sub-pixel warps, ZNCC quality threshold default `min_zncc = 0.75`).
  - `Directional1DDICTracker`: Projected 1D Gauss-Newton tracker immune to tangential edge drift along uniform beams/shafts.
  - `UPSAMPLED_ZNCC`: Guizar-Sicairos DFT upsampled normalized cross-correlation (preserved for both single-ROI mode and multi-sensor comparative parity).

### 2.4 Planar Calibration & Local Jacobians ([`calibration/`](../phasesight/calibration))
- Hierarchy levels (`CameraCalibration`):
  1. `PLANAR_CALIBRATED`: Optional checkerboard intrinsics (`K, D` lens undistortion) + `4+` point projective planar homography `H_px_to_mm`, reprojection RMSE gate (`<= 1.5 px`), required operator target tolerance `physical_scale_rel_unc` (omission emits `REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED` and downgrades validity to `DEGRADED`), and local finite-difference spatial Jacobian `J_geom(u0) = d(X_mm)/d(px)` compensating perspective tilt across the field of view.
  2. `SCALAR_LEGACY`: Single central scale factor (`mm/px`), explicitly flagged `REASON_UNQUANTIFIED_PERSPECTIVE` -> `DEGRADED`.
  3. `PIXEL_ONLY`: Uncalibrated image displacement (`px`), `REASON_PIXEL_ONLY_UNCALIBRATED` -> `DEGRADED`.

### 2.5 Multi-Anchor Ego-Motion & Parallax Gating ([`ego_motion/compensator.py`](../phasesight/ego_motion/compensator.py), [`ego_motion/parallax.py`](../phasesight/ego_motion/parallax.py))
- Hierarchical model selection with Leave-One-Anchor-Out (LOAO) cross-validation:
  - `TIER1_TRANSLATION`: Median 2D shift (`>= 1` valid `2D_FULL` anchor).
  - `TIER2_SIMILARITY`: Huber IRLS 4-DOF translation + scale + in-plane roll.
  - `TIER3_HOMOGRAPHY`: 8-DOF RANSAC + LM planar perspective model, strictly requiring **`>= 5` valid non-collinear anchors** so LOAO retains redundant degrees of freedom (with exactly 4 anchors, `TIER2_SIMILARITY` is the maximum auto-selected tier unless `allow_unvalidated_4pt_homography=True`).
- Active anchor diagnostics: demeaned dynamic `anchor_rms_px`, `_detect_contaminated_anchors` (`n >= 2` anchors detecting resonant pedestals via `>= 3x` RMS ratio & cross-coherence `>= 0.50`), common-mode spectral leakage ratio propagated to per-axis `CONTAMINATED` flags, and parallax depth-ratio bounds (`ParallaxBoundKind`: `NO_PARALLAX_COPLANAR`, `BOUNDED_KNOWN_DEPTH`, `BOUNDED_UNKNOWN_DEPTH`, `EXCEEDED_PARALLAX`, `NO_ANCHOR_STATIC`).

### 2.6 Multichannel CSD / ODS / Basic FDD ([`modal/csd.py`](../phasesight/modal/csd.py), [`modal/ods.py`](../phasesight/modal/ods.py), [`modal/fdd.py`](../phasesight/modal/fdd.py))
- Computes synchronized Welch Hermitian cross-spectral density `S_ij(f)`, magnitude-squared coherence `gamma^2_ij(f)`, cross-phase `phi_ij(f)`, and Bendat-Piersol random phase uncertainty `sigma(phi)`. Enforces `n_segments_eff >= 4.0` before validating coherence/phase.
- `extract_ods(...)`: Selects highest-SNR reference sensor (or explicit reference), masks channels failing `min_coherence` or `phase_f_max_hz`, computes signed phase-resolved ODS vectors, and compares against persisted `SpatialBaseline` (`baseline_mac`, `amplitude_ratio_vs_baseline`).
- `compute_basic_fdd(...)`: SVD singular-value separation on normalized CSD matrices classifying `NATURAL_MODE_CANDIDATE` vs `HARMONIC_OR_FORCED_CANDIDATE`, explicitly tagged `experimental_candidate_only=True`.

### 2.7 Transient STFT & Campbell Analysis ([`modal/transient.py`](../phasesight/modal/transient.py))
- `compute_multipoint_stft(...)`: Synchronized one-sided Hann STFT (`stft_complex (M, F, K_t)`, valid mask interpolation for <= 3-frame gaps, parabolic sub-bin instantaneous ridge tracking).
- `build_campbell_analysis(...)`:
  - **Mode A (`TACHOMETER_ASSISTED`):** Explicitly labeled `order_tracking_method="STFT_RPM_SLICED_ORDER_TRACKING"` (extracts synchronous harmonic amplitudes along interpolated RPM frequency trajectories rather than angle-domain resampling) and detects structural resonance crossings (`aligns_with_structural_ridge`, prominence dB).
  - **Mode B (`TACHOMETER_LESS_RIDGE_ESTIMATE`):** Tracks dominant spectrogram ridges and stationary horizontal resonance bands without external tachometer input, explicitly disclosing absence of absolute shaft RPM calibration.
- `extract_transient_ods_at_time(...)`: Averages a statistically valid multi-frame STFT slice window (`>= 9` clamped overlapping frames when available; hard reject if `< 4` slices or `k_eff < 2.2` Welch Hann-overlap effective averages) to compute genuine cross-spectral coherence (`gamma^2 >= 0.65` default), suppressing uncorrelated white noise (`>= 95%` empirical rejection) and enforcing `MeasurementValidity` rolling-shutter gates.

### 2.8 Convex-Hull VibeField Spatial Solver ([`modal/vibefield.py`](../phasesight/modal/vibefield.py))
- Interpolates real and imaginary complex ODS components (`Re(z), Im(z)`) independently over a `Delaunay` triangulation strictly inside the measured sensor `ConvexHull`, deriving `amplitude_grid = hypot(real_grid, imag_grid)` (preserving physical $180^\circ$ phase-cancellation nodal lines) and strictly masking all points outside the hull as `NaN` (`null` in JSON; zero spatial extrapolation).
- Guards against degenerate geometry: `< 3` coherent sensors -> `INSUFFICIENT_VALID_SENSORS`; SVD minor/major axis ratio `< 0.04`, minor span `< 2.0 px`, or `ConvexHull` normalized area ratio `< 0.02` -> `COLLINEAR_1D_SUPPORT`; stripped `CROSS_PHASE` / `ODS` or `DEGRADED_PARALLAX_UNVERIFIED` -> `BLOCKED_BY_METROLOGY_GATE`.
- Computes Leave-One-Node-Out error (`INTERIOR_DELAUNAY_LONO` or `BOUNDARY_LINEAR_PLANE_LONO`) and optional healthy-baseline difference grids (`|z_cur - z_base|`, `|A_cur| - |A_base|`).

### 2.9 Physical Disturbance Lab ([`metrology/disturbance_lab.py`](../phasesight/metrology/disturbance_lab.py))
- Synthesizes true image/timing corruptions onto real clips via lossless `HFYU` (fallback `FFV1`/`MJPG`) re-encoding and evaluates the full tracking, metrology, and diagnostic pipeline:
  - Continuous multi-frame scanline rolling-shutter row skew (`rolling_shutter_row_us`)
  - Isotropic Gaussian optical defocus (`blur_sigma_px`)
  - Multi-tone camera shake & roll affine transform (`camera_shake_px`, `camera_roll_deg`)
  - Global sinusoidal lighting flicker (`lighting_flicker_amp`)
  - Stochastic dropped frames propagated with explicit sparse `timestamps_override_s` (`frame_drop_rate`)
- Supports optional `max_frames` bounding (`default=120` in REST schema for `< 2 s` interactive response vs `None` for full-clip audits) and parameterized `run_disturbance_sweep(...)` returning `OperatingBoundaryCurve` with valid frame %, `mean_valid_zncc`, `rms_error_px`, `freq_error_hz`, `perturbed_validity_state`, and `layer2_ml_status`.

### 2.10 JCGM Metrology, Uncertainty & Hard ML Pre-Gate ([`metrology/uncertainty.py`](../phasesight/metrology/uncertainty.py), [`metrology/coverage.py`](../phasesight/metrology/coverage.py), [`metrology/validity.py`](../phasesight/metrology/validity.py))
- Propagates GUM combined displacement uncertainty `u_c = sqrt(u_track^2 + u_ego^2 + u_parallax^2 + u_cal^2)` and Welch-Satterthwaite effective degrees of freedom `nu_eff -> U95 = k * u_c` per channel.
- Governs `MeasurementValidity`: `VALID`, `DEGRADED`, or `REJECTED`; `uncertainty_state` remains conservatively labeled `MODEL_ESTIMATED_UNVALIDATED` whenever `compute_coverage_report` empirical coverage falls below `[0.90, 0.98]` PICP / `[0.95, 1.05]` OLS slope thresholds.
- Hard pre-gate locks probabilistic fault ranking (`MEASUREMENT_REJECTED`) under anchor contamination, excessive camera shake/parallax, `REJECTED` validity, insufficient bandwidth, or missing `nominal_rpm`.

### 2.11 Two-Layer Diagnostics & Local ML ([`diagnostics/fusion.py`](../phasesight/diagnostics/fusion.py), [`ml/`](../phasesight/ml))
- **Layer 1 (`Direct Optical Multichannel Spatial Physics`):** Zero ML weights; computes 1X/2X prominence ratios, spatial ODS phase symmetry across drive/non-drive spans, and `SpatialBaseline` MAC deviation (`evidence_available`, physical inspection cues, strict caveats).
- **Layer 2 (`SoftVotingEnsemble`, `models/phasesight_fault_ranker.joblib`):** `5,096.51 KB` calibrated ensemble (`LogisticRegression + RBF-SVM + ShallowLightGBM`) trained exclusively on baseline-relative harmonic order-band features (`ΔOrder`) from accelerometer datasets (`MAFAULDA` + `Brito V3`) across `TIER_2X`, `TIER_3X`, and `TIER_4X` (`4.62–8.50 ms` CPU inference latency). Includes positive order-elevation guardrails and Normal baseline suppression (`WITHIN_BASELINE`), plus optional local Ollama copilot narrative assistance (`POST /api/v1/diagnostics/copilot`).

### 2.12 Real-Time Monitoring Ring Buffer ([`monitoring/`](../phasesight/monitoring))
- Supports bounded circular ring buffer streaming for both single-ROI (`M=1` target + `1` anchor, `512`-sample archive, `2 Hz` spectral tick) and live multi-sensor mesh (`M <= 8` targets + anchors, incremental Welch CSD + ODS + real-time validity gates over `/ws/v1/sessions/mesh/{session_id}`), accepting browser WebSocket JPEG frames (`getUserMedia`), looped high-speed video replay, and RTSP/IP camera streams with exponential reconnect backoff.

### 2.13 Persistence & Reproducible Audit Bundles ([`storage.py`](../phasesight/storage.py))
- Local SQLite registry (`data/storage/phasesight.db`) indexing assets, statistical baselines, spatial baselines, geometric calibrations, single-ROI runs, and multi-sensor mesh runs.
- Writes full-precision `.npz` archives (`timestamps_s`, `raw_px`, `ego_comp_px`, `disp_mm`, `zncc_quality`, Hermitian CSD real/imag tensors) and streams self-contained SHA-256 checksummed audit `.zip` bundles (`manifest.json` + `displacements.csv`) via `/api/runs/mesh/{run_id}/export-bundle`.

### 2.14 FastAPI & WebSocket API ([`backend/`](../backend))
- **Total Surface:** `55` HTTP operations across `50` OpenAPI paths (`54` REST endpoints + `GET /`) and `4` WebSocket routes:
  - `/api/v1/health` (1), `/api/v1/assets*` (5), `/api/v1/baselines*` (2), `/api/v1/videos*` (4), `/api/v1/runs*` (4), `/api/v1/diagnostics*` (6), `/api/v1/sessions*` including `/api/v1/sessions/mesh/*` (14).
  - `/api/calibrations*` (4: intrinsics, planar, list, get).
  - `/api/mesh/preview-texture`, `/api/runs/mesh*` (5 including `/ods` and `/export-bundle`), `/api/baselines/spatial` (2).
  - Extended analytical endpoints ([`backend/routes/v3.py`](../backend/routes/v3.py)): `POST /api/automesh/propose`, `POST /api/runs/mesh/{run_id}/vibefield`, `POST /api/transient/analyze` (LRU cache max 4 sessions), `POST /api/transient/ods-slice`, and `POST /api/disturbance-lab/run`.
  - WebSockets ([`backend/ws.py`](../backend/ws.py)): `/ws/v1/sessions/{session_id}/ingest`, `/ws/v1/sessions/{session_id}/telemetry`, `/ws/v1/sessions/mesh/{session_id}`, and `/ws/v1/mesh/{run_id}/progress`.

### 2.15 Command-Line Interface ([`phasesight/cli.py`](../phasesight/cli.py))
- **Subcommands (`11` top-level / `14` parser actions):** `validate` (`T1–T6` matrix & legacy checks), `generate-synthetic`, `inspect`, `compare`, `ui`, `build-baseline`, `assess`, `db-info`, `asset {create, list, show}`, `capture`, and `inspect-mesh`.

---

## 3. Complete Verification & Benchmark Scorecard

### 3.1 Automated Software Verification
- **Command Executed:** `.venv/bin/pytest -v` (uncontended after all edits)
- **Result:** **`265 passed, 0 failed, 0 skipped`** in `303.08s` across 25 test modules (`test_analysis` 23, `test_api` 16, `test_automesh` 3, `test_baseline` 24, `test_calibration` 5, `test_capture` 18, `test_dic_trackers` 13, `test_disturbance_lab` 3, `test_ego_motion` 14, `test_magnifier` 7, `test_metrology` 9, `test_ml_features` 8, `test_ml_inference` 8, `test_modal_ods` 6, `test_monitoring` 16, `test_spatial_diagnostics` 2, `test_storage` 16, `test_tracker` 22, `test_transient` 3, `test_v2_models` 7, `test_validation_matrix` 13, `test_validation_suite` 1, `test_vibefield` 4, `test_video_pipeline` 18, `test_virtual_sensors` 6; 1 existing Starlette `HTTP_422_UNPROCESSABLE_ENTITY` deprecation warning).

### 3.2 Controlled Synthetic Stress & Mode Comparison ([`v1_vs_v2_audit.json`](v2_benchmark/v1_vs_v2_audit.json), [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md))

| Benchmark Scenario | Single-ROI Baseline (`UPSAMPLED_ZNCC`) | Calibrated Multi-Point Mesh (`ICGN_2D` / Planar / Multi-Anchor) | Source |
|---|---|---|---|
| Sub-pixel Fourier shift (`uint8 + 0.5 px`, `0.10–0.50 px`) | `0.00297–0.00576 px` RMSE, `2.07 ms/f` | **`0.00083–0.00101 px` RMSE** (`3x–7x` lower), gain `1.0013–1.0072`, **`0.49 ms/f`** | [`v1_vs_v2_audit.json`](v2_benchmark/v1_vs_v2_audit.json) |
| `25 deg` tilted plane `mm` scale error | `15.70%` max quadrant RMSE | **`0.0117%`** max quadrant RMSE (`1,340x` lower via `J_geom(u0)`) | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L83) |
| `0.3 deg` camera roll + translation | `0.7691 px` (`-0.44 dB`, worse than raw) | **`0.0074 px`** (`+39.92 dB` attenuation via `TIER3_HOMOGRAPHY`) | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L84) |
| Out-of-plane parallax trap (`d=0.35`, `UNKNOWN_DEPTH`) | Unflagged `0.65x` residual distortion | **`REJECTED_PARALLAX`** (`u_parallax = 0.0771 px`, ML locked) | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L85) |
| Rolling-shutter phase skew (`400 px` span, `20 us/row`) | Unflagged | **`DEGRADED`** (`ROLLING_SHUTTER_PHASE_GATED`, `CROSS_PHASE` & `ODS` stripped) | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L86) |
| `data/portable/camera_only.mp4` negative control | `CONTAMINATED` (`0.0726 px`) | **`REJECTED`**, `CONTAMINATED_ANCHOR` + `EXCESSIVE_CAMERA_SHAKE`, `L2 = MEASUREMENT_REJECTED` | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L71-L74) |

### 3.3 Real High-Speed Optical & Sensor Reference Benchmarks

| Benchmark Dataset | Physical Conditions | Key Measured Result | Source |
|---|---|---|---|
| **Kang 9-Run Steady Rotor** (`1000/2000/3000 RPM`, `Unb1–3`, `500 FPS`) | `1280x800` Phantom AVI vs `1000 Hz` eddy probes | `100%` valid frames; `T1` sync `1X mean |Δf| = 0.050 Hz` (`37.07 dB`), `T3` `mean |Δf| = 0.030 Hz`; restores `3000 RPM` unbalance monotonicity (`0.0640 -> 0.0772 -> 0.0926 px`); `4`-target runtime `1.81–2.20 s`; flags `2000 RPM` bedplate resonance (`PARALLAX_EXCEEDS_SNR` + `CONTAMINATED_ANCHOR`) | [`V1_VS_V2_AUDIT_SCORECARD.md`](v2_benchmark/V1_VS_V2_AUDIT_SCORECARD.md#L39-L63) |
| **Kang `1000rpm-Unb1` 4-Point Spatial ODS** | 4 shaft spans @ `500 FPS`, `35.156 Hz` query | **Optical-vs-Eddy ODS MAC = `0.9477`** (`0.94766`); pairwise coherences `0.9908–1.0000`; `T4` peak freq err `0.03%`, `T1` `0.55%` (validity `DEGRADED`, `PIXEL_ONLY`) | [`1000rpm_unb1_reference_validation.json`](v2_benchmark/1000rpm_unb1_reference_validation.json) |
| **LADISK Printer Bed** (Zenodo `21476609`, `60–300 Hz` sweep, `view_0` & `view_1`) | `384x384` `1000 FPS` decimated MRAW + `6x4` 29-view checkerboard (`20 mm`) + ArUco + PCB 288D01 `acc` | Native intrinsics RMSE `0.0861 px` (`0.0431 px` @ `384x384`); planar RMSE `0.0000` / `0.1912 px`; `25`-pt `ICGN_2D` `100.0%` valid (`ZNCC 0.9987` / `0.9984`); 2-view stereo DLT epipolar residual **`0.00121 px`** (measuring `0.0233–0.0622 mm` out-of-plane `dZ` vs `0.0041 mm` in-plane); 25-pt cross-view MAC **`0.8097` (`77.5 Hz`)**, **`0.8830` (`126.5 Hz`)**, **`0.6317` (`214.5 Hz`)**; band-limited (`50–350 Hz`) driving-region FRF spectral cosine **`0.9206–0.9955`** (`0.0 Hz` peak freq diff) and waveform **`|r| = 0.87–0.96`** (`-0.8717` / `-0.9569`, negative sign from opposite camera-normal vs. accelerometer mounting polarity); honest `N=34` coverage `PICP = 0.765`, `slope = 1.153`, `R^2 = 0.911` under `[g]` vs `PICP = 0.294` literal `[m/s^2]` -> preserves `MODEL_ESTIMATED_UNVALIDATED` disclosure | [`ladisk_printer_bed_validation.json`](v2_benchmark/ladisk_printer_bed_validation.json), [`LADISK_PRINTER_BED_VALIDATION.md`](v2_benchmark/LADISK_PRINTER_BED_VALIDATION.md) |
| **PoliTo CAMELOT 3-Storey Aluminum Frame** (Zenodo `10412857`, *Data* 10(4), 45) | `200 Hz` multi-floor PCB `3701G2FA3G` (`1.0 V/g`) + `25 FPS` Canon `EOS 1100D` `.MOV` | **`COMPLETED` (`7` curated runs across `C_Impulsive` & `D_Roving_hammer`):** `100.0%` valid targets; Mode 1 `|Δf| = 0.049 Hz` (`1.18%–1.64%`), co-located **3-floor Hardware `MAC = 0.9865–0.9948`** (`WO`, `B10`, `B10B11`, `WO_3Y`, `B10B11_3Y`), Mode 2 `MAC = 0.9619–0.9778` (`B10`, `B10B20`); structural stiffening `WO -> B10` (`+0.879 Hz`) & `WO -> B10B11` (`+1.172 Hz`) matched with **`0.000 Hz` shift error** and flagged **`FREQUENCY_SHIFT`** (`MAC = 0.9471–0.9972`) by `SpatialBaseline`; `N=126` coverage `R^2 = 0.984–0.985`, `PICP = 1.000`, `E_n <= 1.0 = 1.000`, OLS slope `0.879–0.884` (`MODEL_ESTIMATED_UNVALIDATED` & `ROLLING_SHUTTER_UNQUANTIFIED` honestly retained) | [`polito_camelot_validation.json`](v2_benchmark/polito_camelot_validation.json), [`POLITO_CAMELOT_VALIDATION.md`](v2_benchmark/POLITO_CAMELOT_VALIDATION.md) |

### 3.4 Transient Resonance & Campbell Order-Slicing Benchmark ([`transient_resonance_benchmark.json`](v2_benchmark/transient_resonance_benchmark.json))
Evaluated on Kang `0 -> 3000 RPM` ramp-up recordings (`500 FPS`, `nperseg=256`, `75%` overlap) against synchronous `1000 Hz` Channel 4 eddy probes:

| Ramp Clip | Frames (`500 Hz`) | Optical Peak (`t`, `f`, `A`) | Eddy Peak `f` | Resonance `|Δf|` | Optical-vs-Eddy Ridge `r` (`MAE`) | Mode A (`STFT_RPM_SLICED_ORDER_TRACKING`) / Mode B Crossings | ODS Valid Count / VibeField Status |
|---|---:|---|---:|---:|---:|---|---|
| `4s-Unb1` | 3,719 | `3.33 s`, `35.66 Hz`, `0.990 px` | `35.16 Hz` | **`0.51 Hz`** | **`0.9984`** (`0.67 Hz`) | `3` crossings (`1X @ 35.16 Hz, 2109 RPM, +23.6 dB`; `2X @ 34.67 Hz, 1040 RPM, +13.5 dB`) / `1` (`35.66 Hz`) | `5` (`coh 0.9985–1.0000`) / `COLLINEAR_1D_SUPPORT` |
| `6s-Unb1` | 3,761 | `4.74 s`, `35.39 Hz`, `1.210 px` | `35.16 Hz` | **`0.23 Hz`** | **`0.9935`** (`0.77 Hz`) | `5` crossings (`1X @ 35.16 Hz, 2109 RPM, +24.3 dB`) / `1` (`35.39 Hz`) | `5` (`coh 0.9992–0.9999`) / `COLLINEAR_1D_SUPPORT` |

*(Honest disclosure: 5 collinear shaft targets span `< 2%` convex-hull thickness, so `compute_vibefield` explicitly emits `COLLINEAR_1D_SUPPORT` rather than interpolating a degenerate 2D surface.)*

### 3.5 AutoMesh Unsupervised Placement vs. Manual Benchmark ROIs
Executed post-fix `propose_virtual_sensor_mesh -> analyse_video_mesh` across 4 datasets (confirming `anchor.plane_relation="COPLANAR_VERIFIED"` only after visual placement verification):

| Dataset (`W x H`) | AutoMesh Runtime & Sizes | AutoMesh Quality (`min / mean valid %`, `1X Err`, Max SNR, `anchor_rms`) | Manual ROI Comparison |
|---|---|---|---|
| `portable/baseline.mp4` (`640x360`) | `0.54 s`, sizes `[31, 31, 31, 31, 31, 31]` (`T`) / `[31, 31, 31]` (`A`) | `98.8% / 99.8%`, `auto_T1` `8.500 Hz` (`err = 0.00007 Hz`), `21.69 dB`, `0.1548 px` | `100%`, `8.501 Hz` (`err = 0.00052 Hz`), `23.53 dB`, `0.1218 px` |
| `1000rpm-Unb1.avi` (`1280x800`) | `0.75 s`, sizes `[21, 21, 31, 21, 45, 45]` (`T`) / `[21, 21, 21]` (`A`) | `100% / 100%`, shaft `auto_T4` `16.728 Hz` (`err = 0.058 Hz`, `26.31 dB`; `auto_T5` `err = 0.052 Hz`; collar `auto_T1` tracks `4X` `66.69 Hz`), `0.0151 px` | `100%`, `16.842 Hz` (`err = 0.161 Hz`), `25.90 dB`, `0.0143 px` |
| `4s-Unb1.avi` (`frames 1500..1530`) | Mid-ramp (`21 / 31 px`) | Automatically selects `1D_DIRECTIONAL` shaft targets (`x=388, 568, 758`) and `2D_FULL` quiet bed anchors (`0.024–0.031 px`) | Aligned manual shaft spans `T1–T5` track `35.66 Hz` resonance (`r=0.9984`) |
| `LADISK view_0_01` (`384x384`, 300f `HFYU`) | `0.18 s`, sizes `[21, 21, 21, 21, 21, 21]` (`T`) / `[45, 21, 21]` (`A`) | `100% / 100%`, `63–66 Hz` swept-shaker band (`34.1–50.85 dB` SNR), `anchor_rms = 0.0569 px` (all field features vibrate under full-plate shaker excitation unless operator locks off-plate ground) | Grid `25`-pt `ICGN_2D`: `100%` valid, `ZNCC 0.9987` |

### 3.6 Disturbance Lab Operating Boundaries & M1 Latency ([`disturbance_lab_boundaries.json`](v2_benchmark/disturbance_lab_boundaries.json), [`DISTURBANCE_LAB_BOUNDARIES.md`](v2_benchmark/DISTURBANCE_LAB_BOUNDARIES.md))
Measured on `data/portable/baseline.mp4` (`HFYU` lossless internal transport):
- **Single-Run Wall-Clock Latency:** **`5.34 s`** (`600` frames full clip, `nperseg=128`); **`1.74 s`** (`120` frames interactive preview cap, `nperseg=64`, default HTTP `max_frames=120`).
- **6-Point Operating Boundary Sweeps (`120` frames each):**

| Sweep Parameter (`runtime`) | Safe Operating Band (`VALID`) | Transition Threshold (`DEGRADED` / `REJECTED`) | Rejection Mechanism & ML Gate |
|---|---|---|---|
| `blur_sigma_px` (`9.13 s`) | `0.0–1.0 px` (`100%` valid, `ZNCC 0.942–0.968`, `rms_err <= 0.038 px`, `freq_err <= 0.0074 Hz`) | **`>= 2.0 px` -> `REJECTED`** (`0.0%` valid frames through `4.0 px`) | `INSUFFICIENT_ANCHORS`, `REJECTED_LOW_TEXTURE`, `ML = MEASUREMENT_REJECTED` |
| `camera_shake_px` (coplanar verified anchor, `8.88 s`) | `0.0–1.0 px` (`100%` valid, `rms_err <= 0.0048 px`, `freq_err <= 0.0021 Hz`) | **`>= 2.0 px` -> `DEGRADED`** (`100%` valid, `freq_err <= 0.0008 Hz`) | `CONTAMINATED_ANCHOR` triggered as residual shake leaks at `>= 2.0 px` |
| `camera_shake_px` (`UNKNOWN_DEPTH` anchor, `10.59 s`) | None (`0.0–0.25 px` already `DEGRADED`) | **`>= 0.50 px` -> `REJECTED`** (flip at `0.50 px` through `3.0 px`) | `DEGRADED_PARALLAX_UNVERIFIED` -> `PARALLAX_EXCEEDS_SNR`, `ML = MEASUREMENT_REJECTED` |

### 3.7 Apple M1 8 GB Decode + Track Throughput Profile ([`m1_hardware_profile.json`](v2_benchmark/m1_hardware_profile.json))

| Benchmark Mode | Sensor Count `M` | `31x31` IC-GN Throughput (`Mean ms/f`) | `45x45` IC-GN Throughput (`Mean ms/f`) | Peak RSS (MB) |
|---|---:|---|---|---:|
| Memory-only raw frames (`1280x720`) | 4 | `775.04 FPS` (`1.29 ms`) | `633.04 FPS` (`1.58 ms`) | `118.1–118.2` |
| Memory-only raw frames (`1280x720`) | 8 | `383.49 FPS` (`2.61 ms`) | `313.83 FPS` (`3.19 ms`) | `118.3–118.6` |
| Memory-only raw frames (`1280x720`) | 64 | `47.27 FPS` (`21.15 ms`) | `38.90 FPS` (`25.71 ms`) | `120.6–122.9` |
| End-to-end `1080p` H.264 MP4 decode + track | 4 | **`228.95 FPS`** (`4.37 ms`) | **`241.90 FPS`** (`4.13 ms`) | `172.5–173.8` |
| End-to-end `1080p` H.264 MP4 decode + track | 8 | **`168.37 FPS`** (`5.94 ms`) | **`153.87 FPS`** (`6.50 ms`) | `174.7–175.3` |
| End-to-end `1080p` H.264 MP4 decode + track | 32 | `57.53 FPS` (`17.38 ms`) | `50.39 FPS` (`19.84 ms`) | `173.1–178.1` |
| End-to-end `1080p` H.264 MP4 decode + track | 64 | **`29.62 FPS`** (`33.76 ms`) | **`26.50 FPS`** (`37.74 ms`) | `174.9–180.1` |

### 3.8 Machine Learning Benchmarks (`models/model_card.json` & `reports/ml_audit/`)
*Explicit domain scope: Layer 2 ML is trained exclusively on contact accelerometer velocity PSD benchmarks (`MAFAULDA` + `Brito V3`) and evaluates baseline-relative harmonic delta-order patterns (`Δ1X–Δ4X`) rather than absolute optical thresholds.*

- **In-Distribution & Bidirectional Transfer (`SoftVotingEnsemble` vs `PhysicsRule`, baseline-relative `ΔOrder`):**
  - `MAFAULDA` Speed CV: `SoftVotingEnsemble` Macro-F1 **`0.8127`** (Accuracy `0.8215`) vs `PhysicsRule` **`0.6760`**.
  - `MAFAULDA` Severity CV: `SoftVotingEnsemble` Macro-F1 **`0.8118`** (Accuracy `0.8191`) vs `PhysicsRule` **`0.6760`**.
  - `Brito` LOOCV: `SoftVotingEnsemble` Macro-F1 **`0.8547`** (Accuracy `0.8554`) vs `PhysicsRule` **`0.6180`**.
  - Bidirectional Cross-Rig Transfer: `MAFAULDA -> Brito` Macro-F1 **`0.9990`** (`standalone` collapses to `0.3360`); `Brito -> MAFAULDA` Macro-F1 **`0.7735`**.
  - OOD Bearing Rejection: `30.3%` (`TIER_2X`), `38.6%` (`TIER_3X`), `47.2%` (`TIER_4X`) escalation on unseen bearing faults while retaining `77.5%–99.6%` in-distribution windows (`retained accuracy 84.6%–99.95%`).
- **Cold 3rd-Machine Contact Accelerometer Transfer (`Qasim & Almubarak 2026`, [`EXPERIMENT2C_QASIM_REPORT.md`](ml_audit/EXPERIMENT2C_QASIM_REPORT.md), `3,545` files, `9,504` fault windows @ `600/900/1200 RPM`):**
  - Zero-shot frozen inference (0 retraining/retuning): **`0.963` (`TIER_2X`) / `0.983` (`TIER_3X`) / `0.987` (`TIER_4X`) Macro-F1** on unbalance vs misalignment (`1.000` run-level F1 across all 3 tiers), outperforming the 5-line physics rule (`0.956 / 0.951 / 0.955`) and standalone baseline-free ratio rules (`0.630`). Raw 3-class accuracy in `TIER_3X` dropped to `0.812` due to `900 RPM` harmonic leakage into looseness (`TIER_4X` recovers `0.948`).
- **Real Optical ML Audit ([`EXPERIMENT3_OPTICAL_ML_REPORT.md`](ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md)):**
  - Refuses (`MEASUREMENT_REJECTED`) on `100%` of anchor-coupled runs (`camera_only.mp4` and bedplate-coupled `Kang 1000/2000 RPM` runs) in `< 0.3 ms`; flags `portable/changed.mp4` (`misalignment 63.3%`, `Δ2X = +15.65 dB`) in `4.82 ms`.

---

## 4. Current UI Baseline (Embedded Screenshots & UX Critique)

All screenshots below reside under `reports/e2e_screenshots/` and were captured against the live Next.js 16 + FastAPI stack (`scripts/test_v2_mesh_ui_e2e.py` and `scripts/test_browser_ui.py`).

### 4.1 Current Screens

![Single-ROI Live Monitor at 500 FPS](e2e_screenshots/01_live_monitor_active.png)
*Figure 1 — Single-ROI Live Monitor (`LiveMonitorView`): 500 FPS Kang replay preset with Cyan/Amber ROI overlays, dual X/Y quality gating (`X VALID 16.69 Hz`, `Y CONTAMINATED`), live displacement oscilloscope, Welch PSD, and RPM observability lock.*

![Geometric Calibration Wizard](e2e_screenshots/v2_01_calibration_wizard.png)
*Figure 2 — Geometric Calibration Wizard (`CalibrationWizard`): Interactive Frame 0 fiducial picker, 4-point planar homography solver (`RMSE: 0.000 px`, `Centroid Scale: 0.5000 mm/px`), optional checkerboard K/D intrinsics inputs, explicit `Scale Rel Unc` input, and scalar/pixel fallback buttons.*

![Multi-Sensor Virtual Mesh Workstation](e2e_screenshots/v2_02_mesh_workstation.png)
*Figure 3 — Multi-Sensor Batch Workstation (`V2MeshInspectWorkspace`): Multi-ROI canvas showing accepted `ICGN_2D` targets/anchors alongside hatched `REJECTED_LOW_TEXTURE` (`T3`), validity & metrology gate banners, discrete-point Spatial ODS vector plot, full-width uncertainty channel table (`95% U95`, `v_eff`), and Two-Layer Diagnostics.*

![Batch Single-ROI Regression, OrbitPlot & Motion Magnifier](e2e_screenshots/v2_04_v1_regression.png)
*Figure 4 — Batch Single-ROI Screening Mode (`BatchInspectView`, `OrbitPlot`, `MotionMagnifierCard`, `DiagnosticPanel`): Guided demo scenarios, harmonic `Δ1X/Δ2X` evidence bars, quarantined band-selective WebP Laplacian motion magnifier, and offline ROI inspector.*

![Live Multi-Sensor Virtual Mesh Streaming](e2e_screenshots/v2_05_live_mesh.png)
*Figure 5 — Real-Time Multi-Sensor Live Mesh (`LiveMeshPanel`): Circular ring buffer (`247 / 512`), live `10.31 Hz` ODS vector visualization with crossed-out `REJECTED_LOW_TEXTURE` anchor (`A2`), calibrated multi-channel `|Δr|` envelope oscilloscope, unclipped `95% U95` channel table, and live Layer 1 spatial physics assessment.*

![Assets, Statistical Baselines & Mesh Run History](e2e_screenshots/v2_03_assets_history.png)
*Figure 6 — Assets & History Inspector (`AssetsHistoryView` + `V2MeshHistorySection`): Asset CRUD, statistical MAD baseline builder, persisted `SpatialBaseline` MAC links, one-click `.zip` SHA-256 audit bundle export, and full historical multi-sensor ODS/table reconstruction.*

### 4.2 Honest UX Baseline Assessment
- **What Works Well Today:**
  - Cohesive industrial dark Zinc/Sky aesthetic with clear semantic color coding (Cyan targets, Amber anchors, Red rejected patches/contamination).
  - Uncompromised scientific honesty surfaced inline (mode uncertainty disclosures, `MODEL_ESTIMATED_UNVALIDATED` badges, crossed-out invalid ODS nodes, and quarantined band-selective Motion Magnifier).
  - Preserves all real-time single-ROI and multi-sensor (`<= 8` channels) workflows side-by-side.
- **Concrete UX & Exposure Gaps to Resolve Next:**
  1. **Unwired Analytical Engines:** `AutoMesh`, `Transient STFT & Campbell Diagram`, `Convex-Hull VibeField`, and `Disturbance Lab` are fully built and tested in `phasesight/` and `backend/routes/v3.py`, but have zero interactive UI panels today.
  2. **Navigation & Dense Vertical Stacking:** Multi-pane vertical scrolling puts setup forms, canvases, ODS plots, tables, and Layer 1/2 diagnostics in one long column; in full-page captures (`v2_02`, `v2_05`), the floating header bar overlaps mid-page canvas sections when scrolling.
  3. **No Dedicated Judge / Guided Validation Mode:** Evaluators currently switch manually across presets and tabs rather than stepping cleanly through curated failure modes, transient resonance sweeps, and physical scale verification in one guided flow.

---

## 5. Comparison Against Commercial Factory Vision & Vibration Systems

| Capability / Dimension | **PhaseSight (Current Baseline)** | **RDI Technologies Iris M / Iris CM** | **ZEISS ARAMIS / Correlated Solutions VIC-3D** | **Industrial IEPE Accelerometers + DAQ (e.g., BK Connect / SKF)** |
|---|---|---|---|---|
| **Primary Modality & Footprint** | Local-first CPU Python/Next.js software (`MP4`/`AVI`/`MRAW`/Webcam/RTSP) | Turnkey ruggedized hardware+software (`i7/32 GB`, 180–1,300 FPS USB3 global-shutter cameras, Iris CM 24/7 continuous) | Turnkey dual-camera stereo-DIC metrology rig (`VDI/VDE 2634`, hardware trigger, narrow-band blue LED) | Contact piezo IEPE sensors wired to multi-channel 24-bit IEPE DAQ (`10–51.2 kHz`) |
| **Noise Floor / Calibration Basis** | Synthetic `0.00083 px` IC-GN RMSE; monocular `J_geom` (`0.0117%` planar err); `MODEL_ESTIMATED_UNVALIDATED` until empirical coverage calibrated | Commercial optical bench spec (`< 0.25 um` @ `1 m` working distance on dedicated Iris M optics) | Factory VDI-certified **3D** sub-micron/microstrain calibration (`X, Y, Z` + strain tensor across curved geometry) | NIST/ISO-16063 factory-calibrated mV/g sensitivity across fixed mounted axis |
| **Out-of-Plane & 3D Deflection** | Monocular 2D planar homography + offline 2-view stereo DLT benchmark helper (`0.00121 px` epipolar on LADISK); flags unverified `UNKNOWN_DEPTH` parallax | Monocular 2D pixel motion amplification per view (Iris MX/M high-speed multi-view add-ons) | Native hardware-synchronized stereo **3D** full-field displacement and surface strain | Direct single-axis or triaxial local acceleration along sensor mounting normal |
| **Usable Bandwidth** | Camera-limited (`Nyquist * 0.84`: `25 Hz` @ `60 FPS`, `210 Hz` @ `500 FPS`, `420 Hz` @ `1000 FPS`) + exposure/rolling-shutter phase gates | Camera-limited (`180–1,300+ FPS`; high-speed options up to several kHz at cropped ROI) | Camera-limited (`10 Hz–100+ kHz` depending on Photron/Phantom stereo heads) | **`0.5 Hz – 20+ kHz`** continuous high-frequency bearing inner/outer/ball envelope fault bands |
| **Honesty / Self-Rejection Gates** | **Unique first-class pipeline:** Hard `ROLLING_SHUTTER_PHASE_GATED`, `PARALLAX_EXCEEDS_SNR`, `CONTAMINATED_ANCHOR`, `COLLINEAR_1D_SUPPORT`, Welch `n_eff` gate, & ML `MEASUREMENT_REJECTED` | Proprietary commercial software; primarily operator-guided visual Motion Amplification (RDI-patented workflow) | Rig-enforced speckle calibration quality, stereo projection residuals, and locked calibration volume | Sensor fault/open-short IEPE bias checks & ISO 20816 severity zones; assumes rigid stud mount |
| **Adversarial Stress & Transparency** | Built-in physical `Disturbance Lab`, SHA-256 audit `.zip` bundle, open CSV/NPZ exports, transparent PICP coverage reporting | Closed proprietary ecosystem | Closed proprietary metrology ecosystem | Standardized `UFF`/`CSV` export; proprietary analyzer software |
| **Entry Hardware & Software Cost** | Open local software (`$0` licensing); runs on existing laptop + webcam or arbitrary high-speed footage | `$25k–$75k+` turnkey commercial hardware + annual enterprise licensing | `$50k–$200k+` certified stereo camera + lighting metrology turnkey package | `~$500–$2,000+` per instrumented point (sensors + cabling + shielded multi-ch DAQ + license) |

### Honest Assessment of Relative Position
- **Where PhaseSight Uniquely Differentiates:** First-principles non-contact multi-point DIC + Hermitian ODS software with **explicit mathematical refusal gates** (parallax depth ratio, rolling-shutter cross-phase horizon, common-mode anchor spectral leakage, 1D collinearity support checks, and hard ML lockouts), automated physics-driven **AutoMesh** ROI/subset sizing, bounded **Convex-Hull VibeField** visualization (zero false spatial extrapolation), and a reproducible physical **Disturbance Lab** running locally on a consumer CPU.
- **Where Commercial Factory Systems Strictly Outperform Today:** Traceable ISO/VDI factory calibration certificates, full 3D stereo out-of-plane field reconstruction (`Z` & surface strain), harsh-environment NEMA/IP67 continuous optical lighting enclosures, and `10–20 kHz` high-frequency rolling-element bearing impact envelope diagnostics that standard `30–500 FPS` video cannot sample above Nyquist.

---

## 6. Current Gaps, Risks & Pre-Submission Checklist (Target: December 26)

1. **Frontend UI Overhaul & Analytical Engine Integration (`frontend/`):**
   - Expose **AutoMesh**, **Transient STFT & Campbell Diagram** (interactive time-frequency cursor driving `ODS` + `VibeField`), **Bounded Convex-Hull VibeField** surfaces with node overlay and `COLLINEAR_1D_SUPPORT` / `BLOCKED_BY_METROLOGY_GATE` states, and **Disturbance Lab** interactive perturbation sliders & Operating Boundary curves.
   - Re-architect layout navigation so top chrome never overlaps scrolled workspace canvases and primary diagnostic conclusions are visible without marathon vertical scrolling.
2. **Guided Judge / Evaluation Mode & Clamped-Ruler Physical Demo:**
   - Implement a streamlined Judge Mode preset selector demonstrating (a) calibrated physical unit tracking against a live/recorded clamped steel ruler deflection verification (`mm` vs physical ground truth), (b) transient critical-speed crossing (`Kang 4s-Unb1` / `6s-Unb1`), and (c) live Disturbance Lab refusal-gate trigger (`VALID -> REJECTED` + ML lockout).
3. **Top-Level Documentation & Visual Polish (`README.md`):**
   - Refine the `README.md` opening hook, link clean refreshed UI screenshots and key validation tables without internal development jargon.
4. **End-to-End Verification & Final Demo Capture:**
   - Run Playwright browser E2E suite covering both legacy single-ROI paths and every new UI workflow (`0` console errors, `0` HTTP 500s).
   - Record concise technical demonstration video showcasing live tracking, AutoMesh placement, Campbell crossing slice -> VibeField, and physical Disturbance Lab failure boundary behavior.
