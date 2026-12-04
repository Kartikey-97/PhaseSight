# PhaseSight V2 — Task 0 Local Repository Audit & Baseline Lock

- **Audit Date:** 2026-12-04
- **Blueprint Verified:** `docs/PHASESIGHT_V2_BLUEPRINT.md` (read in full, 459 lines, prior to Task 0 audit)
- **Repository Root:** `/Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit`
- **Host Observed:** macOS (`Darwin 25.6.0 arm64`), `Apple M1`, `8,589,934,592` bytes (8 GB unified RAM)
- **Code Edits Made During Task 0:** None (documentation-only audit lock in `docs/V2_AUDIT_NOTES.md`)

---

## 1. Git Baseline & Working Tree Lock

- **Branch:** `main` (up to date with `origin/main`)
- **`HEAD` SHA:** `49a69cba88ce859eeedb06baefebf0e77f5143ac`
- **`git status` (pre-audit):** Clean tracked working tree; only untracked file before this note was `docs/PHASESIGHT_V2_BLUEPRINT.md`.
- **`git log -n 10 --oneline`:**
  ```text
  49a69cb (HEAD -> main, origin/main) Merge feat/ml-diagnostics: sub-pixel ZNCC fix, 3-machine baseline-relative ML engine, flagship SaaS UI, and motion magnification
  3e103b3 (origin/feat/ml-diagnostics, feat/ml-diagnostics) docs: polish first-screen README and archive legacy root docs
  2636c5d feat(sprint3): cold Qasim 2026 validation, Zinc/Sky SaaS UI, and Render 512MB pack
  fbd8e8c feat(ml,ui,deploy): integrate SoftVotingEnsemble, eliminate root-cause ML warnings, polish flagship UI & add hosted demo deploy pack
  25f4ffb feat: add quarantined motion magnification, 1-click demos, OrbitPlot, and provenance audit
  c6f45b0 Add benchmark charts, v1.0 README overhaul, Docker setup, and Devpost submission kit (Batch B)
  b40490a Harden ML inference guardrails, add joint-tier training & wire AI screening into CLI and print reports
  aba7bc1 Add Experiment 3A real optical video ML audit and DiagnosticPanel E2E verification
  411e594 Integrate local baseline-relative ML inference engine, API, and DiagnosticPanel UI (Phase 3)
  63eb9dc Add backend package and pythonpath config for CI pytest discovery
  ```

---

## 2. Baseline `pytest` Verification

Ran `.venv/bin/pytest -v` (using `pyproject.toml` config: `testpaths = ["tests"]`, `pythonpath = ["."]`, `addopts = "-q"`):

- **Result:** `171 passed, 1 warning in 253.57s (0:04:13)` across all 13 test files:
  - `tests/test_analysis.py` (23 passed)
  - `tests/test_api.py` (12 passed)
  - `tests/test_baseline.py` (23 passed)
  - `tests/test_capture.py` (13 passed)
  - `tests/test_magnifier.py` (7 passed)
  - `tests/test_ml_features.py` (8 passed)
  - `tests/test_ml_inference.py` (7 passed)
  - `tests/test_monitoring.py` (13 passed)
  - `tests/test_storage.py` (15 passed)
  - `tests/test_tracker.py` (22 passed)
  - `tests/test_validation_matrix.py` (10 passed)
  - `tests/test_validation_suite.py` (1 passed)
  - `tests/test_video_pipeline.py` (17 passed)
- **Observed Warning (1):** `tests/test_api.py::test_baseline_build_valid_axes_enforcement` emits `StarletteDeprecationWarning: 'HTTP_422_UNPROCESSABLE_ENTITY' is deprecated. Use 'HTTP_422_UNPROCESSABLE_CONTENT' instead.` from `.venv/lib/python3.13/site-packages/fastapi/telemetry/_api.py:244`.

---

## 3. `pyproject.toml`, Python 3.14 Status, and Package Versions

### 3.1 `pyproject.toml` Summary
- **Package:** `phasesight-validation-kit` `0.1.0`, `requires-python = ">=3.11"`
- **Core `dependencies`:** `numpy>=1.26`, `scipy>=1.12`, `opencv-python>=4.9`, `matplotlib>=3.8`, `pillow>=10.0`, `fastapi>=0.115`, `uvicorn[standard]>=0.30`, `python-multipart>=0.0.9`, `websockets>=13.0`, `scikit-learn>=1.5`, `lightgbm>=4.0`, `joblib>=1.4`
- **Optional extras:**
  - `backend`: `fastapi`, `uvicorn[standard]`, `python-multipart`, `websockets`, `scikit-learn`, `lightgbm`, `joblib`
  - `dev`: `pytest>=8.0`, `httpx>=0.27`, `httpx2>=2.0`
  - `ml`: `scikit-learn>=1.5`, `lightgbm>=4.0`, `joblib>=1.4`, `pandas>=2.2`, `pyarrow>=15.0` (note: Blueprint Rule 1.4 prohibits adding `pyarrow` as a mandatory V2 core runtime dependency)
- **CLI Entry Point:** `phasesight = "phasesight.cli:main"`
- **CI Matrix (`.github/workflows/ci.yml`):** `python-version: ["3.12", "3.13"]` (plus Node 20 for `frontend/`).

### 3.2 Critical Environment Finding: Python 3.14 vs. `.venv` (Python 3.13.15)
Checking the interpreters installed on this host reveals a discrepancy between the Blueprint's Python 3.14 assumption and the current workspace `.venv`:

1. **`/opt/homebrew/bin/python3` (`Python 3.14.8`):**
   - Path: `/opt/homebrew/Cellar/python@3.14/3.14.8/bin/python3`
   - Installed packages (`pip list`): **only `pip 26.2.1` and `wheel 0.48.0`**.
   - **None** of the PhaseSight runtime or test packages (`numpy`, `scipy`, `opencv-python`, `scikit-learn`, `lightgbm`, `fastapi`, `pydantic`, `pytest`) are installed under Python 3.14.8 yet.
2. **Repository `.venv` (`Python 3.13.15`, used by `scripts/dev.sh` and `.venv/bin/pytest`):**
   - Base interpreter: `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13`
   - All project dependencies are installed and verified passing `pytest`:
     - `numpy`: `2.5.5`
     - `scipy`: `1.18.1`
     - `opencv-python`: `5.1.0.95`
     - `scikit-learn`: `1.9.1`
     - `lightgbm`: `4.7.0`
     - `fastapi`: `0.165.0`
     - `pydantic`: `2.14.4`
     - `matplotlib`: `3.11.2`
     - `pillow`: `13.0.0`
     - `uvicorn`: `0.54.0`
     - `python-multipart`: `0.0.34`
     - `websockets`: `17.4`
     - `joblib`: `1.6.0`
     - `pytest`: `9.2.0`
     - `httpx`: `0.28.1`
     - `httpx2`: `2.16.2`
     - `pandas`: `3.1.1`
     - `pyarrow`: `26.0.1`
3. **Global `/opt/homebrew/bin/pytest` (`Python 3.11.18`):**
   - Shebang points to `/opt/homebrew/opt/python@3.11/bin/python3.11` (`numpy 2.4.6`, `scipy 1.17.1`, `scikit-learn 1.6.1`, `lightgbm 4.7.0`, `fastapi 0.116.2`, `pydantic 2.14.1`, `pytest 9.1.1`, **`opencv-python` NOT INSTALLED**). Running bare `pytest` without `.venv/bin/pytest` fails on `import cv2`.

**Actionable note for V2 setup:** Always invoke `.venv/bin/python` / `.venv/bin/pytest` (currently Python 3.13.15) unless and until a dedicated Python 3.14 virtual environment is intentionally provisioned and verified for `opencv-python`, `scipy`, and `lightgbm` arm64 wheels.

*(Also noted in `frontend/package.json`: Next.js `16.4.6`, React `19.3.0`, Tailwind CSS `4.3.3`, TypeScript `^5`.)*

---

## 4. `phasesight/tracker.py` — `grid_size` Pooling & Return Contracts

- **Confirmed: `grid_size` pools sub-patches into a single ROI displacement measurement, NOT independent sensor channels.**
- **Implementation details (`PhaseCorrelationTracker`, L196–748):**
  - `_init_channel_grids` (L358–398) enables sub-grid tiling only when `grid_size > 1` **and** `roi.width >= grid_size * 24` and `roi.height >= grid_size * 24`; otherwise `effective_grid` silently falls back to `1`.
  - `_compute_subgrid_boxes` (L101–120) splits the ROI into `grid_size x grid_size` tiles with ~25% overlap (`tile_w = max(16, min(width, int(round(width / (1.0 + 0.75 * (grid_size - 1))))))`, same for `tile_h`).
  - `_measure_roi` (L422–465):
    - When `effective_grid == 1`, measures a single patch via `_measure_channel`.
    - When `effective_grid > 1`, evaluates each sub-tile independently, skips tiles whose raw std `< min_texture_std` or response `< min_response`, computes `valid_ratio = len(dx_valid) / len(tiles)`, requires `valid_ratio >= 0.4` (else returns `(nan, nan, median_bad_resp, valid_ratio, any_promoted)`), and **pools all valid sub-tiles via `np.median(dx_valid)`, `np.median(dy_valid)`, `np.median(resp_valid)`** into a single `(dx, dy)` tuple for that ROI.
  - Subpixel algorithms (`SUPPORTED_SUBPIXEL_METHODS = ("upsampled_zncc", "phase_correlate")`):
    - Default `upsampled_zncc` (`upsample_factor=100`): two-stage Guizar-Sicairos DFT upsampling (`_get_zncc_kernel`, `_prepare_zncc_reference`, `_estimate_upsampled_zncc`) against Hann-windowed zero-mean unit-variance reference `_KeyframeChannelState.ref_norm`.
    - `adaptive_keyframe=False` by default (`keyframe_interval=300`); promotes only on near-zero-crossings (`frames_since_keyframe >= keyframe_interval and resp >= 0.75 and hypot(raw_dx, raw_dy) <= 0.20`).
  - `process_patches` / `process` subtracts scalar anchor translation (`relative_dx_px = target_dx - anchor_dx`, `relative_dy_px = target_dy - anchor_dy`) — no rotation, scale, or planar homography compensation.
- **Return types (`phasesight/tracker.py`):**
  - `ROI(x, y, width, height)` (minimum `32x32` px validated by `ROI.validate`).
  - `MotionSample` (aliased as `FrameTrackingResult = MotionSample`, L83–98): frozen dataclass with fields `timestamp_s`, `target_dx_px`, `target_dy_px`, `anchor_dx_px`, `anchor_dy_px`, `relative_dx_px`, `relative_dy_px`, `target_response`, `anchor_response`, `valid: bool = True`, `rejection_reason: str | None = None`, `valid_patch_ratio: float = 1.0`.
  - `check_roi_texture(...) -> tuple[bool, float]` and `validate_rois(...) -> list[str]`.
- **Callers of `grid_size`:** `phasesight/video.py` (`analyse_video`), `phasesight/cli.py` (`inspect --grid-size`), `phasesight/magnifier.py` (forces `grid_size=1`), and `tests/test_tracker.py` (`test_multipatch_grid_rejects_local_glare_occlusion`).
- **V2 boundary:** Keep `PhaseCorrelationTracker`, `grid_size` pooling, and `MotionSample` intact for V1/magnifier/existing tests. V2 multi-point `VirtualSensorMesh` (IC-GN 2D DIC, Directional 1D DIC, structure-tensor scoring) should be added cleanly without repurposing `grid_size`.

---

## 5. Frame Streaming vs. Buffering (`phasesight/video.py` & `phasesight/capture.py`)

### 5.1 `phasesight/video.py` (`analyse_video`, L33–328)
- **Confirmed: Streams frames sequentially without full-video buffering.**
  - Opens `cv2.VideoCapture(str(video_path))` (L66).
  - Reads `first_frame` via `cap.read()` (L93), initializes `PhaseCorrelationTracker(first_frame, ...)` (which copies only the `target_roi` and `anchor_roi` patches into `_target_ref` and `_anchor_ref`).
  - Enters `while True: ok, frame = cap.read()` (L114–137), calling `tracker.process(frame, t_s)` and appending only the lightweight `MotionSample` scalar record to `samples` before the next frame overwrites `frame`.
  - **Minor note for V2 single-pass memory discipline:** `first_frame` remains bound as a local variable until `analyse_video` exits (1 full frame in memory, ~2–6 MB at 1080p) — in V2 multi-sensor batch extraction, explicitly dropping/releasing `first_frame` after building template crops keeps peak RSS even tighter.
- **Additional V1 behaviors to preserve / be aware of:**
  - Timebase logic (L98–150): reads `CAP_PROP_POS_MSEC` unless `fps_override` is passed or PTS stalls (`t_s <= prev_t and pos_msec == first_pts_val`), in which case it falls back to nominal CFR `i / fps` (`inferred_cfr_fallback`). Note that `samples` contains `N - 1` entries (`index = 1 .. N-1`), while `summary["frames_analysed"] = len(samples) + 1`.
  - Tracking failure gate (L153–158): raises `RuntimeError` if **any** single frame has `not s.valid` (V2 sparse sensor arrays instead track per-sensor `valid_frame_mask[m, k]` and allow localized transient occlusion / `NaN` masking per Blueprint §6.1).
  - Writes `{stem}_motion.csv`, `{stem}_spectrum.png`, and `{stem}_summary.json`. Note that `backend/routes/runs.py` (`_execute_analysis`, L64–138) calls `analyse_video` and then re-reads `{stem}_motion.csv` to build `RunArrays`.

### 5.2 `phasesight/capture.py`
- **`grab_preview_frame` (L362–380):** Streams/flushes `warmup_frames` and returns a single frame (`np.ndarray`).
- **`capture_live_clip` (L382–488):** **Explicitly buffers full captured frames in RAM** via `frames: list[np.ndarray]` converted to `frame_arr = np.asarray(frames)` with shape `(N, H, W, 3)` `uint8` inside `CaptureResult`. This is a bounded short-clip helper (`duration_s=5.0` default) and must NOT be used as a pattern for V2 continuous or high-FPS capture/analysis.
- **`calculate_timestamp_stability` (L68–231):** Evaluates `CaptureStabilityReport` (`STABLE`, `WARNING_JITTER`, `REJECTED_UNSTABLE`, `ASSUMED_UNIFORM`) using `std(dt)/median(dt)`, `1.4826 * MAD(dt)/median(dt)`, dropped-frame count (`> 1.5 * median_dt`), and large-gap count (`> 2.5 * median_dt`). Currently has no shutter mode, exposure duration (`exposure_us`), row readout (`row_readout_us`), or `FrequencyEnvelope` computation — those will be added via `AcquisitionMetadata` and `compute_frequency_envelope()` in M0.

### 5.3 Other Streaming Paths Checked
- `phasesight/monitoring/replay_adapter.py` (`PacedVideoReplayAdapter`) and `phasesight/monitoring/rtsp_adapter.py`: stream via `cap.read()` holding only `_latest_frame` for optional preview encoding; `phasesight/monitoring/session.py` (`MonitoringSession`) buffers only scalar `MotionSample` records in `RollingMotionBuffer` (`capacity=512`) and `archive_buffer` (`deque(maxlen=18000)`).

---

## 6. Scalar `mm_per_px` Calibration Plumbing (`analysis.py`, `schemas.py`, `calibration.ts`)

1. **`phasesight/analysis.py`:**
   - `resolve_mm_per_px(scale_calibration)` (L25–40): reads `scale_calibration["mm_per_px"]` or falls back to `physical_mm / pixel_distance`, returning a validated finite positive `float | None`.
   - `compute_calibrated_axis_metrics(...)` (L43–75): applies isotropic scalar scaling `rms_mm = rms_displacement_px * mm_per_px`, `rms_um = rms_mm * 1000.0`, and computes narrowband peak sinusoidal velocity `estimated_velocity_mm_s = 2 * pi * dominant_frequency_hz * sqrt(2) * rms_mm` only when `signal_quality == "VALID"`.
   - **Hardcoded bandwidth guards observed across DSP/ML callers:**
     - `analyse_displacement` (L271) uses `upper = min(max_frequency_hz if max_frequency_hz is not None else nyquist * 0.9, nyquist * 0.95)`.
     - `phasesight/cli.py:582`, `backend/routes/runs.py:204`, and `backend/routes/diagnostics.py:79` all hardcode `f_usable_hz = 0.45 * fps`. (V2 replaces this with per-acquisition `FrequencyEnvelope` using $\alpha = 0.42$, exposure sinc $-3\text{ dB}$ ceiling $0.443 / T_{\text{exp}}$, and rolling-shutter phase limits.)
     - Also note `analyse_displacement` (L267) uses `signal.welch(..., average="median")`. V2 multichannel CSD (`phasesight/modal/csd.py`) should keep mean segment averaging to preserve Hermitian positive semi-definiteness and exact Bendat-Piersol effective DOF $n_{d,\text{eff}}$.
2. **`backend/schemas.py`:**
   - `ScaleCalibration` (L63–77): `pixel_distance: float > 0`, `physical_mm: float > 0`, `mm_per_px: float | None = Field(default=None, gt=0)` (auto-computed in `finalize_scale` validator), `reference_label: str = "2-Point Fiducial"`, `point_a: tuple[float, float] | None`, `point_b: tuple[float, float] | None`.
   - Embedded as `scale_calibration: ScaleCalibration | None = None` in `AssetCreateRequest`, `AssetUpdateRequest`, `AssetResponse`, and `SessionStartRequest`.
   - Persisted per asset in `assets.scale_calibration_json` and inherited or overridden per run in `backend/routes/runs.py:_score_and_persist_run` (L153–171) and `backend/manager.py` (L83–96).
3. **`frontend/src/lib/calibration.ts` (+ `types.ts`, `RoiInteractiveCanvas.tsx`, `BatchInspectView.tsx`, `LiveMonitorView.tsx`):**
   - `CALIBRATION_DISCLOSURE = "Narrowband sinusoidal peak velocity estimate from 2-point co-planar fiducial scale"`.
   - `formatPhysicalRms(metrics, scale)`: uses `metrics.rms_displacement_mm ?? metrics.rms_displacement_px * scale.mm_per_px` -> `"X.XXX mm (YYY µm)"`.
   - `formatPeakVelocity(metrics, scale)`: requires `metrics.signal_quality === "VALID"`, uses `metrics.estimated_velocity_mm_s ?? 2 * Math.PI * f * Math.SQRT2 * mm` -> `"~Z.Z mm/s"`.
   - `formatScaleBadge(scale)`: renders `"SCALE: X.XXXX mm/px · <label>"`.
   - `RoiInteractiveCanvas.tsx` (L670) calculates `mm_per_px: physMm / draftPixelDistance` from two user-picked points.

---

## 7. Exact V1 SQLite & NPZ Schema (`phasesight/storage.py`)

### 7.1 Connection & Pragmas (`create_connection`, L343–360)
- `sqlite3.connect(path_str, check_same_thread=False)` with `conn.row_factory = sqlite3.Row`
- `PRAGMA foreign_keys = ON;`
- File-backed DBs also set `PRAGMA journal_mode = WAL;` and `PRAGMA synchronous = NORMAL;`
- Schema migration gate in `init_schema`: checks `PRAGMA user_version;`; currently sets `PRAGMA user_version = 1;` (`if current_version < 1:`).
- On-disk layout under `storage_root` (`PHASESIGHT_STORAGE_ROOT` or `data/storage`): `phasesight.db`, `npz/runs/`, `npz/baselines/`, `evidence/`.

### 7.2 Exact V1 SQLite Tables & Indexes (`init_schema`, L374–436)
```sql
CREATE TABLE IF NOT EXISTS assets (
    asset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    nominal_speed_rpm REAL,
    target_roi_json TEXT NOT NULL,
    anchor_roi_json TEXT NOT NULL,
    expected_fps REAL NOT NULL CHECK (expected_fps > 0),
    scale_calibration_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS baselines (
    baseline_id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    run_count INTEGER NOT NULL CHECK (run_count >= 1),
    camera_settings_json TEXT NOT NULL DEFAULT '{}',
    baseline_record_json TEXT NOT NULL,
    npz_rel_path TEXT,
    notes TEXT NOT NULL DEFAULT '',
    version TEXT NOT NULL DEFAULT '1.0'
);

CREATE TABLE IF NOT EXISTS inspection_runs (
    run_id TEXT PRIMARY KEY,
    asset_id TEXT NOT NULL REFERENCES assets(asset_id) ON DELETE CASCADE,
    baseline_id TEXT REFERENCES baselines(baseline_id) ON DELETE SET NULL,
    timestamp TEXT NOT NULL,
    video_path TEXT NOT NULL,
    measured_fps REAL NOT NULL CHECK (measured_fps > 0),
    duration_s REAL NOT NULL CHECK (duration_s >= 0),
    frames_analysed INTEGER NOT NULL CHECK (frames_analysed >= 0),
    valid_patch_ratio REAL NOT NULL DEFAULT 1.0,
    npz_rel_path TEXT,
    summary_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'Unassessed'
);

CREATE TABLE IF NOT EXISTS review_events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES inspection_runs(run_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (status IN ('Normal', 'Review', 'Low confidence')),
    triggered_features_json TEXT NOT NULL DEFAULT '[]',
    operator_note TEXT NOT NULL DEFAULT '',
    evidence_image_rel_path TEXT,
    evaluation_json TEXT,
    created_at TEXT NOT NULL,
    operator_id TEXT NOT NULL DEFAULT 'operator'
);

CREATE INDEX IF NOT EXISTS idx_baselines_asset_id ON baselines(asset_id);
CREATE INDEX IF NOT EXISTS idx_runs_asset_id ON inspection_runs(asset_id);
CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON inspection_runs(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_runs_baseline_id ON inspection_runs(baseline_id);
CREATE INDEX IF NOT EXISTS idx_review_events_run_id ON review_events(run_id);
CREATE INDEX IF NOT EXISTS idx_review_events_created_at ON review_events(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_review_events_status ON review_events(status);

PRAGMA user_version = 1;
```

### 7.3 Exact V1 NPZ Format (`RunArrays`, L263–337)
- Saved via `np.savez_compressed` under `npz/runs/{run_id}.npz` (and `npz/baselines/{baseline_id}.npz`).
- **Required arrays (`float64`):** `timestamps_s`, `relative_dx_px`, `relative_dy_px`.
- **Optional arrays (`float64`):** `target_dx_px`, `target_dy_px`, `anchor_dx_px`, `anchor_dy_px`, `target_response`, `anchor_response`, `x_frequencies_hz`, `x_psd_px2_per_hz`, `y_frequencies_hz`, `y_psd_px2_per_hz`.
- **Versioning note:** V1 NPZ files have **no** `format_version` key. V2 NPZ readers must treat missing `format_version` as V1, while additive V2 migration in `init_schema` must bump `PRAGMA user_version = 2;` with `if current_version < 2:` creating `calibrations`, `mesh_runs`, and `spatial_baselines` without altering any V1 tables.

---

## 8. ML Pre-Gate & Abstention Entry Points (`phasesight/ml/inference.py` & `features.py`)

- **Primary inference entry point:** `diagnose_spectrum_pair(...)` in `phasesight/ml/inference.py:644–1221` (re-exported via `phasesight/ml/__init__.py`).
- **Existing pre-gate and abstention flow:**
  1. **Optical / Anchor Gate (`STATUS_MEASUREMENT_REJECTED`, L706–747):** Checks `x_usable` (`has_x and signal_quality == "VALID" and not x_contam`) and `y_usable`. If neither axis is usable, short-circuits to `DiagnosticResult(status="MEASUREMENT_REJECTED", model_evidence={"candidate_mechanisms": [], ...})` before order integration or ML inference.
  2. **Bandwidth / RPM / 1X-Prominence Gate (`STATUS_OUTSIDE_ENVELOPE`, L780–930):** Calls `check_ml_observability(...)` (`phasesight/ml/features.py:169–265`) first for `(nominal_rpm, eff_usable)` (`TIER_2X >= 2.3*f1`, `TIER_3X >= 3.3*f1`, `TIER_4X >= 4.3*f1`) and second after `extract_order_band_summary(...)` for `prominence_1x_db >= 6.0` dB.
  3. **Baseline Reference Gate (`STATUS_OUTSIDE_ENVELOPE`, L932–987):** Requires healthy reference `base_prim` (`baseline_summary` or `baseline_freqs`/`baseline_psd`).
  4. **Healthy Baseline Suppression (`STATUS_WITHIN_BASELINE`, L1041–1071):** If `baseline_status == "normal"` (case-insensitive) and `not force_evaluate`, suppresses mechanism ranking.
  5. **Positive Order-Elevation Guardrail (`STATUS_MECHANISM_UNCERTAIN`, L1073–1136):** Rejects sub-noise/negative order shifts (`max_elevation_db < 1.5` or `max_sync_db < 0.0` without strong broadband/half-order).
  6. **ML Inference & OOD/Margin Gate (`_predict_with_artifact` / `_evaluate_abstention_single`, L240–457 & L1138–1221):** Loads `models/phasesight_fault_ranker.joblib` (`SoftVotingEnsemble`, falling back to `physics_rule_ranker` if missing) and enforces broadband dominance OOD (`STATUS_UNKNOWN_FAULT_PATTERN`), clipped k-NN distance threshold (`knn_d > knn_thresh`), `max_prob < 0.60`, `margin < 0.18`, and `unconfirmed_2x_misalignment` (`STATUS_MECHANISM_UNCERTAIN`).
- **Exact V2 Hard Gate Hook Location:**
  - Add `validity: MeasurementValidity | None = None` as an optional keyword-only argument on `diagnose_spectrum_pair(...)` (keeping all existing callers backward-compatible).
  - Place the hard V2 metrology gate **at the very top of `diagnose_spectrum_pair` (immediately before Gate 1 at L706, before `x_usable`/`y_usable` or `force_evaluate` handling)**: if `validity is not None and (validity.validity_state == "REJECTED" or "ML_DIAGNOSTICS" not in validity.permitted_analyses)`, unconditionally return `DiagnosticResult(status=STATUS_MEASUREMENT_REJECTED, ...)` with `candidate_mechanisms=[]`, `abstention_label=STATUS_MEASUREMENT_REJECTED`, and `validity.reasons` surfaced in `abstention_reason` / `recommended_inspection`. Also cap `f_usable_hz` from `validity.frequency_envelope.f_max_hz` when provided.
