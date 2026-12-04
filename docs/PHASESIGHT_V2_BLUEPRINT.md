# PhaseSight V2 — Master Architecture & Implementation Blueprint

> **Purpose of this file:** Drop-in source of truth for developers and coding agents (e.g., Antigravity). Read this document before planning or writing any PhaseSight V2 code. It defines *what* we are building, *why* each mathematical and architectural choice was made, *how* V2 fits into the existing repository without breaking V1, and *what acceptance tests* prove each piece works.

---

## 1. Agent Operating Rules & Non-Negotiable Invariants

Any developer or coding agent working on PhaseSight V2 MUST follow these rules:

1. **Preserve the framework-independent Python core:** All optical tracking, calibration, ego-motion compensation, DSP, ODS/modal analysis, uncertainty math, and diagnostic reasoning MUST live inside `phasesight/`. Never move scientific logic into `backend/` (FastAPI) or `frontend/` (Next.js). The headless CLI (`phasesight/cli.py`) and batch pipelines must work without starting the web server.
2. **Extend, do not rewrite working V1 modules:** Keep existing V1 entry points, CLI flags, SQLite V1 tables, NPZ V1 reads, `phasesight/ml/` model loading, and all existing tests in `tests/` passing without regression. A V1 single-ROI analysis is simply a 1-channel special case of V2.
3. **Hard metrology gate over ML:** If the metrology engine marks a measurement `REJECTED` (or omits `"ML_DIAGNOSTICS"` from `permitted_analyses`), `phasesight/ml/inference.py` MUST unconditionally return an abstention state. ML is never allowed to override physical measurement rejection.
4. **No heavy or exotic runtime dependencies:** Target hardware is an **Apple Silicon MacBook Air M1 (8 GB unified RAM, macOS arm64)** running **Python 3.14** (package metadata supports Python $\ge 3.11$). Build all V2 core algorithms strictly with existing stack dependencies (`numpy`, `scipy`, `opencv-python`, `scikit-learn`, `lightgbm`, `fastapi`, `pydantic`). Do **not** add PyTorch, PyArrow/Parquet, `numba`, `pyIDI`, or `pyOMA2` as mandatory runtime dependencies.
5. **Strict streaming memory discipline:** Never decode or buffer entire videos in RAM. Process recorded videos frame-by-frame in a single streaming pass so peak RSS remains $\le 350\text{ MB}$ at $M = 32$ sensors on 1080p footage.
6. **Scientific honesty in code, outputs, and UI:**
   - Never hardcode a universal camera frequency limit (e.g., $250\text{ Hz}$). Always compute a per-acquisition `FrequencyEnvelope`.
   - Never label model-estimated uncertainty as `"EMPIRICALLY_VALIDATED"` until an independent reference coverage test passes.
   - Never claim ISO 20816 / ISO 13373 / GUM compliance.
   - Never render smooth interpolated spatial heatmaps across pixels where no virtual sensor was actually tracked.
   - Never treat deterministic rotating-machinery harmonics ($1\times, 2\times, 3\times$ RPM) as natural structural resonance modes.
7. **Scope fence:** Implement **Horizon A (Core V2 through December 25, 2026)** only. Do **not** implement Horizon B items (PT-ETS stroboscopic hardware, SOFI, stereo 3D DIC, Cov-SSI/EFDD, OPC-UA/PLC integration, or retraining a new optical ML model) unless explicitly prompted after Horizon A is complete.

---

## 2. Product Vision & Scope Boundary

### 2.1 Product Identity
**PhaseSight turns camera footage into an auditable multi-point vibration measurement, detects when the measurement cannot be trusted, and produces evidence-backed mechanical fault hypotheses—all locally, without attaching a vibration sensor to the machine.**

PhaseSight V2 evolves the repository from a **single-ROI optical vibrometer** into a **Metrology-Audited Sparse Virtual Sensor Array**:
- Observes $M$ discrete structural locations on a machine simultaneously ($M = 4\text{ to }32+$ in batch; $M = 4\text{ to }16$ live, benchmarked on M1 8 GB) plus stationary reference anchors.
- Produces independently identifiable virtual measurement channels with physical coordinates, local geometric Jacobians, acquisition timing, valid frequency envelopes, ego-motion residuals, coherence-bounded cross-channel phase, Operational Deflection Shapes (ODS), quantified Type A/B uncertainty, and explicit rejection reasons.
- Pairs a new **Layer 1 (Interpretable Spatial Physics Evidence)** engine with the existing **Layer 2 (Single-Channel Baseline-Relative Order ML)** engine under a unified metrology gate.

### 2.2 Scope Boundary: Horizon A vs. Horizon B

| Build Now — Horizon A (Through Dec 25, 2026) | Deferred — Horizon B (Post-Dec 25 Research) | Explicitly Abandoned |
| :--- | :--- | :--- |
| Independent sparse `VirtualSensor` channels (fixed-ref IC-GN 2D DIC, Directional 1D DIC, `upsampled_zncc`, PyrLK) | Encoder-synchronized stroboscopic DIC (PT-ETS) with RP2040 + pulsed LED | SOFI (fluorescence microscopy; irrelevant to machinery vibration) |
| Planar geometric calibration (`H_px_to_mm`, `cv2.undistortPoints`, exact $2\times 2$ local Jacobian $J_{\text{geom}}$) | Stereo 3D DIC for out-of-plane ($\delta Z$) vibration | Universal hardcoded if/else phase-to-fault rules |
| Multi-anchor ego-motion compensation (1-anchor, Huber similarity, RANSAC+Huber homography) + parallax gate | Hybrid optical + single contact IEPE accelerometer ($1\text{–}15\text{ kHz}$ bearing envelopes) | Claiming ADXL355 validates $20\text{ kHz}$ bearing diagnostics |
| Multichannel Welch CSD, MSC coherence, Bendat-Piersol phase uncertainty, complex ODS, `SpatialBaseline` MAC, broadband-gated Basic FDD | Advanced OMA (EFDD, Cov-SSI) and optical-domain ML retraining on $\ge 40\text{–}60$ real multi-point optical runs | Blind inversion of exposure $\operatorname{sinc}(f T_{\text{exp}})$ near nulls |
| GUM-structured covariance uncertainty propagation + `MeasurementValidity` + hard ML pre-gate | Independent hardware reference coverage campaign ($\ge 30$ runs vs. ADXL355/IEPE) for `EMPIRICALLY_VALIDATED` status | Claiming 4 background anchors eliminate parallax |
| Layer 1 spatial physics evidence + additive SQLite/NPZ v2 + FastAPI/Next.js V2 workstation + Kang rotor benchmark | Long-term thermal/camera drift tracking, PoE/GigE edge packaging, OPC-UA/MQTT SCADA export | Claiming ISO 20816 certification or universal accelerometer replacement |

---

## 3. Existing Repository Map & Local Pre-Edit Checklist

### 3.1 Existing Codebase Structure (Verified at `49a69cba88ce859eeedb06baefebf0e77f5143ac`)
- **Core optical & DSP:** `phasesight/tracker.py`, `phasesight/analysis.py`, `phasesight/video.py`, `phasesight/capture.py`, `phasesight/baseline.py`, `phasesight/magnifier.py`, `phasesight/cli.py`.
- **Live monitoring:** `phasesight/monitoring/` (`ring_buffer.py`, `rolling_analysis.py`, `session.py`, `rtsp_adapter.py`, `replay_adapter.py`).
- **ML diagnostics:** `phasesight/ml/` (`features.py`, `inference.py`, `ollama_triage.py`), tracked artifact `models/phasesight_fault_ranker.joblib` and `models/model_card.json`.
- **Persistence:** `phasesight/storage.py` (SQLite metadata + NPZ measurement arrays).
- **Synthetic & validation:** `phasesight/synthetic.py`, `phasesight/validation.py`, `data/portable/` (`baseline.mp4`, `changed.mp4`, `camera_only.mp4`).
- **Backend (FastAPI):** `backend/main.py`, `backend/manager.py`, `backend/schemas.py`, `backend/ws.py`, `backend/routes/{assets,baselines,diagnostics,health,runs,sessions,videos}.py`.
- **Frontend (Next.js):** `frontend/src/components/{AppShell,AssetsHistoryView,BatchInspectView,DiagnosticPanel,LiveMonitorView,MotionMagnifierCard,OrbitPlot,OscilloscopeCanvas,RoiInteractiveCanvas,SessionReportModal,SpectrumPlot}.tsx`, `frontend/src/lib/{api,calibration,config,printReport,types,useTelemetrySocket,webcamStreamer}.ts`.
- **Tests & CI:** 13 existing `pytest` files in `tests/` and `.github/workflows/ci.yml`.
- **Benchmarks & reports:** `tools/ml_audit/`, `tools/rotor_dataset_benchmark/`, `reports/ml_audit/`, `reports/rotor_dataset_benchmark/` (Kang rotor dataset: `1000/2000/3000 RPM`, `Unb1–Unb3`, `4s/6s` ramp-ups).

### 3.2 Mandatory Pre-Edit Audit (Before Milestone 1)
Before editing any existing module, inspect the live `HEAD` commit and confirm:
1. Run `git log -n 10 --oneline` and `pytest` to confirm a green baseline.
2. In `phasesight/tracker.py`: check how `grid_size` and sub-patch tracking work (confirm they pool sub-patches into one ROI measurement rather than creating independent channels) and note existing return types.
3. In `phasesight/video.py`: confirm whether frames are streamed sequentially (`cv2.VideoCapture.read()` loop keeping only template + current frame) or buffered in memory.
4. In `phasesight/analysis.py`, `backend/schemas.py`, and `frontend/src/lib/calibration.ts`: inspect how scalar `mm_per_px` is stored and passed.
5. In `phasesight/storage.py`: inspect existing SQLite table schemas and NPZ keys so V2 migrations are 100% additive and backward-compatible.
6. In `phasesight/ml/inference.py` and `phasesight/ml/features.py`: locate the exact pre-gate / abstention entry point so V2 `MeasurementValidity` hooks in cleanly.
7. In `pyproject.toml`: verify installed Python 3.14 wheel versions (`numpy`, `scipy`, `cv2`, `sklearn`, `lightgbm`, `fastapi`, `pydantic`).

---

## 4. Audited Scientific & Mathematical Laws (Read Before Coding)

These engineering corrections resolved flaws in earlier research drafts. Implement **these exact equations**, not simplified approximations.

### 4.1 Per-Acquisition Frequency Validity Envelope
Never assume a camera reaches $250\text{ Hz}$ (e.g., at $522\text{ FPS}$ with a $0.45 \times \text{FPS}$ guard, $0.45 \times 522 = 234.9\text{ Hz} < 250\text{ Hz}$). Compute bounds dynamically from measured timestamps $\{t_k\}_{k=0}^{N-1}$:
- Effective sample rate: $f_s = 1 / \operatorname{median}(\Delta t_k)$, Nyquist $f_N = f_s / 2$.
- Timing jitter ratio: $\eta_{\text{jit}} = \operatorname{IQR}(\Delta t_k) / \operatorname{median}(\Delta t_k)$. If $\eta_{\text{jit}} > 0.05$ or dropped-frame fraction $> 0.02$, flag non-uniform sampling and degrade phase validity.
- Conservative usable bandwidth ceiling:
  $$f_{\max} = \min\!\big(\alpha f_s,\; f_{\text{exp}},\; f_{\text{SNR}}\big)$$
  - $\alpha = 0.42$ nominal anti-alias/window-rolloff guard.
  - Exposure $-3\text{ dB}$ sinc ceiling: $f_{\text{exp}} = \frac{0.443}{T_{\text{exp}}}$ when exposure duration $T_{\text{exp}}$ is known (if unknown, tag exposure bias `UNQUANTIFIED`).
- Rolling-shutter cross-channel phase ceiling: for vertical pixel separation $|\Delta y|$ and row readout time $t_{\text{row}}$, rolling-shutter phase skew is $\Delta\phi_{\text{RS}}(f) = 2\pi f |\Delta y|\, t_{\text{row}}$. Without calibrated $t_{\text{row}}$ compensation, phase validity across separated rows is capped at:
  $$f_{\text{phase},\max} = \frac{\phi_{\text{tol}}}{2\pi |\Delta y|\, t_{\text{row}}}, \qquad \phi_{\text{tol}} = 5^\circ = 0.0873\text{ rad}$$
  *(Example: for a standard rolling-shutter webcam with $t_{\text{row}} = 27.8\ \mu\text{s}$ and $|\Delta y| = 500\text{ px}$, $f_{\text{phase},\max} \approx 1.0\text{ Hz}$. Uncompensated rolling-shutter webcams MUST gate out cross-channel phase/ODS across vertically separated sensors.)*
- Minimum valid frequency: $f_{\min} = \max(3 / T_{\text{win}},\; f_{\text{drift}})$ where $T_{\text{win}}$ is Welch segment duration.

### 4.2 Exposure-Time $\operatorname{sinc}$ Transfer Function Gate
Motion blur over exposure $T_{\text{exp}}$ attenuates small sinusoidal vibrations approximately by $H_{\text{exp}}(f) = \operatorname{sinc}(f T_{\text{exp}}) = \frac{\sin(\pi f T_{\text{exp}})}{\pi f T_{\text{exp}}}$.
- **Rule:** Never invert $1 / H_{\text{exp}}(f)$ for $f > 0.443 / T_{\text{exp}}$ (where $|H_{\text{exp}}| < 0.707$ and noise amplification diverges near $1 / T_{\text{exp}}$). Inside $f \le 0.443 / T_{\text{exp}}$, inversion is optional only when $T_{\text{exp}}$ is explicitly logged, and displacement uncertainty MUST be scaled by $1 / H_{\text{exp}}(f)$.

### 4.3 Homography & Parallax Physics
A planar homography $H = K\!\left(R - \frac{t n^T}{d}\right)\!K^{-1}$ is exact **only** on a single 3D plane $\Pi$ or under pure camera rotation ($t = 0$). Under lateral camera translation $\Delta t_x$, subtracting a background homography fitted to anchors at depth $Z_a$ leaves a parallax error on a target at depth $Z_t$:
$$\Delta u_{\text{parallax}} = f_x \Delta t_x \left(\frac{1}{Z_t} - \frac{1}{Z_a}\right) = \Delta u_a \left(\frac{Z_a}{Z_t} - 1\right)$$
- **Rule:** Co-planar anchors ($|Z_a - Z_t| / Z_t \le 0.10$) are required for clean parallax-free compensation. If anchors have `plane_relation == "UNKNOWN_DEPTH"` and camera translation exceeds $0.05\text{ px RMS}$, downgrade validity to `DEGRADED_PARALLAX_UNVERIFIED` (or `REJECTED` if parallax uncertainty exceeds signal SNR) and propagate $\sigma_{\text{parallax}} = \beta_{\text{depth}} \cdot \text{RMS}(\Delta u_{\text{ego}})$ (default $\beta_{\text{depth}} = 0.5$ unless $|Z_a - Z_t|/Z_t$ is supplied).

### 4.4 Broadband Velocity & Acceleration Noise Growth
If displacement tracking has flat white noise PSD $S_d(f) = \sigma_d^2 / f_N$, differentiating into velocity ($2\pi f$) and acceleration ($(2\pi f)^2$) amplifies high-frequency noise dramatically:
- Broadband RMS velocity noise grows as $\propto f_{\max}^{3/2}$.
- Broadband RMS acceleration noise grows as $\propto f_{\max}^{5/2}$.
- **Rule:** Default optical outputs to **displacement ($\mu\text{m}$ or $\text{mm}$)** and **band-limited/narrowband velocity ($\text{mm/s}$)**. Compute derived acceleration only inside narrowband peaks with $\text{SNR} \ge 10\text{ dB}$ and never display un-gated broadband optical acceleration.

### 4.5 Reference Hardware & Standards Facts (For Docs, Benchmarks & UI Copy)
- **ADXL355:** Max ODR $= 4000\text{ Hz}$, internal digital LPF $-3\text{ dB}$ corner $= 1000\text{ Hz}$ ($\text{ODR}/4$), MEMS resonance $\approx 2.4\text{ kHz}$. Valid reference for **$0.5\text{–}500\text{ Hz}$** structural/rotor vibration only—never for $2\text{–}20\text{ kHz}$ bearing diagnostics (which require stud-mounted IEPE + $\ge 48\text{ kS/s}$ 24-bit DAQ).
- **ISO 20816 / 13373 / 16063 / 2954:** ISO 20816 severity zones depend on machine group, power, foundation stiffness, and $10\text{–}1000\text{ Hz}$ RMS velocity. Express velocity in standard $\text{mm/s RMS}$ labeled *"Band-Limited Optical Velocity Estimate (Non-Certified)"*; never claim ISO compliance.

---

## 5. Final V2 System Architecture & Module Map

```text
  [Acquisition & Timebase Audit]  phasesight/capture.py, video.py, monitoring/
                 |  Streaming grayscale frames + timestamps + shutter metadata
                 v
  +-------------------------------+     +------------------------------------------+
  | Geometric Calibration         |     | Sparse Multi-Point Tracker               |
  | phasesight/calibration/       |     | phasesight/tracker.py +                  |
  | (intrinsics, planar H, J_xy)  |     | phasesight/virtual_sensors/              |
  +---------------+---------------+     +--------------------+---------------------+
                  | H_px_to_mm, J_geom, u_cal                | Raw (dx_i(t), dy_i(t)) + ZNCC_i(t)
                  |                                          v
                  |                     +------------------------------------------+
                  |                     | Multi-Anchor Ego-Motion & Parallax Gate  |
                  |                     | phasesight/ego_motion/                   |
                  |                     +--------------------+---------------------+
                  |                                          | Compensated px + LOAO residual
                  +--------------------+---------------------+
                                       v
                  +--------------------------------------------------+
                  | Metrology & Uncertainty Engine                   |
                  | phasesight/metrology/                            |
                  | (J*Sigma*J^T, FrequencyEnvelope, ValidityStatus) |
                  +------------------------+-------------------------+
                                           |
                     +---------------------+---------------------+
                     v                                           v
  +-------------------------------------+     +--------------------------------------+
  | Single-Channel DSP & V1 Baselines   |     | Multichannel Spatial Dynamics        |
  | phasesight/analysis.py              |     | phasesight/modal/                    |
  | phasesight/baseline.py (+Spatial)   |     | (CSD, coherence, phase, ODS, FDD)    |
  +------------------+------------------+     +------------------+-------------------+
                     +---------------------+---------------------+
                                           v
                  +--------------------------------------------------+
                  | Two-Layer Diagnostic Engine                      |
                  | Layer 1: phasesight/diagnostics/ (Spatial Rules) |
                  | Layer 2: phasesight/ml/ (Existing Order ML)      |
                  | [HARD GATE: REJECTED metrology blocks ML!]       |
                  +------------------------+-------------------------+
                                           v
                  +--------------------------------------------------+
                  | Additive Storage (SQLite v2 + NPZ v2)            |
                  | phasesight/storage.py                            |
                  +---------------+------------------+---------------+
                                  v                  v
                       phasesight/cli.py     backend/ (FastAPI + WS) -> frontend/ (Next.js)
```

### Target Directory Layout (New vs. Extended Modules)
```text
phasesight/
├── analysis.py              # EXTEND: factor reusable Welch helpers; keep V1 API intact
├── baseline.py              # EXTEND: add SpatialBaseline + MAC deviation comparison
├── capture.py               # EXTEND: AcquisitionMetadata + compute_frequency_envelope()
├── cli.py                   # EXTEND: add --mesh-config, --calibration, --ods flags
├── magnifier.py             # UNCHANGED (isolated visual magnification)
├── storage.py               # EXTEND: additive SQLite v2 tables + NPZ format_version=2
├── synthetic.py             # EXTEND: multi-point ODS, 1D-edge, tilted-plane, parallax, RS scenes
├── tracker.py               # EXTEND: IC-GN 2D DIC, Directional 1D DIC, structure-tensor score
├── validation.py            # EXTEND: V2 negative controls & scientific gates
├── video.py                 # EXTEND: single-pass streaming multi-sensor extraction
├── virtual_sensors/         # NEW: models.py, selector.py, mesh.py
├── calibration/             # NEW: intrinsics.py, planar.py, jacobian.py
├── ego_motion/              # NEW: compensator.py, parallax.py
├── modal/                   # NEW: csd.py, ods.py, fdd.py
├── metrology/               # NEW: validity.py, uncertainty.py, coverage.py
├── diagnostics/             # NEW: spatial_rules.py, fusion.py
├── ml/                      # EXTEND: wire hard validity gate into inference.py
└── monitoring/              # EXTEND: M-channel ring buffer & live rolling ODS (M <= 16)
```

---

## 6. Subsystem Engineering Specifications

### 6.1 Subsystem A: Virtual Sensor Mesh & Trackers (`phasesight/tracker.py`, `phasesight/virtual_sensors/`)

**Do not conflate four distinct concepts:**
1. *Single ROI (V1)* -> one box, one $(x(t), y(t))$ series.
2. *Sub-patch pooled ROI (existing `grid_size`)* -> multiple sub-patches averaged into one channel (SNR boost, **not** spatial observability).
3. *Sparse Virtual Sensor Mesh (V2)* -> $M$ independent, labeled structural channels $\{S_1, \dots, S_M\}$ producing synchronized 2D series $\mathbf{u}_m(t) \in \mathbb{R}^2$.
4. *Dense Optical Flow* -> rejected for core metrology (heavy on M1 8 GB, spatial smoothing bias, no per-point uncertainty).

**Step 1 — Structure-Tensor Pre-Placement Gate (`selector.py`):**
For each candidate ROI subset $W$ (default $31 \times 31\text{ px}$; auto-expand to $41 \times 41$ or $61 \times 61$ if needed, capped at $< 0.25 \times$ inter-sensor spacing), compute Sobel/Scharr gradients $(I_x, I_y)$ and:
$$M_W = \sum_{(x,y) \in W} \begin{bmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{bmatrix}$$
Extract eigenvalues $\lambda_1 \ge \lambda_2 \ge 0$, condition number $\kappa = \lambda_1 / (\lambda_2 + \epsilon)$, and $\text{SSSIG} = \lambda_1 + \lambda_2$.
- **2D Valid (`2D_FULL`):** $\lambda_2 \ge \tau_{\text{2D}}$ and $\kappa \le 10$ -> use **IC-GN 2D DIC** (or `upsampled_zncc` / `PyrLK`).
- **1D Edge / Aperture Regime (`1D_DIRECTIONAL`):** $\lambda_1 \ge \tau_{\text{1D}}$ and ($\lambda_2 < \tau_{\text{2D}}$ or $\kappa > 10$) -> use **Directional 1D DIC** projected strictly along dominant gradient unit eigenvector $\mathbf{e}_1$. Tag orthogonal axis $\mathbf{e}_2$ as `UNOBSERVABLE_APERTURE`.
- **Rejected (`REJECTED_LOW_TEXTURE` / `REJECTED_SATURATED`):** $\lambda_1 < \tau_{\text{1D}}$ or $> 10\%$ pixels saturated ($\le 2$ or $\ge 253$).

**Step 2 — Fixed-Reference IC-GN 2D Translation DIC (`tracker.py`):**
- Always correlate frame $k$ against a **fixed reference template** $T_0$ (never chain frame $k-1 \to k$, which causes $\sqrt{k}$ random-walk drift). Use a single sharp frame $T_0$ if the machine is already vibrating at $t=0$ (averaging moving frames blurs gradients).
- **Precompute once on $T_0$:** zero-mean normalized template $\tilde{T}_0$, image gradients $\nabla T_0 = (T_x, T_y)$, and constant $2\times 2$ Gauss-Newton Hessian:
  $$H_{\text{GN}} = \sum_{(x,y)\in W} \nabla T_0(x,y)^T \nabla T_0(x,y)$$
- **Per-frame update (2–5 iterations, convergence $|\Delta p| < 10^{-4}\text{ px}$):**
  1. Optional coarse integer initialization via fast template/phase shift if displacement $> 2\text{ px}$.
  2. Sample warped current image $I_k(x + p_x, y + p_y)$ using bicubic interpolation (`scipy.ndimage.map_coordinates` or `cv2.remap` with `INTER_CUBIC`).
  3. Normalize $I_k$ to zero-mean unit-variance over $W$ (ZNSSD invariance to linear illumination flicker).
  4. Solve $\Delta p = -H_{\text{GN}}^{-1} \sum_W \nabla T_0^T (\tilde{I}_k - \tilde{T}_0)$ and update $p \leftarrow p - \Delta p$.
- **Directional 1D DIC:** Restrict update to scalar step along $\mathbf{e}_1$: $g_1 = \nabla T_0 \cdot \mathbf{e}_1$, $h_1 = \sum_W g_1^2$, $\Delta s = -h_1^{-1} \sum_W g_1 (\tilde{I}_k - \tilde{T}_0)$, $p \leftarrow p - \Delta s\,\mathbf{e}_1$.
- **Occlusion & quality gate:** Compute final ZNCC correlation $\rho_k$. If $\rho_k < 0.85$ or iterations hit max (10) without convergence, set `valid_frame_mask[m, k] = False` and record `NaN`. Do not silently interpolate gaps $> 3$ frames.

**Synchronization & Memory Budget (M1 8 GB):**
- Single decoded grayscale frame $I_k$ feeds all $M$ sensors simultaneously ($\sim 2\text{ MB}$ at 1080p).
- $32$ precomputed $41\times 41$ templates + Hessians take $\sim 215\text{ KB}$.
- $32\text{ sensors} \times 2\text{ axes} \times 60{,}000\text{ frames} \times 4\text{ bytes}$ (`float32`) $= 15.4\text{ MB}$.

---

### 6.2 Subsystem B: Planar Calibration & Multi-Anchor Ego-Motion (`phasesight/calibration/`, `phasesight/ego_motion/`)

**Calibration Levels (`calibration/`):**
- `PIXEL_ONLY`: uncalibrated pixels; physical velocity/mm suppressed.
- `SCALAR_LEGACY`: preserves existing V1 `mm_per_px`; tags perspective uncertainty `UNQUANTIFIED_PERSPECTIVE`.
- `PLANAR_CALIBRATED` (V2 Primary):
  1. *Intrinsics (optional, cached per camera/lens/focus lock):* `cv2.calibrateCamera` on 12–20 checkerboard/ChArUco views -> $K, D$. Undistort tracked 2D points via `cv2.undistortPoints` (fast, zero image resampling blur).
  2. *Target-Plane Homography:* From ChArUco board or $\ge 4$ non-collinear landmarks on machine plane $\Pi$ ($Z=0$), solve $H_{\text{px}\to\text{mm}} \in \mathbb{R}^{3\times 3}$ (`cv2.findHomography`). Reject if reprojection RMSE $> 1.5\text{ px}$ or points are near-collinear.
  3. *Exact Local Displacement Jacobian (`jacobian.py`):* Let $\mathcal{H}(u,v) = \big(N_x(u,v)/W(u,v),\; N_y(u,v)/W(u,v)\big)^T$ where $N_x = h_{11}u + h_{12}v + h_{13}$, $N_y = h_{21}u + h_{22}v + h_{23}$, $W = h_{31}u + h_{32}v + h_{33}$. Compute analytically at each sensor's undistorted reference center $u_0 = (u,v)$:
     $$J_{\text{geom}}(u_0) = \frac{1}{W^2}\begin{bmatrix} h_{11}W - h_{31}N_x & h_{12}W - h_{32}N_x \\ h_{21}W - h_{31}N_y & h_{22}W - h_{32}N_y \end{bmatrix}$$
     Map small compensated pixel displacements via $\delta X(t) = J_{\text{geom}}(u_0)\,\delta u(t)$.

**Multi-Anchor Camera-Motion Compensation (`ego_motion/`):**
- **Tier 1 (1 static anchor — V1 fallback):** Pure translation $\hat{u}_{\text{ego}}(u_m, t) = u_{a,1}(t)$.
- **Tier 2 (2–3 co-planar anchors):** Robust 4-DOF 2D Similarity transform (translation + roll + scale) via Huber IRLS.
- **Tier 3 ($\ge 4$ non-collinear co-planar anchors — V2 Primary):** Robust Planar Homography (or 6-DOF Affine fallback if anchors span $< 15\%$ of frame) via RANSAC + Huber IRLS per frame.
- **Self-audit metrics:**
  1. Compute Leave-One-Anchor-Out (LOAO) cross-validation RMSE $r_{\text{ego}}(t)$ across anchors.
  2. *Contaminated-anchor check:* If an anchor exhibits strong narrowband coherence ($\gamma^2 > 0.5$) with target machine running speed while disagreeing with peer anchors, mark it `CONTAMINATED_ANCHOR` and exclude it from IRLS.
  3. *Parallax gate (`parallax.py`):* Inspect `plane_relation` of active anchors. If `UNKNOWN_DEPTH` and $\text{RMS}(\Delta u_{\text{ego}}) > 0.05\text{ px}$, add Type B $\sigma_{\text{parallax}}$ and downgrade validity (`DEGRADED_PARALLAX_UNVERIFIED` or `REJECTED`).

---

### 6.3 Subsystem C: Multichannel Spatial Dynamics (`phasesight/modal/`, `phasesight/baseline.py`)

- **Welch CSD Matrix (`csd.py`):** Reuse windowing/detrending helpers from `phasesight/analysis.py`. For $M$ valid ego-motion-compensated channels (Hann window, 50% overlap, target $n_d \ge 8$ effective segments):
  $$[G_{xx}(f_k)]_{ij} = \frac{2}{f_s n_d U} \sum_{r=1}^{n_d} X_i^{(r)}(f_k)\,\big(X_j^{(r)}(f_k)\big)^*$$
- **Magnitude-Squared Coherence (MSC):**
  $$\gamma^2_{ij}(f_k) = \frac{|G_{ij}(f_k)|^2}{G_{ii}(f_k)\,G_{jj}(f_k)} \in [0, 1]$$
- **Relative Phase & Bendat-Piersol Uncertainty:**
  $$\Delta\phi_{ij}(f_k) = \arg\big(G_{ij}(f_k)\big), \qquad \sigma_{\Delta\phi,ij}(f_k) \approx \frac{\sqrt{1 - \gamma^2_{ij}(f_k)}}{\sqrt{\gamma^2_{ij}(f_k)}\,\sqrt{2 n_{d,\text{eff}}}}\;\text{(rad)}$$
  **Phase mask gate:** Mask $\Delta\phi_{ij}(f_k)$ as `INCOHERENT_OR_PHASE_INVALID` whenever $\gamma^2_{ij}(f_k) < 0.70$, $n_{d,\text{eff}} < 4$, or $f_k > f_{\text{phase},\max}$ (rolling shutter).
- **Complex ODS (`ods.py`, default for rotating machinery):** At frequency $f^*$ (e.g., $1\times, 2\times, 3\times$ RPM or selected peak), pick highest-SNR valid channel $r$ as phase reference and form:
  $$\psi_i(f^*) = \sqrt{G_{ii}(f^*)\,\Delta f_{\text{ENBW}}} \cdot \exp\!\Big(j\,\arg\big(G_{ir}(f^*)\big)\Big)$$
- **Healthy-vs-Current Spatial Baseline (`baseline.py`):** Store reference complex ODS $\boldsymbol{\psi}_{\text{base}}(f^*)$ keyed by sensor layout hash. Compare via **Modal Assurance Criterion (MAC)** plus scalar amplitude ratio $R_{\text{amp}}$:
  $$\text{MAC}(\boldsymbol{\psi}_{\text{cur}}, \boldsymbol{\psi}_{\text{base}}) = \frac{|\boldsymbol{\psi}_{\text{cur}}^H \boldsymbol{\psi}_{\text{base}}|^2}{(\boldsymbol{\psi}_{\text{cur}}^H \boldsymbol{\psi}_{\text{cur}})(\boldsymbol{\psi}_{\text{base}}^H \boldsymbol{\psi}_{\text{base}})}, \qquad R_{\text{amp}} = \frac{\|\boldsymbol{\psi}_{\text{cur}}\|_2}{\|\boldsymbol{\psi}_{\text{base}}\|_2}$$
- **Basic FDD (`fdd.py`, `[Experimental]`):** Compute `scipy.linalg.svd` of $G_{xx}(f_k) = U_k S_k U_k^H$ across bins to produce singular value spectra $s_1(f_k), s_2(f_k)$ and candidate mode shape $\mathbf{u}_1(f_{\text{peak}})$. **Harmonic guard:** compute narrowband kurtosis/crest factor around each peak; if deterministic tonal sinusoid is detected, label peak `FORCED_HARMONIC_ODS` (never `NATURAL_MODE`).

---

### 6.4 Subsystem D: Metrology, Uncertainty & Hard ML Gate (`phasesight/metrology/`)

Implement JCGM 100:2008 / 102:2011 covariance propagation separating **shared (correlated)** errors (calibration $H$, timebase $f_s$, ego-motion rig shake, parallax) from **independent** errors (per-sensor tracking noise $\sigma_{\text{track},m}$, Welch finite-average variance):

- **Per-sensor displacement variance:**
  - Tracking noise: $\sigma_{\text{track},m} = \max\big(\sigma_{\text{HF-PSD},m},\; \sigma_I / \sqrt{\text{SSSIG}_m}\big)$ (empirical high-frequency floor bounded below by Cramér-Rao lower bound).
  - Ego-motion residual: LOAO RMSE $r_{\text{ego}}$.
  - Parallax Type B: $\sigma_{\text{parallax}} / \sqrt{3}$.
  - Geometric calibration: $\Sigma_H$ propagated from reprojection RMSE $\epsilon_{\text{reproj}}$ + target scale tolerance (`physical_scale_rel_unc`).
- **Covariance propagation:** For any derived quantity $y = g(\mathbf{z})$ (absolute amplitude, relative ratio $R_{ij} = A_i/A_j$, velocity $V = 2\pi f D$), compute:
  $$u_c^2(y) = \nabla g(\mathbf{z})^T\,\Sigma_{\mathbf{z}}\,\nabla g(\mathbf{z}), \qquad U_{95}(y) = k(\nu_{\text{eff}})\,u_c(y)$$
  Notice that for **relative amplitude ratios** $R_{ij}$, shared scale uncertainty cancels automatically inside $\nabla g^T \Sigma \nabla g$, yielding tighter relative uncertainty than absolute mm uncertainty.
- **Velocity uncertainty:** $u(V(f)) = \sqrt{(2\pi f\,u(D))^2 + (2\pi D\,u(f))^2}$.
- **Phase uncertainty:** $\sigma_{\Delta\phi,\text{total}} = \sqrt{\sigma_{\Delta\phi,\text{BP}}^2 + \sigma_{\phi,\text{RS}}^2}$.
- **Coverage verification utility (`coverage.py`):** Computes normalized error $E_n = \frac{|y_{\text{opt}} - y_{\text{ref}}|}{\sqrt{U_{95,\text{opt}}^2 + U_{95,\text{ref}}^2}}$ and empirical 95% PICP. Acceptance bar to flip `uncertainty_state` to `EMPIRICALLY_VALIDATED`: $\text{PICP} \in [0.90, 0.98]$, $E_n \le 1.0$ on $\ge 90\%$ of $\ge 30$ independent reference trials, and regression slope $\in [0.95, 1.05]$.
- **Hard ML Pre-Gate (`phasesight/ml/inference.py`):** Accept optional `validity: MeasurementValidity`. If `validity.validity_state == "REJECTED"` or `"ML_DIAGNOSTICS" not in validity.permitted_analyses`, short-circuit immediately and return abstention with `validity.reasons`.

---

### 6.5 Subsystem E: Two-Layer Diagnostics (`phasesight/diagnostics/`, `phasesight/ml/`)

- **Layer 1 — Spatial Physics Evidence (`spatial_rules.py`):**
  Computes interpretable, baseline-relative physical indicators (never hardcoded universal absolute-phase labels):
  1. Order shifts at $1\times, 2\times, 3\times, 0.5\times$ and broadband floor (reusing order extraction from `phasesight/ml/features.py`).
  2. Spatial shape preservation (`ods_mac_1x`, `ods_mac_2x`) vs. uniform scaling (`amplitude_ratio_vs_baseline`).
  3. Structural joint discontinuity: relative amplitude & phase jump between machine foot sensor(s) and baseplate sensor(s) (optical indicator for soft-foot / mounting looseness).
  4. Baseline-relative cross-bearing phase shift $\Delta(\Delta\phi_{12}) = \Delta\phi_{12,\text{cur}} - \Delta\phi_{12,\text{base}}$ (cancels unknown static camera/mounting geometry!).
  Outputs structured `PhysicsHypothesis` items listing supporting evidence, contradicting evidence, and uncertainty bounds.
- **Layer 2 — Existing Order ML (`phasesight/ml/inference.py`):**
  Continues running the existing `SoftVotingEnsemble` on the primary valid target channel (gated by V2 `MeasurementValidity`), explicitly tagged in outputs as *"Accelerometer-Trained Order Classifier (Domain-Transferred Prior)"*.

---

## 7. Exact Data Contracts, Storage v2, API & UI

### 7.1 Core Python Dataclasses (`phasesight/virtual_sensors/models.py` & `phasesight/metrology/validity.py`)

```python
from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass(frozen=True)
class AcquisitionMetadata:
    camera_id: str
    width: int
    height: int
    nominal_fps: float
    measured_fps: float
    timestamp_jitter_ratio: float          # IQR(dt) / median(dt)
    dropped_frame_fraction: float
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"]
    exposure_us: Optional[float] = None
    row_readout_us: Optional[float] = None


@dataclass(frozen=True)
class CameraCalibration:
    calibration_id: str
    level: Literal["PIXEL_ONLY", "SCALAR_LEGACY", "PLANAR_CALIBRATED"]
    camera_matrix_k: Optional[list[list[float]]] = None       # 3x3
    dist_coeffs: Optional[list[float]] = None                 # [k1, k2, p1, p2, k3]
    homography_px_to_mm: Optional[list[list[float]]] = None   # 3x3
    scalar_mm_per_px: Optional[float] = None
    reprojection_rmse_px: Optional[float] = None
    physical_scale_rel_unc: float = 0.01
    plane_label: str = "primary_machine_plane"


@dataclass
class VirtualSensorSpec:
    sensor_id: str
    label: str
    role: Literal["TARGET", "STATIC_ANCHOR"]
    asset_id: str
    bbox_xywh: tuple[int, int, int, int]
    ref_center_px: tuple[float, float]
    tracker_algo: Literal["AUTO", "ICGN_2D", "DIRECTIONAL_1D", "UPSAMPLED_ZNCC", "PYRLK"] = "AUTO"
    dof_mode: Literal["2D_FULL", "1D_DIRECTIONAL", "REJECTED"] = "2D_FULL"
    valid_axis_unit: Optional[tuple[float, float]] = None     # Unit e1 if 1D_DIRECTIONAL
    plane_relation: Literal["COPLANAR_VERIFIED", "OFF_PLANE_KNOWN_DEPTH", "UNKNOWN_DEPTH"] = "UNKNOWN_DEPTH"
    depth_ratio_za_over_zt: Optional[float] = None
    physical_pos_mm: Optional[tuple[float, float]] = None
    local_jacobian_mm_per_px: Optional[list[list[float]]] = None  # 2x2 J_geom(u0)


@dataclass(frozen=True)
class FrequencyEnvelope:
    f_min_hz: float
    f_max_hz: float
    nyquist_hz: float
    limiting_factor: Literal["NYQUIST_GUARD", "EXPOSURE_SINC", "JITTER", "ROLLING_SHUTTER_PHASE"]
    phase_f_max_hz: Optional[float]


@dataclass(frozen=True)
class MeasurementValidity:
    calibration_state: Literal["CALIBRATED_PLANAR", "CALIBRATED_SCALAR_LEGACY", "PIXEL_ONLY"]
    validity_state: Literal["VALID", "DEGRADED", "REJECTED"]
    uncertainty_state: Literal["EMPIRICALLY_VALIDATED", "MODEL_ESTIMATED_UNVALIDATED", "INSUFFICIENT_EVIDENCE"]
    frequency_envelope: FrequencyEnvelope
    permitted_analyses: list[str]
    reasons: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class UncertaintyBudget:
    u_tracking_px: float
    u_ego_residual_px: float
    u_parallax_px: float
    u_calibration_rel: float
    u_combined_disp_mm: Optional[float]
    u_expanded_95_disp_mm: Optional[float]
    k_factor: float
    dof_effective: float


@dataclass(frozen=True)
class OdsResult:
    frequency_hz: float
    order_multiple: Optional[float]
    reference_sensor_id: str
    sensor_ids: list[str]
    amplitudes: list[float]
    phases_deg: list[float]
    phase_unc_deg: list[Optional[float]]
    coherences: list[float]
    valid_mask: list[bool]
    baseline_mac: Optional[float] = None
    amplitude_ratio_vs_baseline: Optional[float] = None
```

### 7.2 Additive Storage v2 (`phasesight/storage.py`)
Do **not** alter existing V1 tables or V1 NPZ keys. Add:
- **SQLite tables:**
  - `calibrations(id TEXT PRIMARY KEY, asset_id TEXT, level TEXT, payload_json TEXT, created_at TEXT)`
  - `mesh_runs(run_id TEXT PRIMARY KEY, asset_id TEXT, calibration_id TEXT, schema_version TEXT, validity_json TEXT, ods_json TEXT, diagnostics_v2_json TEXT, npz_path TEXT, created_at TEXT)`
  - `spatial_baselines(id TEXT PRIMARY KEY, asset_id TEXT, sensor_layout_hash TEXT, ods_ref_json TEXT, created_at TEXT)`
- **Versioned NPZ (`format_version = 2`):** `timestamps_s (T, f64)`, `sensor_ids (M, U)`, `raw_px (M, T, 2, f32)`, `ego_comp_px (M, T, 2, f32)`, `disp_mm (M, T, 2, f32)`, `zncc_quality (M, T, f32)`, `valid_frame_mask (M, T, bool)`, `freqs_hz (F, f32)`, `csd_real (F, M, M, f32)`, `csd_imag (F, M, M, f32)`.

### 7.3 FastAPI Routes (`backend/routes/calibrations.py`, `backend/routes/mesh.py`) & CLI (`phasesight/cli.py`)
- `POST /api/calibrations/intrinsics` -> checkerboard images -> `CameraCalibration` + reprojection RMSE.
- `POST /api/calibrations/planar` -> 4+ points or ChArUco frame + mm dims -> `H_px_to_mm` + local Jacobian preview.
- `POST /api/mesh/preview-texture` -> frame + candidate ROIs -> structure-tensor classification (`2D_FULL`, `1D_DIRECTIONAL`, `REJECTED`).
- `POST /api/runs/mesh` -> starts background multi-sensor batch analysis; streams `{stage, frame_idx, total_frames, eta_s}` over `backend/ws.py`.
- `GET /api/runs/{run_id}/ods?freq_hz=...` -> returns `OdsResult` + coherence matrix + baseline MAC at any frequency.
- `POST /api/baselines/spatial` -> saves/updates healthy `SpatialBaseline`.
- **CLI extensions:** `--mesh-config <json>`, `--calibration <id_or_json>`, `--ods-freqs <list>` (all existing V1 CLI flags unchanged).

### 7.4 Frontend Components (`frontend/src/components/`)
1. **`RoiInteractiveCanvas.tsx` (extended):** Place labeled `TARGET` (Sky blue) and `STATIC_ANCHOR` (Amber) boxes with `plane_relation` selector; live `/api/mesh/preview-texture` overlay showing 2D crosshairs, 1D directional arrow, or red hatched rejection.
2. **`CalibrationWizard.tsx` (new):** 2-step modal (intrinsics profile + 4-point/ChArUco planar registration), perspective grid overlay, hover local `mm/px` readout, hard block if RMSE $> 1.5\text{ px}$.
3. **`SpatialOdsView.tsx` (new):** Coupled to `SpectrumPlot.tsx` frequency cursor. Draws scaled **phasor arrows + phase uncertainty arcs** directly on the reference machine frame, plus optional discrete-point exaggerated ODS animation with baseline ghost markers and live `MAC` / `R_amp` readout. **No smooth pixel heatmaps.** Rejected/incoherent channels render as grey crossed-out nodes with hover reason tooltips.
4. **`MeshChannelTable.tsx` & `UncertaintyBadge.tsx` (new):** Per-sensor metrics table + global metrology status banner (`MODEL_ESTIMATED_UNVALIDATED` vs. `EMPIRICALLY_VALIDATED`).
5. **`DiagnosticPanel.tsx` (extended):** Two explicit tabs: **Layer 1: Spatial Physics Evidence** and **Layer 2: Single-Channel Order ML** (locked abstention banner if `validity_state == "REJECTED"`).
6. **Audit Bundle Export (`printReport.ts`):** One-click export of metadata, calibration, sensor specs, validity, uncertainty budget, ODS, and CSV time series.

---

## 8. Test Suite, Negative Controls & Acceptance Criteria

All 13 existing `tests/` files must pass at every commit. Add the following V2 verification tests:

| Test File / Benchmark | What It Tests | Quantitative Acceptance Criterion |
| :--- | :--- | :--- |
| `tests/test_dic_trackers.py` | IC-GN 2D DIC, Directional 1D DIC, occlusion, zero-drift (1,000 frames) | Synthetic RMSE $\le 0.015\text{ px}$ ($\text{SNR} = 35\text{ dB}$); drift $\le 0.05\text{ px}$ over 1,000 frames; 1D edge normal RMSE $\le 0.02\text{ px}$ & tangential axis masked |
| `tests/test_calibration.py` | $25^\circ$ tilted plane homography + $J_{\text{geom}}(u_0)$ vs. scalar `mm_per_px` | Local Jacobian recovers mm within $\le 1.0\%$ across all 4 quadrants; collinear points raise `CalibrationGeometryError` |
| `tests/test_ego_motion.py` | Tier 1/2/3 under translation + $0.3^\circ$ roll; contaminated anchor; parallax trap | Tier 3 cuts co-planar camera shake by $\ge 85\%$ and beats 1-anchor by $\ge 50\%$ under roll; contaminated anchor excluded; off-plane trap triggers degradation/rejection |
| `tests/test_modal_ods.py` | Synthetic 4-DOF bending & rocking modes; coherence masking; Basic FDD | $\text{MAC} \ge 0.98$, relative phase err $\le 3^\circ$ ($\gamma^2 \ge 0.9$); uncorrelated noise 100% phase-masked; tonal peak labeled `FORCED_HARMONIC_ODS` |
| `tests/test_metrology.py` & `test_ml_inference.py` | Frequency envelope, rolling-shutter gate, shared-scale cancellation, hard ML block | $522\text{ FPS} \implies f_{\max} \le 219.2\text{ Hz}$; rolling-shutter vertical offset strips `"ODS"`/`"CROSS_PHASE"`; `REJECTED` forces ML abstention 100% of the time |
| `tests/test_storage.py` & `test_api.py` | Additive SQLite migration, NPZ v2 round-trip, V1 backward reads, REST workflow | Existing V1 DB opens cleanly; V1 & V2 runs coexist; end-to-end API pipeline passes on synthetic clip |
| `tests/test_validation_matrix.py` | 4 mandatory negative controls: static noise, co-planar shake, parallax trap, RS phase trap | Zero false peaks on static/co-planar shake; deterministic refusal/degradation on parallax & RS traps |
| `tools/benchmarks/bench_virtual_mesh.py` | M1 8 GB throughput & peak RSS for $M \in \{4, 8, 16, 32, 64\}$ on 1080p | Target: peak RSS $\le 350\text{ MB}$ at $M=32$; IC-GN $\ge 60\text{ FPS}$ at $M=16$ & $\ge 30\text{ FPS}$ at $M=32$ (measure & record actuals!) |
| `tools/rotor_dataset_benchmark/` | Kang rotor (`1000/2000/3000 RPM`, `Unb1–3`) multi-point V2 mesh | Frequency within $\pm 1$ FFT bin of reference sensors; monotonic amplitude across `Unb1 < Unb2 < Unb3`; coherent cross-span phase |

---

## 9. Horizon A Build Sequence (Milestones M0–M5, Dec 4–25, 2026)

Execute strictly in sequence. Complete tests and clean `git diff` at each milestone before moving on.

- **M0 (Dec 4–5) — Local Audit & Core Contracts:** Run Section 3.2 checklist, save findings to `docs/V2_AUDIT_NOTES.md`, add core dataclasses (`models.py`, `validity.py`), and add `compute_frequency_envelope()` to `capture.py`.
- **M1 (Dec 5–9) — Virtual Sensor Mesh, DIC Trackers & Streaming Video:** Add structure-tensor scorer, IC-GN 2D DIC, Directional 1D DIC, `VirtualSensorMesh`, streaming multi-sensor pass in `video.py`, synthetic ODS/edge scenes, and M1 benchmark (`bench_virtual_mesh.py`). *Fallback:* if IC-GN needs further optimization on M1, use vectorized `upsampled_zncc` in batch + `PyrLK` live.
- **M2 (Dec 10–13) — Planar Calibration & Multi-Anchor Ego-Motion:** Build `phasesight/calibration/` and `phasesight/ego_motion/` + tilted-plane & parallax-trap tests. *Fallback:* ship 4-point planar homography first and keep checkerboard intrinsics wizard secondary if schedule tightens.
- **M3 (Dec 14–17) — Spatial Dynamics (CSD/ODS/MAC) & Metrology Gate:** Factor shared Welch helpers in `analysis.py`, build `phasesight/modal/` (`csd.py`, `ods.py`, `fdd.py`), `SpatialBaseline` in `baseline.py`, `phasesight/metrology/` (`uncertainty.py`, `coverage.py`), and wire the hard ML gate in `phasesight/ml/inference.py`. *Fallback:* keep Basic FDD backend-only if UI time is tight.
- **M4 (Dec 18–21) — Layer 1 Diagnostics, Storage v2, API & UI:** Build `phasesight/diagnostics/`, additive SQLite/NPZ v2 in `storage.py`, CLI flags, FastAPI routes, and Next.js V2 components (`RoiInteractiveCanvas`, `CalibrationWizard`, `SpatialOdsView`, `MeshChannelTable`, `UncertaintyBadge`, split `DiagnosticPanel`). *Fallback:* keep live mesh capped at $M \le 8$ and prioritize batch workstation polish.
- **M5 (Dec 22–25) — Kang Rotor Validation, Negative Controls & Freeze:** Run multi-point V2 benchmark on Kang rotor dataset, execute full negative-control matrix and M1 profile, reconcile stale docs (`README.md`, `.planning/STATE.md`), verify full `pytest` + CI green.

---

## 10. Horizon B Context (Do Not Build Yet — Architectural Hooks Only)

Keep existing hooks clean for post-December 25 work:
1. **Hardware validation kit (India est. ₹12k–₹20k):** OV9281 UVC global-shutter camera + DC constant-current LED + flat ChArUco plate + dual ADXL355 + RP2040 LED sync (or borrowed university guarded MFS/shaker rig) to run $\ge 30$ independent trials via `phasesight/metrology/coverage.py`.
2. **Hybrid Optical + Single IEPE Accelerometer & Optical ML:** Pair optical $<250\text{ Hz}$ ODS with one contact IEPE sensor for $1\text{–}15\text{ kHz}$ bearings; collect recording-disjoint multi-point optical fault recordings and run Baseline A (single-channel) vs. Baseline B (multi-point amplitude) vs. Proposed (amplitude + phase + coherence + ODS + uncertainty) ablation.
3. **True PT-ETS (Encoder-Synchronized Stroboscopic DIC):** 6-stage RP2040 + optical tach + $\le 50\ \mu\text{s}$ pulsed LED track, respecting separate coherent attenuation $H_{\text{amp}}(f) = \exp(-2\pi^2 f^2 \sigma_t^2)$ vs. jitter SNR $-20\log_{10}(2\pi f \sigma_t)$.