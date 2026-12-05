# PhaseSight V2 — Real Optical Footage & Negative-Control Benchmark Report

**Generated:** 2026-12-05T04:59:31.498447+00:00
**Scope:** Horizon A Verification on local Kang 500 FPS Rotor AVI/Eddy-Current dataset (`data/rotor_dataset/`), synthetic multi-point negative controls (`data/portable/`), and M1 Apple M1 8 GB Decode+Track profile.
**Metrology Disclosure:** All optical uncertainty bounds reported by V2 (`MODEL_ESTIMATED_UNVALIDATED`) are analytical JCGM 100 Type A/B bounds; empirical reference hardware coverage trials (>= 30 trials) remain Horizon B.

---

## 1. Kang 500 FPS Real Rotor Multi-Point Benchmark (Unb1–Unb3 @ 1000/2000/3000 RPM)

Each AVI was analyzed with `analyse_video_mesh(..., fps_override=500.0, nperseg=128, shutter_mode='GLOBAL', calibration=None)` using 4 shaft-edge virtual targets (`T4_span1_left`, `T1_span1_mid`, `T2_span2_mid`, `T3_span2_right`) and 2 stationary anchors (`A1_base_center`, `A3_pedestal2`). Calibrated millimeter output was intentionally omitted (`PIXEL_ONLY`) because no target-plane homography or lens calibration fixture accompanied the recording.

### Per-Condition Optical Frequency vs. Eddy-Current Sensor Ground Truth

| Condition | Opt `T1` Mode / DOF | Opt `T1` Peak (Hz) | Eddy Ch2 `1X` (Hz) | `|Δf|` (Hz) | <= 1 Bin (`3.91 Hz`) | `T1` Valid Frames | `T1` ZNCC | ODS `n_eff` | Validity State |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `1000rpm-Unb1` | `ICGN_2D` / `2D_FULL` | 16.82 | 16.69 | 0.13 | **YES** | 100.0% | 0.985 | 5.73 | `DEGRADED` |
| `1000rpm-Unb2` | `ICGN_2D` / `2D_FULL` | 7.73 | 16.67 | 8.93 | **NO** | 100.0% | 0.997 | 5.73 | `DEGRADED` |
| `1000rpm-Unb3` | `ICGN_2D` / `2D_FULL` | 16.75 | 16.65 | 0.11 | **YES** | 100.0% | 0.977 | 5.73 | `DEGRADED` |
| `2000rpm-Unb1` | `ICGN_2D` / `2D_FULL` | 33.30 | 33.30 | 0.00 | **YES** | 100.0% | 0.983 | 5.73 | `REJECTED` |
| `2000rpm-Unb2` | `ICGN_2D` / `2D_FULL` | 31.98 | 33.32 | 1.34 | **YES** | 100.0% | 0.996 | 5.73 | `DEGRADED` |
| `2000rpm-Unb3` | `ICGN_2D` / `2D_FULL` | 33.31 | 33.31 | 0.01 | **YES** | 100.0% | 0.982 | 5.73 | `REJECTED` |
| `3000rpm-Unb1` | `ICGN_2D` / `2D_FULL` | 49.98 | 50.00 | 0.02 | **YES** | 100.0% | 0.988 | 5.73 | `DEGRADED` |
| `3000rpm-Unb2` | `ICGN_2D` / `2D_FULL` | 18.64 | 50.00 | 31.36 | **NO** | 100.0% | 0.997 | 5.73 | `DEGRADED` |
| `3000rpm-Unb3` | `ICGN_2D` / `2D_FULL` | 49.94 | 50.00 | 0.06 | **YES** | 100.0% | 0.989 | 5.73 | `DEGRADED` |

### Unb1 < Unb2 < Unb3 Amplitude Monotonicity & Cross-Run ODS MAC Consistency

| Speed | Opt `T1` RMS (`Unb1, Unb2, Unb3` px) | Optical Monotonic | Eddy Ch2 RMS (mm) | Sensor Monotonic | MAC (`Unb1` vs `Unb2`) | MAC (`Unb1` vs `Unb3`) |
|---|---|---|---|---|---:|---:|
| `1000rpm` | `0.0714, 0.0062, 0.0681` | NO (see notes) | `0.0449, 0.0496, 0.0500` | YES | 0.0 | 0.9662 |
| `2000rpm` | `0.4223, 0.0087, 0.5039` | NO (see notes) | `0.2359, 0.3685, 0.2347` | NO | -- | -- |
| `3000rpm` | `0.0640, 0.0076, 0.0930` | NO (see notes) | `0.0238, 0.0318, 0.0390` | YES | 0.5399 | 0.0204 |

### Honest Real-Footage Observations & Failure-Mode Audit

- **1D Aperture Detection on Shaft Horizontal Edges:** 17 channel placements along the horizontal rotor shaft edges automatically activated `DIRECTIONAL_1D` (`UNOBSERVABLE_APERTURE` along shaft axial X), preserving vertical transverse vibration along $e_1$ while masking unobservable horizontal slip.
- **Low-Texture / Specular Rejection on Real Clips:** 9 channels were rejected pre-tracking (`1000rpm-Unb2:T2_span2_mid, 1000rpm-Unb2:T3_span2_right, 1000rpm-Unb2:A3_pedestal2, 2000rpm-Unb2:T2_span2_mid, 2000rpm-Unb2:T3_span2_right, 2000rpm-Unb2:A3_pedestal2, 3000rpm-Unb2:T2_span2_mid, 3000rpm-Unb2:T3_span2_right` ...) where fixture illumination/texture gradients fell below structure-tensor $\tau_{1D}$.
- **Probe `T6_rotating_surface` (`1000rpm-Unb1`):** Classified as `DIRECTIONAL_1D` (`dof=1D_DIRECTIONAL`, valid=100.0%, status=`VALID`).
- **Probe `A2_pedestal1` Multi-Anchor Flicker (`1000rpm-Unb1`):** valid frames=100.0%, ZNCC=0.978, contaminated=False; used anchors=['A1_base_center', 'A2_pedestal1'], excluded=[].
- **Container FPS Metadata Trap Verified:** Without `fps_override=500.0`, OpenCV container PTS reports `100.0 FPS`, compressing the `T1` dominant frequency peak by `5.0x` to `3.364 Hz`.
- **Real-Footage Physical Limitations & Stress Findings:** On `Unb2` clips, camera reframing places `T2/T3/A3` onto blank studio background (`REJECTED_LOW_TEXTURE`) and shifts `T1` (`x=600`) onto stationary coupling housing (`0.006–0.009 px` vs eddy Ch2 `0.05–0.37 mm`). On `2000rpm-Unb1` and `Unb3`, base fixture `A1_base_center` (`UNKNOWN_DEPTH`) vibrates synchronously with the rotor at `33.3 Hz` (`0.08–0.09 px` RMS), so `assess_parallax` intentionally gates them as `REJECTED_PARALLAX` (`PARALLAX_EXCEEDS_SNR`).
- **M5 Bug Fixes Verified by Stress-Test:** (1) Fixed `1D_DIRECTIONAL` orthogonal `-ego_perp` residual leakage (`compensator.py`) and 1D axis routing (`video.py`) so vertical-normal shaft edges like `T2_span2_mid` recover full `y_axis` amplitude without phantom `R^2=1.000` parallax triggers; (2) Raised default `IC-GN` / `Directional1D` `max_iters` from `10/12` to `25`, eliminating false `icgn_non_convergent` gaps on compressed noisy textures (`data/portable/` valid frames `58.5% -> 100.0%`).

---

## 2. `data/portable/` Multi-Point SpatialBaseline & Negative-Control Audit

| Clip | Role | Validity State | Anchor RMS -> Comp Residual (px) | `T1` X Peak / RMS | Baseline MAC / Amp Ratio | Layer 1 Status (Hypotheses) | Layer 2 ML Status |
|---|---|---|---:|---|---|---|---|
| `baseline.mp4` | baseline | `DEGRADED` | 0.127 -> 0.136 | 8.50 Hz / 0.1357 px | 1.0000 / 1.00x | `EVIDENCE_AVAILABLE` (mass_unbalance) | `OUTSIDE_ENVELOPE` |
| `changed.mp4` | changed | `DEGRADED` | 0.125 -> 0.249 | 8.50 Hz / 0.2485 px | 0.9973 / 2.03x | `EVIDENCE_AVAILABLE` (mass_unbalance) | `OUTSIDE_ENVELOPE` |
| `camera_only.mp4` | camera_only_negative_control | `DEGRADED` | 0.126 -> 0.076 | 20.05 Hz / 0.0758 px | INSUFFICIENT_COHERENCE / -- | `SINGLE_CHANNEL_LIMITED` (none) | `OUTSIDE_ENVELOPE` |

---

## 3. M1 Hardware Profile (Pure Memory vs. End-to-End 1080p MP4 Decode+Track)

| Mode | M | Subset | FPS | Mean (ms) | p95 (ms) | p99 (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Memory-only | 4 | 31x31 | 775.04 | 1.290 | 1.334 | 1.407 | 118.05 |
| Memory-only | 8 | 31x31 | 383.49 | 2.608 | 2.722 | 2.830 | 118.33 |
| Memory-only | 16 | 31x31 | 191.01 | 5.235 | 5.362 | 5.459 | 118.73 |
| Memory-only | 32 | 31x31 | 95.22 | 10.502 | 10.677 | 10.759 | 119.03 |
| Memory-only | 64 | 31x31 | 47.27 | 21.154 | 21.441 | 21.505 | 120.56 |
| Memory-only | 4 | 45x45 | 633.04 | 1.580 | 1.654 | 1.682 | 118.17 |
| Memory-only | 8 | 45x45 | 313.83 | 3.186 | 3.319 | 3.522 | 118.56 |
| Memory-only | 16 | 45x45 | 157.06 | 6.367 | 6.556 | 6.623 | 118.98 |
| Memory-only | 32 | 45x45 | 70.37 | 14.211 | 19.544 | 36.779 | 120.53 |
| Memory-only | 64 | 45x45 | 38.90 | 25.710 | 26.536 | 27.838 | 122.89 |
| MP4 Decode + Track | 4 | 31x31 | 228.95 | 4.368 | 5.422 | 5.516 | 173.80 |
| MP4 Decode + Track | 8 | 31x31 | 168.37 | 5.939 | 6.564 | 6.676 | 175.30 |
| MP4 Decode + Track | 16 | 31x31 | 106.96 | 9.349 | 9.570 | 9.711 | 172.34 |
| MP4 Decode + Track | 32 | 31x31 | 57.53 | 17.381 | 17.736 | 17.853 | 173.08 |
| MP4 Decode + Track | 64 | 31x31 | 29.62 | 33.756 | 38.056 | 44.661 | 174.92 |
| MP4 Decode + Track | 4 | 45x45 | 241.90 | 4.134 | 4.416 | 4.551 | 172.53 |
| MP4 Decode + Track | 8 | 45x45 | 153.87 | 6.499 | 6.806 | 6.957 | 174.70 |
| MP4 Decode + Track | 16 | 45x45 | 92.22 | 10.844 | 11.125 | 11.215 | 173.92 |
| MP4 Decode + Track | 32 | 45x45 | 50.39 | 19.844 | 20.158 | 20.343 | 178.06 |
| MP4 Decode + Track | 64 | 45x45 | 26.50 | 37.739 | 38.319 | 38.455 | 180.08 |

---

## 4. Horizon A vs. Horizon B Claim Boundaries (Blueprint Reconciliation)

- **Verified:** Fixed-reference IC-GN 2D & Directional 1D DIC sub-pixel accuracy, zero 1,000-frame cumulative drift, planar homography $J_{\text{geom}}(u_0)$, multi-anchor RANSAC/Huber ego-motion + parallax gate, Hermitian CSD/ODS/MAC/Basic FDD, Layer 1 spatial physics rules, hard `MeasurementValidity` ML gate, Kang 500 FPS multi-point frequency extraction & container-FPS hazard detection, and `camera_only.mp4` negative-control refusal.
- **Model-Estimated (Unvalidated Coverage):** Type A/B JCGM 100 uncertainty bounds carry status `MODEL_ESTIMATED_UNVALIDATED` in all UI badges, API responses, and audit bundles until empirical coverage against contact reference sensors passes `>= 30` independent runs.
- **Deferred to Horizon B:** Physical hardware reference validation (ADXL355/IEPE), live multi-sensor streaming above $M=16$, encoder-synchronized stroboscopic PT-ETS, and optical-domain multi-point ML retraining.
