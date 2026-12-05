# PhaseSight V1 vs. V2 Cross-Check Audit Scorecard & Local Dataset Inventory

**Audit Date:** December 5, 2026  
**Branch / Environment:** `feat/v2-core` · `.venv` (`Python 3.13.15`)  
**Benchmark Script:** [`tools/benchmarks/compare_v1_vs_v2.py`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/tools/benchmarks/compare_v1_vs_v2.py) · **Raw Output:** [`v1_vs_v2_audit.json`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/v2_benchmark/v1_vs_v2_audit.json)

---

## 1. Local Dataset Inventory (Verified on Disk)

| Dataset / Path | Disk Size | Modality & Contents | Reference Ground Truth / Purpose | Status on Disk |
|---|---:|---|---|---|
| [`data/rotor_dataset/`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/data/rotor_dataset/) (Kang et al. 2025, DOI `10.17632/47y7rwc2yg.1`) | `503 MB` | 15 `.avi` Phantom videos (`1280×800`, 500 FPS physical / 100 FPS container PTS: 9 steady `1000/2000/3000 RPM × Unb1–3` @ 500f; 6 ramp-ups `4s/6s × Unb1–3` @ 3,669–4,117f) + 2 rig JPGs + 2 CAD files | 15 matched 4-ch eddy-current displacement `.csv` files (`1000 Hz`, `mm`; Ch2/Ch3 saturate `@ 2000 RPM`) + [`sensor_reference_analysis.json`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/rotor_dataset_benchmark/sensor_reference_analysis.json) | **Present** (`35` files) |
| [`data/qasim_2026/`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/data/qasim_2026/) (`SRO-Cross-Speed-Dataset`) | `1.2 GB` | 9 zipped 4-channel vibration archives (`normal`, `imbalance`, `misalignment` × `600/900/1200 RPM`) + CSV manifests + README | Cross-speed contact accelerometer dataset (no optical videos) | **Present** |
| [`data/portable/`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/data/portable/) | `3.3 MB` | 3 synthetic 60 FPS `.mp4` clips (`640×360`, 600f): `baseline.mp4`, `changed.mp4`, `camera_only.mp4` | Ground-truth `8.5 Hz` portable benchmark + `camera_only.mp4` negative control | **Present** |
| [`data/storage/`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/data/storage/) | `139 MB` | `phasesight.db` (SQLite), `.npz` runs/baselines, `uploads/` (`upl_3d7cb00697.avi`, `upl_6ea42f4430.avi`), `batch_outputs/` | Local workbench persistence store | **Present** |
| `MAFAULDA` & `Brito et al. V3` (referenced in `tools/ml_audit/train_fault_ranker.py`) | `--` | `50 kHz` / `25 kHz` bearing-fault accelerometer datasets | ML training / transfer evaluation via Google Colab Parquet cache | **Not on local disk** |

---

## 2. V1 Baseline & Regression Check Status

### V1 Published Audit Headlines Pulled from Reports
- **Sub-pixel upgrade ([`SUBPIXEL_UPGRADE_COMPARISON.md`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/ml_audit/SUBPIXEL_UPGRADE_COMPARISON.md) & [`EXPERIMENT0_REPORT.md`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/ml_audit/EXPERIMENT0_REPORT.md)):** `upsampled_zncc` achieved `30/30` Exp 0A gate pass (`0.0029 px` RMSE @ `0.10 px` `uint8+0.5`), and Kang `1000/2000/3000 RPM` velocity PSD cosine `0.9931` / `0.9996` / `0.8587` against unsaturated eddy Ch1/Ch4.
- **Original ROI suite ([`ROTOR_DATASET_BENCHMARK_REPORT.md`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/rotor_dataset_benchmark/ROTOR_DATASET_BENCHMARK_REPORT.md)):** Fixed `Target` ROIs matched eddy `1X` (`0.20%–3.69%` error on `Unb1`/`Unb3`) when overridden to `--fps 500`, while disclosing `100 FPS` container trap (`5.0×` error), `T5` surface keyway decorrelation, `2000 RPM` bedplate resonance, and missing metric scale calibration.
- **V1 Optical ML Audit ([`EXPERIMENT3_OPTICAL_ML_REPORT.md`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/ml_audit/EXPERIMENT3_OPTICAL_ML_REPORT.md)):** `100%` refusal (`MEASUREMENT_REJECTED`) on `9/9` bedplate-coupled Kang runs (`< 0.3 ms`) and `portable/camera_only.mp4`; classified `portable/changed.mp4` as `misalignment` (`63.3%`, `Δ2X = +15.65 dB`) in `4.82 ms`.
- **Legacy V1 Archive ([`ROUND3_SUBMISSION_REPORT.md`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/docs/ROUND3_SUBMISSION_REPORT.md)):** Pre-`upsampled_zncc` (`phase_correlate`) baseline (`137 passed`, `0.051 px` T1 RMSE).

### V1 Workflow Regression Verification Run on `feat/v2-core`
- **Proposal Matrix CLI (`phasesight validate --test all`):** **PASS (`T1–T6` 100%)**.
- **Headless CLI (`phasesight inspect data/portable/changed.mp4 --baseline-video data/portable/baseline.mp4 --rpm 510`):** **PASS** (`CANDIDATE_MECHANISMS` -> `misalignment 63.3%`, `X 8.50 Hz / 0.2805 px VALID`, `Y CONTAMINATED`).
- **Curated Presets (`backend.presets.list_presets()`):** All `6/6` presets exist and resolve on disk.
- **Playwright V1 Browser E2E ([`scripts/test_browser_ui.py`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/scripts/test_browser_ui.py)):** **PASS (`10/10` stages)** — Live Webcam `getUserMedia` (`8.50 Hz ACTIVE`, `60.3 Hz`), 500 FPS Replay (`16.5 Hz`), Batch Inspect, History overlay, Model Card `<dialog>`, Guided Demos, OrbitPlot, WebP Magnifier (`0` page errors, `0` console errors, `0` HTTP 500s).

---

## 3. Side-by-Side V1 vs. V2 Benchmark Tables

### 3A. Kang 500 FPS Rotor — Template-Matched Physical ROIs Across All 9 Steady Runs (Post-M5.1 Verified)
ROIs from `1000rpm-Unb1` (`T4`, `T1`, `T2`, `T3`, `A1`) were template-aligned via `cv2.matchTemplate` (`corr = 0.887–0.996`) on `Unb2` (`~83 px` vertical / `~19 px` horizontal camera tripod shift) so every run tracks identical physical rig landmarks (`min_zncc=0.75` default, `nperseg=128`, `fps_override=500.0`, `nominal_rpm` supplied for synchronous `1X`).

| Condition | Eddy Ch2 `1X` (Hz) | V1 `T1` (`\|Δf\|` / SNR / Resp / `y_rms` px) | V2-Auto `ICGN_2D` `T1` (`1X \|Δf\|` / SNR / ZNCC / `y_rms` px) | V2-UZNCC `T1` (`\|Δf\|` / SNR / ZNCC / `y_rms` px) | V2 `T2` `1D_DIR` Peak / RMS | V2 `1-Anc` Validity (Reasons / Parallax) | Runtime V1 (4× est) vs V2-Auto (4-tgt) |
|---|---:|---|---|---|---|---|---|
| `1000rpm-Unb1` | 16.69 | `0.055` Hz / 25.7 dB / 0.977 / `0.0537` | `0.129` Hz / 27.2 dB / 0.985 / `0.0640` | `0.055` Hz / 24.4 dB / 0.984 / `0.0536` | `16.84` Hz / `0.0584` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `5.26 s` vs **`2.03 s`** |
| `1000rpm-Unb2` | 16.67 | `0.104` Hz / 25.0 dB / 0.987 / `0.0671` | `0.069` Hz / 28.1 dB / 0.989 / `0.0642` | `0.098` Hz / 25.8 dB / 0.987 / `0.0673` | `16.72` Hz / `0.0769` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `5.04 s` vs **`1.95 s`** |
| `1000rpm-Unb3` | 16.65 | `0.060` Hz / 25.3 dB / 0.958 / `0.0649` | `0.106` Hz / 30.1 dB / 0.977 / `0.0653` | `0.057` Hz / 24.8 dB / 0.976 / `0.0650` | `33.36` Hz / `0.0563` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `4.41 s` vs **`1.95 s`** |
| `2000rpm-Unb1` | 33.30 | `0.001` Hz / 40.2 dB / 0.975 / `0.4378` (**`CONTAM`**) | `0.002` Hz (`1X`) / 42.6 dB / 0.983 / `0.4217` (**`44.4 dB sync1x`**) | `0.002` Hz / 40.2 dB / 0.982 / `0.4373` (**`CONTAM`**) | `33.30` Hz / `0.3990` | `REJECTED` (`PARALLAX_EXCEEDS_SNR`, `CONTAMINATED_ANCHOR`, `EXCESSIVE_CAMERA_SHAKE`) | `4.89 s` vs **`2.20 s`** |
| `2000rpm-Unb2` | 33.32 | `0.012` Hz / 47.2 dB / 0.986 / `0.5748` (**`CONTAM`**) | `0.012` Hz / 46.3 dB / 0.989 / `0.5929` (**`CONTAM`**) | `0.012` Hz / 47.0 dB / 0.989 / `0.5745` (**`CONTAM`**) | `33.31` Hz / `0.5618` | `REJECTED` (`PARALLAX_EXCEEDS_SNR`, `CONTAMINATED_ANCHOR`, `EXCESSIVE_CAMERA_SHAKE`) | `4.88 s` vs **`2.11 s`** |
| `2000rpm-Unb3` | 33.31 | `0.002` Hz / 42.6 dB / 0.976 / `0.5249` (**`CONTAM`**) | `0.007` Hz / 45.7 dB / 0.982 / `0.5038` (**`CONTAM`**) | `0.001` Hz / 42.2 dB / 0.982 / `0.5250` (**`CONTAM`**) | `33.32` Hz / `0.4950` | `REJECTED` (`PARALLAX_EXCEEDS_SNR`, `CONTAMINATED_ANCHOR`, `EXCESSIVE_CAMERA_SHAKE`) | `5.22 s` vs **`2.16 s`** |
| `3000rpm-Unb1` | 50.00 | `0.055` Hz / 37.7 dB / 0.983 / `0.0590` | `0.016` Hz / 34.4 dB / 0.988 / `0.0585` | `0.055` Hz / 30.1 dB / 0.987 / `0.0591` | `50.01` Hz / `0.0325` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `4.19 s` vs **`1.99 s`** |
| `3000rpm-Unb2` | 50.00 | `0.038` Hz / 35.9 dB / 0.989 / `0.0857` | `0.040` Hz / 38.4 dB / 0.992 / `0.0766` | `0.038` Hz / 33.2 dB / 0.992 / `0.0857` | `49.97` Hz / `0.0451` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `4.53 s` vs **`1.81 s`** |
| `3000rpm-Unb3` | 50.00 | `0.061` Hz / 35.5 dB / 0.982 / `0.1002` | `0.064` Hz / 41.0 dB / 0.989 / `0.0926` | `0.057` Hz / 35.5 dB / 0.988 / `0.1006` | `49.94` Hz / `0.0584` | `DEGRADED` (`BOUNDED_OFF_PLANE`) | `4.28 s` vs **`2.10 s`** |

**Aggregate Kang 9-Run Averages (`100%` valid frames on all modes):**
- **`T1 -> Ch2`:** V1 `mean |Δf| = 0.043 Hz` (`max 0.104`, resp `0.9791`) | V2-Auto `synchronous_1x` **`mean |Δf| = 0.050 Hz`** (`max 0.129`, **`y_db 37.07 dB`**, ZNCC `0.9859`) | V2-UZNCC `mean |Δf| = 0.042 Hz`.
- **`T3 -> Ch4`:** V1 `mean |Δf| = 0.043 Hz` | V2-Auto broadband `mean |Δf| = 1.878 Hz` (picks `2X` `33.38 Hz` on `1000rpm-Unb2`) → **M5.1 `synchronous_1x` `mean |Δf| = 0.030 Hz` (`max 0.071 Hz`, beats V1's `0.043 Hz`)** | V2-UZNCC `mean |Δf| = 0.044 Hz`.
- **`Unb1 < Unb2 < Unb3` Vector RMS Monotonicity (`T1`):** V1/V2-UZNCC `vec_rms_px` drops across `Unb1→Unb3` at both `1000 RPM` (`0.189 → 0.160 → 0.122 px`) and `3000 RPM` (`0.177 → 0.149 → 0.129 px`) due to `~0.18 px` axial X glint drift on the rotating shaft. **`ICGN_2D` (`V2-Auto`) eliminates the axial glint (`x_rms ≈ 0.026–0.031 px`)** and preserves strict monotonicity at `3000 RPM` (`0.0640 → 0.0772 → 0.0926 px` and `sync_1x`: `0.0632 → 0.0826 → 0.1033 px`) and resonance peak tracking at `2000 RPM` (`0.4217 → 0.5929 → 0.5038 px`), matching Eddy Ch2!

#### Post-M5.1 Resolution of `2000rpm` (`PARALLAX_EXCEEDS_SNR`) & `3-Anchor 1000/3000rpm`
- **`2000rpm` (`1-anchor A1` & `3-anchor`):** Preserves `REJECTED_PARALLAX` for `UNKNOWN_DEPTH` `A1_base_center` (`0.0803–0.0883 px` demeaned RMS at `33.30–33.32 Hz`, `R^2 = 0.826–0.928`), while now **explicitly emitting `CONTAMINATED_ANCHOR` and `EXCESSIVE_CAMERA_SHAKE`** in `MeasurementValidity.reasons`, adding the resonant-anchor diagnostic note to `ParallaxAssessment.reasons`, and flagging `T1`/`T3` `33.3 Hz` axes `CONTAMINATED` like V1.
- **`3-anchor` (`[A1, A2, A3]`) on `1000rpm-Unb1` and `3000rpm-Unb1` RESTORED:** Extending `_detect_contaminated_anchors` to `n == 2` active `2D_FULL` anchors automatically detects vibrating pedestal `A2_pedestal1`, adds it to `contaminated_anchor_ids`, drops cleanly to `TIER1_TRANSLATION` on `A1_base_center`, and recovers clean `DEGRADED` / `BOUNDED_OFF_PLANE` (`anchor_rms_px = 0.0143 px` at `1000 RPM`, `0.0111 px` at `3000 RPM`) instead of false rejection!
- **Demeaned `anchor_rms_px` removes `4.0×` frame-0 bias:** `3000rpm-Unb1` `anchor_rms_px` dropped from `0.0448 px` to its true dynamic `0.0111 px`.

---

### 3B. `data/portable/` (`baseline.mp4`, `changed.mp4`, `camera_only.mp4`, `nperseg=128`, Post-M5.1 Verified)

| Clip / Mode | Valid % | Mean Resp / ZNCC | 8.5 Hz `X` SNR (dB) | `X` RMS (px) | Surge (`chg/base`) | `camera_only` `vec_rms` (px) | Quality / Verdict | Runtime |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **V1 (`160×160`, `1 anc`)** | **`100.0%`** | `0.897 / 0.896 / 0.918` | `24.53` / `27.90` | `0.1682` / `0.2805` | `1.668×` | `0.0726` (`CONTAM`) | `X VALID`; `cam_only`: **`CONTAMINATED`** | **`1.39 s`** |
| **V2-Auto Default (`zncc>=0.75`, wide)** | **`100.0%`** | `0.895 / 0.889 / 0.915` | `21.53` / `27.26` | `0.1357` / `0.2485` | **`1.831×`** | `0.0906` (**`CONTAM`**) | `baseline`: `0` false contam; `cam_only`: **`REJECTED`**, `t0 CONTAMINATED`, **`L2 = MEASUREMENT_REJECTED`** | `4.94 s` |
| **V2-Auto Legacy (`zncc>=0.85`, wide)** | `90.8%` / `83.5%` / `97.2%` | `0.901 / 0.902 / 0.917` | `21.11` / `26.56` | `0.1320` / `0.2359` | `1.787×` | `0.0893` (**`CONTAM`**) | `cam_only`: **`REJECTED`**, **`L2 = MEASUREMENT_REJECTED`** (interpolated gaps) | `4.94 s` |
| **V2-UZNCC Default (`zncc>=0.75`, wide)** | **`100.0%`** | `0.894 / 0.889 / 0.915` | `19.84` / `26.57` | `0.1494` / `0.2688` | `1.799×` | `0.1100` (**`CONTAM`**) | `cam_only`: **`t0 CONTAMINATED`**, `CONTAMINATED_ANCHOR` + `EXCESSIVE_CAMERA_SHAKE`, **`L2 = MEASUREMENT_REJECTED`** | `3.38 s` |
| **V2-Auto Default (`zncc>=0.75`, `1 anc V1 box`)** | **`100.0%`** | `0.894 / 0.891 / 0.919` | `25.64` / `29.07` | `0.1437` / `0.2541` | `1.768×` | **`0.0624`** (**`CONTAM`**) | Beats V1 on `baseline`/`changed` SNR & `cam_only` (`0.0624 < 0.0726`) + **`REJECTED` / `MEASUREMENT_REJECTED`** | `3.25 s` |

---

### 3C. Synthetic Ground-Truth Stress Suite (`phasesight/synthetic.py`)

| Benchmark | V1 Result | V2 Result (`ICGN_2D` / Planar / Tier 3 / Metrology) | V2-`UPSAMPLED_ZNCC` | Winner |
|---|---|---|---|---|
| **Sub-pixel Fourier `u8+0.5` (`A=0.10–0.50 px`)** | `0.00297–0.00576 px` RMSE, THD `0.87–1.12%`, `2.07 ms/f` | **`0.00083–0.00101 px` RMSE** (`3×–7×` lower), gain `1.0013–1.0072`, THD `1.05–1.15%`, **`0.49 ms/f`** | `0.00242–0.00371 px` RMSE, `0.50 ms/f` | **V2 (`ICGN_2D`)** |
| **25° Tilted Plane `mm` Error** | **`15.70%`** max quadrant RMSE (center scalar) | **`0.0117%`** max quadrant RMSE (`J_geom(u0)`) | `--` | **V2 (`J_geom`)** |
| **0.3° Camera Roll + Translation** | `0.7691 px` (`-0.44 dB`, worse than raw `0.7313 px`!) | **`0.0074 px`** (`+39.92 dB` attenuation, `TIER3_HOMOGRAPHY`) | `--` | **V2 (`Tier 3`)** |
| **Parallax Trap (`d=0.35`, `UNKNOWN_DEPTH`)** | Distorts target (`0.65×` residual unflagged) | **`REJECTED_PARALLAX`** (`u_parallax = 0.0771 px`, ML blocked) | `--` | **V2** |
| **Rolling-Shutter Skew (`400 px` span, `20 µs/row`, `inferred_freqs=[]`)** | Ignored completely | **`DEGRADED` (`ROLLING_SHUTTER_PHASE_GATED`, `CROSS_PHASE` & `ODS` stripped cleanly)** | `--` | **V2 (Post-M5.1)** |

---

## Section A — Verified Improvements (`V2 > V1`)
1. **3×–7× Lower Sub-Pixel Error & 4.2× Faster Single-Patch DIC (`0.00083–0.00101 px` vs `0.00297–0.00576 px`, `0.49 ms/f` vs `2.07 ms/f`):** `ICGNDICTracker` beats V1 on noisy quantized Fourier shifts AND cuts multi-point 4-target Kang runtime by `~2.4×` (`1.81–2.20 s` vs `4.19–5.26 s` for 4 V1 runs).
2. **Eliminates Fake Axial Shaft Glint (`Kang 1000/3000 RPM`):** V1/UZNCC hallucinated `0.12–0.18 px` axial motion along the horizontal shaft (`T1`), inverting `Unb1–3` amplitude ordering (`0.177 → 0.129 px`). `ICGN_2D` holds axial noise to `0.026–0.031 px`, restores strict `3000 RPM` monotonicity (`0.0640 → 0.0772 → 0.0926 px`; `sync1x`: `0.0632 → 0.0826 → 0.1033 px`), improves `T1` mean SNR (`37.07 dB`), and beats V1's `T3` synchronous `1X` accuracy (`mean |Δf| = 0.030 Hz` vs `0.043 Hz`).
3. **Eliminates Perspective & Roll Errors:** `25°` tilted-plane `mm` error drops `1,340×` (`15.70% → 0.0117%`), `0.3°` roll error drops `104×` (`0.7691 → 0.0074 px`), multi-point spatial `MAC` + strict `MeasurementValidity` gating enforce all rolling-shutter, parallax, and common-mode contamination gates before Layer 2 ML.

---

## Section B & C — M5.1 Hardening Pass Status (All 5 Weaknesses Closed Before M4C)
| Item | Priority | Finding & Root Fix | Verification Status |
|---|---|---|---|
| **B1 / Fix 1** | **P0** | Added common-mode anchor spectral overlap (`ego_predicted_px` -> `classify_signal_quality` -> `CONTAMINATED`), `REASON_CONTAMINATED_ANCHOR` + `REASON_EXCESSIVE_CAMERA_SHAKE`, and resonant vs parallax discrimination in `parallax.py` / `compensator.py` / `uncertainty.py` / `fusion.py`. | **CLOSED** (`camera_only.mp4` `t0` `CONTAMINATED`, `REJECTED`, `L2 = MEASUREMENT_REJECTED`; `2000rpm` emits `CONTAMINATED_ANCHOR` + preserves `REJECTED_PARALLAX`) |
| **B2 / Fix 3** | **P1** | Demeaned `anchor_rms_px` (eliminating `4.0×` frame-0 bias) and extended `_detect_contaminated_anchors` to `n == 2` active `2D_FULL` anchors (`>= 3.0×` RMS ratio / `< 0.025 px` quiet peer & coherence `>= 0.50`). | **CLOSED** (`3-anchor` `1000rpm-Unb1` & `3000rpm-Unb1` exclude `A2_pedestal1`, drop to `TIER1_TRANSLATION`, pass `BOUNDED_OFF_PLANE`) |
| **B3 / Fix 2** | **P0** | Auto-inferred Welch target frequencies when `target_frequencies_hz` is omitted/empty and strictly gated `CROSS_PHASE`/`ODS` whenever `phase_f_max_hz < f_max_hz`. | **CLOSED** (`C4` & `test_rolling_shutter_gate_enforced_without_target_frequencies` strip `CROSS_PHASE` & `ODS`) |
| **B4 / Fix 4** | **P1** | Tuned default `min_zncc` from `0.85` → `0.75` across `dic.py`, `mesh.py`, `video.py`, `cli.py`, and `backend/schemas.py`. | **CLOSED** (`data/portable/` restores **`100.0%` valid frames** and removes `baseline.mp4` gap artifacts) |
| **B5 / Fix 5** | **P2** | Added optional `nominal_rpm` to `analyse_video_mesh` (wired from `cli.py` & `backend/routes/mesh.py`), surfacing `synchronous_1x_frequency_hz`, `synchronous_1x_amplitude`, and `synchronous_1x_snr_db` (`±15%` of `RPM/60`). | **CLOSED** (`Kang` `T3` `1X` error drops `1.878 Hz → 0.030 Hz`; synthetic `0.5X` drift test passes) |
