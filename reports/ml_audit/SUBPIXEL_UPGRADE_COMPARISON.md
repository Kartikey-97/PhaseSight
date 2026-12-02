# Sub-Pixel Estimator Upgrade Comparison (Experiment 0C)

## 1. Decision Summary

`PhaseCorrelationTracker` in `phasesight/tracker.py` has been upgraded from `cv2.phaseCorrelate` (`phase_correlate`, retained as an explicit `subpixel_method="phase_correlate"` option) to **two-stage Guizar-Sicairos DFT-upsampled Zero-Mean Normalized Cross-Correlation** (`subpixel_method="upsampled_zncc"`, `upsample_factor=100` default).

### Why `cv2.phaseCorrelate` Failed Under 8-Bit Quantization
- `cv2.phaseCorrelate` whitens all DFT frequencies uniformly (`F_ref * conj(F_cur) / |F_ref * conj(F_cur)|`), amplifying zero-signal high-frequency 8-bit quantization noise (`0.25–0.50 cyc/px`) relative to true low/mid-band texture signal.
- Combined with `5x5` centroid interpolation around integer peaks, this injected **10%–23% spurious 2X/3X pixel-locking harmonics** at `A = 0.10–0.20 px`, caused **integer-peak switching distortion at `A = 1.00 px`**, and degraded Kang `3000rpm-Unb3 Target_C` optical-vs-eddy-current velocity cosine similarity to `0.3416` (spurious `-4.1 dB` 2X ratio vs `-29.3 dB` sensor truth).

### Why `upsampled_zncc` Won Over `ic_lucas_kanade`
- Both `upsampled_zncc` and `ic_lucas_kanade` scored `10/10` on Experiment 0A `uint8 + sigma=0.5`, achieved `0` rejected Kang frames, and ran `< 1 ms` per `64x64` patch pair on CPU.
- However, `ic_lucas_kanade` (using OpenCV `cv2.INTER_CUBIC` image resampling) attenuated true small-amplitude displacement by ~13–17% (`RMSE = 0.0161–0.0290 px`) and grazed the gate boundary at `A = 0.50 px` on `uint8 + sigma=0.5` (`3X = 4.93%`), whereas `upsampled_zncc` evaluates exact Fourier shift interpolation without spatial smoothing, delivering **`0.0024–0.0045 px` RMSE (6x–10x lower error)**, max spurious harmonic `< 1.3%` for `A >= 0.10 px`, highest Kang `3000rpm` velocity cosine (`0.8587`), and nearly **2x lower CPU latency (`0.387 ms` vs `0.671 ms` per 64x64 pair)**.

---

## 2. Side-by-Side 3-Estimator Benchmark (`tools/ml_audit/benchmark_subpixel_estimators.py`)

Source: [`reports/ml_audit/estimator_benchmark.json`](file:///Users/kartikeygupta/Desktop/PhaseSight_Validation_Kit/reports/ml_audit/estimator_benchmark.json)

| Estimator | Exp0A f32 | Exp0A u8 | Exp0A u8+0.5 | RMSE@0.10 | RMSE@0.20 | RMSE@0.35 | RMSE@1.00 | Kang 1000 Cos | Kang 2000 Cos | Kang 3000 Cos | Kang 3000 2X Err (dB) | Rejected | Lat 64 (ms/pair) | Lat 128 (ms/pair) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `phase_correlate` | 10/10 | 4/10 | 2/10 | 0.0690 | 0.0762 | 0.0958 | 0.1863 | 0.9120 | 0.9810 | 0.6370 | 18.52 | 0 | 0.130 | 0.416 |
| **`upsampled_zncc`** | **10/10** | **10/10** | **10/10** | **0.0029** | **0.0024** | **0.0030** | **0.0045** | **0.9931** | **0.9996** | **0.8587** | **7.48** | **0** | **0.387** | **0.955** |
| `ic_lucas_kanade` | 10/10 | 10/10 | 10/10 | 0.0161 | 0.0261 | 0.0290 | 0.0231 | 0.9881 | 0.9997 | 0.8559 | 5.93 | 0 | 0.671 | 1.552 |

---

## 3. Experiment 0A Before vs. After (`uint8 quantized + noise (sigma=0.5)`)

Baseline: commit `4899b94` (`phase_correlate`, `17/30` total Exp 0A gate pass, `2/10` on `uint8 + sigma=0.5`).  
Upgraded: `upsampled_zncc` (`30/30` total Exp 0A gate pass, `10/10` on `uint8 + sigma=0.5`).

| ROI | Amp (px) | Before RMSE (px) | After RMSE (px) | Before 2X (%) | After 2X (%) | Before 3X (%) | After 3X (%) | Before THD (%) | After THD (%) | Before Verdict | After Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 64x64 | 0.02 | 0.08321 | 0.00276 | 60.98% | 4.24% | 90.72% | 4.00% | 109.31% | 5.83% | SUB_GATE | SUB_GATE |
| 64x64 | 0.05 | 0.08489 | 0.00295 | 42.12% | 1.15% | 25.96% | 1.28% | 49.48% | 1.71% | SUB_GATE | SUB_GATE |
| 64x64 | 0.10 | 0.10854 | 0.00299 | 23.38% | 1.18% | 21.20% | 0.63% | 31.56% | 1.34% | FAIL | **PASS** |
| 64x64 | 0.20 | 0.09079 | 0.00267 | 8.46% | 0.33% | 7.53% | 0.39% | 11.33% | 0.51% | FAIL | **PASS** |
| 64x64 | 0.35 | 0.10811 | 0.00325 | 4.94% | 0.26% | 4.92% | 0.27% | 6.97% | 0.38% | PASS | **PASS** |
| 64x64 | 0.50 | 0.14028 | 0.00383 | 3.02% | 0.19% | 3.13% | 0.07% | 4.36% | 0.20% | PASS | **PASS** |
| 64x64 | 1.00 | 0.24738 | 0.00596 | 5.00% | 0.12% | 6.57% | 0.06% | 8.26% | 0.13% | FAIL | **PASS** |
| 128x128 | 0.02 | 0.05308 | 0.00265 | 36.40% | 3.04% | 65.97% | 1.95% | 75.34% | 3.62% | SUB_GATE | SUB_GATE |
| 128x128 | 0.05 | 0.05086 | 0.00279 | 25.86% | 1.33% | 23.92% | 1.06% | 35.23% | 1.71% | SUB_GATE | SUB_GATE |
| 128x128 | 0.10 | 0.05162 | 0.00289 | 10.58% | 1.26% | 14.30% | 0.45% | 17.78% | 1.34% | FAIL | **PASS** |
| 128x128 | 0.20 | 0.06177 | 0.00235 | 7.40% | 0.29% | 7.45% | 0.31% | 10.50% | 0.43% | FAIL | **PASS** |
| 128x128 | 0.35 | 0.07011 | 0.00289 | 5.35% | 0.29% | 4.34% | 0.14% | 6.89% | 0.32% | FAIL | **PASS** |
| 128x128 | 0.50 | 0.09138 | 0.00315 | 4.55% | 0.13% | 4.02% | 0.32% | 6.07% | 0.34% | PASS | **PASS** |
| 128x128 | 1.00 | 0.12111 | 0.00291 | 3.03% | 0.13% | 6.65% | 0.08% | 7.30% | 0.16% | FAIL | **PASS** |

---

## 4. Experiment 0B.2 Before vs. After (Kang `3000rpm` Rows, Plus `1000/2000rpm` Summary)

### Kang `3000rpm` Per-Condition Comparison

| Condition | Pairing | Sen 2X/1X (dB) | Before Cam 2X/1X (dB) | After Cam 2X/1X (dB) | Before Vel Cos (Raw / Excess) | After Vel Cos (Raw / Excess) | Before Vel r (Raw / Excess) | After Vel r (Raw / Excess) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3000rpm-Unb1 | Target_D_vs_Ch1 | -27.2 | -19.1 | -22.2 | 0.9416 / 0.9525 | **0.9981 / 0.9986** | 0.9592 / 0.9637 | **0.9987 / 0.9988** |
| 3000rpm-Unb1 | Target_C_vs_Ch4 | -29.1 | -5.7 | -17.3 | 0.5871 / 0.5978 | **0.9812 / 0.9884** | 0.4422 / 0.4580 | **0.9919 / 0.9944** |
| 3000rpm-Unb2 | Target_D_vs_Ch1 | -29.8 | -7.3 | -26.0 | **0.7279 / 0.7504** | 0.3695 / 0.3681 | **0.6911 / 0.7083** | 0.1381 / 0.1375 |
| 3000rpm-Unb2 | Target_C_vs_Ch4 | -25.3 | -7.2 | -14.1 | 0.4022 / 0.3866 | **0.8117 / 0.8134** | 0.0964 / 0.0887 | **0.7679 / 0.7689** |
| 3000rpm-Unb3 | Target_D_vs_Ch1 | -30.4 | -16.6 | -23.0 | 0.8215 / 0.8245 | **0.9934 / 0.9936** | 0.7853 / 0.7867 | **0.9948 / 0.9949** |
| 3000rpm-Unb3 | Target_C_vs_Ch4 | -29.3 | -4.1 | -23.6 | 0.3416 / 0.3134 | **0.9981 / 0.9987** | -0.0670 / -0.0945 | **0.9988 / 0.9990** |

### Kang `1000rpm` and `2000rpm` Summary
- `1000rpm`: mean Vel Cos (Raw) improved from `0.9120` (`Target_C-Unb1`: `0.7540`, `Target_C-Unb3`: `0.8411`) to **`0.9931`** (`min = 0.9841`, `max = 0.9995`), and mean `|Cam 2X/1X - Sen 2X/1X|` fell from `3.55 dB` to **`0.79 dB`**.
- `2000rpm`: mean Vel Cos (Raw) improved from `0.9810` (`Target_C-Unb3`: `0.9367`) to **`0.9996`** (`min = 0.9977`, `max = 1.0000`), and mean `|Cam 2X/1X - Sen 2X/1X|` fell from `14.42 dB` to **`8.19 dB`**.
- Remaining outlier: `3000rpm-Unb2 Target_D_vs_Ch1` shows strong displacement `2X/1X` improvement (`-7.3 -> -26.0 dB` vs sensor `-29.8 dB`), while velocity cosine (`0.3695`) is pulled down by $(2\pi f)^2$-amplified `3X`/`4X` camera noise in that blurry shifted frame (`3X/1X = -18.5 dB` disp).

---

## 5. Companion Signal-Quality Floor Finding (`phasesight/analysis.py`)

With `upsampled_zncc` reducing the broadband tracker noise floor by ~10x in PSD (`~0.030 px` -> `~0.008 px` RMS on compressed null video), 8-bit `mp4v` H.264 quantization interacting with aliased `100 Hz -> 20 Hz` lighting flicker in static/camera-only null clips produces `0.007–0.009 px` RMS residuals that can stand `10–17 dB` above the ultra-quiet ZNCC floor (`peak_to_median_db >= 10.0`). Adding a sub-pixel RMS floor `min_rms_px: float = 0.015` to `classify_signal_quality` prevents promoting codec quantization ripples to `"VALID"` while preserving >2x headroom below the smallest real vibration (`Kang 3000rpm-Unb1 Target_C` at `0.0318 px` RMS and Exp 0A `0.10 px` tones at `0.0707 px` RMS).
