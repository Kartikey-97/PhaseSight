# Experiment 0: Optical Honesty & Paired Sensor Audit

Pre-flight empirical diagnostic evaluating (A) `PhaseCorrelationTracker` sub-pixel pixel locking / spurious harmonics and (B) optical-vs-eddy-current order spectrum fidelity on the Kang 500 FPS rotor benchmark.

---

## Experiment 0A: Pixel-Locking & Spurious Harmonic Audit

- **Speckle Target:** `256x256` band-limited (`std=40.49`, `min=5.5`, `max=248.8`), exact Fourier shift `dx(t) = A * sin(2*pi*8.5*t)`, `fs = 60.0 Hz`, `N = 600` frames, `nperseg = 256`.
- **Pre-Registered Gate (`A >= 0.10 px`):** `amp_2x_pct < 5.0%` (`< -26 dB`) AND `amp_3x_pct < 5.0%`.
- **Gate Summary:** `17 / 30` configurations passed.

| Condition | ROI | Amp (px) | f1 Err (Hz) | RMSE (px) | 2X/1X (dB) | amp_2x (%) | 3X/1X (dB) | amp_3x (%) | THD (%) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| float32 noise-free | 64x64 | 0.02 | 0.0037 | 0.00398 | -62.2 | 0.08% | -91.9 | 0.00% | 0.08% | SUB_GATE (A<0.10) |
| float32 noise-free | 64x64 | 0.05 | 0.0037 | 0.00994 | -54.5 | 0.19% | -83.7 | 0.01% | 0.19% | SUB_GATE (A<0.10) |
| float32 noise-free | 64x64 | 0.10 | 0.0037 | 0.01983 | -49.5 | 0.34% | -69.5 | 0.03% | 0.34% | PASS |
| float32 noise-free | 64x64 | 0.20 | 0.0037 | 0.03931 | -44.4 | 0.61% | -61.6 | 0.08% | 0.61% | PASS |
| float32 noise-free | 64x64 | 0.35 | 0.0037 | 0.06761 | -39.6 | 1.04% | -54.1 | 0.20% | 1.06% | PASS |
| float32 noise-free | 64x64 | 0.50 | 0.0037 | 0.09462 | -40.5 | 0.95% | -47.4 | 0.43% | 1.04% | PASS |
| float32 noise-free | 64x64 | 1.00 | 0.0037 | 0.23617 | -30.6 | 2.95% | -31.2 | 2.75% | 4.03% | PASS |
| float32 noise-free | 128x128 | 0.02 | 0.0037 | 0.00578 | -63.9 | 0.06% | -98.6 | 0.00% | 0.06% | SUB_GATE (A<0.10) |
| float32 noise-free | 128x128 | 0.05 | 0.0037 | 0.01445 | -56.4 | 0.15% | -82.6 | 0.01% | 0.15% | SUB_GATE (A<0.10) |
| float32 noise-free | 128x128 | 0.10 | 0.0037 | 0.02892 | -52.3 | 0.24% | -72.2 | 0.02% | 0.24% | PASS |
| float32 noise-free | 128x128 | 0.20 | 0.0037 | 0.05801 | -52.0 | 0.25% | -69.9 | 0.03% | 0.25% | PASS |
| float32 noise-free | 128x128 | 0.35 | 0.0037 | 0.10086 | -45.9 | 0.51% | -57.9 | 0.13% | 0.52% | PASS |
| float32 noise-free | 128x128 | 0.50 | 0.0037 | 0.14254 | -39.8 | 1.02% | -53.0 | 0.23% | 1.04% | PASS |
| float32 noise-free | 128x128 | 1.00 | 0.0037 | 0.31191 | -45.4 | 0.54% | -35.4 | 1.70% | 1.78% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.02 | 0.5121 | 0.05801 | -1.8 | 81.42% | -4.1 | 62.60% | 102.70% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 64x64 | 0.05 | 8.4978 | 0.05331 | +4.5 | 167.04% | +3.0 | 141.05% | 218.63% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 64x64 | 0.10 | 0.0002 | 0.04368 | -18.8 | 11.47% | -10.1 | 31.14% | 33.19% | FAIL |
| uint8 quantized, noise-free | 64x64 | 0.20 | 0.0027 | 0.08643 | -19.7 | 10.39% | -16.6 | 14.73% | 18.03% | FAIL |
| uint8 quantized, noise-free | 64x64 | 0.35 | 0.0051 | 0.12462 | -34.1 | 1.97% | -29.8 | 3.24% | 3.79% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.50 | 0.0018 | 0.16043 | -30.9 | 2.86% | -33.0 | 2.25% | 3.64% | PASS |
| uint8 quantized, noise-free | 64x64 | 1.00 | 0.0029 | 0.31708 | -19.8 | 10.22% | -22.0 | 7.98% | 12.97% | FAIL |
| uint8 quantized, noise-free | 128x128 | 0.02 | 17.4519 | 0.02394 | -4.3 | 60.63% | -1.1 | 87.93% | 106.81% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 128x128 | 0.05 | 0.0116 | 0.02913 | -16.4 | 15.17% | -7.1 | 44.18% | 46.71% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 128x128 | 0.10 | 0.0079 | 0.03199 | -15.3 | 17.26% | -16.0 | 15.82% | 23.41% | FAIL |
| uint8 quantized, noise-free | 128x128 | 0.20 | 0.0045 | 0.04733 | -25.1 | 5.58% | -23.9 | 6.36% | 8.46% | FAIL |
| uint8 quantized, noise-free | 128x128 | 0.35 | 0.0046 | 0.06742 | -37.9 | 1.27% | -33.5 | 2.11% | 2.46% | PASS |
| uint8 quantized, noise-free | 128x128 | 0.50 | 0.0035 | 0.10930 | -32.9 | 2.28% | -30.5 | 2.97% | 3.75% | PASS |
| uint8 quantized, noise-free | 128x128 | 1.00 | 0.0055 | 0.16797 | -27.9 | 4.04% | -16.8 | 14.49% | 15.04% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.02 | 0.0633 | 0.08321 | -4.3 | 60.98% | -0.8 | 90.72% | 109.31% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.05 | 0.0250 | 0.08489 | -7.5 | 42.12% | -11.7 | 25.96% | 49.48% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.10 | 0.0126 | 0.10854 | -12.6 | 23.38% | -13.5 | 21.20% | 31.56% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.20 | 0.0048 | 0.09079 | -21.5 | 8.46% | -22.5 | 7.53% | 11.33% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.35 | 0.0018 | 0.10811 | -26.1 | 4.94% | -26.2 | 4.92% | 6.97% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.50 | 0.0028 | 0.14028 | -30.4 | 3.02% | -30.1 | 3.13% | 4.36% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 1.00 | 0.0031 | 0.24738 | -26.0 | 5.00% | -23.6 | 6.57% | 8.26% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.02 | 0.0378 | 0.05308 | -8.8 | 36.40% | -3.6 | 65.97% | 75.34% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.05 | 0.0028 | 0.05086 | -11.7 | 25.86% | -12.4 | 23.92% | 35.23% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.10 | 0.0124 | 0.05162 | -19.5 | 10.58% | -16.9 | 14.30% | 17.78% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.20 | 0.0057 | 0.06177 | -22.6 | 7.40% | -22.6 | 7.45% | 10.50% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.35 | 0.0038 | 0.07011 | -25.4 | 5.35% | -27.2 | 4.34% | 6.89% | FAIL |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.50 | 0.0043 | 0.09138 | -26.8 | 4.55% | -27.9 | 4.02% | 6.07% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 1.00 | 0.0060 | 0.12111 | -30.4 | 3.03% | -23.5 | 6.65% | 7.30% | FAIL |

---

## Experiment 0B.1: Velocity PSD Mathematical Equivalence Sanity Check

- **Signal:** `1X = 16.67 Hz`, `2X = 33.33 Hz (-10 dB disp)`, `3X = 50.00 Hz (-18 dB disp)`, `fs = 500 Hz`, `N = 2000`, `nperseg = 256`.

| Method | Refined 1X (Hz) | 2X/1X (dB) | 3X/1X (dB) |
|---|---:|---:|---:|
| `P_vv_cam = (2*pi*f)^2 * P_xx` | 16.804 | -3.948 | -8.469 |
| `P_vv_acc = P_aa / (2*pi*f)^2` | 16.517 | -3.949 | -8.571 |
| **Abs Difference** | — | **0.0007 dB** | **0.1026 dB** |

- **Sanity Check Verdict:** **PASS** (threshold `< 0.2 dB`).

---

## Experiment 0B.2: Kang 500 FPS Rotor Benchmark — Camera vs. Eddy-Current Sensor

- **Raw Video & Sensor Files Found on Disk:** `9/9` steady-state `.avi` files (`data/rotor_dataset/Raw videos/`), `9/9` steady-state `.csv` files (`data/rotor_dataset/Sensor data/`).
- **Cached Artifacts Inspected:** `reports/rotor_dataset_benchmark/dataset_inventory.json, reports/rotor_dataset_benchmark/sensor_reference_analysis.json, reports/rotor_dataset_benchmark/benchmark_results.json, tools/rotor_dataset_benchmark/phase2_sensor_analysis.py` and `6` cached `*_motion.csv` runs.
- **Unsaturated Pairing Policy:** `data/rotor_dataset/README.md` flags Ch #2 and Ch #3 as saturated at 2000 RPM, so both unsaturated channels (`Target_D <-> Ch#1` and `Target_C <-> Ch#4`) are audited across all 9 conditions (with template-matched ROI alignment compensating for `Unb2`'s ~85 px vertical camera shift).

| Condition | Pairing | Cam 1X (Hz) | Sen 1X (Hz) | Δf1 (Hz) | Cam 2X/1X (dB) | Sen 2X/1X (dB) | Cam 3X/1X (dB) | Sen 3X/1X (dB) | Vel Cos (Raw) | Vel r (Raw) | Vel Cos (Excess) | Vel r (Excess) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1000rpm-Unb1 | Target_D_vs_Ch1 | 16.44 | 16.65 | 0.213 | +2.4 | +2.8 | -10.8 | -29.0 | 0.9328 | 0.9258 | 0.9562 | 0.9415 |
| 1000rpm-Unb1 | Target_C_vs_Ch4 | 16.04 | 16.66 | 0.612 | +4.9 | +1.9 | -6.0 | -26.6 | 0.7540 | 0.6422 | 0.7960 | 0.7081 |
| 1000rpm-Unb2 | Target_D_vs_Ch1 | 16.57 | 16.65 | 0.080 | +6.1 | +3.5 | -6.4 | -30.4 | 0.9871 | 0.9864 | 0.9936 | 0.9937 |
| 1000rpm-Unb2 | Target_C_vs_Ch4 | 15.94 | 16.66 | 0.712 | +14.9 | +1.4 | +1.7 | -25.4 | 0.9660 | 0.9534 | 0.9834 | 0.9816 |
| 1000rpm-Unb3 | Target_D_vs_Ch1 | 16.69 | 16.65 | 0.036 | +3.5 | +2.6 | -9.5 | -28.9 | 0.9911 | 0.9922 | 0.9951 | 0.9936 |
| 1000rpm-Unb3 | Target_C_vs_Ch4 | 16.47 | 16.66 | 0.189 | +2.4 | +1.7 | -3.5 | -27.9 | 0.8411 | 0.7958 | 0.8762 | 0.8276 |
| 2000rpm-Unb1 | Target_D_vs_Ch1 | 33.34 | 33.34 | 0.008 | -24.9 | -30.4 | -17.6 | -47.3 | 0.9870 | 0.9894 | 0.9884 | 0.9899 |
| 2000rpm-Unb1 | Target_C_vs_Ch4 | 33.38 | 33.34 | 0.036 | -19.8 | -35.6 | -21.7 | -39.9 | 0.9954 | 0.9983 | 0.9976 | 0.9990 |
| 2000rpm-Unb2 | Target_D_vs_Ch1 | 33.34 | 33.35 | 0.004 | -22.3 | -34.8 | -27.6 | -42.2 | 0.9898 | 0.9914 | 0.9904 | 0.9917 |
| 2000rpm-Unb2 | Target_C_vs_Ch4 | 33.35 | 33.35 | 0.003 | -20.0 | -41.6 | -32.0 | -38.7 | 0.9992 | 0.9994 | 0.9994 | 0.9994 |
| 2000rpm-Unb3 | Target_D_vs_Ch1 | 33.33 | 33.35 | 0.011 | -23.9 | -29.8 | -16.4 | -46.7 | 0.9779 | 0.9808 | 0.9786 | 0.9811 |
| 2000rpm-Unb3 | Target_C_vs_Ch4 | 33.34 | 33.34 | 0.007 | -16.0 | -41.2 | -17.9 | -39.4 | 0.9367 | 0.9542 | 0.9388 | 0.9551 |
| 3000rpm-Unb1 | Target_D_vs_Ch1 | 50.08 | 49.98 | 0.102 | -19.1 | -27.2 | -15.7 | -56.5 | 0.9416 | 0.9592 | 0.9525 | 0.9637 |
| 3000rpm-Unb1 | Target_C_vs_Ch4 | 50.04 | 49.98 | 0.063 | -5.7 | -29.1 | -12.4 | -35.9 | 0.5871 | 0.4422 | 0.5978 | 0.4580 |
| 3000rpm-Unb2 | Target_D_vs_Ch1 | 49.91 | 49.98 | 0.068 | -7.3 | -29.8 | -12.1 | -39.8 | 0.7279 | 0.6911 | 0.7504 | 0.7083 |
| 3000rpm-Unb2 | Target_C_vs_Ch4 | 49.91 | 49.98 | 0.072 | -7.2 | -25.3 | -17.0 | -24.4 | 0.4022 | 0.0964 | 0.3866 | 0.0887 |
| 3000rpm-Unb3 | Target_D_vs_Ch1 | 49.96 | 49.98 | 0.013 | -16.6 | -30.4 | -22.4 | -57.6 | 0.8215 | 0.7853 | 0.8245 | 0.7867 |
| 3000rpm-Unb3 | Target_C_vs_Ch4 | 49.90 | 49.98 | 0.077 | -4.1 | -29.3 | -11.0 | -37.3 | 0.3416 | -0.0670 | 0.3134 | -0.0945 |

### Progressive Severity Delta: `Unb3` relative to `Unb1` (Noise-Floor-Clamped ΔOrder dB)

| RPM | Pairing | Δ1X Cam (dB) | Δ1X Sen (dB) | Δ2X Cam (dB) | Δ2X Sen (dB) | Δ3X Cam (dB) | Δ3X Sen (dB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1000 | Target_D_vs_Ch1 | +3.15 | +0.35 | +4.24 | +0.15 | +4.44 | +0.44 |
| 1000 | Target_C_vs_Ch4 | +8.27 | +0.34 | +5.76 | +0.12 | +10.73 | -0.99 |
| 2000 | Target_D_vs_Ch1 | +0.34 | +1.95 | +1.27 | +2.56 | +1.57 | +2.53 |
| 2000 | Target_C_vs_Ch4 | +6.26 | +1.71 | +9.99 | -3.85 | +10.02 | +2.27 |
| 3000 | Target_D_vs_Ch1 | +4.15 | +3.23 | +6.58 | +0.06 | -2.55 | +0.36 |
| 3000 | Target_C_vs_Ch4 | -3.07 | +1.00 | -1.41 | +0.78 | -1.62 | -0.36 |
