# Experiment 0: Optical Honesty & Paired Sensor Audit

Pre-flight empirical diagnostic evaluating (A) `PhaseCorrelationTracker` sub-pixel pixel locking / spurious harmonics and (B) optical-vs-eddy-current order spectrum fidelity on the Kang 500 FPS rotor benchmark.

---

## Experiment 0A: Pixel-Locking & Spurious Harmonic Audit

- **Speckle Target:** `256x256` band-limited (`std=40.49`, `min=5.5`, `max=248.8`), exact Fourier shift `dx(t) = A * sin(2*pi*8.5*t)`, `fs = 60.0 Hz`, `N = 600` frames, `nperseg = 256`.
- **Pre-Registered Gate (`A >= 0.10 px`):** `amp_2x_pct < 5.0%` (`< -26 dB`) AND `amp_3x_pct < 5.0%`.
- **Gate Summary:** `30 / 30` configurations passed.

| Condition | ROI | Amp (px) | f1 Err (Hz) | RMSE (px) | 2X/1X (dB) | amp_2x (%) | 3X/1X (dB) | amp_3x (%) | THD (%) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| float32 noise-free | 64x64 | 0.02 | 0.0037 | 0.00264 | -30.4 | 3.02% | -33.9 | 2.02% | 3.63% | SUB_GATE (A<0.10) |
| float32 noise-free | 64x64 | 0.05 | 0.0037 | 0.00277 | -40.8 | 0.91% | -42.7 | 0.73% | 1.17% | SUB_GATE (A<0.10) |
| float32 noise-free | 64x64 | 0.10 | 0.0037 | 0.00288 | -37.0 | 1.41% | -50.2 | 0.31% | 1.45% | PASS |
| float32 noise-free | 64x64 | 0.20 | 0.0037 | 0.00244 | -49.5 | 0.34% | -56.3 | 0.15% | 0.37% | PASS |
| float32 noise-free | 64x64 | 0.35 | 0.0037 | 0.00319 | -53.8 | 0.21% | -51.0 | 0.28% | 0.35% | PASS |
| float32 noise-free | 64x64 | 0.50 | 0.0037 | 0.00375 | -55.4 | 0.17% | -70.3 | 0.03% | 0.17% | PASS |
| float32 noise-free | 64x64 | 1.00 | 0.0037 | 0.00587 | -61.6 | 0.08% | -68.2 | 0.04% | 0.09% | PASS |
| float32 noise-free | 128x128 | 0.02 | 0.0037 | 0.00264 | -30.4 | 3.02% | -33.9 | 2.02% | 3.63% | SUB_GATE (A<0.10) |
| float32 noise-free | 128x128 | 0.05 | 0.0037 | 0.00277 | -40.8 | 0.91% | -42.7 | 0.73% | 1.17% | SUB_GATE (A<0.10) |
| float32 noise-free | 128x128 | 0.10 | 0.0036 | 0.00287 | -37.7 | 1.30% | -49.2 | 0.35% | 1.34% | PASS |
| float32 noise-free | 128x128 | 0.20 | 0.0037 | 0.00229 | -51.8 | 0.26% | -51.4 | 0.27% | 0.37% | PASS |
| float32 noise-free | 128x128 | 0.35 | 0.0037 | 0.00279 | -50.8 | 0.29% | -54.8 | 0.18% | 0.34% | PASS |
| float32 noise-free | 128x128 | 0.50 | 0.0037 | 0.00319 | -60.6 | 0.09% | -51.7 | 0.26% | 0.28% | PASS |
| float32 noise-free | 128x128 | 1.00 | 0.0037 | 0.00295 | -57.3 | 0.14% | -62.4 | 0.08% | 0.16% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.02 | 0.0042 | 0.00266 | -28.2 | 3.87% | -30.3 | 3.05% | 4.93% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 64x64 | 0.05 | 0.0039 | 0.00284 | -35.8 | 1.63% | -37.9 | 1.28% | 2.07% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 64x64 | 0.10 | 0.0036 | 0.00291 | -39.1 | 1.11% | -42.8 | 0.72% | 1.32% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.20 | 0.0038 | 0.00254 | -50.6 | 0.30% | -47.5 | 0.42% | 0.51% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.35 | 0.0036 | 0.00317 | -52.6 | 0.23% | -54.0 | 0.20% | 0.31% | PASS |
| uint8 quantized, noise-free | 64x64 | 0.50 | 0.0037 | 0.00383 | -53.2 | 0.22% | -60.3 | 0.10% | 0.24% | PASS |
| uint8 quantized, noise-free | 64x64 | 1.00 | 0.0037 | 0.00587 | -59.7 | 0.10% | -60.2 | 0.10% | 0.14% | PASS |
| uint8 quantized, noise-free | 128x128 | 0.02 | 0.0042 | 0.00266 | -28.2 | 3.87% | -30.3 | 3.05% | 4.93% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 128x128 | 0.05 | 0.0041 | 0.00280 | -35.0 | 1.78% | -38.9 | 1.13% | 2.11% | SUB_GATE (A<0.10) |
| uint8 quantized, noise-free | 128x128 | 0.10 | 0.0039 | 0.00289 | -38.5 | 1.19% | -42.9 | 0.72% | 1.39% | PASS |
| uint8 quantized, noise-free | 128x128 | 0.20 | 0.0038 | 0.00232 | -51.1 | 0.28% | -47.8 | 0.41% | 0.49% | PASS |
| uint8 quantized, noise-free | 128x128 | 0.35 | 0.0036 | 0.00282 | -50.1 | 0.31% | -55.0 | 0.18% | 0.36% | PASS |
| uint8 quantized, noise-free | 128x128 | 0.50 | 0.0037 | 0.00313 | -56.5 | 0.15% | -49.7 | 0.33% | 0.36% | PASS |
| uint8 quantized, noise-free | 128x128 | 1.00 | 0.0037 | 0.00295 | -57.3 | 0.14% | -62.4 | 0.08% | 0.16% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.02 | 0.0034 | 0.00276 | -27.4 | 4.24% | -28.0 | 4.00% | 5.83% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.05 | 0.0042 | 0.00295 | -38.8 | 1.15% | -37.9 | 1.28% | 1.71% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.10 | 0.0033 | 0.00299 | -38.6 | 1.18% | -44.0 | 0.63% | 1.34% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.20 | 0.0038 | 0.00267 | -49.6 | 0.33% | -48.1 | 0.39% | 0.51% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.35 | 0.0036 | 0.00325 | -51.6 | 0.26% | -51.5 | 0.27% | 0.38% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 0.50 | 0.0037 | 0.00383 | -54.5 | 0.19% | -62.7 | 0.07% | 0.20% | PASS |
| uint8 quantized + noise (sigma=0.5) | 64x64 | 1.00 | 0.0037 | 0.00596 | -58.3 | 0.12% | -64.9 | 0.06% | 0.13% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.02 | 0.0037 | 0.00265 | -30.3 | 3.04% | -34.2 | 1.95% | 3.62% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.05 | 0.0033 | 0.00279 | -37.5 | 1.33% | -39.5 | 1.06% | 1.71% | SUB_GATE (A<0.10) |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.10 | 0.0037 | 0.00289 | -38.0 | 1.26% | -46.9 | 0.45% | 1.34% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.20 | 0.0037 | 0.00235 | -50.6 | 0.29% | -50.2 | 0.31% | 0.43% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.35 | 0.0038 | 0.00289 | -50.8 | 0.29% | -57.4 | 0.14% | 0.32% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 0.50 | 0.0037 | 0.00315 | -57.6 | 0.13% | -50.0 | 0.32% | 0.34% | PASS |
| uint8 quantized + noise (sigma=0.5) | 128x128 | 1.00 | 0.0037 | 0.00291 | -57.4 | 0.13% | -61.7 | 0.08% | 0.16% | PASS |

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
| 1000rpm-Unb1 | Target_D_vs_Ch1 | 16.58 | 16.65 | 0.070 | +4.7 | +2.8 | -14.7 | -29.0 | 0.9910 | 0.9896 | 0.9923 | 0.9900 |
| 1000rpm-Unb1 | Target_C_vs_Ch4 | 16.61 | 16.66 | 0.050 | +1.3 | +1.9 | -22.6 | -26.6 | 0.9995 | 0.9997 | 1.0000 | 1.0000 |
| 1000rpm-Unb2 | Target_D_vs_Ch1 | 16.62 | 16.65 | 0.030 | +3.8 | +3.5 | -14.0 | -30.4 | 0.9841 | 0.9843 | 0.9861 | 0.9852 |
| 1000rpm-Unb2 | Target_C_vs_Ch4 | 16.64 | 16.66 | 0.013 | +0.4 | +1.4 | -16.0 | -25.4 | 0.9896 | 0.9931 | 0.9924 | 0.9944 |
| 1000rpm-Unb3 | Target_D_vs_Ch1 | 16.65 | 16.65 | 0.007 | +2.8 | +2.6 | -23.6 | -28.9 | 0.9959 | 0.9957 | 0.9967 | 0.9961 |
| 1000rpm-Unb3 | Target_C_vs_Ch4 | 16.65 | 16.66 | 0.005 | +0.9 | +1.7 | -16.3 | -27.9 | 0.9986 | 0.9993 | 0.9997 | 0.9998 |
| 2000rpm-Unb1 | Target_D_vs_Ch1 | 33.34 | 33.34 | 0.002 | -25.1 | -30.4 | -26.5 | -47.3 | 0.9998 | 0.9998 | 0.9998 | 0.9998 |
| 2000rpm-Unb1 | Target_C_vs_Ch4 | 33.34 | 33.34 | 0.003 | -27.8 | -35.6 | -32.7 | -39.9 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2000rpm-Unb2 | Target_D_vs_Ch1 | 33.34 | 33.35 | 0.002 | -31.1 | -34.8 | -31.6 | -42.2 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2000rpm-Unb2 | Target_C_vs_Ch4 | 33.34 | 33.35 | 0.003 | -31.5 | -41.6 | -33.8 | -38.7 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2000rpm-Unb3 | Target_D_vs_Ch1 | 33.34 | 33.35 | 0.002 | -39.5 | -29.8 | -21.3 | -46.7 | 0.9977 | 0.9978 | 0.9977 | 0.9978 |
| 2000rpm-Unb3 | Target_C_vs_Ch4 | 33.34 | 33.34 | 0.001 | -28.8 | -41.2 | -41.0 | -39.4 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 3000rpm-Unb1 | Target_D_vs_Ch1 | 49.99 | 49.98 | 0.017 | -22.2 | -27.2 | -30.5 | -56.5 | 0.9981 | 0.9987 | 0.9986 | 0.9988 |
| 3000rpm-Unb1 | Target_C_vs_Ch4 | 49.99 | 49.98 | 0.017 | -17.3 | -29.1 | -18.3 | -35.9 | 0.9812 | 0.9919 | 0.9884 | 0.9944 |
| 3000rpm-Unb2 | Target_D_vs_Ch1 | 49.95 | 49.98 | 0.026 | -26.0 | -29.8 | -18.5 | -39.8 | 0.3695 | 0.1381 | 0.3681 | 0.1375 |
| 3000rpm-Unb2 | Target_C_vs_Ch4 | 49.95 | 49.98 | 0.026 | -14.1 | -25.3 | -19.5 | -24.4 | 0.8117 | 0.7679 | 0.8134 | 0.7689 |
| 3000rpm-Unb3 | Target_D_vs_Ch1 | 49.97 | 49.98 | 0.006 | -23.0 | -30.4 | -26.2 | -57.6 | 0.9934 | 0.9948 | 0.9936 | 0.9949 |
| 3000rpm-Unb3 | Target_C_vs_Ch4 | 49.96 | 49.98 | 0.014 | -23.6 | -29.3 | -27.4 | -37.3 | 0.9981 | 0.9988 | 0.9987 | 0.9990 |

### Progressive Severity Delta: `Unb3` relative to `Unb1` (Noise-Floor-Clamped ΔOrder dB)

| RPM | Pairing | Δ1X Cam (dB) | Δ1X Sen (dB) | Δ2X Cam (dB) | Δ2X Sen (dB) | Δ3X Cam (dB) | Δ3X Sen (dB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1000 | Target_D_vs_Ch1 | +4.96 | +0.35 | +3.09 | +0.15 | -3.98 | +0.44 |
| 1000 | Target_C_vs_Ch4 | +0.53 | +0.34 | +0.14 | +0.12 | +6.79 | -0.99 |
| 2000 | Target_D_vs_Ch1 | +2.27 | +1.95 | -12.19 | +2.56 | +7.54 | +2.53 |
| 2000 | Target_C_vs_Ch4 | +2.12 | +1.71 | +1.17 | -3.85 | -6.14 | +2.27 |
| 3000 | Target_D_vs_Ch1 | +5.89 | +3.23 | +4.99 | +0.06 | +6.99 | +0.36 |
| 3000 | Target_C_vs_Ch4 | +4.22 | +1.00 | -2.06 | +0.78 | -4.30 | -0.36 |
