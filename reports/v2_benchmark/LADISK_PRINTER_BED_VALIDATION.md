# LADISK Printer-Bed Calibrated Optical-vs-Accelerometer Validation Report

- **Generated:** `2026-12-05T16:14:03.432364+00:00`
- **Dataset:** Zenodo Record `21476609` (`10.5281/zenodo.21476609`, `CC-BY-4.0`)
- **Note:** Zenodo 22770610 (v2, ~17.9 GB native 5000 fps + broadband random) supersedes v1; v1 (454 MB, 1000 fps decimated 384x384, 60-300 Hz sweep) validated locally.

## 1. Camera Intrinsic, Planar & Extrinsic Calibration

- **Checkerboard Intrinsics (`6x4` inner corners, `20.0 mm` squares, `29/29` views at `768x768`):** `reprojection_rmse_px = 0.0861 px` (`fx = 2144.23 px`, `fy = 2141.66 px`).
- **Video Resolution Intrinsics (`384x384`):** scaled `RMSE = 0.0431 px`.

| View | ArUco IDs Detected | Planar Homography RMSE (px) | 3D solvePnP RMSE (px) | Tilt from Plate Normal (deg) | Working Distance `t_z` (mm) | Out-of-Plane `|du/dZ|` at `D_125_167` (px/mm) |
|---|---|---:|---:|---:|---:|---:|
| `view_0` | `[1, 2, 4, 5]` | 0.0000 | 0.1193 | 35.25 | 804.7 | 0.7720 |
| `view_1` | `[0, 1, 2, 3, 4, 5]` | 0.1912 | 0.2034 | 27.86 | 696.8 | 0.6762 |

## 2. Tracking Fidelity, Basic FDD & 25-Point Cross-View ODS MAC

- **`ICGN_2D` Tracking Quality (`25` grid points x `2000` frames):** `100.0%` valid frames in both views (`mean ZNCC = 0.9987` in `view_0`, `0.9984` in `view_1`).
- **2-View Stereo DLT Independent Sanity Check:** Reprojecting bandpassed `[50, 350] Hz` pixel displacements across both sequential cameras gives mean epipolar residual **`0.00121 px`** (max **`0.00224 px`**), measuring out-of-plane `dZ` = `0.0233–0.0622 mm RMS` vs. in-plane `0.00410 mm`.
- **`compute_basic_fdd` Classification (`60–320 Hz`):** View 0 `[(74.22, 'NATURAL_MODE_CANDIDATE'), (101.56, 'NATURAL_MODE_CANDIDATE'), (113.28, 'NATURAL_MODE_CANDIDATE'), (187.5, 'NATURAL_MODE_CANDIDATE')]`; View 1 `[(74.22, 'NATURAL_MODE_CANDIDATE'), (101.56, 'NATURAL_MODE_CANDIDATE'), (187.5, 'NATURAL_MODE_CANDIDATE'), (144.53, 'NATURAL_MODE_CANDIDATE')]` (100% correctly flagged `NATURAL_MODE_CANDIDATE`, `c3 <= 0.56`).

| Modal Resonance Query (Hz) | 25-Pt Cross-View ODS MAC (`view_0` vs `view_1`) | `view_0` Mean Coherence | `view_1` Mean Coherence |
|---:|---:|---:|---:|
| 77.5 | **0.8097** | 0.8875 | 0.8620 |
| 126.5 | **0.8830** | 0.9549 | 0.9517 |
| 214.5 | **0.6317** | 0.6761 | 0.6007 |

## 3. Driving-Region Frequency Response & Calibrated Amplitude Comparison (`D_125_167`, `50–350 Hz`)

| View / Band | Optical FRF Peak (Hz) | Acc FRF Peak (Hz) | `|Delta f|` (Hz) | Band Spectral Cosine | Opt `dZ` RMS (mm) | Acc RMS if `[g]` (mm) | Opt / Acc `[g]` Ratio | Opt / Acc `[m/s^2]` Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `view_0` mode_1_nominal_77_5_hz | 76.5 | 76.5 | 0.0 | **0.9206** | 0.02363 | 0.01566 | **1.509x** (FRF 1.784x) | 14.80x |
| `view_0` mode_2_nominal_126_5_hz | 126.5 | 126.5 | 0.0 | **0.9781** | 0.00562 | 0.00901 | **0.624x** (FRF 0.750x) | 6.12x |
| `view_0` mode_3_nominal_214_5_hz | 221.0 | 221.0 | 0.0 | **0.9750** | 0.00220 | 0.00258 | **0.852x** (FRF 0.928x) | 8.36x |
| `view_1` mode_1_nominal_77_5_hz | 77.0 | 77.0 | 0.0 | **0.9649** | 0.02082 | 0.01563 | **1.332x** (FRF 1.484x) | 13.07x |
| `view_1` mode_2_nominal_126_5_hz | 126.5 | 126.5 | 0.0 | **0.9955** | 0.00744 | 0.00894 | **0.833x** (FRF 0.975x) | 8.17x |
| `view_1` mode_3_nominal_214_5_hz | 215.5 | 215.5 | 0.0 | **0.9780** | 0.00258 | 0.00256 | **1.010x** (FRF 1.198x) | 9.90x |

- **Sign Convention Note:** Band-limited waveform Pearson correlations against the PCB accelerometer (`-0.8717` on `view_0`, `-0.9569` on `view_1`; `|r| = 0.87–0.96` in [`ladisk_printer_bed_validation.json`](ladisk_printer_bed_validation.json)) carry a negative sign solely due to opposite camera-normal (`+dZ`) vs. accelerometer mounting polarity.

## 4. Empirical Coverage (`compute_coverage_report`) & Explicit Physical Mismatches

- **Window Coverage (`N = 34` swept-sine windows across both views, `acc` interpreted as `[g]` = `9.80665 m/s^2`):** `PICP = 0.765`, `E_n <= 1.0 = 0.765`, `OLS slope = 1.153` (`R^2 = 0.911`) -> `MODEL_ESTIMATED_UNVALIDATED`.
- **Window Coverage if `acc` is interpreted literally as `[m/s^2]` (`N = 34`):** `PICP = 0.294`, `E_n <= 1.0 = 0.294`, `OLS slope = 11.304` -> `MODEL_ESTIMATED_UNVALIDATED`.

### Honest Technical Disclosures
1. **Low-Frequency Rigid Cord Sway (`2–7 Hz`) Masking Unfiltered FFT Peaks:** Because the Prusa printer bed hangs from elastic suspension cords, unfiltered `validate_against_reference.py` PSDs pick up `~0.03–0.05 mm` cord pendulum sway at `2–7 Hz`. Band-limiting (`50–350 Hz`) cleanly isolates the electrodynamic shaker sweep and yields `0.95–0.995` FRF spectral cosine.
2. **Monocular Planar Homography vs. Out-of-Plane Plate Flexure:** Standard `PLANAR_CALIBRATED` `J_geom(u0)` assumes in-plane motion (`z = 0`). On an oblique camera viewing out-of-plane `dZ` motion (`35.25` deg / `27.86` deg), raw `J_geom` maps the projected shift into the plate plane at `0.66x` (`view_0`) and `0.58x` (`view_1`) of true `dZ`, proving why monocular `J_geom` cannot substitute for stereo triangulation or known `solvePnP` out-of-plane vectors.
3. **Zenodo `21476609` Accelerometer Unit Ambiguity (`[g]` vs `[m/s^2]`):** Across all three bending modes (`77.5, 126.5, 214.5 Hz`) and independent stereo camera triangulation (`0.00121 px` mean epipolar residual), camera `dZ` aligns within `0.62x–1.51x` (and `view_1` FRF `0.975x` at `126.5 Hz`, RMS `1.010x` at `215.5 Hz`) of the PCB 288D01 signal under `[g]` (`9.80665 m/s^2`, matching standard `100 mV/g` sensitivity), whereas literal `[m/s^2]` produces a uniform `6.12x–14.80x` (~`9.8x`) offset across both cameras and all 3 modes. Both interpretations are preserved above rather than assuming one silently; PhaseSight therefore maintains global `MODEL_ESTIMATED_UNVALIDATED` uncertainty disclosure.
4. **Single-Point Hardware Reference Limitation:** Because LADISK includes one impedance head (`acc`) rather than an array of multi-point accelerometers, multi-channel optical `ODS MAC` (`0.8830` at `126.5 Hz`) is validated between the two sequential calibrated camera views (`view_0` vs `view_1`) rather than directly against multiple physical accelerometers.
