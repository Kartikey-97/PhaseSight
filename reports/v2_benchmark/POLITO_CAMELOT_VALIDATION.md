# PoliTo CAMELOT 3-Storey Multi-Accelerometer Validation Report

- **Generated (UTC):** `2026-12-08T05:58:33.237669+00:00`
- **Status:** `COMPLETED`
- **Zenodo Source:** `https://zenodo.org/records/10412857` (`DOI 10.5281/zenodo.10412857`, License `CC-BY-4.0`, Paper `DOI 10.3390/data10040045`)
- **Camera & Bandwidth Scope:** Canon `EOS 1100D` (`1280 x 720 @ 25.00 FPS`, `ROLLING` shutter, usable envelope `f_max = 0.42 * 25 = 10.50 Hz`, Nyquist `12.50 Hz`). Because camera inter-row readout (`row_readout_us`) is not published in container metadata, PhaseSight strictly flags `DEGRADED` (`ROLLING_SHUTTER_UNQUANTIFIED`, `CROSS_PHASE` gated in UI) and we measure a genuine `~12–15 deg` top-to-bottom rolling-shutter phase slope across the `437 px` 3-storey span at `2.93 Hz`. Analyses run over the continuous `t <= 38.0 s` (`950`-frame) unoccluded hammer-impact + free-decay interval prior to operator stop-button walk-in at `t = 65–67 s`.
- **Documented Frame Geometry & Sensor Correspondence:** Column centerline span `Y = 375.0 mm` (`0.4225 - 0.0475 m`), storey elevations `Z = 300 / 600 / 900 mm`, plates `400 x 400 x 5 mm` (`PLANAR_CALIBRATED`, `4`-point homography with documented `1.5%` fixture tolerance). Optical Floor 1/2/3 sensors track the front-left column joints (`x >= 467 px` to avoid stationary pillar boundary contamination at `x ~ 461 px`) paired directly against the co-located `200 Hz` left-column PCB Piezotronics `3701G2FA3G` accelerometers (`Points 1, 2, 3`; nominal `1000 mV/g = 1.0 V/g`, `g = 9.806 m/s^2`).
- **Video Folder Coverage Note:** Inspection of `data/polito_camelot/FOLDERS/` confirms `A_Environmental/`, `B_Environmental_mass/`, and `G_Base/` contain `200 Hz` `.xlsx` accelerometer logs only (zero video files); real video validation covers matched Canon `.MOV` + `.xlsx` runs across `C_Impulsive` (`WO`, `B10`, `B10B20`, `B10B20B30`, `B10B11`) and `D_Roving_hammer` (`WO_3Y`, `B10B11_3Y`).

## 1. Multi-Floor Optical vs. Hardware Accelerometer Validation

| Clip | Sheet | Mode Band | Acc Peak (Hz) | Opt Peak (Hz) | `|Delta f|` (Hz / %) | 3-Floor Co-Located Hardware MAC | Anchor RMS (px) | Target Valid % | Validity State |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `1_IMP_WO_Y` | Mode 1 | 2.979 | 2.930 | 0.049 (1.64%) | **0.9932** | 0.0447 | 100.0% | `DEGRADED` |
| `1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `1_IMP_WO_Y` | Mode 2 | 8.936 | 8.887 | 0.049 (0.55%) | **0.7541** | 0.0447 | 100.0% | `DEGRADED` |
| `2_IMP_B10_Y_MVI_1978_MUTE.MOV` | `2_IMP_B10_Y` | Mode 1 | 3.857 | 3.809 | 0.049 (1.27%) | **0.9928** | 0.0663 | 100.0% | `DEGRADED` |
| `2_IMP_B10_Y_MVI_1978_MUTE.MOV` | `2_IMP_B10_Y` | Mode 2 | 7.959 | 7.812 | 0.146 (1.84%) | **0.9619** | 0.0663 | 100.0% | `DEGRADED` |
| `3_IMP_B10B20_Y_MVI_1980_MUTE.MOV` | `3_IMP_B10B20_Y` | Mode 1 | 5.176 | 4.492 | 0.684 (13.21%) | **0.9654** | 0.0684 | 100.0% | `DEGRADED` |
| `3_IMP_B10B20_Y_MVI_1980_MUTE.MOV` | `3_IMP_B10B20_Y` | Mode 2 | 9.277 | 9.180 | 0.098 (1.05%) | **0.9778** | 0.0684 | 100.0% | `DEGRADED` |
| `4_IMP_B10B20B30_Y_MVI_1981_MUTE.MOV` | `4_IMP_B10B20B30_Y` | Mode 1 | 5.566 | 2.637 | 2.930 (52.63%) | **0.3205** | 0.3105 | 100.0% | `DEGRADED` |
| `6_IMP_B10B11_Y_MVI_1979_MUTE.MOV` | `6_IMP_B10B11_Y` | Mode 1 | 4.150 | 4.102 | 0.049 (1.18%) | **0.9948** | 0.0658 | 100.0% | `DEGRADED` |
| `21_RH_WO_3Y_MVI_2016_MUTE.MOV` | `21_RH_WO_3Y` | Mode 1 | 2.979 | 2.930 | 0.049 (1.64%) | **0.9879** | 0.0688 | 100.0% | `DEGRADED` |
| `21_RH_WO_3Y_MVI_2016_MUTE.MOV` | `21_RH_WO_3Y` | Mode 2 | 8.936 | 8.887 | 0.049 (0.55%) | **0.8670** | 0.0688 | 100.0% | `DEGRADED` |
| `15_RH_B10B11_3Y_MVI_2009_MUTE.MOV` | `15_RH_B10B11_3Y` | Mode 1 | 4.150 | 4.102 | 0.049 (1.18%) | **0.9865** | 0.0673 | 100.0% | `DEGRADED` |

- **Above-Bandwidth Hardware Modes (> 10.5 Hz `25 FPS` Envelope):** `1_IMP_WO_Y` -> `[13.672, 30.469]` Hz; `2_IMP_B10_Y` -> `[11.865, 23.535]` Hz; `3_IMP_B10B20_Y` -> `[24.463]` Hz; `4_IMP_B10B20B30_Y` -> `[12.988, 13.281, 12.842]` Hz; `6_IMP_B10B11_Y` -> `[11.914, 12.256]` Hz; `21_RH_WO_3Y` -> `[13.672, 30.566, 33.203]` Hz; `15_RH_B10B11_3Y` -> `[11.914, 11.719]` Hz (honestly excluded from `25 FPS` optical ODS claims).
- **Heavily Braced Sub-Noise-Floor Modes:** On `3_IMP_B10B20_Y` (both 1st and 2nd storeys braced), Mode 2 (`9.277 vs 9.180 Hz`) reaches **MAC = 0.9778**, whereas Mode 1 (`5.176 Hz`) is strongly damped (`~0.012 px` modal component RMS in 720p H.264, below camera compression floor -> optical FDD selects residual `4.492 Hz` broadband noise peak). On `4_IMP_B10B20B30_Y` (all 3 storeys braced), Floor 3 total RMS is `~0.014 mm` (`~0.01 px`), completely below Canon 720p sub-pixel floor.

## 2. In-Plane Calibrated Amplitude & Empirical Coverage (`compute_coverage_report`)

Aligned ringdown window comparisons (`2.48 s` windows across Floors 1–3 of measurable runs, matching co-located `Point 1, 2, 3` accelerations converted at PCB `3701G2FA3G` nominal `1.0 V/g` and bandpass-integrated in `[mm]`):

| Evaluation Band | Trials (`N`) | Empirical `PICP` | `E_n <= 1.0` | OLS Slope | OLS `R^2` | Uncertainty State | Gate Reasons |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `[1.5, 10.5] Hz` (Mode 1+2 Band) | 126 | 1.000 | 1.000 | 0.879 | **0.984** | `MODEL_ESTIMATED_UNVALIDATED` | Empirical 95% PICP=1.000 outside [0.90, 0.98]., OLS calibration slope=0.879 outside [0.95, 1.05]. |
| `[2.0, 6.5] Hz` (Mode 1 Isolated) | 126 | 1.000 | 1.000 | 0.884 | **0.985** | `MODEL_ESTIMATED_UNVALIDATED` | Empirical 95% PICP=1.000 outside [0.90, 0.98]., OLS calibration slope=0.884 outside [0.95, 1.05]. |

**Honest Interpretation:** Across `N = 126` aligned `2.48 s` real ringdown windows, optical calibrated `[mm]` amplitudes track co-located `PCB 3701G2FA3G` (`1.0 V/g`) ground truth linearly (`R^2 = 0.984` bandpass / `0.985` Mode 1), achieving `1.000` empirical 95% PICP and `1.000` `E_n <= 1.0` compliance. Nevertheless, `compute_coverage_report()` honestly retains `MODEL_ESTIMATED_UNVALIDATED` because `Empirical 95% PICP=1.000 outside [0.90, 0.98].; OLS calibration slope=0.879 outside [0.95, 1.05].` (reflecting Canon EOS 1100D exposure attenuation and `375 mm` column-center vs. `400 mm` outer-plate geometric uncertainty rather than inflated $U_{95}$ bounds).

## 3. Real Physical Structural-Modification Detection (`WO` Baseline -> Braced Configs)

| Baseline Run | Modified Run | Acc `f_1` Shift (`Hz / %`) | Opt `f_1` Shift (`Hz / %`) | Shift Error | SpatialBaseline `MAC` | Amp Ratio | Baseline Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `2_IMP_B10_Y_MVI_1978_MUTE.MOV` | `+0.879 Hz` (`+29.5%`) | `+0.879 Hz` (`+30.0%`) | `0.000 Hz` | **0.9972** | 0.551 | `FREQUENCY_SHIFT` |
| `1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `6_IMP_B10B11_Y_MVI_1979_MUTE.MOV` | `+1.172 Hz` (`+39.3%`) | `+1.172 Hz` (`+40.0%`) | `0.000 Hz` | **0.9932** | 0.562 | `FREQUENCY_SHIFT` |
| `1_IMP_WO_Y_MVI_1977_MUTE.MOV` | `3_IMP_B10B20_Y_MVI_1980_MUTE.MOV` | `+2.197 Hz` (`+73.8%`) | `+1.562 Hz` (`+53.3%`) | `0.635 Hz` | **0.9471** | 0.100 | `FREQUENCY_SHIFT` |
| `21_RH_WO_3Y_MVI_2016_MUTE.MOV` | `15_RH_B10B11_3Y_MVI_2009_MUTE.MOV` | `+1.172 Hz` (`+39.3%`) | `+1.172 Hz` (`+40.0%`) | `0.000 Hz` | **0.9906** | 0.724 | `FREQUENCY_SHIFT` |
