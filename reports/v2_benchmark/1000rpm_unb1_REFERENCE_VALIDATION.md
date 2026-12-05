# PhaseSight V2 External Reference Validation Report

- **Generated:** `2026-12-05T15:38:01.297920+00:00`
- **Video:** `data/rotor_dataset/Raw videos/1000rpm-Unb1.avi` (`500` frames @ `500.00 Hz`)
- **Reference CSV:** `data/rotor_dataset/Sensor data/1000rpm-Unb1.csv` (displacement, `1000.00 Hz`)
- **Metrology Status:** `DEGRADED` · Calibration: `PIXEL_ONLY` · Uncertainty: `MODEL_ESTIMATED_UNVALIDATED`
- **Cross-Correlation Alignment:** `dt = -0.0340 s` (`|r| = 0.675`)

## Per-Channel Comparison

| Optical Sensor | Ref Channel | Opt Freq (Hz) | Ref Freq (Hz) | Freq Err (%) | Opt RMS | Ref RMS (mm) | Amp Ratio | U95 (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| T4_span1_left | ch1 | 33.326 | 33.318 | 0.03% | 0.0563 px | 0.0323 | 1.741 | -- |
| T1_span1_mid | ch2 | 16.821 | 16.728 | 0.55% | 0.0653 px | 0.0482 | 1.355 | -- |
| T2_span2_mid | ch3 | 16.842 | 33.318 | 49.45% | 0.0589 px | 0.0462 | 1.274 | -- |
| T3_span2_right | ch4 | 16.686 | 33.316 | 49.92% | 0.0737 px | 0.0226 | 3.260 | -- |

## Spatial ODS Modal Assurance Criterion (MAC)

- **Query Frequency:** `35.156 Hz`
- **ODS MAC (Optical vs. Reference Array):** **`0.9477`**
