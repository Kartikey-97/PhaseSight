# Camera Compatibility & Operating Envelope Study (500 FPS to 15 FPS CCTV)

- **Generated (UTC):** `2026-12-07T09:26:00.668271+00:00`
- **Real Footage Source:** `Kang et al. (2025) 500 FPS Real Rotor (1000rpm-Unb1 & 3000rpm-Unb1) vs Eddy Probes`
- **Subsampling Basis:** 250 and 500 FPS use single-pass 1.00 s native subsampling. 15-120 FPS use exact nearest real 500 FPS exposures over a phase-continuous 480-frame periodic shaft cycle (16 rev @ 1000 RPM, 48 rev @ 3000 RPM) so Welch PSD always runs on >= 72 real frames.

## 1. Camera Class vs. Motor RPM Operating Matrix

| Camera Class | FPS | Exposure (us) | Usable `f_max` (0.42 * FPS, Hz) | Max Observable `1X` (RPM) | Max Observable `2X` (RPM) | `1,000 RPM` (`16.7 Hz`) | `1,800 RPM` (`30.0 Hz`) | `3,000 RPM` (`50.0 Hz`) |
|---|---:|---:|---:|---:|---:|---|---|---|
| 15 FPS CCTV / Security Stream | 15 | 10000 | **6.30** | 378 | 189 | Aliased (1X > f_max) | Aliased (1X > f_max) | Aliased (1X > f_max) |
| 25 FPS PAL CCTV / Webcam | 25 | 10000 | **10.50** | 630 | 315 | Aliased (1X > f_max) | Aliased (1X > f_max) | Aliased (1X > f_max) |
| 30 FPS USB Webcam / NTSC CCTV | 30 | 8000 | **12.60** | 756 | 378 | Aliased (1X > f_max) | Aliased (1X > f_max) | Aliased (1X > f_max) |
| 60 FPS Global Webcam / Action Cam | 60 | 2000 | **25.20** | 1512 | 756 | 1X Only (2X Out-of-Band) | Aliased (1X > f_max) | Aliased (1X > f_max) |
| 120 FPS Industrial Global-Shutter | 120 | 1000 | **50.40** | 3024 | 1512 | 1X + 2X Observable | 1X Only (2X Out-of-Band) | 1X Only (2X Out-of-Band) |
| 250 FPS Machine Vision Camera | 250 | 500 | **105.00** | 6300 | 3150 | 1X + 2X Observable | 1X + 2X Observable | 1X + 2X Observable |
| 500 FPS High-Speed Optical Camera | 500 | 500 | **210.00** | 12600 | 6300 | 1X + 2X Observable | 1X + 2X Observable | 1X + 2X Observable |

## 2. Empirical Real-Footage Ladder & Degradations — `1000rpm-Unb1` (`1X = 16.69 Hz`, `2X = 33.25 Hz`)

| Tier | FPS | `f_max` (Hz) | `1X` / `2X` In Env | `T1` Sync `1X` (Hz) | `|Delta f_{1X}|` (Hz) | `T1` Dom Peak (Hz) | Valid % | Mean ZNCC | Validity State | `CROSS_PHASE` | Gate Reasons |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| 15 FPS Global-Shutter | 15 | 6.30 | NO / NO | OUT | -- | 3.34 | 100.0% | 0.9913 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 25 FPS Global-Shutter | 25 | 10.50 | NO / NO | OUT | -- | 8.34 | 100.0% | 0.9926 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, CONTAMINATED_ANCHOR, UNOBSERVABLE_APERTURE` |
| 30 FPS Global-Shutter | 30 | 12.60 | NO / NO | OUT | -- | 3.34 | 100.0% | 0.9913 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_BANDWIDTH, UNOBSERVABLE_APERTURE` |
| 60 FPS Global-Shutter | 60 | 25.20 | YES / NO | 16.64 | 0.05 | 16.64 | 100.0% | 0.9909 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_BANDWIDTH, UNOBSERVABLE_APERTURE` |
| 120 FPS Global-Shutter | 120 | 50.40 | YES / YES | 16.54 | 0.15 | 33.33 | 100.0% | 0.9908 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 250 FPS Global-Shutter | 250 | 105.00 | YES / YES | 16.64 | 0.05 | 33.34 | 100.0% | 0.9908 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 500 FPS Global-Shutter | 500 | 210.00 | YES / YES | 16.82 | 0.13 | 16.82 | 100.0% | 0.9910 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 60 FPS Heavy CCTV Compression (q=20 + mp4v) | 60 | 25.20 | YES / NO | 16.66 | 0.03 | 26.67 | 100.0% | 0.9856 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_BANDWIDTH, UNOBSERVABLE_APERTURE, CONTAMINATED_ANCHOR, EXCESSIVE_CAMERA_SHAKE` |
| 60 FPS Low-Light + Shot Noise (0.18x) | 60 | 25.20 | YES / NO | OUT | -- | -- | 0.8% | 0.4798 | `REJECTED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_ANCHORS, REJECTED_SATURATED, TRACKING_CORRELATION_LOW, NO_VALID_SENSORS` |
| 60 FPS Rolling Shutter (25 us/row) | 60 | 25.20 | YES / NO | 16.67 | 0.02 | 16.67 | 100.0% | 0.9930 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, ROLLING_SHUTTER_PHASE_GATED, UNOBSERVABLE_APERTURE` |
| 120 FPS Heavy CCTV Compression (q=20 + mp4v) | 120 | 50.40 | YES / YES | 16.62 | 0.07 | 33.17 | 100.0% | 0.9855 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE, CONTAMINATED_ANCHOR` |
| 120 FPS Low-Light + Shot Noise (0.18x) | 120 | 50.40 | YES / YES | OUT | -- | -- | 0.4% | 0.5000 | `REJECTED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_ANCHORS, REJECTED_SATURATED, TRACKING_CORRELATION_LOW, NO_VALID_SENSORS` |
| 120 FPS Rolling Shutter (25 us/row) | 120 | 50.40 | YES / YES | 16.74 | 0.05 | 16.74 | 100.0% | 0.9930 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, ROLLING_SHUTTER_PHASE_GATED, UNOBSERVABLE_APERTURE` |

## 3. Empirical Real-Footage Ladder & Degradations — `3000rpm-Unb1` (`1X = 50.00 Hz`, `2X = 100.00 Hz`)

| Tier | FPS | `f_max` (Hz) | `1X` / `2X` In Env | `T1` Sync `1X` (Hz) | `|Delta f_{1X}|` (Hz) | `T1` Dom Peak (Hz) | Valid % | Mean ZNCC | Validity State | `CROSS_PHASE` | Gate Reasons |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| 15 FPS Global-Shutter | 15 | 6.30 | NO / NO | OUT | -- | 4.98 | 100.0% | 0.9934 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 25 FPS Global-Shutter | 25 | 10.50 | NO / NO | OUT | -- | 1.04 | 100.0% | 0.9979 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 30 FPS Global-Shutter | 30 | 12.60 | NO / NO | OUT | -- | 10.01 | 100.0% | 0.9934 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 60 FPS Global-Shutter | 60 | 25.20 | NO / NO | OUT | -- | 9.98 | 100.0% | 0.9925 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 120 FPS Global-Shutter | 120 | 50.40 | YES / NO | 49.96 | 0.04 | 49.96 | 100.0% | 0.9922 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 250 FPS Global-Shutter | 250 | 105.00 | YES / YES | 49.97 | 0.03 | 49.97 | 100.0% | 0.9931 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 500 FPS Global-Shutter | 500 | 210.00 | YES / YES | 49.98 | 0.02 | 49.98 | 100.0% | 0.9921 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 60 FPS Heavy CCTV Compression (q=20 + mp4v) | 60 | 25.20 | NO / NO | OUT | -- | 10.02 | 100.0% | 0.9877 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 60 FPS Low-Light + Shot Noise (0.18x) | 60 | 25.20 | NO / NO | OUT | -- | -- | 0.8% | 0.4812 | `REJECTED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_ANCHORS, REJECTED_SATURATED, TRACKING_CORRELATION_LOW, NO_VALID_SENSORS` |
| 60 FPS Rolling Shutter (25 us/row) | 60 | 25.20 | NO / NO | OUT | -- | 9.99 | 100.0% | 0.9923 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, ROLLING_SHUTTER_PHASE_GATED, UNOBSERVABLE_APERTURE` |
| 120 FPS Heavy CCTV Compression (q=20 + mp4v) | 120 | 50.40 | YES / NO | 49.95 | 0.05 | 49.95 | 100.0% | 0.9870 | `DEGRADED` | PERMITTED | `PIXEL_ONLY_UNCALIBRATED, UNOBSERVABLE_APERTURE` |
| 120 FPS Low-Light + Shot Noise (0.18x) | 120 | 50.40 | YES / NO | OUT | -- | -- | 0.7% | 0.4801 | `REJECTED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, INSUFFICIENT_ANCHORS, REJECTED_SATURATED, TRACKING_CORRELATION_LOW, NO_VALID_SENSORS` |
| 120 FPS Rolling Shutter (25 us/row) | 120 | 50.40 | YES / NO | 49.96 | 0.04 | 49.96 | 100.0% | 0.9924 | `DEGRADED` | STRIPPED | `PIXEL_ONLY_UNCALIBRATED, ROLLING_SHUTTER_PHASE_GATED, UNOBSERVABLE_APERTURE` |
