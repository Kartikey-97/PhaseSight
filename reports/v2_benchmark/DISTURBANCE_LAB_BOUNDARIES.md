# Disturbance Lab Operating Boundary & Latency Benchmark (`data/portable/baseline.mp4`)

## M1 Single-Run & Sweep Wall-Clock Latency
- Full clip (`600` frames, `nperseg=128`): **5.34 s**
- Interactive preview cap (`120` frames, `nperseg=64`, default `/api/disturbance-lab/run` `max_frames=120`): **1.74 s**
- 6-point `camera_shake_px` sweep (coplanar anchor, `120` frames): **8.88 s**
- 6-point `blur_sigma_px` sweep (`120` frames): **9.13 s**
- 6-point `camera_shake_px` sweep (`UNKNOWN_DEPTH` anchor, `120` frames): **10.59 s**

## Sweep: `camera_shake_px` (total `8.88 s`)

| Value | Valid Frame % | Mean ZNCC | RMS Error (px) | Freq Error (Hz) | Validity State | Layer 2 ML Status |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0.00 | 100.0% | 0.9416 | 0.0000 | 0.0000 | `VALID` | `OUTSIDE_ENVELOPE` |
| 0.25 | 100.0% | 0.9418 | 0.0035 | 0.0007 | `VALID` | `OUTSIDE_ENVELOPE` |
| 0.50 | 100.0% | 0.9423 | 0.0045 | 0.0021 | `VALID` | `OUTSIDE_ENVELOPE` |
| 1.00 | 100.0% | 0.9425 | 0.0048 | 0.0006 | `VALID` | `OUTSIDE_ENVELOPE` |
| 2.00 | 100.0% | 0.9424 | 0.0041 | 0.0002 | `DEGRADED` | `OUTSIDE_ENVELOPE` |
| 3.00 | 100.0% | 0.9424 | 0.0047 | 0.0008 | `DEGRADED` | `OUTSIDE_ENVELOPE` |

## Sweep: `blur_sigma_px` (total `9.13 s`)

| Value | Valid Frame % | Mean ZNCC | RMS Error (px) | Freq Error (Hz) | Validity State | Layer 2 ML Status |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0.00 | 100.0% | 0.9416 | 0.0000 | 0.0000 | `VALID` | `OUTSIDE_ENVELOPE` |
| 0.50 | 100.0% | 0.9547 | 0.0106 | 0.0006 | `VALID` | `OUTSIDE_ENVELOPE` |
| 1.00 | 100.0% | 0.9678 | 0.0384 | 0.0074 | `VALID` | `OUTSIDE_ENVELOPE` |
| 2.00 | 0.0% | 0.0000 | N/A | N/A | `REJECTED` | `MEASUREMENT_REJECTED` |
| 3.00 | 0.0% | 0.0000 | N/A | N/A | `REJECTED` | `MEASUREMENT_REJECTED` |
| 4.00 | 0.0% | 0.0000 | N/A | N/A | `REJECTED` | `MEASUREMENT_REJECTED` |

## Sweep: `camera_shake_px_unknown_depth` (total `10.59 s`)

| Value | Valid Frame % | Mean ZNCC | RMS Error (px) | Freq Error (Hz) | Validity State | Layer 2 ML Status |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 0.00 | 100.0% | 0.9416 | 0.0000 | 0.0000 | `DEGRADED` | `OUTSIDE_ENVELOPE` |
| 0.25 | 100.0% | 0.9418 | 0.0035 | 0.0007 | `DEGRADED` | `OUTSIDE_ENVELOPE` |
| 0.50 | 100.0% | 0.9423 | 0.0045 | 0.0021 | `REJECTED` | `MEASUREMENT_REJECTED` |
| 1.00 | 100.0% | 0.9425 | 0.0048 | 0.0006 | `REJECTED` | `MEASUREMENT_REJECTED` |
| 2.00 | 100.0% | 0.9424 | 0.0041 | 0.0002 | `REJECTED` | `MEASUREMENT_REJECTED` |
| 3.00 | 100.0% | 0.9424 | 0.0047 | 0.0008 | `REJECTED` | `MEASUREMENT_REJECTED` |
