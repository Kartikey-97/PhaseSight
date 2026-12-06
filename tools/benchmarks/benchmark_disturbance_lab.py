"""Wall-clock latency and real-clip Operating Boundary benchmark for Disturbance Lab."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from phasesight.metrology.disturbance_lab import (
    DisturbanceConfig,
    run_disturbance_experiment,
    run_disturbance_sweep,
)
from phasesight.virtual_sensors.models import CameraCalibration, VirtualSensorSpec

VIDEO_PATH = Path("data/portable/baseline.mp4")
REPORT_JSON = Path("reports/v2_benchmark/disturbance_lab_boundaries.json")
REPORT_MD = Path("reports/v2_benchmark/DISTURBANCE_LAB_BOUNDARIES.md")


def _portable_sensors() -> tuple[list[VirtualSensorSpec], CameraCalibration]:
    sensors = [
        VirtualSensorSpec(
            sensor_id="T1",
            label="Target Plate",
            role="TARGET",
            asset_id="portable_bench",
            bbox_xywh=(360, 110, 160, 160),
            ref_center_px=(440.0, 190.0),
            tracker_algo="AUTO",
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="A1",
            label="Static Anchor",
            role="STATIC_ANCHOR",
            asset_id="portable_bench",
            bbox_xywh=(60, 100, 160, 160),
            ref_center_px=(140.0, 180.0),
            tracker_algo="AUTO",
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    cal = CameraCalibration(
        calibration_id="portable_bench_cal",
        level="PLANAR_CALIBRATED",
        homography_px_to_mm=[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0, 0, 1]],
        reprojection_rmse_px=0.2,
        physical_scale_rel_unc=0.01,
    )
    return sensors, cal


def run_benchmark() -> dict[str, Any]:
    sensors, cal = _portable_sensors()
    results: dict[str, Any] = {"video": str(VIDEO_PATH), "latency": {}, "sweeps": {}}

    # 1. Warm ML cache once (as in live backend), then benchmark 600-frame full clip vs 120-frame & 180-frame preview
    run_disturbance_experiment(
        VIDEO_PATH, sensors, DisturbanceConfig(), calibration=cal, nperseg=64, max_frames=96
    )

    t0 = time.perf_counter()
    full_exp = run_disturbance_experiment(
        VIDEO_PATH,
        sensors,
        DisturbanceConfig(camera_shake_px=1.0),
        calibration=cal,
        nperseg=128,
        max_frames=None,
    )
    dt_full = time.perf_counter() - t0

    t1 = time.perf_counter()
    fast_exp = run_disturbance_experiment(
        VIDEO_PATH,
        sensors,
        DisturbanceConfig(camera_shake_px=1.0),
        calibration=cal,
        nperseg=64,
        max_frames=120,
    )
    dt_fast = time.perf_counter() - t1

    results["latency"] = {
        "full_600_frames_s": round(dt_full, 3),
        "full_frames_total": full_exp.frames_total,
        "preview_120_frames_s": round(dt_fast, 3),
        "preview_frames_total": fast_exp.frames_total,
    }

    # 2. Full 6-point sweeps using interactive preview cap (120 frames, nperseg=64)
    shake_vals = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0]
    t_sw1 = time.perf_counter()
    shake_curve = run_disturbance_sweep(
        VIDEO_PATH,
        sensors,
        "camera_shake_px",
        shake_vals,
        calibration=cal,
        nperseg=64,
        max_frames=120,
    )
    dt_sw1 = time.perf_counter() - t_sw1
    results["sweeps"]["camera_shake_px"] = {
        "elapsed_s": round(dt_sw1, 3),
        **shake_curve.to_dict(),
    }

    blur_vals = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0]
    t_sw2 = time.perf_counter()
    blur_curve = run_disturbance_sweep(
        VIDEO_PATH,
        sensors,
        "blur_sigma_px",
        blur_vals,
        calibration=cal,
        nperseg=64,
        max_frames=120,
    )
    dt_sw2 = time.perf_counter() - t_sw2
    results["sweeps"]["blur_sigma_px"] = {
        "elapsed_s": round(dt_sw2, 3),
        **blur_curve.to_dict(),
    }

    # Additional UNKNOWN_DEPTH camera-shake boundary sweep to capture parallax rejection threshold
    unk_sensors = [
        VirtualSensorSpec(
            **{
                **s.to_dict(),
                "plane_relation": "UNKNOWN_DEPTH" if s.role == "STATIC_ANCHOR" else s.plane_relation,
            }
        )
        for s in sensors
    ]
    t_sw3 = time.perf_counter()
    shake_unk_curve = run_disturbance_sweep(
        VIDEO_PATH,
        unk_sensors,
        "camera_shake_px",
        shake_vals,
        calibration=cal,
        nperseg=64,
        max_frames=120,
    )
    dt_sw3 = time.perf_counter() - t_sw3
    results["sweeps"]["camera_shake_px_unknown_depth"] = {
        "elapsed_s": round(dt_sw3, 3),
        **shake_unk_curve.to_dict(),
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md = [
        "# Disturbance Lab Operating Boundary & Latency Benchmark (`data/portable/baseline.mp4`)",
        "",
        "## M1 Single-Run & Sweep Wall-Clock Latency",
        f"- Full clip (`{full_exp.frames_total}` frames, `nperseg=128`): **{dt_full:.2f} s**",
        f"- Interactive preview cap (`{fast_exp.frames_total}` frames, `nperseg=64`, default `/api/disturbance-lab/run` `max_frames=120`): **{dt_fast:.2f} s**",
        f"- 6-point `camera_shake_px` sweep (coplanar anchor, `120` frames): **{dt_sw1:.2f} s**",
        f"- 6-point `blur_sigma_px` sweep (`120` frames): **{dt_sw2:.2f} s**",
        f"- 6-point `camera_shake_px` sweep (`UNKNOWN_DEPTH` anchor, `120` frames): **{dt_sw3:.2f} s**",
        "",
    ]

    for pname, sw in results["sweeps"].items():
        md.extend([
            f"## Sweep: `{pname}` (total `{sw['elapsed_s']:.2f} s`)",
            "",
            "| Value | Valid Frame % | Mean ZNCC | RMS Error (px) | Freq Error (Hz) | Validity State | Layer 2 ML Status |",
            "| ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ])
        for pt in sw["points"]:
            zncc_s = f"{pt['mean_valid_zncc']:.4f}" if pt["mean_valid_zncc"] is not None else "N/A"
            rms_s = f"{pt['rms_error_px']:.4f}" if pt["rms_error_px"] is not None else "N/A"
            fe_s = f"{pt['freq_error_hz']:.4f}" if pt["freq_error_hz"] is not None else "N/A"
            md.append(
                f"| {pt['param_value']:.2f} | {100.0 * pt['valid_frame_fraction']:.1f}% | {zncc_s} | {rms_s} | {fe_s} | "
                f"`{pt['perturbed_validity_state']}` | `{pt['layer2_ml_status']}` |"
            )
        md.append("")

    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
