from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import (
    analyse_displacement,
    classify_signal_quality,
    compute_calibrated_axis_metrics,
    is_anchor_contaminated,
)
from .calibration.jacobian import transform_displacement_px_to_mm, try_compute_local_jacobian
from .calibration.planar import project_px_to_mm
from .ego_motion.compensator import compensate_ego_motion
from .tracker import PhaseCorrelationTracker, ROI
from .virtual_sensors.mesh import VirtualSensorMeshTracker
from .virtual_sensors.models import CameraCalibration, VirtualSensorSpec


def parse_roi(value: str) -> ROI:
    try:
        parts = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise ValueError("ROI must be x,y,width,height (integers)") from exc
    if len(parts) != 4:
        raise ValueError("ROI must be x,y,width,height")
    return ROI(*parts)


def analyse_video(
    video_path: str | Path,
    target_roi: ROI,
    anchor_roi: ROI,
    output_dir: str | Path,
    *,
    fps_override: float | None = None,
    min_frequency_hz: float = 0.5,
    max_frequency_hz: float | None = None,
    nperseg: int = 256,
    allow_unstable_sampling: bool = False,
    grid_size: int = 1,
    mm_per_px: float | None = None,
) -> dict:
    from .capture import CaptureStabilityReport, calculate_timestamp_stability

    if int(grid_size) < 1:
        raise ValueError("grid_size must be >= 1")
    scale_calibration: dict | None = None
    if mm_per_px is not None:
        mm_val = float(mm_per_px)
        if not np.isfinite(mm_val) or mm_val <= 0:
            raise ValueError("mm_per_px must be a finite positive number")
        scale_calibration = {
            "pixel_distance": 1.0,
            "physical_mm": mm_val,
            "mm_per_px": mm_val,
            "reference_label": "CLI --mm-per-px",
        }

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    if fps_override is not None:
        try:
            fps_val = float(fps_override)
        except (TypeError, ValueError):
            cap.release()
            raise ValueError(
                f"Invalid explicit FPS override: {fps_override}. Must be a finite positive number."
            )
        if not np.isfinite(fps_val) or fps_val <= 0:
            cap.release()
            raise ValueError(
                f"Invalid explicit FPS override: {fps_override}. Must be a finite positive number."
            )
        fps = fps_val
        is_override = True
    else:
        fps_meta = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_meta
        if not np.isfinite(fps) or fps <= 0 or fps > 1000:
            cap.release()
            raise ValueError("Could not determine a valid FPS; pass --fps explicitly")
        is_override = False

    first_ok, first_frame = cap.read()
    if not first_ok:
        cap.release()
        raise RuntimeError("Video contains no readable frames")

    first_pts_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    initial_pts_ok = (
        first_pts_msec is not None
        and np.isfinite(first_pts_msec)
        and float(first_pts_msec) >= 0.0
    )
    first_pts_val = float(first_pts_msec) if initial_pts_ok else 0.0

    tracker = PhaseCorrelationTracker(
        first_frame, target_roi, anchor_roi, grid_size=int(grid_size)
    )
    samples = []
    pts_s: list[float] = []
    backend_pts_reliable = initial_pts_ok and not is_override
    index = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if is_override:
                t_s = index / fps
            else:
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if backend_pts_reliable and pos_msec is not None and np.isfinite(pos_msec):
                    t_s = (float(pos_msec) - first_pts_val) / 1000.0
                    prev_t = pts_s[-1] if pts_s else 0.0
                    if t_s <= prev_t and pos_msec == first_pts_val:
                        # Container returns frozen / unadvancing timestamps (e.g. constant 0.0)
                        backend_pts_reliable = False
                        t_s = index / fps
                else:
                    t_s = index / fps

            pts_s.append(t_s)
            sample = tracker.process(frame, t_s)
            samples.append(sample)
            index += 1
    finally:
        cap.release()

    if len(samples) < 32:
        raise RuntimeError("Video is too short: need at least 33 frames")

    if is_override:
        pts_s = [i / fps for i in range(1, len(samples) + 1)]
        timestamp_source = "explicit_fps_override"
    elif not backend_pts_reliable:
        # If backend PTS degraded or was frozen, fall back to nominal CFR timestamps
        pts_s = [i / fps for i in range(1, len(samples) + 1)]
        timestamp_source = "inferred_cfr_fallback"
    else:
        timestamp_source = "container_pts"

    # Reject tracking failure frames explicitly
    invalid_samples = [s for s in samples if not s.valid]
    if invalid_samples:
        raise RuntimeError(
            f"Tracking quality gate failed: {len(invalid_samples)} / {len(samples)} frames rejected "
            f"({invalid_samples[0].rejection_reason}). Cannot perform vibration analysis with invalid tracking samples."
        )

    timestamps = np.asarray(pts_s, dtype=np.float64)

    # Validate temporal sampling stability
    if is_override:
        stability = CaptureStabilityReport(
            total_frames=len(timestamps),
            duration_s=float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
            nominal_fps=float(fps),
            measured_fps=float(fps),
            median_dt_s=float(1.0 / fps),
            mean_dt_s=float(1.0 / fps),
            std_dt_s=float("nan"),
            min_dt_s=float(1.0 / fps),
            max_dt_s=float(1.0 / fps),
            jitter_ratio=float("nan"),
            robust_jitter_ratio=float("nan"),
            dropped_frames_count=None,
            dropped_frame_indices=[],
            large_gap_count=0,
            status="ASSUMED_UNIFORM",
            status_reasons=[
                "Timestamps were synthesized from an explicit FPS override. "
                "Physical capture timing, dropped frames, and exposure jitter were not independently verified."
            ],
        )
    else:
        stability = calculate_timestamp_stability(timestamps, nominal_fps=fps)
        if stability.status == "REJECTED_UNSTABLE" and not allow_unstable_sampling:
            raise RuntimeError(
                f"Video temporal sampling is rejected as unstable ({stability.status}): "
                f"{'; '.join(stability.status_reasons)}"
            )

    dx = np.asarray([s.relative_dx_px for s in samples], dtype=np.float64)
    dy = np.asarray([s.relative_dy_px for s in samples], dtype=np.float64)
    x_result = analyse_displacement(
        timestamps,
        dx,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        nperseg=nperseg,
    )
    y_result = analyse_displacement(
        timestamps,
        dy,
        min_frequency_hz=min_frequency_hz,
        max_frequency_hz=max_frequency_hz,
        nperseg=nperseg,
    )
    target_dx = np.asarray([s.target_dx_px for s in samples], dtype=np.float64)
    target_dy = np.asarray([s.target_dy_px for s in samples], dtype=np.float64)
    anchor_dx = np.asarray([s.anchor_dx_px for s in samples], dtype=np.float64)
    anchor_dy = np.asarray([s.anchor_dy_px for s in samples], dtype=np.float64)
    target_x_result = analyse_displacement(timestamps, target_dx, min_frequency_hz=min_frequency_hz, max_frequency_hz=max_frequency_hz, nperseg=nperseg)
    target_y_result = analyse_displacement(timestamps, target_dy, min_frequency_hz=min_frequency_hz, max_frequency_hz=max_frequency_hz, nperseg=nperseg)
    anchor_x_result = analyse_displacement(timestamps, anchor_dx, min_frequency_hz=min_frequency_hz, max_frequency_hz=max_frequency_hz, nperseg=nperseg)
    anchor_y_result = analyse_displacement(timestamps, anchor_dy, min_frequency_hz=min_frequency_hz, max_frequency_hz=max_frequency_hz, nperseg=nperseg)

    csv_path = output_dir / f"{video_path.stem}_motion.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "timestamp_s", "target_dx_px", "target_dy_px", "anchor_dx_px", "anchor_dy_px",
            "relative_dx_px", "relative_dy_px", "target_response", "anchor_response",
            "valid", "rejection_reason",
        ])
        for sample in samples:
            writer.writerow([
                sample.timestamp_s, sample.target_dx_px, sample.target_dy_px,
                sample.anchor_dx_px, sample.anchor_dy_px, sample.relative_dx_px,
                sample.relative_dy_px, sample.target_response, sample.anchor_response,
                sample.valid, sample.rejection_reason or "",
            ])

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(timestamps, dx, linewidth=0.8, label="relative X")
    axes[0].plot(timestamps, dy, linewidth=0.8, label="relative Y", alpha=0.7)
    axes[0].set(title="Measured relative displacement", xlabel="Time (s)", ylabel="Pixels")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)
    axes[1].semilogy(x_result.frequencies_hz, x_result.psd_px2_per_hz, label="X PSD")
    axes[1].semilogy(y_result.frequencies_hz, y_result.psd_px2_per_hz, label="Y PSD", alpha=0.7)
    axes[1].axvline(x_result.dominant_frequency_hz, linestyle="--", linewidth=1, label=f"X peak {x_result.dominant_frequency_hz:.2f} Hz")
    axes[1].set(title="Welch power spectral density", xlabel="Frequency (Hz)", ylabel="PSD (px²/Hz)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    plot_path = output_dir / f"{video_path.stem}_spectrum.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    valid_response = np.asarray([min(s.target_response, s.anchor_response) for s in samples])
    mean_response = float(np.mean(np.clip(valid_response, 0.0, 1.0)))
    x_contaminated = is_anchor_contaminated(x_result, anchor_x_result)
    y_contaminated = is_anchor_contaminated(y_result, anchor_y_result)
    x_quality = "CONTAMINATED" if x_contaminated else classify_signal_quality(x_result, mean_phase_response=mean_response)
    y_quality = "CONTAMINATED" if y_contaminated else classify_signal_quality(y_result, mean_phase_response=mean_response)
    mean_valid_patch_ratio = (
        float(np.mean([s.valid_patch_ratio for s in samples])) if samples else 1.0
    )

    x_axis_dict = {
        "dominant_frequency_hz": x_result.dominant_frequency_hz,
        "rms_displacement_px": x_result.rms_px,
        "peak_to_median_db": x_result.peak_to_median_db,
        "signal_quality": x_quality,
        "anchor_dominant_frequency_hz": anchor_x_result.dominant_frequency_hz,
        "anchor_peak_to_median_db": anchor_x_result.peak_to_median_db,
        "target_dominant_frequency_hz": target_x_result.dominant_frequency_hz,
        "second_harmonic_ratio": x_result.second_harmonic_ratio if x_quality == "VALID" else None,
        "frequency_resolution_hz": x_result.frequency_resolution_hz,
        "sampling_rate_hz": x_result.sampling_rate_hz,
    }
    y_axis_dict = {
        "dominant_frequency_hz": y_result.dominant_frequency_hz,
        "rms_displacement_px": y_result.rms_px,
        "peak_to_median_db": y_result.peak_to_median_db,
        "signal_quality": y_quality,
        "anchor_dominant_frequency_hz": anchor_y_result.dominant_frequency_hz,
        "anchor_peak_to_median_db": anchor_y_result.peak_to_median_db,
        "target_dominant_frequency_hz": target_y_result.dominant_frequency_hz,
        "second_harmonic_ratio": y_result.second_harmonic_ratio if y_quality == "VALID" else None,
        "frequency_resolution_hz": y_result.frequency_resolution_hz,
        "sampling_rate_hz": y_result.sampling_rate_hz,
    }
    if scale_calibration is not None:
        x_axis_dict.update(
            compute_calibrated_axis_metrics(
                x_result.rms_px,
                x_result.dominant_frequency_hz,
                x_quality,
                scale_calibration,
            )
        )
        y_axis_dict.update(
            compute_calibrated_axis_metrics(
                y_result.rms_px,
                y_result.dominant_frequency_hz,
                y_quality,
                scale_calibration,
            )
        )

    summary = {
        "video": str(video_path),
        "fps_used": fps,
        "frames_analysed": len(samples) + 1,
        "duration_s": float(timestamps[-1] - timestamps[0]),
        "timestamp_source": timestamp_source,
        "timebase_source": timestamp_source,
        "grid_size": int(grid_size),
        "valid_patch_ratio": mean_valid_patch_ratio,
        "scale_calibration": scale_calibration,
        "temporal_stability": stability.to_dict(),
        "target_roi_xywh": asdict(target_roi),
        "anchor_roi_xywh": asdict(anchor_roi),
        "x_axis": x_axis_dict,
        "y_axis": y_axis_dict,
        "mean_min_phase_correlation_response": mean_response,
        "interpretation": "Screening measurement in pixels; not a calibrated vibration diagnosis.",
        "quality_notes": {
            "CONTAMINATED": "A strong peak at the same frequency appears in the anchor ROI; inspect the anchor for shared motion, lighting/compression artefacts or a poor reference region.",
            "LOW_SIGNAL": "No sufficiently prominent, reliable vibration peak was found in this axis.",
        },
        "outputs": {"csv": str(csv_path), "plot": str(plot_path)},
    }
    summary_path = output_dir / f"{video_path.stem}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["outputs"]["summary"] = str(summary_path)
    return summary


def _max_false_run(valid_mask: np.ndarray) -> int:
    """Return length of longest contiguous False run in a 1D boolean mask."""
    max_run = 0
    cur_run = 0
    for flag in valid_mask:
        if not bool(flag):
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return max_run


def _interpolate_short_gaps(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Linearly interpolate short (<= 3 frame) invalid gaps for spectral evaluation only."""
    arr = np.asarray(values, dtype=np.float64).copy()
    if np.all(valid_mask):
        return arr
    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) == 0:
        return arr
    all_idx = np.arange(len(arr))
    return np.interp(all_idx, valid_idx, arr[valid_idx])


def analyse_video_mesh(
    video_path: str | Path,
    sensors: Sequence[VirtualSensorSpec],
    output_dir: str | Path | None = None,
    *,
    fps_override: float | None = None,
    min_frequency_hz: float = 0.5,
    max_frequency_hz: float | None = None,
    nperseg: int = 256,
    auto_expand_subset: bool = True,
    min_zncc: float = 0.85,
    min_valid_frame_fraction: float = 0.5,
    camera_id: str = "video_file",
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN",
    exposure_us: float | None = None,
    row_readout_us: float | None = None,
    calibration: CameraCalibration | None = None,
) -> dict[str, Any]:
    """Stream video frame-by-frame to track M independent virtual sensors simultaneously."""
    from .capture import (
        CaptureStabilityReport,
        acquisition_metadata_from_stability,
        calculate_timestamp_stability,
        compute_frequency_envelope,
    )

    if not sensors:
        raise ValueError("analyse_video_mesh requires at least one VirtualSensorSpec")

    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    if fps_override is not None:
        try:
            fps_val = float(fps_override)
        except (TypeError, ValueError):
            cap.release()
            raise ValueError(
                f"Invalid explicit FPS override: {fps_override}. Must be a finite positive number."
            )
        if not np.isfinite(fps_val) or fps_val <= 0:
            cap.release()
            raise ValueError(
                f"Invalid explicit FPS override: {fps_override}. Must be a finite positive number."
            )
        fps = fps_val
        is_override = True
    else:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0 or fps > 1000:
            cap.release()
            raise ValueError("Could not determine a valid FPS; pass --fps explicitly")
        is_override = False

    first_ok, first_frame = cap.read()
    if not first_ok or first_frame is None:
        cap.release()
        raise RuntimeError("Video contains no readable frames")

    frame_height, frame_width = int(first_frame.shape[0]), int(first_frame.shape[1])
    first_pts_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    initial_pts_ok = (
        first_pts_msec is not None
        and np.isfinite(first_pts_msec)
        and float(first_pts_msec) >= 0.0
    )
    first_pts_val = float(first_pts_msec) if initial_pts_ok else 0.0

    mesh = VirtualSensorMeshTracker(
        first_frame,
        list(sensors),
        auto_expand_subset=auto_expand_subset,
        min_zncc=min_zncc,
    )
    mesh.process_frame(first_frame, 0.0)
    # Drop full first_frame reference immediately before streaming remaining frames
    del first_frame

    backend_pts_reliable = initial_pts_ok and not is_override
    prev_t = 0.0
    index = 1
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if is_override:
                t_s = index / fps
            else:
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if backend_pts_reliable and pos_msec is not None and np.isfinite(pos_msec):
                    t_s = (float(pos_msec) - first_pts_val) / 1000.0
                    if t_s <= prev_t and pos_msec == first_pts_val:
                        backend_pts_reliable = False
                        t_s = index / fps
                else:
                    t_s = index / fps

            prev_t = t_s
            mesh.process_frame(frame, t_s)
            index += 1
    finally:
        cap.release()

    ts = mesh.to_timeseries()
    n_frames = len(ts.timestamps_s)
    if n_frames < 2:
        raise RuntimeError("Video is too short: need at least 2 frames")

    if is_override:
        timestamps = np.asarray([i / fps for i in range(n_frames)], dtype=np.float64)
        timestamp_source = "explicit_fps_override"
    elif not backend_pts_reliable:
        timestamps = np.asarray([i / fps for i in range(n_frames)], dtype=np.float64)
        timestamp_source = "inferred_cfr_fallback"
    else:
        timestamps = ts.timestamps_s
        timestamp_source = "container_pts"

    ts = replace(ts, timestamps_s=timestamps)
    duration_s = float(timestamps[-1] - timestamps[0])

    if is_override or n_frames < 32:
        stability = CaptureStabilityReport(
            total_frames=n_frames,
            duration_s=duration_s,
            nominal_fps=float(fps),
            measured_fps=float(fps),
            median_dt_s=float(1.0 / fps),
            mean_dt_s=float(1.0 / fps),
            std_dt_s=float("nan"),
            min_dt_s=float(1.0 / fps),
            max_dt_s=float(1.0 / fps),
            jitter_ratio=float("nan"),
            robust_jitter_ratio=float("nan"),
            dropped_frames_count=None,
            dropped_frame_indices=[],
            large_gap_count=0,
            status="ASSUMED_UNIFORM",
            status_reasons=(
                ["Short video (< 32 frames); timing stability inferred from nominal FPS."]
                if n_frames < 32
                else ["Timestamps synthesized from explicit FPS override."]
            ),
        )
    else:
        stability = calculate_timestamp_stability(timestamps, nominal_fps=fps)

    acq_meta = acquisition_metadata_from_stability(
        stability,
        camera_id=camera_id,
        width=frame_width,
        height=frame_height,
        shutter_mode=shutter_mode,
        exposure_us=exposure_us,
        row_readout_us=row_readout_us,
    )
    y_centers = [s.ref_center_px[1] for s in mesh.sensors]
    max_span_y = float(max(y_centers) - min(y_centers)) if len(y_centers) >= 2 else 0.0
    freq_env = compute_frequency_envelope(
        acq_meta,
        window_duration_s=max(duration_s, 1.0 / fps),
        max_vertical_sensor_span_px=max_span_y,
    )

    ego_res = compensate_ego_motion(ts, mesh.sensors, calibration=calibration)
    target_pos_by_sensor: dict[str, int] = {}
    target_sensor_ids: list[str] = []
    for spec in mesh.sensors:
        if spec.role == "TARGET":
            target_pos_by_sensor[spec.sensor_id] = len(target_sensor_ids)
            target_sensor_ids.append(spec.sensor_id)

    has_physical_cal = calibration is not None and calibration.level in (
        "PLANAR_CALIBRATED",
        "SCALAR_LEGACY",
    )
    disp_mm_targets: np.ndarray | None = (
        np.full((len(target_sensor_ids), n_frames, 2), np.nan, dtype=np.float64)
        if has_physical_cal and target_sensor_ids
        else None
    )

    sensor_summaries: list[dict[str, Any]] = []
    for m, spec in enumerate(mesh.sensors):
        mask = ts.valid_mask[m]
        valid_fraction = float(np.mean(mask))
        max_gap = _max_false_run(mask)
        mean_zncc = float(np.mean(ts.zncc[m, mask])) if np.any(mask) else 0.0

        spec_for_summary = spec
        if has_physical_cal and calibration is not None:
            phys_pos = project_px_to_mm(spec.ref_center_px, calibration)
            j_geom = try_compute_local_jacobian(spec.ref_center_px, calibration)
            spec_for_summary = replace(
                spec,
                physical_pos_mm=(float(phys_pos[0]), float(phys_pos[1])),
                local_jacobian_mm_per_px=j_geom.tolist() if j_geom is not None else None,
            )

        # Use ego-motion-compensated displacement for TARGET sensors, raw displacement for anchors
        t_idx = target_pos_by_sensor.get(spec.sensor_id)
        if t_idx is not None:
            active_trace_px = ego_res.compensated_px[t_idx]
            active_mask = mask & np.all(np.isfinite(active_trace_px), axis=1)
            active_valid_fraction = float(np.mean(active_mask))
            active_max_gap = _max_false_run(active_mask)
            if disp_mm_targets is not None and calibration is not None:
                valid_rows = np.all(np.isfinite(active_trace_px), axis=1)
                if np.any(valid_rows):
                    mapped_mm, _ = transform_displacement_px_to_mm(
                        active_trace_px[valid_rows], spec.ref_center_px, calibration
                    )
                    disp_mm_targets[t_idx, valid_rows, :] = mapped_mm
        else:
            active_trace_px = np.asarray(ts.raw_px[m], dtype=np.float64)
            active_mask = mask
            active_valid_fraction = valid_fraction
            active_max_gap = max_gap

        x_axis_summary: dict[str, Any] | None = None
        y_axis_summary: dict[str, Any] | None = None
        if spec.dof_mode == "REJECTED":
            spectrum_status = mesh.texture_scores[m].classification
        elif n_frames < 32:
            spectrum_status = "SHORT_CLIP_NO_WELCH"
        elif active_valid_fraction < min_valid_frame_fraction or int(np.sum(active_mask)) < 32:
            spectrum_status = "INSUFFICIENT_VALID_FRAMES"
        elif active_max_gap > 3:
            spectrum_status = "OCCLUDED_GAPS_EXCEED_3_FRAMES"
        else:
            spectrum_status = "VALID" if active_valid_fraction == 1.0 else "INTERPOLATED_SHORT_GAPS"
            dx_series = _interpolate_short_gaps(active_trace_px[:, 0], active_mask)
            x_res = analyse_displacement(
                timestamps,
                dx_series,
                min_frequency_hz=min_frequency_hz,
                max_frequency_hz=max_frequency_hz,
                nperseg=nperseg,
                max_tolerated_gap_ratio=2.5 if is_override else 1.5,
            )
            x_qual = classify_signal_quality(x_res, mean_phase_response=mean_zncc)
            x_axis_summary = {
                "dominant_frequency_hz": x_res.dominant_frequency_hz,
                "rms_displacement_px": x_res.rms_px,
                "peak_to_median_db": x_res.peak_to_median_db,
                "signal_quality": x_qual,
            }
            if t_idx is not None and disp_mm_targets is not None:
                dx_mm_series = _interpolate_short_gaps(disp_mm_targets[t_idx, :, 0], active_mask)
                x_mm_res = analyse_displacement(
                    timestamps,
                    dx_mm_series,
                    min_frequency_hz=min_frequency_hz,
                    max_frequency_hz=max_frequency_hz,
                    nperseg=nperseg,
                    max_tolerated_gap_ratio=2.5 if is_override else 1.5,
                )
                x_axis_summary["rms_displacement_mm"] = float(x_mm_res.rms_px)
                x_axis_summary["rms_displacement_um"] = float(x_mm_res.rms_px * 1000.0)

            if spec.dof_mode == "2D_FULL":
                dy_series = _interpolate_short_gaps(active_trace_px[:, 1], active_mask)
                y_res = analyse_displacement(
                    timestamps,
                    dy_series,
                    min_frequency_hz=min_frequency_hz,
                    max_frequency_hz=max_frequency_hz,
                    nperseg=nperseg,
                    max_tolerated_gap_ratio=2.5 if is_override else 1.5,
                )
                y_qual = classify_signal_quality(y_res, mean_phase_response=mean_zncc)
                y_axis_summary = {
                    "dominant_frequency_hz": y_res.dominant_frequency_hz,
                    "rms_displacement_px": y_res.rms_px,
                    "peak_to_median_db": y_res.peak_to_median_db,
                    "signal_quality": y_qual,
                }
                if t_idx is not None and disp_mm_targets is not None:
                    dy_mm_series = _interpolate_short_gaps(disp_mm_targets[t_idx, :, 1], active_mask)
                    y_mm_res = analyse_displacement(
                        timestamps,
                        dy_mm_series,
                        min_frequency_hz=min_frequency_hz,
                        max_frequency_hz=max_frequency_hz,
                        nperseg=nperseg,
                        max_tolerated_gap_ratio=2.5 if is_override else 1.5,
                    )
                    y_axis_summary["rms_displacement_mm"] = float(y_mm_res.rms_px)
                    y_axis_summary["rms_displacement_um"] = float(y_mm_res.rms_px * 1000.0)

        sensor_summaries.append(
            {
                "spec": spec_for_summary.to_dict(),
                "texture_score": mesh.texture_scores[m].to_dict(),
                "unobservable_axis_reason": ts.unobservable_axis_reasons[m],
                "valid_frame_fraction": valid_fraction,
                "max_invalid_gap_frames": max_gap,
                "mean_valid_zncc": mean_zncc,
                "contaminated_anchor": spec.sensor_id in ego_res.contaminated_anchor_ids,
                "spectrum_status": spectrum_status,
                "x_axis": x_axis_summary,
                "y_axis": y_axis_summary,
            }
        )

    result: dict[str, Any] = {
        "video": str(video_path),
        "fps_used": fps,
        "frames_analysed": n_frames,
        "duration_s": duration_s,
        "timestamp_source": timestamp_source,
        "acquisition_metadata": acq_meta.to_dict(),
        "frequency_envelope": freq_env.to_dict(),
        "temporal_stability": stability.to_dict(),
        "calibration": calibration.to_dict() if calibration is not None else None,
        "ego_motion": ego_res.to_dict(include_arrays=False),
        "target_sensor_ids": target_sensor_ids,
        "sensors": sensor_summaries,
        "timeseries": ts,
        "ego_compensated_px": ego_res.compensated_px,
        "disp_mm": disp_mm_targets,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        summary_file = out_path / f"{video_path.stem}_mesh_summary.json"
        non_json_keys = {"timeseries", "ego_compensated_px", "disp_mm"}
        serializable = {k: v for k, v in result.items() if k not in non_json_keys}
        summary_file.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
        result["summary_json_path"] = str(summary_file)

    return result
