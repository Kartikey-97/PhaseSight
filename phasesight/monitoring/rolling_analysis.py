from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import datetime
import math
import time
from typing import Any, Literal, Mapping, Sequence
import numpy as np

from phasesight.analysis import (
    analyse_displacement,
    classify_signal_quality,
    compute_calibrated_axis_metrics,
    is_anchor_contaminated,
    max_false_run,
    summarise_axis_trace,
)
from phasesight.baseline import BaselineRecord, SpatialBaseline, evaluate_run_against_baseline
from phasesight.calibration.jacobian import (
    resolve_1d_projection_unit_vector,
    transform_displacement_px_to_mm,
    try_compute_local_jacobian,
)
from phasesight.calibration.planar import project_px_to_mm
from phasesight.capture import (
    CaptureStabilityReport,
    acquisition_metadata_from_stability,
    calculate_timestamp_stability,
    compute_frequency_envelope,
)
from phasesight.diagnostics.spatial_rules import evaluate_spatial_physics
from phasesight.ego_motion.compensator import compensate_ego_motion
from phasesight.metrology.uncertainty import evaluate_mesh_metrology
from phasesight.modal.csd import CrossSpectralResult, compute_csd_matrix
from phasesight.modal.ods import extract_ods
from phasesight.monitoring.ring_buffer import BufferSnapshot, MeshBufferSnapshot
from phasesight.tracker import ROI
from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries
from phasesight.virtual_sensors.models import CameraCalibration, OdsResult, VirtualSensorSpec
from phasesight.virtual_sensors.selector import TextureScore


@dataclass(frozen=True)
class RollingAxisMetrics:
    available: bool
    dominant_frequency_hz: float | None
    rms_displacement_px: float | None
    peak_to_median_db: float | None
    second_harmonic_ratio: float | None
    frequency_resolution_hz: float | None
    sampling_rate_hz: float | None
    signal_quality: str  # "BUFFERING" | "VALID" | "LOW_SIGNAL" | "CONTAMINATED" | "DEGRADED"
    anchor_contaminated: bool
    anchor_dominant_frequency_hz: float | None
    anchor_peak_to_median_db: float | None
    target_dominant_frequency_hz: float | None
    rms_displacement_mm: float | None = None
    rms_displacement_um: float | None = None
    estimated_velocity_mm_s: float | None = None


@dataclass(frozen=True)
class RollingAnalysisResult:
    state: str  # "BUFFERING" | "WARMING_UP" | "ACTIVE" | "DEGRADED"
    buffer_filled: int
    buffer_capacity: int
    required_warmup_samples: int
    window_duration_s: float
    valid_ratio: float
    measured_fps: float
    nyquist_hz: float
    usable_max_hz: float
    timebase_source: str
    timing_status: str
    jitter_ratio: float | None
    dropped_frames: int | None
    nperseg_used: int
    x_axis: RollingAxisMetrics
    y_axis: RollingAxisMetrics
    frequencies_hz: list[float]
    x_psd: list[float]
    y_psd: list[float]
    mean_min_phase_response: float | None
    baseline_assessment: dict | None
    warnings: list[str]
    should_reset_buffer: bool
    mean_target_response: float | None = None
    mean_anchor_response: float | None = None
    scale_calibration: dict[str, Any] | None = None


def select_adaptive_nperseg(
    fs: float,
    nperseg_override: int | None = None,
    target_segment_s: float = 2.5,
) -> int:
    """Select appropriate Welch nperseg segment size for the estimated sampling rate."""
    if nperseg_override is not None:
        return max(32, int(nperseg_override))
    if fs >= 200.0:
        return 256  # exact parity with 500 FPS rotor benchmark

    for cand in (256, 128, 64, 32):
        if cand / fs <= target_segment_s:
            return cand
    return 32


def _unavailable_axis_metrics(signal_quality: str = "BUFFERING") -> RollingAxisMetrics:
    return RollingAxisMetrics(
        available=False,
        dominant_frequency_hz=None,
        rms_displacement_px=None,
        peak_to_median_db=None,
        second_harmonic_ratio=None,
        frequency_resolution_hz=None,
        sampling_rate_hz=None,
        signal_quality=signal_quality,
        anchor_contaminated=False,
        anchor_dominant_frequency_hz=None,
        anchor_peak_to_median_db=None,
        target_dominant_frequency_hz=None,
    )


def analyze_rolling_window(
    snapshot: BufferSnapshot,
    *,
    expected_fps: float = 30.0,
    timebase_source: str = "measured",
    nperseg_override: int | None = None,
    min_frequency_hz: float = 0.5,
    max_frequency_hz: float | None = None,
    target_roi: ROI | None = None,
    anchor_roi: ROI | None = None,
    baseline: BaselineRecord | None = None,
    scale_calibration: dict[str, Any] | None = None,
) -> RollingAnalysisResult:
    """Analyze a rolling window of motion samples into online vibration metrics."""
    warnings: list[str] = []
    buffer_filled = snapshot.count
    buffer_capacity = snapshot.capacity

    # 1. Preliminary sampling rate estimation to choose nperseg
    if timebase_source == "explicit_fps_override":
        fs_est = float(expected_fps)
    elif snapshot.count >= 2:
        dt_prelim = np.diff(snapshot.timestamps_s)
        median_dt_prelim = float(np.median(dt_prelim)) if len(dt_prelim) > 0 else 0.0
        fs_est = (1.0 / median_dt_prelim) if median_dt_prelim > 0 else float(expected_fps)
    else:
        fs_est = float(expected_fps)

    nperseg = select_adaptive_nperseg(fs_est, nperseg_override=nperseg_override)
    required_warmup_samples = 2 * nperseg

    # 2. Adaptive Active Analysis Window:
    # min(snapshot.count, max(2 * nperseg, 3 * nperseg)) capped at snapshot.capacity
    target_active_samples = min(snapshot.capacity, max(2 * nperseg, 3 * nperseg))
    active_window_samples = min(snapshot.count, target_active_samples)
    slice_start = snapshot.count - active_window_samples

    active_timestamps = snapshot.timestamps_s[slice_start:]
    active_rel_dx = snapshot.relative_dx_px[slice_start:]
    active_rel_dy = snapshot.relative_dy_px[slice_start:]
    active_anc_dx = snapshot.anchor_dx_px[slice_start:]
    active_anc_dy = snapshot.anchor_dy_px[slice_start:]
    active_tgt_dx = snapshot.target_dx_px[slice_start:]
    active_tgt_dy = snapshot.target_dy_px[slice_start:]
    active_tgt_resp = snapshot.target_response[slice_start:]
    active_anc_resp = snapshot.anchor_response[slice_start:]
    active_valid = snapshot.valid[slice_start:]

    n_active = len(active_timestamps)
    active_valid_ratio = float(np.mean(active_valid)) if n_active > 0 else 0.0
    active_duration_s = (
        float(active_timestamps[-1] - active_timestamps[0]) if n_active > 1 else 0.0
    )

    if n_active > 0:
        min_resp = np.minimum(active_tgt_resp, active_anc_resp)
        mean_min_phase_resp = float(np.mean(min_resp))
        mean_target_resp = float(np.mean(active_tgt_resp))
        mean_anchor_resp = float(np.mean(active_anc_resp))
    else:
        mean_min_phase_resp = None
        mean_target_resp = None
        mean_anchor_resp = None

    # 3. Principled Live-Stream Timing Gate on Active Window
    large_gap_count = 0
    drop_fraction = 0.0
    dropped_frames = None
    jitter_ratio = None
    max_tolerated_gap_ratio = 1.5
    max_tolerated_jitter = 0.15

    if timebase_source == "explicit_fps_override":
        measured_fps = float(expected_fps)
        timing_status = "ASSUMED_UNIFORM"
    else:
        if n_active >= 2:
            dt = np.diff(active_timestamps)
            has_non_monotonic = bool(np.any(dt <= 0))
            median_dt = float(np.median(dt)) if len(dt) > 0 else 0.0
            measured_fps = (1.0 / median_dt) if median_dt > 0 else float(expected_fps)

            if n_active < 32:
                if has_non_monotonic:
                    timing_status = "REJECTED_UNSTABLE"
                else:
                    timing_status = "BUFFERING"
            else:
                stability_report = calculate_timestamp_stability(
                    active_timestamps, nominal_fps=expected_fps
                )
                large_gap_count = stability_report.large_gap_count
                raw_dropped_count = stability_report.dropped_frames_count or 0
                raw_jitter = (
                    float(stability_report.jitter_ratio)
                    if np.isfinite(stability_report.jitter_ratio)
                    else 0.0
                )
                drop_fraction = float(raw_dropped_count) / max(1, n_active - 1)
                dropped_frames = raw_dropped_count
                jitter_ratio = raw_jitter

                # Hard DEGRADED: burst stall (> 2.5x median dt), non-monotonic, severe jitter (>= 0.22), or excessive drops (> 8%)
                is_hard_unstable = (
                    large_gap_count > 0
                    or has_non_monotonic
                    or raw_jitter >= 0.22
                    or drop_fraction > 0.08
                )

                if is_hard_unstable:
                    timing_status = "REJECTED_UNSTABLE"
                elif (
                    large_gap_count == 0
                    and drop_fraction <= 0.08
                    and raw_jitter < 0.22
                    and (raw_dropped_count > 0 or raw_jitter >= 0.05)
                ):
                    timing_status = "WARNING_JITTER"
                    warnings.append(
                        f"Minor browser frame jitter/skips ({drop_fraction:.1%} drops, jitter={raw_jitter:.1%}) — resampled onto uniform grid"
                    )
                    max_tolerated_gap_ratio = 2.5
                    max_tolerated_jitter = 0.22
                else:
                    timing_status = "STABLE"
        else:
            measured_fps = float(expected_fps)
            timing_status = "BUFFERING"

    fs = measured_fps if measured_fps > 0 else float(expected_fps)
    nyquist_hz = fs / 2.0
    usable_max_hz = min(
        max_frequency_hz if max_frequency_hz is not None else nyquist_hz * 0.9,
        nyquist_hz * 0.95,
    )

    is_severe_timing = (
        (timing_status == "REJECTED_UNSTABLE" and n_active >= 32)
        or (n_active >= 2 and np.any(np.diff(active_timestamps) <= 0))
        or large_gap_count > 0
    )
    if is_severe_timing:
        should_reset = large_gap_count > 0
        warnings.append(
            f"Severe timestamp instability detected (status={timing_status}, large_gap_count={large_gap_count})."
        )
        return RollingAnalysisResult(
            state="DEGRADED",
            buffer_filled=buffer_filled,
            buffer_capacity=buffer_capacity,
            required_warmup_samples=required_warmup_samples,
            window_duration_s=active_duration_s,
            valid_ratio=active_valid_ratio,
            measured_fps=measured_fps,
            nyquist_hz=nyquist_hz,
            usable_max_hz=usable_max_hz,
            timebase_source=timebase_source,
            timing_status=timing_status,
            jitter_ratio=jitter_ratio,
            dropped_frames=dropped_frames,
            nperseg_used=nperseg,
            x_axis=_unavailable_axis_metrics("DEGRADED"),
            y_axis=_unavailable_axis_metrics("DEGRADED"),
            frequencies_hz=[],
            x_psd=[],
            y_psd=[],
            mean_min_phase_response=mean_min_phase_resp,
            baseline_assessment=None,
            warnings=warnings,
            should_reset_buffer=should_reset,
            mean_target_response=mean_target_resp,
            mean_anchor_response=mean_anchor_resp,
        )

    if buffer_filled < nperseg:
        return RollingAnalysisResult(
            state="BUFFERING",
            buffer_filled=buffer_filled,
            buffer_capacity=buffer_capacity,
            required_warmup_samples=required_warmup_samples,
            window_duration_s=active_duration_s,
            valid_ratio=active_valid_ratio,
            measured_fps=measured_fps,
            nyquist_hz=nyquist_hz,
            usable_max_hz=usable_max_hz,
            timebase_source=timebase_source,
            timing_status=timing_status,
            jitter_ratio=jitter_ratio,
            dropped_frames=dropped_frames,
            nperseg_used=nperseg,
            x_axis=_unavailable_axis_metrics("BUFFERING"),
            y_axis=_unavailable_axis_metrics("BUFFERING"),
            frequencies_hz=[],
            x_psd=[],
            y_psd=[],
            mean_min_phase_response=mean_min_phase_resp,
            baseline_assessment=None,
            warnings=warnings,
            should_reset_buffer=False,
            mean_target_response=mean_target_resp,
            mean_anchor_response=mean_anchor_resp,
        )

    if active_valid_ratio < 0.85:
        rejection_reasons = []
        if mean_target_resp is not None and mean_target_resp < 0.15:
            rejection_reasons.append(f"target_low_response ({mean_target_resp:.2f} < 0.15)")
        elif n_active > 0 and np.count_nonzero(active_tgt_resp < 0.15) > 0:
            rejection_reasons.append(f"target_low_response ({mean_target_resp:.2f} < 0.15)" if mean_target_resp is not None else "target_low_response")

        if mean_anchor_resp is not None and mean_anchor_resp < 0.15:
            rejection_reasons.append(f"anchor_low_response ({mean_anchor_resp:.2f} < 0.15)")
        elif n_active > 0 and np.count_nonzero(active_anc_resp < 0.15) > 0:
            rejection_reasons.append(f"anchor_low_response ({mean_anchor_resp:.2f} < 0.15)" if mean_anchor_resp is not None else "anchor_low_response")

        if not rejection_reasons:
            rejection_reasons.append(f"correlation_peak_low ({mean_min_phase_resp:.2f} < 0.15)" if mean_min_phase_resp is not None else "insufficient response")

        reason_str = "; ".join(rejection_reasons)
        warnings.append(
            f"Low tracking validity ({active_valid_ratio:.1%} < 85.0%): {reason_str} — place ROIs on sharp high-contrast edges and keep camera/target rigid"
        )
        return RollingAnalysisResult(
            state="DEGRADED",
            buffer_filled=buffer_filled,
            buffer_capacity=buffer_capacity,
            required_warmup_samples=required_warmup_samples,
            window_duration_s=active_duration_s,
            valid_ratio=active_valid_ratio,
            measured_fps=measured_fps,
            nyquist_hz=nyquist_hz,
            usable_max_hz=usable_max_hz,
            timebase_source=timebase_source,
            timing_status=timing_status,
            jitter_ratio=jitter_ratio,
            dropped_frames=dropped_frames,
            nperseg_used=nperseg,
            x_axis=_unavailable_axis_metrics("DEGRADED"),
            y_axis=_unavailable_axis_metrics("DEGRADED"),
            frequencies_hz=[],
            x_psd=[],
            y_psd=[],
            mean_min_phase_response=mean_min_phase_resp,
            baseline_assessment=None,
            warnings=warnings,
            should_reset_buffer=False,
            mean_target_response=mean_target_resp,
            mean_anchor_response=mean_anchor_resp,
        )

    rel_dx = active_rel_dx.copy()
    rel_dy = active_rel_dy.copy()
    anc_dx = active_anc_dx.copy()
    anc_dy = active_anc_dy.copy()
    tgt_dx = active_tgt_dx.copy()
    tgt_dy = active_tgt_dy.copy()
    timestamps = active_timestamps.copy()

    if active_valid_ratio < 1.0:
        warnings.append(
            f"Tracking valid ratio is {active_valid_ratio:.1%}. Interpolated missing samples."
        )
        valid_idx = np.flatnonzero(active_valid)
        all_idx = np.arange(n_active)
        rel_dx = np.interp(all_idx, valid_idx, rel_dx[valid_idx])
        rel_dy = np.interp(all_idx, valid_idx, rel_dy[valid_idx])
        anc_dx = np.interp(all_idx, valid_idx, anc_dx[valid_idx])
        anc_dy = np.interp(all_idx, valid_idx, anc_dy[valid_idx])
        tgt_dx = np.interp(all_idx, valid_idx, tgt_dx[valid_idx])
        tgt_dy = np.interp(all_idx, valid_idx, tgt_dy[valid_idx])

    analysis_gap_ratio = (
        2.5 if timebase_source != "explicit_fps_override" else max_tolerated_gap_ratio
    )
    analysis_jitter = (
        0.22 if timebase_source != "explicit_fps_override" else max_tolerated_jitter
    )

    try:
        rel_x_res = analyse_displacement(
            timestamps,
            rel_dx,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
        rel_y_res = analyse_displacement(
            timestamps,
            rel_dy,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
        anc_x_res = analyse_displacement(
            timestamps,
            anc_dx,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
        anc_y_res = analyse_displacement(
            timestamps,
            anc_dy,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
        tgt_x_res = analyse_displacement(
            timestamps,
            tgt_dx,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
        tgt_y_res = analyse_displacement(
            timestamps,
            tgt_dy,
            min_frequency_hz=min_frequency_hz,
            max_frequency_hz=usable_max_hz,
            nperseg=nperseg,
            max_tolerated_gap_ratio=analysis_gap_ratio,
            max_tolerated_jitter=analysis_jitter,
        )
    except ValueError as exc:
        warnings.append(f"Spectral analysis failed: {exc}")
        return RollingAnalysisResult(
            state="DEGRADED",
            buffer_filled=buffer_filled,
            buffer_capacity=buffer_capacity,
            required_warmup_samples=required_warmup_samples,
            window_duration_s=active_duration_s,
            valid_ratio=active_valid_ratio,
            measured_fps=measured_fps,
            nyquist_hz=nyquist_hz,
            usable_max_hz=usable_max_hz,
            timebase_source=timebase_source,
            timing_status=timing_status,
            jitter_ratio=jitter_ratio,
            dropped_frames=dropped_frames,
            nperseg_used=nperseg,
            x_axis=_unavailable_axis_metrics("DEGRADED"),
            y_axis=_unavailable_axis_metrics("DEGRADED"),
            frequencies_hz=[],
            x_psd=[],
            y_psd=[],
            mean_min_phase_response=mean_min_phase_resp,
            baseline_assessment=None,
            warnings=warnings,
            should_reset_buffer=False,
            mean_target_response=mean_target_resp,
            mean_anchor_response=mean_anchor_resp,
        )

    x_contam = is_anchor_contaminated(rel_x_res, anc_x_res)
    y_contam = is_anchor_contaminated(rel_y_res, anc_y_res)

    x_qual = classify_signal_quality(
        rel_x_res, mean_phase_response=mean_min_phase_resp
    )
    y_qual = classify_signal_quality(
        rel_y_res, mean_phase_response=mean_min_phase_resp
    )

    x_sig_qual = "CONTAMINATED" if x_contam else x_qual
    y_sig_qual = "CONTAMINATED" if y_contam else y_qual

    x_cal = compute_calibrated_axis_metrics(
        float(rel_x_res.rms_px),
        float(rel_x_res.dominant_frequency_hz),
        x_sig_qual,
        scale_calibration,
    )
    y_cal = compute_calibrated_axis_metrics(
        float(rel_y_res.rms_px),
        float(rel_y_res.dominant_frequency_hz),
        y_sig_qual,
        scale_calibration,
    )

    x_metrics = RollingAxisMetrics(
        available=True,
        dominant_frequency_hz=float(rel_x_res.dominant_frequency_hz),
        rms_displacement_px=float(rel_x_res.rms_px),
        peak_to_median_db=float(rel_x_res.peak_to_median_db),
        second_harmonic_ratio=rel_x_res.second_harmonic_ratio,
        frequency_resolution_hz=float(rel_x_res.frequency_resolution_hz),
        sampling_rate_hz=float(rel_x_res.sampling_rate_hz),
        signal_quality=x_sig_qual,
        anchor_contaminated=x_contam,
        anchor_dominant_frequency_hz=float(anc_x_res.dominant_frequency_hz),
        anchor_peak_to_median_db=float(anc_x_res.peak_to_median_db),
        target_dominant_frequency_hz=float(tgt_x_res.dominant_frequency_hz),
        rms_displacement_mm=x_cal["rms_displacement_mm"],
        rms_displacement_um=x_cal["rms_displacement_um"],
        estimated_velocity_mm_s=x_cal["estimated_velocity_mm_s"],
    )

    y_metrics = RollingAxisMetrics(
        available=True,
        dominant_frequency_hz=float(rel_y_res.dominant_frequency_hz),
        rms_displacement_px=float(rel_y_res.rms_px),
        peak_to_median_db=float(rel_y_res.peak_to_median_db),
        second_harmonic_ratio=rel_y_res.second_harmonic_ratio,
        frequency_resolution_hz=float(rel_y_res.frequency_resolution_hz),
        sampling_rate_hz=float(rel_y_res.sampling_rate_hz),
        signal_quality=y_sig_qual,
        anchor_contaminated=y_contam,
        anchor_dominant_frequency_hz=float(anc_y_res.dominant_frequency_hz),
        anchor_peak_to_median_db=float(anc_y_res.peak_to_median_db),
        target_dominant_frequency_hz=float(tgt_y_res.dominant_frequency_hz),
        rms_displacement_mm=y_cal["rms_displacement_mm"],
        rms_displacement_um=y_cal["rms_displacement_um"],
        estimated_velocity_mm_s=y_cal["estimated_velocity_mm_s"],
    )

    if buffer_filled < 2 * nperseg:
        state = "WARMING_UP"
        warnings.append(
            f"Warming up: buffer contains {buffer_filled} samples (< 2 * nperseg = {2 * nperseg}). "
            "Preliminary spectral estimate with fewer than 3 Welch segments."
        )
    else:
        state = "ACTIVE"

    baseline_assessment = None
    if (
        baseline is not None
        and state == "ACTIVE"
        and target_roi is not None
        and anchor_roi is not None
    ):
        try:
            summary_dict = {
                "x_axis": {
                    "dominant_frequency_hz": x_metrics.dominant_frequency_hz,
                    "rms_displacement_px": x_metrics.rms_displacement_px,
                    "peak_to_median_db": x_metrics.peak_to_median_db,
                    "second_harmonic_ratio": x_metrics.second_harmonic_ratio,
                    "signal_quality": x_metrics.signal_quality,
                },
                "y_axis": {
                    "dominant_frequency_hz": y_metrics.dominant_frequency_hz,
                    "rms_displacement_px": y_metrics.rms_displacement_px,
                    "peak_to_median_db": y_metrics.peak_to_median_db,
                    "second_harmonic_ratio": y_metrics.second_harmonic_ratio,
                    "signal_quality": y_metrics.signal_quality,
                },
                "target_roi_xywh": {
                    "x": int(target_roi.x),
                    "y": int(target_roi.y),
                    "width": int(target_roi.width),
                    "height": int(target_roi.height),
                },
                "anchor_roi_xywh": {
                    "x": int(anchor_roi.x),
                    "y": int(anchor_roi.y),
                    "width": int(anchor_roi.width),
                    "height": int(anchor_roi.height),
                },
                "fps_used": float(fs),
                "sampling_rate_hz": float(fs),
            }
            eval_axis = "both"
            curr_x_valid = x_metrics.signal_quality == "VALID"
            curr_y_valid = y_metrics.signal_quality == "VALID"
            if curr_x_valid and not curr_y_valid:
                eval_axis = "x"
            elif curr_y_valid and not curr_x_valid:
                eval_axis = "y"

            eval_res = evaluate_run_against_baseline(
                summary_dict, baseline, axis=eval_axis
            )
            baseline_assessment = eval_res.to_dict()
            baseline_assessment["overall_status"] = eval_res.status
            dev_zs = [
                abs(v.get("z_robust", 0.0))
                for v in baseline_assessment.get("deviations", {}).values()
                if v and v.get("z_robust") is not None
            ]
            baseline_assessment["max_z_score"] = (
                max(dev_zs) if dev_zs else 0.0
            )
        except Exception as exc:
            warnings.append(f"Baseline assessment failed: {exc}")

    return RollingAnalysisResult(
        state=state,
        buffer_filled=buffer_filled,
        buffer_capacity=buffer_capacity,
        required_warmup_samples=required_warmup_samples,
        window_duration_s=active_duration_s,
        valid_ratio=active_valid_ratio,
        measured_fps=measured_fps,
        nyquist_hz=nyquist_hz,
        usable_max_hz=usable_max_hz,
        timebase_source=timebase_source,
        timing_status=timing_status,
        jitter_ratio=jitter_ratio,
        dropped_frames=dropped_frames,
        nperseg_used=nperseg,
        x_axis=x_metrics,
        y_axis=y_metrics,
        frequencies_hz=[float(f) for f in rel_x_res.frequencies_hz],
        x_psd=[float(p) for p in rel_x_res.psd_px2_per_hz],
        y_psd=[float(p) for p in rel_y_res.psd_px2_per_hz],
        mean_min_phase_response=mean_min_phase_resp,
        baseline_assessment=baseline_assessment,
        warnings=warnings,
        should_reset_buffer=False,
        mean_target_response=mean_target_resp,
        mean_anchor_response=mean_anchor_resp,
        scale_calibration=scale_calibration,
    )


@dataclass(frozen=True)
class MeshTelemetryPacket:
    """Compact JSON-serializable live V2 telemetry packet for real-time M<=8 mesh monitoring."""

    session_id: str
    state: str
    seq: int
    timestamp_utc: str
    buffer_filled: int
    buffer_capacity: int
    required_warmup_samples: int
    window_duration_s: float
    valid_ratio: float
    measured_fps: float
    dropped_frames: int
    jitter_ratio: float | None
    timing_status: str
    timebase_source: str
    pinned_ods_freq_hz: float | None
    active_ods_freq_hz: float | None
    ods_units: Literal["mm", "px"] | None
    validity: dict[str, Any]
    sensors: list[dict[str, Any]]
    ego_motion_summary: dict[str, Any]
    ods_live: dict[str, Any] | None
    baseline_mac: float | None
    layer1_status: str
    layer1_summary: dict[str, Any] | None
    warnings: list[str]
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize packet cleanly to JSON-compatible dict."""
        return asdict(self)


def _last_finite_xy(arr: np.ndarray, valid_mask: np.ndarray | None = None) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    vm = np.all(np.isfinite(arr), axis=1)
    if valid_mask is not None and len(valid_mask) == len(arr):
        vm = vm & np.asarray(valid_mask, dtype=bool)
    idx = np.flatnonzero(vm)
    if len(idx) == 0:
        return [0.0, 0.0]
    row = arr[int(idx[-1])]
    return [float(row[0]), float(row[1])]


def _trace_rms_xy(arr: np.ndarray, valid_mask: np.ndarray | None = None) -> float:
    if len(arr) < 2:
        return 0.0
    vm = np.all(np.isfinite(arr), axis=1)
    if valid_mask is not None and len(valid_mask) == len(arr):
        vm = vm & np.asarray(valid_mask, dtype=bool)
    if int(np.sum(vm)) < 2:
        return 0.0
    centered = arr[vm] - np.mean(arr[vm], axis=0)
    return float(math.sqrt(max(0.0, float(np.mean(np.sum(centered * centered, axis=1))))))


def _primary_axis_stats(entry: Mapping[str, Any]) -> tuple[float | None, float, str, float | None, float | None]:
    """Return (dominant_freq_hz, rms_px, signal_quality, sync_1x_freq_hz, sync_1x_amp_px)."""
    x_ax = entry.get("x_axis") if isinstance(entry.get("x_axis"), Mapping) else None
    y_ax = entry.get("y_axis") if isinstance(entry.get("y_axis"), Mapping) else None
    cands = [ax for ax in (x_ax, y_ax) if ax is not None]
    if not cands:
        spec = entry.get("spec") or {}
        if spec.get("dof_mode") == "REJECTED":
            return None, 0.0, str(entry.get("spectrum_status") or "REJECTED"), None, None
        return None, 0.0, "WARMING_UP", None, None

    valid_cands = [ax for ax in cands if ax.get("signal_quality") == "VALID"]
    pool = valid_cands if valid_cands else cands
    best = max(pool, key=lambda ax: float(ax.get("rms_displacement_px") or 0.0))
    vec_rms_px = math.sqrt(sum(float(ax.get("rms_displacement_px") or 0.0) ** 2 for ax in cands))
    f_dom = best.get("dominant_frequency_hz")
    s1_f = best.get("synchronous_1x_frequency_hz")
    s1_a = best.get("synchronous_1x_amplitude")
    return (
        float(f_dom) if f_dom is not None else None,
        float(vec_rms_px),
        str(best.get("signal_quality") or "LOW_SIGNAL"),
        float(s1_f) if s1_f is not None else None,
        float(s1_a) if s1_a is not None else None,
    )


class RollingMeshAnalyzer:
    """Throttled real-time V2 rolling analyzer producing MeshTelemetryPacket & persistable runs."""

    def __init__(
        self,
        *,
        session_id: str,
        sensors: Sequence[VirtualSensorSpec],
        texture_scores: Sequence[TextureScore],
        unobservable_axis_reasons: Sequence[str | None],
        frame_shape: tuple[int, int],
        expected_fps: float = 30.0,
        timebase_source: str = "measured",
        camera_id: str = "live_session",
        shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN",
        exposure_us: float | None = None,
        row_readout_us: float | None = None,
        calibration: CameraCalibration | None = None,
        spatial_baseline: SpatialBaseline | None = None,
        nominal_rpm: float | None = None,
        nperseg_override: int | None = None,
        min_frequency_hz: float = 0.5,
        max_frequency_hz: float | None = None,
        min_valid_frame_fraction: float = 0.5,
        analysis_interval_s: float = 0.5,
        min_frame_stride: int = 15,
        window_frames: int | None = None,
        pinned_ods_freq_hz: float | None = None,
        sensor_groups: Mapping[str, str] | None = None,
    ) -> None:
        self.session_id = str(session_id)
        self.sensors = list(sensors)
        self.texture_scores = list(texture_scores)
        self.unobservable_axis_reasons = list(unobservable_axis_reasons)
        self.frame_shape = (int(frame_shape[0]), int(frame_shape[1]))
        self.expected_fps = max(1.0, float(expected_fps))
        self.timebase_source = str(timebase_source)
        self.camera_id = str(camera_id)
        self.shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = shutter_mode
        self.exposure_us = float(exposure_us) if exposure_us is not None else None
        self.row_readout_us = float(row_readout_us) if row_readout_us is not None else None
        self.calibration = calibration
        self.spatial_baseline = spatial_baseline
        self.nominal_rpm = float(nominal_rpm) if nominal_rpm is not None else None
        self.nperseg_override = int(nperseg_override) if nperseg_override is not None else None
        self.min_frequency_hz = float(min_frequency_hz)
        self.max_frequency_hz = float(max_frequency_hz) if max_frequency_hz is not None else None
        self.min_valid_frame_fraction = float(min_valid_frame_fraction)
        self.analysis_interval_s = max(0.05, float(analysis_interval_s))
        self.min_frame_stride = max(1, int(min_frame_stride))
        self.window_frames = int(window_frames) if window_frames is not None else None
        self.pinned_ods_freq_hz: float | None = (
            float(pinned_ods_freq_hz) if pinned_ods_freq_hz is not None else None
        )
        self.sensor_groups = dict(sensor_groups) if sensor_groups is not None else None

        self._last_analysis_wall_s: float = 0.0
        self._last_analysis_total_seen: int = -1
        self._last_packet: MeshTelemetryPacket | None = None

    def set_pinned_ods_frequency(self, freq_hz: float | None) -> None:
        """Pin or clear the live ODS evaluation frequency and reset throttle cache."""
        if freq_hz is not None:
            val = float(freq_hz)
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"ods freq_hz must be finite and > 0, got {freq_hz}")
            self.pinned_ods_freq_hz = val
        else:
            self.pinned_ods_freq_hz = None
        self._last_analysis_total_seen = -1

    def build_persistable_mesh_result(
        self,
        snapshot: MeshBufferSnapshot,
        *,
        video_label: str = "",
        extra_ods_frequencies_hz: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Compute full V2 mesh analysis dict from a snapshot, suitable for V2 SQLite/NPZ storage."""
        computed = self._compute_snapshot(
            snapshot,
            extra_ods_frequencies_hz=extra_ods_frequencies_hz,
            include_layer1=False,
        )
        res = dict(computed["mesh_result"])
        if video_label:
            res["video"] = video_label
        return res

    def analyze(
        self,
        snapshot: MeshBufferSnapshot,
        *,
        dropped_frames: int = 0,
        extra_warnings: Sequence[str] = (),
        error_message: str | None = None,
        force: bool = False,
    ) -> MeshTelemetryPacket:
        """Return throttled MeshTelemetryPacket (reusing cache if cadence has not elapsed)."""
        now_wall = time.perf_counter()
        frames_delta = int(snapshot.total_samples_seen) - int(self._last_analysis_total_seen)
        wall_delta = now_wall - self._last_analysis_wall_s

        if (
            not force
            and self._last_packet is not None
            and wall_delta < self.analysis_interval_s
            and frames_delta < self.min_frame_stride
        ):
            return self._last_packet

        win_snap = snapshot
        if self.window_frames is not None and snapshot.count > self.window_frames:
            start = snapshot.count - self.window_frames
            win_snap = MeshBufferSnapshot(
                timestamps_s=np.ascontiguousarray(snapshot.timestamps_s[start:]),
                sensor_ids=list(snapshot.sensor_ids),
                raw_px=np.ascontiguousarray(snapshot.raw_px[:, start:, :]),
                zncc=np.ascontiguousarray(snapshot.zncc[:, start:]),
                valid_mask=np.ascontiguousarray(snapshot.valid_mask[:, start:]),
                count=int(snapshot.count - start),
                capacity=snapshot.capacity,
                valid_ratio=float(np.mean(snapshot.valid_mask[:, start:])),
                total_samples_seen=snapshot.total_samples_seen,
            )

        computed = self._compute_snapshot(
            win_snap,
            dropped_frames=dropped_frames,
            extra_warnings=extra_warnings,
            error_message=error_message,
            include_layer1=True,
        )
        packet: MeshTelemetryPacket = computed["packet"]
        self._last_analysis_wall_s = now_wall
        self._last_analysis_total_seen = int(snapshot.total_samples_seen)
        self._last_packet = packet
        return packet

    def _compute_snapshot(
        self,
        snapshot: MeshBufferSnapshot,
        *,
        dropped_frames: int = 0,
        extra_warnings: Sequence[str] = (),
        error_message: str | None = None,
        extra_ods_frequencies_hz: Sequence[float] | None = None,
        include_layer1: bool = True,
    ) -> dict[str, Any]:
        h_img, w_img = self.frame_shape
        n_frames = int(snapshot.count)
        timestamps_raw = np.asarray(snapshot.timestamps_s, dtype=np.float64)
        warnings_list: list[str] = list(extra_warnings)

        # Estimate FPS & stability cleanly across all buffer fill levels
        if n_frames >= 2:
            dt_prelim = np.diff(timestamps_raw)
            pos_dt = dt_prelim[dt_prelim > 0]
            med_dt = float(np.median(pos_dt)) if len(pos_dt) > 0 else (1.0 / self.expected_fps)
            prelim_fps = (1.0 / med_dt) if med_dt > 0.0 else self.expected_fps
        else:
            prelim_fps = self.expected_fps

        if self.timebase_source == "explicit_fps_override":
            fps = float(self.expected_fps)
            timestamps = np.arange(n_frames, dtype=np.float64) / fps if n_frames > 0 else timestamps_raw
            duration_s = float(timestamps[-1] - timestamps[0]) if n_frames >= 2 else 0.0
            stability = CaptureStabilityReport(
                total_frames=n_frames,
                duration_s=duration_s,
                nominal_fps=fps,
                measured_fps=fps,
                median_dt_s=1.0 / fps,
                mean_dt_s=1.0 / fps,
                std_dt_s=0.0,
                min_dt_s=1.0 / fps,
                max_dt_s=1.0 / fps,
                jitter_ratio=0.0,
                robust_jitter_ratio=0.0,
                dropped_frames_count=0,
                dropped_frame_indices=[],
                large_gap_count=0,
                status="ASSUMED_UNIFORM",
                status_reasons=["FPS overridden by operator (--fps)."],
            )
        elif n_frames >= 32:
            if self.timebase_source == "browser_media_time":
                stability = calculate_timestamp_stability(
                    timestamps_raw,
                    nominal_fps=self.expected_fps,
                    warning_jitter_threshold=0.10,
                    reject_jitter_threshold=0.25,
                    max_tolerated_dropped_frames=max(6, int(round(0.05 * n_frames))),
                    large_gap_ratio=5.0,
                    max_tolerated_large_gaps=2,
                )
            else:
                stability = calculate_timestamp_stability(
                    timestamps_raw, nominal_fps=self.expected_fps
                )
            timestamps = timestamps_raw
            duration_s = float(timestamps[-1] - timestamps[0])
            fps = (
                float(stability.measured_fps)
                if math.isfinite(stability.measured_fps) and stability.measured_fps > 0.0
                else prelim_fps
            )
        else:
            timestamps = timestamps_raw
            duration_s = float(timestamps[-1] - timestamps[0]) if n_frames >= 2 else 0.0
            fps = max(1.0, float(prelim_fps))
            stability = CaptureStabilityReport(
                total_frames=n_frames,
                duration_s=duration_s,
                nominal_fps=float(self.expected_fps),
                measured_fps=fps,
                median_dt_s=1.0 / fps,
                mean_dt_s=1.0 / fps,
                std_dt_s=0.0,
                min_dt_s=1.0 / fps,
                max_dt_s=1.0 / fps,
                jitter_ratio=0.0,
                robust_jitter_ratio=0.0,
                dropped_frames_count=0,
                dropped_frame_indices=[],
                large_gap_count=0,
                status="WARNING_JITTER",
                status_reasons=[f"Buffering telemetry ({n_frames}/32 frames before spectral estimation)."],
            )

        y_centers = [s.ref_center_px[1] for s in self.sensors]
        max_span_y = float(max(y_centers) - min(y_centers)) if len(y_centers) >= 2 else 0.0
        acq_meta = acquisition_metadata_from_stability(
            stability,
            camera_id=self.camera_id,
            width=w_img,
            height=h_img,
            shutter_mode=self.shutter_mode,
            exposure_us=self.exposure_us,
            row_readout_us=self.row_readout_us,
        )
        freq_env = compute_frequency_envelope(
            acq_meta,
            window_duration_s=max(duration_s, 1.0 / max(fps, 1.0)),
            max_vertical_sensor_span_px=max_span_y,
        )

        adaptive_nperseg = select_adaptive_nperseg(fps, nperseg_override=self.nperseg_override)
        required_warmup = max(32, min(int(snapshot.capacity), 2 * adaptive_nperseg))
        nperseg_eff = max(16, min(int(adaptive_nperseg), max(16, n_frames)))

        ts = VirtualSensorTimeSeries(
            timestamps_s=timestamps,
            sensor_ids=[s.sensor_id for s in self.sensors],
            roles=[s.role for s in self.sensors],
            raw_px=snapshot.raw_px,
            zncc=snapshot.zncc,
            valid_mask=snapshot.valid_mask,
            dof_mode=[s.dof_mode for s in self.sensors],
            valid_axis=[s.valid_axis_unit for s in self.sensors],
            texture_scores=list(self.texture_scores),
            resolved_bboxes_xywh=[s.bbox_xywh for s in self.sensors],
            unobservable_axis_reasons=list(self.unobservable_axis_reasons),
        )

        target_pos_by_sensor: dict[str, int] = {}
        target_sensor_ids: list[str] = []
        for s in self.sensors:
            if s.role == "TARGET":
                target_pos_by_sensor[s.sensor_id] = len(target_sensor_ids)
                target_sensor_ids.append(s.sensor_id)

        ego_res = compensate_ego_motion(ts, self.sensors, calibration=self.calibration)
        has_physical_cal = self.calibration is not None and self.calibration.level in (
            "PLANAR_CALIBRATED",
            "SCALAR_LEGACY",
        )
        disp_mm_targets: np.ndarray | None = (
            np.full((len(target_sensor_ids), n_frames, 2), np.nan, dtype=np.float64)
            if has_physical_cal and target_sensor_ids and n_frames > 0
            else None
        )

        sensor_summaries: list[dict[str, Any]] = []
        gap_ratio = 2.5 if self.timebase_source in ("explicit_fps_override", "browser_media_time", "rtsp_arrival_clock") else 1.5

        for m, spec in enumerate(self.sensors):
            mask = ts.valid_mask[m] if n_frames > 0 else np.empty(0, dtype=bool)
            valid_fraction = float(np.mean(mask)) if n_frames > 0 else 0.0
            max_gap = max_false_run(mask) if n_frames > 0 else 0
            mean_zncc = float(np.mean(ts.zncc[m, mask])) if (n_frames > 0 and np.any(mask)) else 0.0

            spec_for_summary = spec
            j_geom: np.ndarray | None = None
            if has_physical_cal and self.calibration is not None:
                phys_pos = project_px_to_mm(spec.ref_center_px, self.calibration)
                j_geom = try_compute_local_jacobian(spec.ref_center_px, self.calibration)
                spec_for_summary = replace(
                    spec,
                    physical_pos_mm=(float(phys_pos[0]), float(phys_pos[1])),
                    local_jacobian_mm_per_px=j_geom.tolist() if j_geom is not None else None,
                )

            t_idx = target_pos_by_sensor.get(spec.sensor_id)
            if t_idx is not None:
                active_trace_px = ego_res.compensated_px[t_idx]
                active_mask = mask & np.all(np.isfinite(active_trace_px), axis=1) if n_frames > 0 else mask
                active_valid_fraction = float(np.mean(active_mask)) if n_frames > 0 else 0.0
                active_max_gap = max_false_run(active_mask) if n_frames > 0 else 0
                if disp_mm_targets is not None and self.calibration is not None and n_frames > 0:
                    valid_rows = np.all(np.isfinite(active_trace_px), axis=1)
                    if np.any(valid_rows):
                        mapped_mm, _ = transform_displacement_px_to_mm(
                            active_trace_px[valid_rows], spec.ref_center_px, self.calibration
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
                spectrum_status = (
                    self.texture_scores[m].classification
                    if m < len(self.texture_scores)
                    else "REJECTED_LOW_TEXTURE"
                )
            elif n_frames < 32:
                spectrum_status = "BUFFERING"
            elif stability.status == "REJECTED_UNSTABLE":
                spectrum_status = "TIMING_REJECTED"
            elif active_valid_fraction < self.min_valid_frame_fraction or int(np.sum(active_mask)) < 32:
                spectrum_status = "INSUFFICIENT_VALID_FRAMES"
            elif active_max_gap > 3:
                spectrum_status = "OCCLUDED_GAPS_EXCEED_3_FRAMES"
            else:
                spectrum_status = "VALID" if active_valid_fraction == 1.0 else "INTERPOLATED_SHORT_GAPS"
                has_mm = t_idx is not None and disp_mm_targets is not None
                try:
                    if spec.dof_mode == "1D_DIRECTIONAL":
                        if spec.valid_axis_unit is not None:
                            ux, uy = float(spec.valid_axis_unit[0]), float(spec.valid_axis_unit[1])
                            n_e = math.hypot(ux, uy)
                            ux, uy = (ux / n_e, uy / n_e) if n_e > 1e-9 else (1.0, 0.0)
                        else:
                            ux, uy = 1.0, 0.0
                        trace_1d_px = active_trace_px[:, 0] * ux + active_trace_px[:, 1] * uy
                        trace_1d_mm: np.ndarray | None = None
                        if has_mm:
                            assert disp_mm_targets is not None and t_idx is not None
                            if j_geom is not None:
                                v_mm = j_geom @ np.array([ux, uy], dtype=np.float64)
                                v_nrm = float(np.linalg.norm(v_mm))
                                if v_nrm > 1e-12:
                                    u_mm = v_mm / v_nrm
                                    trace_1d_mm = (
                                        disp_mm_targets[t_idx, :, 0] * float(u_mm[0])
                                        + disp_mm_targets[t_idx, :, 1] * float(u_mm[1])
                                    )
                            if trace_1d_mm is None:
                                trace_1d_mm = disp_mm_targets[t_idx, :, 0] * ux + disp_mm_targets[t_idx, :, 1] * uy
                        ego_1d_px = (
                            ego_res.ego_predicted_px[t_idx, :, 0] * ux
                            + ego_res.ego_predicted_px[t_idx, :, 1] * uy
                            if t_idx is not None and ego_res.used_anchor_ids
                            else None
                        )
                        summary_1d = summarise_axis_trace(
                            timestamps,
                            trace_1d_px,
                            active_mask,
                            mean_zncc,
                            min_frequency_hz=self.min_frequency_hz,
                            max_frequency_hz=self.max_frequency_hz,
                            nperseg=nperseg_eff,
                            max_tolerated_gap_ratio=gap_ratio,
                            trace_mm=trace_1d_mm,
                            anchor_trace_px=ego_1d_px,
                            nominal_rpm=self.nominal_rpm,
                        )
                        if abs(ux) >= abs(uy):
                            x_axis_summary = summary_1d
                        else:
                            y_axis_summary = summary_1d
                    else:
                        ego_x_px = (
                            ego_res.ego_predicted_px[t_idx, :, 0]
                            if t_idx is not None and ego_res.used_anchor_ids
                            else None
                        )
                        ego_y_px = (
                            ego_res.ego_predicted_px[t_idx, :, 1]
                            if t_idx is not None and ego_res.used_anchor_ids
                            else None
                        )
                        x_axis_summary = summarise_axis_trace(
                            timestamps,
                            active_trace_px[:, 0],
                            active_mask,
                            mean_zncc,
                            min_frequency_hz=self.min_frequency_hz,
                            max_frequency_hz=self.max_frequency_hz,
                            nperseg=nperseg_eff,
                            max_tolerated_gap_ratio=gap_ratio,
                            trace_mm=disp_mm_targets[t_idx, :, 0] if has_mm else None,  # type: ignore[index]
                            anchor_trace_px=ego_x_px,
                            nominal_rpm=self.nominal_rpm,
                        )
                        y_axis_summary = summarise_axis_trace(
                            timestamps,
                            active_trace_px[:, 1],
                            active_mask,
                            mean_zncc,
                            min_frequency_hz=self.min_frequency_hz,
                            max_frequency_hz=self.max_frequency_hz,
                            nperseg=nperseg_eff,
                            max_tolerated_gap_ratio=gap_ratio,
                            trace_mm=disp_mm_targets[t_idx, :, 1] if has_mm else None,  # type: ignore[index]
                            anchor_trace_px=ego_y_px,
                            nominal_rpm=self.nominal_rpm,
                        )
                except ValueError as exc:
                    spectrum_status = "SPECTRAL_DEGRADED"
                    warnings_list.append(f"{spec.sensor_id}: {exc}")

            sensor_summaries.append(
                {
                    "spec": spec_for_summary.to_dict(),
                    "texture_score": (
                        self.texture_scores[m].to_dict() if m < len(self.texture_scores) else None
                    ),
                    "unobservable_axis_reason": (
                        self.unobservable_axis_reasons[m]
                        if m < len(self.unobservable_axis_reasons)
                        else None
                    ),
                    "valid_frame_fraction": valid_fraction,
                    "max_invalid_gap_frames": max_gap,
                    "mean_valid_zncc": mean_zncc,
                    "contaminated_anchor": spec.sensor_id in ego_res.contaminated_anchor_ids,
                    "spectrum_status": spectrum_status,
                    "x_axis": x_axis_summary,
                    "y_axis": y_axis_summary,
                }
            )

        detected_freqs: list[float] = []
        sync_1x_freqs: list[float] = []
        contaminated_target_ids: list[str] = []
        has_uncontaminated_target_signal = False
        for s_info in sensor_summaries:
            if s_info["spec"]["role"] != "TARGET":
                continue
            ax_qualities: list[str] = []
            for ax_key in ("x_axis", "y_axis"):
                ax_data = s_info.get(ax_key)
                if isinstance(ax_data, dict):
                    q = str(ax_data.get("signal_quality") or "")
                    ax_qualities.append(q)
                    if q == "VALID":
                        has_uncontaminated_target_signal = True
                        f_dom = ax_data.get("dominant_frequency_hz")
                        if f_dom is not None and math.isfinite(float(f_dom)) and float(f_dom) > 0.0:
                            detected_freqs.append(float(f_dom))
                        f_1x = ax_data.get("synchronous_1x_frequency_hz")
                        if f_1x is not None and math.isfinite(float(f_1x)) and float(f_1x) > 0.0:
                            sync_1x_freqs.append(float(f_1x))
            if ax_qualities and "VALID" not in ax_qualities and "CONTAMINATED" in ax_qualities:
                contaminated_target_ids.append(str(s_info["spec"]["sensor_id"]))

        if self.pinned_ods_freq_hz is not None:
            detected_freqs.append(float(self.pinned_ods_freq_hz))

        csd_res: CrossSpectralResult | None = None
        ods_units: Literal["mm", "px"] | None = None
        if len(target_sensor_ids) >= 2 and n_frames >= 32 and stability.status != "REJECTED_UNSTABLE":
            use_mm = (
                disp_mm_targets is not None
                and self.calibration is not None
                and self.calibration.level != "PIXEL_ONLY"
                and ego_res.parallax_assessment.status
                not in ("REJECTED_PARALLAX", "DEGRADED_PARALLAX_UNVERIFIED")
            )
            source_arr = disp_mm_targets if use_mm else ego_res.compensated_px
            ods_units = "mm" if use_mm else "px"
            assert source_arr is not None

            x_pow = 0.0
            y_pow = 0.0
            for t_i in range(len(target_sensor_ids)):
                vm_t = np.all(np.isfinite(source_arr[t_i]), axis=1)
                if np.any(vm_t):
                    cx = source_arr[t_i, vm_t, 0] - np.mean(source_arr[t_i, vm_t, 0])
                    cy = source_arr[t_i, vm_t, 1] - np.mean(source_arr[t_i, vm_t, 1])
                    x_pow += float(np.mean(cx * cx))
                    y_pow += float(np.mean(cy * cy))
            axis_col = 1 if y_pow > x_pow else 0

            spec_by_id = {sp.sensor_id: (idx, sp) for idx, sp in enumerate(self.sensors)}
            signal_mat = np.full((len(target_sensor_ids), n_frames), np.nan, dtype=np.float64)
            mask_mat = np.zeros((len(target_sensor_ids), n_frames), dtype=bool)
            for ti, sid in enumerate(target_sensor_ids):
                m_idx, sp = spec_by_id[sid]
                if sp.dof_mode == "REJECTED":
                    continue
                trace_2d = source_arr[ti]
                valid_t = ts.valid_mask[m_idx] & np.all(np.isfinite(trace_2d), axis=1)
                if sp.dof_mode == "1D_DIRECTIONAL" and sp.valid_axis_unit is not None:
                    u_vec = resolve_1d_projection_unit_vector(
                        sp.valid_axis_unit,
                        sp.ref_center_px,
                        self.calibration,
                        use_mm=use_mm,
                        axis_col=axis_col,
                    )
                    scalar = trace_2d[:, 0] * float(u_vec[0]) + trace_2d[:, 1] * float(u_vec[1])
                else:
                    scalar = trace_2d[:, axis_col]
                signal_mat[ti] = scalar
                mask_mat[ti] = valid_t

            try:
                csd_res = compute_csd_matrix(
                    signal_mat,
                    fs_hz=fps,
                    sensor_ids=target_sensor_ids,
                    nperseg=min(nperseg_eff, n_frames),
                    axis_valid_mask=mask_mat,
                )
            except ValueError:
                csd_res = None

        validity, uncertainty_budgets, metrology_summary = evaluate_mesh_metrology(
            acq_meta,
            freq_env,
            self.sensors,
            timeseries=ts,
            ego_motion=ego_res,
            calibration=self.calibration,
            compensated_px=ego_res.compensated_px,
            disp_mm=disp_mm_targets,
            target_frequencies_hz=detected_freqs,
            texture_scores=self.texture_scores,
            min_valid_frame_fraction=self.min_valid_frame_fraction,
            n_segments_eff=csd_res.n_segments_eff if csd_res is not None else None,
            contaminated_target_ids=contaminated_target_ids,
            has_uncontaminated_target_signal=has_uncontaminated_target_signal,
            nominal_rpm=self.nominal_rpm,
        )

        # Select primary live ODS query frequency
        query_freqs: list[float] = []
        if (
            self.pinned_ods_freq_hz is not None
            and math.isfinite(self.pinned_ods_freq_hz)
            and 0.0 < self.pinned_ods_freq_hz < 0.5 * fps
        ):
            query_freqs = [float(self.pinned_ods_freq_hz)]
        elif sync_1x_freqs:
            query_freqs = [float(np.median(sync_1x_freqs))]
        elif detected_freqs:
            query_freqs = [float(np.median(detected_freqs))]
        elif csd_res is not None:
            band = (csd_res.freqs_hz >= freq_env.f_min_hz) & (csd_res.freqs_hz <= freq_env.f_max_hz)
            if np.any(band):
                sum_psd = np.sum(csd_res.psd_matrix, axis=1)
                band_idx = np.flatnonzero(band)
                band_vals = sum_psd[band_idx]
                pk_local = int(np.argmax(band_vals))
                pk_val = float(band_vals[pk_local])
                med_val = float(np.median(band_vals))
                prominence_db = (
                    10.0 * math.log10(max(pk_val, 1e-18) / max(med_val, 1e-18))
                    if len(band_vals) >= 4
                    else 0.0
                )
                pk = int(band_idx[pk_local])
                if csd_res.freqs_hz[pk] > 0.0 and prominence_db >= 8.0:
                    query_freqs = [float(csd_res.freqs_hz[pk])]

        if extra_ods_frequencies_hz:
            for fq in extra_ods_frequencies_hz:
                if fq is not None and math.isfinite(float(fq)) and 0.0 < float(fq) < 0.5 * fps:
                    val_fq = float(fq)
                    if all(abs(val_fq - q) > 1e-3 for q in query_freqs):
                        query_freqs.append(val_fq)

        baseline_ods_by_freq = self.spatial_baseline.reference_ods_by_freq if self.spatial_baseline else None
        ods_results: list[OdsResult] = []
        if csd_res is not None and validity.validity_state != "REJECTED":
            for fq in query_freqs:
                base_ods = None
                if baseline_ods_by_freq:
                    numeric_keys: list[tuple[float, str]] = []
                    for raw_k in baseline_ods_by_freq.keys():
                        try:
                            f_val = float(raw_k)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(f_val):
                            numeric_keys.append((f_val, str(raw_k)))
                    if numeric_keys:
                        best_f, best_k = min(numeric_keys, key=lambda item: abs(item[0] - fq))
                        if csd_res.df_hz > 0 and abs(best_f - fq) <= max(csd_res.df_hz * 2.0, 1.0):
                            base_ods = baseline_ods_by_freq[best_k]
                ods_results.append(
                    extract_ods(
                        csd_res,
                        fq,
                        validity=validity,
                        baseline_ods=base_ods,
                    )
                )

        mesh_result: dict[str, Any] = {
            "video": "",
            "fps_used": fps,
            "frames_analysed": n_frames,
            "duration_s": duration_s,
            "timestamp_source": self.timebase_source,
            "acquisition_metadata": acq_meta.to_dict(),
            "frequency_envelope": freq_env.to_dict(),
            "temporal_stability": stability.to_dict(),
            "calibration": self.calibration.to_dict() if self.calibration is not None else None,
            "ego_motion": ego_res.to_dict(include_arrays=False),
            "measurement_validity": validity.to_dict(),
            "uncertainty_budgets": {sid: b.to_dict() for sid, b in uncertainty_budgets.items()},
            "metrology_summary": metrology_summary,
            "ods_units": ods_units,
            "ods_results": [ods.to_dict() for ods in ods_results],
            "csd_summary": (
                {
                    "sensor_ids": list(csd_res.sensor_ids),
                    "df_hz": float(csd_res.df_hz),
                    "enbw_hz": float(csd_res.enbw_hz),
                    "n_segments_eff": float(csd_res.n_segments_eff),
                    "channel_valid": list(csd_res.channel_valid),
                }
                if csd_res is not None
                else None
            ),
            "target_sensor_ids": target_sensor_ids,
            "sensors": sensor_summaries,
            "timeseries": ts,
            "ego_compensated_px": ego_res.compensated_px,
            "disp_mm": disp_mm_targets,
            "csd": csd_res,
        }

        layer1_report = None
        if include_layer1:
            layer1_report = evaluate_spatial_physics(
                mesh_result,
                spatial_baseline=self.spatial_baseline,
                nominal_rpm=self.nominal_rpm,
                sensor_groups=self.sensor_groups,
            )

        primary_ods = ods_results[0] if ods_results else None
        baseline_mac: float | None = primary_ods.baseline_mac if primary_ods is not None else None

        # Compact per-sensor telemetry summary for live UI rendering
        compact_sensors: list[dict[str, Any]] = []
        for m, s_info in enumerate(sensor_summaries):
            sp_d = s_info["spec"]
            sid = str(sp_d["sensor_id"])
            t_idx = target_pos_by_sensor.get(sid)
            if t_idx is not None:
                arr_px = ego_res.compensated_px[t_idx]
                arr_mm = disp_mm_targets[t_idx] if disp_mm_targets is not None else None
                m_valid = ts.valid_mask[m] & np.all(np.isfinite(arr_px), axis=1)
                latest_px = _last_finite_xy(arr_px, ts.valid_mask[m])
                latest_mm = _last_finite_xy(arr_mm, ts.valid_mask[m]) if arr_mm is not None else None
                rms_px_fallback = _trace_rms_xy(arr_px, m_valid)
                rms_mm_val = _trace_rms_xy(arr_mm, m_valid) if arr_mm is not None else None
            else:
                arr_px = np.asarray(ts.raw_px[m], dtype=np.float64)
                m_valid = ts.valid_mask[m] & np.all(np.isfinite(arr_px), axis=1)
                latest_px = _last_finite_xy(arr_px, ts.valid_mask[m])
                latest_mm = None
                rms_px_fallback = _trace_rms_xy(arr_px, m_valid)
                rms_mm_val = None

            dom_f, rms_spec_px, sig_q, s1_f, s1_a = _primary_axis_stats(s_info)
            if n_frames < 32:
                sig_q = "BUFFERING"
            budget_s = uncertainty_budgets.get(sid)
            last_zncc = float(ts.zncc[m, -1]) if n_frames > 0 and math.isfinite(float(ts.zncc[m, -1])) else float(s_info["mean_valid_zncc"])
            compact_sensors.append(
                {
                    "sensor_id": sid,
                    "label": str(sp_d["label"]),
                    "role": str(sp_d["role"]),
                    "dof_mode": str(sp_d["dof_mode"]),
                    "classification": (s_info.get("texture_score") or {}).get("classification"),
                    "ref_center_px": list(sp_d["ref_center_px"]),
                    "bbox_xywh": list(sp_d["bbox_xywh"]),
                    "latest_disp_px": latest_px,
                    "latest_disp_mm": latest_mm,
                    "rms_px": rms_spec_px if dom_f is not None else rms_px_fallback,
                    "rms_mm": rms_mm_val,
                    "dominant_freq_hz": dom_f,
                    "synchronous_1x_frequency_hz": s1_f,
                    "synchronous_1x_amplitude": s1_a,
                    "zncc": last_zncc,
                    "mean_valid_zncc": float(s_info["mean_valid_zncc"]),
                    "signal_quality": sig_q,
                    "valid_fraction": float(s_info["valid_frame_fraction"]),
                    "contaminated_anchor": bool(s_info.get("contaminated_anchor", False)),
                    "u_expanded_95_disp_mm": budget_s.u_expanded_95_disp_mm if budget_s is not None else None,
                }
            )

        if n_frames < 32:
            state = "BUFFERING"
        elif n_frames < required_warmup:
            state = "WARMING_UP"
        elif stability.status == "REJECTED_UNSTABLE" or validity.validity_state == "REJECTED":
            state = "DEGRADED"
        else:
            state = "ACTIVE"

        packet = MeshTelemetryPacket(
            session_id=self.session_id,
            state=state,
            seq=int(snapshot.total_samples_seen),
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            buffer_filled=n_frames,
            buffer_capacity=int(snapshot.capacity),
            required_warmup_samples=required_warmup,
            window_duration_s=duration_s,
            valid_ratio=float(snapshot.valid_ratio),
            measured_fps=float(fps),
            dropped_frames=int(dropped_frames) + int(stability.dropped_frames_count or 0),
            jitter_ratio=float(stability.jitter_ratio) if stability.jitter_ratio is not None else None,
            timing_status=str(stability.status),
            timebase_source=self.timebase_source,
            pinned_ods_freq_hz=self.pinned_ods_freq_hz,
            active_ods_freq_hz=float(primary_ods.frequency_hz) if primary_ods is not None else (query_freqs[0] if query_freqs else None),
            ods_units=ods_units,
            validity=validity.to_dict(),
            sensors=compact_sensors,
            ego_motion_summary=ego_res.to_dict(include_arrays=False),
            ods_live=primary_ods.to_dict() if primary_ods is not None else None,
            baseline_mac=float(baseline_mac) if baseline_mac is not None else None,
            layer1_status=(
                layer1_report.status if layer1_report is not None else "INSUFFICIENT_MEASUREMENT_VALIDITY"
            ),
            layer1_summary=(
                {
                    "status": layer1_report.status,
                    "top_hypothesis": (
                        layer1_report.hypotheses[0].to_dict() if layer1_report.hypotheses else None
                    ),
                    "caveats": list(layer1_report.caveats),
                }
                if layer1_report is not None
                else None
            ),
            warnings=list(dict.fromkeys(warnings_list + list(stability.status_reasons))),
            error_message=error_message,
        )
        return {
            "packet": packet,
            "mesh_result": mesh_result,
            "layer1_report": layer1_report,
        }
