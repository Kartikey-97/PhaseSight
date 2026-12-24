from __future__ import annotations

import collections
from dataclasses import asdict, dataclass, field, replace
import datetime
import threading
import time
from typing import Any, Literal
import uuid

import cv2
import numpy as np

from phasesight.baseline import BaselineRecord, SpatialBaseline
from phasesight.diagnostics import run_two_layer_diagnostics
from phasesight.metrology.validity import MeasurementValidity
from phasesight.monitoring.ring_buffer import (
    BufferSnapshot,
    MeshBufferSnapshot,
    MeshRingBuffer,
    RollingMotionBuffer,
)
from phasesight.monitoring.rolling_analysis import (
    MeshTelemetryPacket,
    RollingAnalysisResult,
    RollingMeshAnalyzer,
    analyze_rolling_window,
)
from phasesight.storage import RunArrays, StorageManager, mesh_arrays_from_result
from phasesight.tracker import MotionSample, PhaseCorrelationTracker, ROI
from phasesight.virtual_sensors import (
    CameraCalibration,
    VirtualSensorMeshTracker,
    VirtualSensorSpec,
)


@dataclass(frozen=True)
class MonitoringConfig:
    session_id: str
    source_type: str  # "browser_webcam" | "video_replay" | "rtsp_stream" | "mock_stream"
    target_roi: ROI
    anchor_roi: ROI
    expected_fps: float = 30.0
    timebase_source: str = "measured"
    buffer_capacity: int = 512
    archive_capacity: int = 18000
    analysis_interval_s: float = 0.25
    nperseg_override: int | None = None
    asset_id: str | None = None
    video_path: str | None = None
    baseline: BaselineRecord | None = None
    baseline_id: str | None = None
    min_texture_std: float = 2.0
    scale_calibration: dict[str, Any] | None = None


class MonitoringSession:
    """Thread-safe continuous vibration monitoring session."""

    def __init__(self, config: MonitoringConfig) -> None:
        self.config = config
        self.state = "CREATED"
        self.tracker: PhaseCorrelationTracker | None = None
        self.rolling_buffer = RollingMotionBuffer(config.buffer_capacity)
        self.archive_buffer: collections.deque[MotionSample] = collections.deque(
            maxlen=config.archive_capacity
        )
        self.pending_traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=2000)
        self._recalibrate_requested = False
        self._last_timestamp_s: float | None = None
        self._last_analysis_time_s: float = 0.0
        self._last_telemetry: dict[str, Any] | None = None
        self._last_activity_monotonic: float = time.monotonic()
        self._active_ws_clients: int = 0
        self.error_message: str | None = None
        self.warnings: list[str] = []
        self._lock = threading.RLock()

    def touch_activity(self) -> None:
        with self._lock:
            self._last_activity_monotonic = time.monotonic()

    def increment_ws_clients(self) -> None:
        with self._lock:
            self._active_ws_clients += 1
            self._last_activity_monotonic = time.monotonic()

    def decrement_ws_clients(self) -> None:
        with self._lock:
            self._active_ws_clients = max(0, self._active_ws_clients - 1)
            self._last_activity_monotonic = time.monotonic()

    def idle_seconds(self) -> float:
        with self._lock:
            if self._active_ws_clients > 0:
                return 0.0
            return max(0.0, time.monotonic() - self._last_activity_monotonic)

    def ingest_patches(
        self,
        target_patch: np.ndarray,
        anchor_patch: np.ndarray,
        timestamp_s: float,
    ) -> MotionSample | None:
        """Process isolated target and anchor patch frames."""
        with self._lock:
            if self.state in ("STOPPING", "STOPPED", "PERSISTED", "ERROR"):
                return None

            # First call locks reference patches
            if self.tracker is None:
                self.state = "CALIBRATING"
                try:
                    self.tracker = PhaseCorrelationTracker.from_patches(
                        target_patch,
                        anchor_patch,
                        self.config.target_roi,
                        self.config.anchor_roi,
                        min_texture_std=self.config.min_texture_std,
                    )
                    self.state = "BUFFERING"
                except Exception as exc:
                    self.state = "ERROR"
                    self.error_message = str(exc)
                    raise

            # Handle pending recalibration request
            if self._recalibrate_requested:
                self._recalibrate_requested = False
                try:
                    self.tracker.recalibrate(target_patch, anchor_patch)
                    self.rolling_buffer.clear()
                    self.state = "BUFFERING"
                except Exception as exc:
                    self.warnings.append(f"Recalibration failed: {exc}")

            # Handle severe inter-frame gap
            if (
                self._last_timestamp_s is not None
                and self.config.timebase_source != "explicit_fps_override"
            ):
                expected_dt = 1.0 / self.config.expected_fps
                dt = timestamp_s - self._last_timestamp_s
                if dt > 2.5 * expected_dt and len(self.rolling_buffer) >= 10:
                    self.rolling_buffer.clear()
                    self.warnings.append(
                        f"Severe timestamp gap ({dt:.3f}s > 2.5 * {expected_dt:.3f}s); reset rolling buffer."
                    )
                    self.state = "BUFFERING"

            self._last_timestamp_s = timestamp_s
            if self.config.source_type not in ("replay", "video_replay") or self._active_ws_clients > 0:
                self._last_activity_monotonic = time.monotonic()

            sample = self.tracker.process_patches(
                target_patch, anchor_patch, timestamp_s
            )
            self.rolling_buffer.append(sample)
            self.archive_buffer.append(sample)
            self.pending_traces.append(
                {
                    "timestamp_s": float(sample.timestamp_s),
                    "t": float(sample.timestamp_s),
                    "target_dx_px": float(sample.target_dx_px),
                    "target_dy_px": float(sample.target_dy_px),
                    "anchor_dx_px": float(sample.anchor_dx_px),
                    "anchor_dy_px": float(sample.anchor_dy_px),
                    "relative_dx_px": float(sample.relative_dx_px),
                    "relative_dy_px": float(sample.relative_dy_px),
                    "rel_dx_px": float(sample.relative_dx_px),
                    "rel_dy_px": float(sample.relative_dy_px),
                    "raw_target_dx": float(sample.target_dx_px),
                    "raw_target_dy": float(sample.target_dy_px),
                    "raw_anchor_dx": float(sample.anchor_dx_px),
                    "raw_anchor_dy": float(sample.anchor_dy_px),
                    "valid": bool(sample.valid),
                    "target_response": float(sample.target_response),
                    "anchor_response": float(sample.anchor_response),
                    "target_corr": float(sample.target_response),
                    "anchor_corr": float(sample.anchor_response),
                }
            )
            return sample

    def ingest_frame(
        self, frame: np.ndarray, timestamp_s: float
    ) -> MotionSample | None:
        """Crop ROIs from a full image frame and ingest patches."""
        target_patch = self.config.target_roi.crop(frame)
        anchor_patch = self.config.anchor_roi.crop(frame)
        return self.ingest_patches(target_patch, anchor_patch, timestamp_s)

    def request_recalibration(self) -> None:
        """Signal that the next ingested frame should recalibrate references."""
        with self._lock:
            self._recalibrate_requested = True
            self._last_activity_monotonic = time.monotonic()

    def mark_error(self, message: str) -> None:
        """Transition the session into ERROR state cleanly from an adapter."""
        with self._lock:
            if self.state not in ("STOPPING", "STOPPED", "PERSISTED"):
                self.state = "ERROR"
            self.error_message = str(message)

    def drain_trace_batch(self) -> list[dict[str, Any]]:
        """Drain accumulated trace points for streaming down WebSockets."""
        with self._lock:
            batch = list(self.pending_traces)
            self.pending_traces.clear()
            return batch

    def get_rolling_telemetry(self, force: bool = False) -> dict[str, Any] | None:
        """Run rolling spectral analysis and return JSON-serializable telemetry."""
        with self._lock:
            import time

            now = time.perf_counter()
            if not force and self._last_telemetry is not None:
                if (now - self._last_analysis_time_s) < self.config.analysis_interval_s:
                    return self._last_telemetry

            snapshot = self.rolling_buffer.snapshot()
            analysis: RollingAnalysisResult = analyze_rolling_window(
                snapshot,
                expected_fps=self.config.expected_fps,
                timebase_source=self.config.timebase_source,
                nperseg_override=self.config.nperseg_override,
                target_roi=self.config.target_roi,
                anchor_roi=self.config.anchor_roi,
                baseline=self.config.baseline,
                scale_calibration=self.config.scale_calibration,
            )

            if analysis.should_reset_buffer:
                self.rolling_buffer.clear()

            if self.state not in ("ERROR", "STOPPING", "STOPPED", "PERSISTED"):
                self.state = analysis.state

            telemetry = {
                "session_id": self.config.session_id,
                "state": self.state,
                "timestamp_utc": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "seq": len(self.archive_buffer),
                "processed_samples": len(self.archive_buffer),
                "buffer_filled": analysis.buffer_filled,
                "buffer_capacity": analysis.buffer_capacity,
                "required_warmup_samples": analysis.required_warmup_samples,
                "window_duration_s": analysis.window_duration_s,
                "valid_ratio": analysis.valid_ratio,
                "measured_fps": analysis.measured_fps,
                "nyquist_hz": analysis.nyquist_hz,
                "usable_max_hz": analysis.usable_max_hz,
                "timebase_source": analysis.timebase_source,
                "timing_status": analysis.timing_status,
                "jitter_ratio": analysis.jitter_ratio,
                "dropped_frames": analysis.dropped_frames,
                "nperseg_used": analysis.nperseg_used,
                "x_axis": asdict(analysis.x_axis),
                "y_axis": asdict(analysis.y_axis),
                "frequencies_hz": analysis.frequencies_hz,
                "x_psd": analysis.x_psd,
                "y_psd": analysis.y_psd,
                "mean_min_phase_response": analysis.mean_min_phase_response,
                "mean_target_response": analysis.mean_target_response,
                "mean_anchor_response": analysis.mean_anchor_response,
                "baseline_assessment": analysis.baseline_assessment,
                "scale_calibration": analysis.scale_calibration or self.config.scale_calibration,
                "warnings": list(set(self.warnings + analysis.warnings)),
                "error_message": self.error_message,
            }
            self._last_analysis_time_s = now
            self._last_telemetry = telemetry
            return telemetry

    def stop_and_persist(self, storage: StorageManager | None = None) -> dict[str, Any]:
        """Finalize monitoring session, compute final run summary, and persist to storage."""
        with self._lock:
            self.state = "STOPPING"
            telemetry = self.get_rolling_telemetry(force=True)

            samples = list(self.archive_buffer)
            if not samples:
                self.state = "PERSISTED"
                return {
                    "session_id": self.config.session_id,
                    "session_mode": "continuous_monitoring",
                    "status": "NoData",
                    "frames_analysed": 0,
                    "run_id": None,
                }

            timestamps = np.asarray([s.timestamp_s for s in samples], dtype=np.float64)
            duration_s = (
                float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0
            )
            valid_count = sum(1 for s in samples if s.valid)
            valid_ratio = float(valid_count / len(samples)) if samples else 0.0

            x_axis_summary = telemetry["x_axis"] if telemetry else {}
            y_axis_summary = telemetry["y_axis"] if telemetry else {}
            eval_dict = telemetry.get("baseline_assessment") if telemetry else None
            run_status = (
                eval_dict.get("status", "Unassessed") if eval_dict else "Unassessed"
            )

            measured_fps_val = float(
                telemetry.get("measured_fps", self.config.expected_fps)
                if telemetry and telemetry.get("measured_fps")
                else (self.config.expected_fps if self.config.expected_fps else 30.0)
            )
            if not np.isfinite(measured_fps_val) or measured_fps_val <= 0.0:
                if len(timestamps) > 1 and duration_s > 0:
                    measured_fps_val = float((len(timestamps) - 1) / duration_s)
                elif self.config.expected_fps and self.config.expected_fps > 0:
                    measured_fps_val = float(self.config.expected_fps)
                else:
                    measured_fps_val = 30.0

            summary: dict[str, Any] = {
                "session_mode": "continuous_monitoring",
                "source_type": self.config.source_type,
                "session_id": self.config.session_id,
                "timebase_source": self.config.timebase_source,
                "timestamp_source": self.config.timebase_source,
                "timestamp_utc": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "duration_s": duration_s,
                "frames_analysed": len(samples),
                "valid_patch_ratio": valid_ratio,
                "measured_fps": measured_fps_val,
                "fps_used": measured_fps_val,
                "sampling_rate_hz": measured_fps_val,
                "target_roi_xywh": {
                    "x": self.config.target_roi.x,
                    "y": self.config.target_roi.y,
                    "width": self.config.target_roi.width,
                    "height": self.config.target_roi.height,
                },
                "anchor_roi_xywh": {
                    "x": self.config.anchor_roi.x,
                    "y": self.config.anchor_roi.y,
                    "width": self.config.anchor_roi.width,
                    "height": self.config.anchor_roi.height,
                },
                "temporal_stability": {
                    "status": telemetry.get("timing_status", "UNKNOWN")
                    if telemetry
                    else "UNKNOWN",
                    "timebase_source": self.config.timebase_source,
                    "jitter_ratio": telemetry.get("jitter_ratio")
                    if telemetry
                    else None,
                    "dropped_frames": telemetry.get("dropped_frames")
                    if telemetry
                    else None,
                },
                "x_axis": x_axis_summary,
                "y_axis": y_axis_summary,
                "baseline_assessment": eval_dict,
                "scale_calibration": self.config.scale_calibration,
                "warnings": telemetry.get("warnings", []) if telemetry else [],
            }

            run_id = None
            if storage is not None and self.config.asset_id:
                # Check that asset exists in storage
                asset = storage.get_asset(self.config.asset_id)
                if asset is not None:
                    freqs = np.asarray(
                        telemetry.get("frequencies_hz", []), dtype=np.float64
                    )
                    x_psd = np.asarray(telemetry.get("x_psd", []), dtype=np.float64)
                    y_psd = np.asarray(telemetry.get("y_psd", []), dtype=np.float64)

                    run_arrays = RunArrays(
                        timestamps_s=timestamps,
                        relative_dx_px=np.asarray(
                            [s.relative_dx_px for s in samples], dtype=np.float64
                        ),
                        relative_dy_px=np.asarray(
                            [s.relative_dy_px for s in samples], dtype=np.float64
                        ),
                        target_dx_px=np.asarray(
                            [s.target_dx_px for s in samples], dtype=np.float64
                        ),
                        target_dy_px=np.asarray(
                            [s.target_dy_px for s in samples], dtype=np.float64
                        ),
                        anchor_dx_px=np.asarray(
                            [s.anchor_dx_px for s in samples], dtype=np.float64
                        ),
                        anchor_dy_px=np.asarray(
                            [s.anchor_dy_px for s in samples], dtype=np.float64
                        ),
                        target_response=np.asarray(
                            [s.target_response for s in samples], dtype=np.float64
                        ),
                        anchor_response=np.asarray(
                            [s.anchor_response for s in samples], dtype=np.float64
                        ),
                        x_frequencies_hz=freqs if len(freqs) > 0 else None,
                        x_psd_px2_per_hz=x_psd if len(x_psd) > 0 else None,
                        y_frequencies_hz=freqs if len(freqs) > 0 else None,
                        y_psd_px2_per_hz=y_psd if len(y_psd) > 0 else None,
                    )

                    video_target = (
                        self.config.video_path
                        or f"stream://{self.config.source_type}/{self.config.session_id}"
                    )
                    actual_baseline_id = None
                    if self.config.baseline_id and storage.get_baseline(self.config.baseline_id):
                        actual_baseline_id = self.config.baseline_id
                    elif self.config.baseline and storage.get_baseline(self.config.baseline.baseline_id):
                        actual_baseline_id = self.config.baseline.baseline_id
                    elif self.config.asset_id:
                        latest_b = storage.get_latest_baseline_for_asset(self.config.asset_id)
                        if latest_b:
                            actual_baseline_id = latest_b.baseline_id

                    rec_obs_summary = None
                    if asset.nominal_speed_rpm is not None and len(freqs) >= 4:
                        try:
                            from phasesight.ml import build_run_order_band_summary

                            rec_obs_summary = build_run_order_band_summary(
                                nominal_rpm=asset.nominal_speed_rpm,
                                f_usable_hz=(
                                    telemetry.get("usable_max_hz")
                                    if telemetry
                                    else 0.45 * measured_fps_val
                                ),
                                freqs_x=freqs,
                                psd_x=x_psd,
                                freqs_y=freqs,
                                psd_y=y_psd,
                            )
                        except Exception:
                            rec_obs_summary = None
                    if rec_obs_summary is not None:
                        summary["order_band_summary"] = rec_obs_summary

                    rec = storage.create_inspection_run(
                        asset_id=self.config.asset_id,
                        video_path=video_target,
                        measured_fps=float(
                            telemetry.get("measured_fps", self.config.expected_fps)
                            if telemetry
                            else self.config.expected_fps
                        ),
                        duration_s=duration_s,
                        frames_analysed=len(samples),
                        summary=summary,
                        baseline_id=actual_baseline_id,
                        arrays=run_arrays,
                        valid_patch_ratio=valid_ratio,
                        status=run_status if run_status in ("Normal", "Review", "Low confidence") else "Unassessed",
                    )
                    run_id = rec.run_id
                    summary["run_id"] = run_id

            self.state = "PERSISTED"
            return summary


@dataclass(frozen=True)
class MeshMonitoringConfig:
    """Configuration for real-time M <= 8 virtual sensor mesh monitoring session."""

    session_id: str
    source_type: str  # "browser_webcam" | "replay" | "rtsp" | "webcam" | "mock_stream"
    sensors: list[VirtualSensorSpec]
    expected_fps: float = 30.0
    timebase_source: str = "measured"
    camera_id: str = "live_session"
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN"
    exposure_us: float | None = None
    row_readout_us: float | None = None
    buffer_capacity: int = 512
    archive_capacity: int = 2048
    analysis_interval_s: float = 0.5
    min_frame_stride: int = 15
    nperseg_override: int | None = None
    min_zncc: float = 0.75
    auto_expand_subset: bool = True
    min_valid_frame_fraction: float = 0.5
    asset_id: str | None = None
    video_path: str | None = None
    calibration: CameraCalibration | None = None
    calibration_id: str | None = None
    spatial_baseline: SpatialBaseline | None = None
    spatial_baseline_id: str | None = None
    nominal_rpm: float | None = None
    pinned_ods_freq_hz: float | None = None
    sensor_groups: dict[str, str] | None = None
    owner_id: str = "default"


class MeshMonitoringSession:
    """Thread-safe real-time V2 monitoring session with strict O(1) ring-buffer memory."""

    def __init__(self, config: MeshMonitoringConfig) -> None:
        if not config.sensors:
            raise ValueError("MeshMonitoringSession requires at least one VirtualSensorSpec")
        if len(config.sensors) > 8:
            raise ValueError(
                f"MeshMonitoringSession supports at most 8 real-time channels, got {len(config.sensors)}"
            )
        self.config = config
        self.state = "CREATED"
        self.tracker: VirtualSensorMeshTracker | None = None
        sensor_ids = [s.sensor_id for s in config.sensors]
        self.rolling_buffer = MeshRingBuffer(sensor_ids, capacity=config.buffer_capacity, max_sensors=8)
        self.archive_buffer = MeshRingBuffer(
            sensor_ids,
            capacity=max(int(config.buffer_capacity), int(config.archive_capacity)),
            max_sensors=8,
        )
        self.analyzer: RollingMeshAnalyzer | None = None
        self.pending_traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=512)
        self._recalibrate_requested = False
        self._last_timestamp_s: float | None = None
        self._dropped_frames_estimate = 0
        self._last_telemetry: dict[str, Any] | None = None
        self._latest_preview_jpeg: bytes | None = None
        self._reference_frame_jpeg: bytes | None = None
        self._last_preview_encode_wall_s: float = 0.0
        self._last_activity_monotonic: float = time.monotonic()
        self._active_ws_clients: int = 0
        self.error_message: str | None = None
        self.warnings: list[str] = []
        self._lock = threading.RLock()

    def touch_activity(self) -> None:
        with self._lock:
            self._last_activity_monotonic = time.monotonic()

    def increment_ws_clients(self) -> None:
        with self._lock:
            self._active_ws_clients += 1
            self._last_activity_monotonic = time.monotonic()

    def decrement_ws_clients(self) -> None:
        with self._lock:
            self._active_ws_clients = max(0, self._active_ws_clients - 1)
            self._last_activity_monotonic = time.monotonic()

    def idle_seconds(self) -> float:
        with self._lock:
            if self._active_ws_clients > 0:
                return 0.0
            return max(0.0, time.monotonic() - self._last_activity_monotonic)

    def _init_tracker_and_analyzer(self, frame: np.ndarray) -> None:
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if frame.ndim == 3
            else np.asarray(frame)
        )
        self.tracker = VirtualSensorMeshTracker(
            gray,
            self.config.sensors,
            auto_expand_subset=self.config.auto_expand_subset,
            min_zncc=self.config.min_zncc,
            record_history=False,
        )
        self.analyzer = RollingMeshAnalyzer(
            session_id=self.config.session_id,
            sensors=self.tracker.sensors,
            texture_scores=self.tracker.texture_scores,
            unobservable_axis_reasons=self.tracker._unobservable_reasons,
            frame_shape=self.tracker.frame_shape,
            expected_fps=self.config.expected_fps,
            timebase_source=self.config.timebase_source,
            camera_id=self.config.camera_id,
            shutter_mode=self.config.shutter_mode,
            exposure_us=self.config.exposure_us,
            row_readout_us=self.config.row_readout_us,
            calibration=self.config.calibration,
            spatial_baseline=self.config.spatial_baseline,
            nominal_rpm=self.config.nominal_rpm,
            nperseg_override=self.config.nperseg_override,
            min_valid_frame_fraction=self.config.min_valid_frame_fraction,
            analysis_interval_s=self.config.analysis_interval_s,
            min_frame_stride=self.config.min_frame_stride,
            pinned_ods_freq_hz=self.config.pinned_ods_freq_hz,
            sensor_groups=self.config.sensor_groups,
        )
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            self._reference_frame_jpeg = buf.tobytes()

    def ingest_frame(
        self, frame: np.ndarray, timestamp_s: float
    ) -> list[tuple[float, float, float, bool]] | None:
        """Process one video/camera frame synchronously across M <= 8 sensors without retaining frame history."""
        with self._lock:
            if self.state in ("STOPPING", "STOPPED", "PERSISTED", "ERROR"):
                return None

            t_val = float(timestamp_s)
            if self.tracker is None:
                self.state = "CALIBRATING"
                try:
                    self._init_tracker_and_analyzer(frame)
                    self.state = "BUFFERING"
                except Exception as exc:
                    self.state = "ERROR"
                    self.error_message = str(exc)
                    raise
            elif self._recalibrate_requested:
                self._recalibrate_requested = False
                try:
                    self._init_tracker_and_analyzer(frame)
                    self.rolling_buffer.clear()
                    self.archive_buffer.clear()
                    self.pending_traces.clear()
                    self.state = "BUFFERING"
                except Exception as exc:
                    self.warnings.append(f"Recalibration failed: {exc}")

            if self._last_timestamp_s is not None:
                if t_val <= self._last_timestamp_s:
                    return None
                if self.config.timebase_source != "explicit_fps_override":
                    expected_dt = 1.0 / max(self.config.expected_fps, 1.0)
                    dt = t_val - self._last_timestamp_s
                    is_browser_cam = self.config.source_type == "browser_webcam"
                    if dt > 2.5 * expected_dt and len(self.rolling_buffer) >= 10:
                        self._dropped_frames_estimate += max(1, int(round(dt / expected_dt)) - 1)
                        # On cloud WebSocket webcams, brief Wi-Fi/4G jitter (>2.5x dt) shouldn't wipe
                        # warmup every few seconds; only flush the rolling buffer on true stalls (>350ms).
                        stall_limit = max(0.35, 4.5 * expected_dt) if is_browser_cam else (2.5 * expected_dt)
                        if dt > stall_limit:
                            self.rolling_buffer.clear()
                            self.warnings.append(
                                f"Severe timestamp gap ({dt:.3f}s > {stall_limit:.3f}s); reset rolling window."
                            )
                            self.state = "BUFFERING"

            self._last_timestamp_s = t_val
            # Only refresh idle activity when an actual WS client is consuming or pushing frames
            # so abandoned RTSP/replay/webcam streams reap cleanly instead of leaking forever.
            if self._active_ws_clients > 0:
                self._last_activity_monotonic = time.monotonic()
            assert self.tracker is not None
            results = self.tracker.process_frame(frame, t_val)

            raw_arr = np.asarray([(r[0], r[1]) for r in results], dtype=np.float32)
            z_arr = np.asarray([r[2] for r in results], dtype=np.float32)
            v_arr = np.asarray([r[3] for r in results], dtype=bool)
            self.rolling_buffer.append_frame(t_val, raw_arr, z_arr, v_arr)
            self.archive_buffer.append_frame(t_val, raw_arr, z_arr, v_arr)

            channels: dict[str, list[Any]] = {}
            for sp, (dx, dy, zncc, valid) in zip(self.tracker.sensors, results):
                channels[sp.sensor_id] = [
                    0.0 if not np.isfinite(dx) else float(dx),
                    0.0 if not np.isfinite(dy) else float(dy),
                    float(zncc),
                    bool(valid),
                ]
            self.pending_traces.append({"t": t_val, "channels": channels})
            return results

    def ingest_jpeg(
        self,
        jpeg_bytes: bytes,
        timestamp_s: float,
        *,
        recalibrate: bool = False,
    ) -> list[tuple[float, float, float, bool]] | None:
        """Decode a single WebSocket JPEG frame (mode A browser_webcam) and track without storing frame history."""
        if not jpeg_bytes:
            return None
        buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            raise ValueError("Failed to decode JPEG webcam frame")
        with self._lock:
            if recalibrate:
                self._recalibrate_requested = True
            self._latest_preview_jpeg = jpeg_bytes
            return self.ingest_frame(gray, timestamp_s)

    def request_recalibration(self) -> None:
        """Request reference T0 re-capture on the next frame."""
        with self._lock:
            self._recalibrate_requested = True
            self._last_activity_monotonic = time.monotonic()

    def set_ods_frequency(self, freq_hz: float | None) -> None:
        """Dynamically pin or clear the live ODS frequency while streaming."""
        with self._lock:
            self._last_activity_monotonic = time.monotonic()
            self.config = replace(self.config, pinned_ods_freq_hz=freq_hz)
            if self.analyzer is not None:
                self.analyzer.set_pinned_ods_frequency(freq_hz)

    def mark_error(self, message: str) -> None:
        """Record terminal stream/adapter error."""
        with self._lock:
            if self.state not in ("STOPPING", "STOPPED", "PERSISTED"):
                self.state = "ERROR"
            self.error_message = str(message)

    def mark_stopped(self) -> None:
        """Mark session stopped on natural stream EOF or shutdown."""
        with self._lock:
            if self.state not in ("PERSISTED", "ERROR"):
                self.state = "STOPPED"

    def get_latest_frame_jpeg(self) -> bytes | None:
        """Return latest preview JPEG if available, falling back to reference T0 JPEG."""
        with self._lock:
            return self._latest_preview_jpeg or self._reference_frame_jpeg

    def get_reference_frame_jpeg(self) -> bytes | None:
        """Return compressed reference T0 frame JPEG bytes."""
        with self._lock:
            return self._reference_frame_jpeg

    def drain_trace_batch(self) -> list[dict[str, Any]]:
        """Drain bounded live trace points for WebSocket oscilloscope streaming."""
        with self._lock:
            batch = list(self.pending_traces)
            self.pending_traces.clear()
            return batch

    def get_rolling_telemetry(self, force: bool = False) -> dict[str, Any]:
        """Return throttled (or forced) JSON-safe MeshTelemetryPacket dictionary."""
        with self._lock:
            if self.analyzer is None:
                return {
                    "session_id": self.config.session_id,
                    "state": self.state,
                    "seq": 0,
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "buffer_filled": 0,
                    "buffer_capacity": self.rolling_buffer.capacity,
                    "required_warmup_samples": 64,
                    "window_duration_s": 0.0,
                    "valid_ratio": 0.0,
                    "measured_fps": self.config.expected_fps,
                    "dropped_frames": self._dropped_frames_estimate,
                    "jitter_ratio": None,
                    "timing_status": "BUFFERING",
                    "timebase_source": self.config.timebase_source,
                    "pinned_ods_freq_hz": self.config.pinned_ods_freq_hz,
                    "active_ods_freq_hz": None,
                    "ods_units": None,
                    "validity": {
                        "calibration_state": (
                            "CALIBRATED_PLANAR"
                            if self.config.calibration is not None and self.config.calibration.level == "PLANAR_CALIBRATED"
                            else ("CALIBRATED_SCALAR_LEGACY" if self.config.calibration is not None and self.config.calibration.level == "SCALAR_LEGACY" else "PIXEL_ONLY")
                        ),
                        "validity_state": "DEGRADED",
                        "uncertainty_state": "MODEL_ESTIMATED_UNVALIDATED",
                        "frequency_envelope": {
                            "f_min_hz": 0.5,
                            "f_max_hz": 0.42 * float(self.config.expected_fps),
                            "nyquist_hz": 0.5 * float(self.config.expected_fps),
                            "limiting_factor": "NYQUIST_GUARD",
                            "phase_f_max_hz": None,
                            "exposure_attenuation_quantified": self.config.exposure_us is not None,
                        },
                        "permitted_analyses": ["PIXEL_SPECTRUM"],
                        "reasons": [],
                    },
                    "sensors": [
                        {
                            "sensor_id": s.sensor_id,
                            "label": s.label,
                            "role": s.role,
                            "dof_mode": s.dof_mode,
                            "classification": None,
                            "ref_center_px": list(s.ref_center_px),
                            "bbox_xywh": list(s.bbox_xywh),
                            "latest_disp_px": [0.0, 0.0],
                            "latest_disp_mm": None,
                            "rms_px": 0.0,
                            "rms_mm": None,
                            "dominant_freq_hz": None,
                            "synchronous_1x_frequency_hz": None,
                            "synchronous_1x_amplitude": None,
                            "zncc": 0.0,
                            "mean_valid_zncc": 0.0,
                            "signal_quality": "BUFFERING",
                            "valid_fraction": 0.0,
                            "contaminated_anchor": False,
                            "u_expanded_95_disp_mm": None,
                        }
                        for s in self.config.sensors
                    ],
                    "ego_motion_summary": {
                        "tier_used": "NONE",
                        "anchor_rms_px": 0.0,
                        "loao_rmse_px": None,
                        "contaminated_anchor_ids": [],
                        "used_anchor_ids": [],
                        "parallax_assessment": {"status": "OK_COPLANAR", "u_parallax_px": 0.0, "reasons": []},
                    },
                    "ods_live": None,
                    "baseline_mac": None,
                    "layer1_status": "INSUFFICIENT_MEASUREMENT_VALIDITY",
                    "layer1_summary": None,
                    "warnings": list(self.warnings),
                    "error_message": self.error_message,
                }

            snap = self.rolling_buffer.snapshot()
            packet: MeshTelemetryPacket = self.analyzer.analyze(
                snap,
                dropped_frames=self._dropped_frames_estimate,
                extra_warnings=self.warnings,
                error_message=self.error_message,
                force=force,
            )
            if self.state not in ("ERROR", "STOPPING", "STOPPED", "PERSISTED"):
                self.state = packet.state
            telemetry = packet.to_dict()
            telemetry["state"] = self.state
            self._last_telemetry = telemetry
            return telemetry

    def capture_snapshot(
        self,
        storage: StorageManager | None = None,
        *,
        run_id: str | None = None,
        persist_run: bool = True,
    ) -> dict[str, Any]:
        """Compute full V2 mesh analysis from current buffered window and optionally persist to SQLite + NPZ v2."""
        with self._lock:
            if self.analyzer is None or len(self.archive_buffer) == 0:
                return {
                    "session_id": self.config.session_id,
                    "status": "NoData",
                    "frames_analysed": 0,
                    "run_id": None,
                }

            snap = self.archive_buffer.snapshot()
            video_label = (
                self.config.video_path
                or f"stream://{self.config.source_type}/{self.config.session_id}"
            )
            mesh_res = self.analyzer.build_persistable_mesh_result(
                snap,
                video_label=video_label,
            )
            diag_v2 = run_two_layer_diagnostics(
                mesh_res,
                spatial_baseline=self.config.spatial_baseline,
                nominal_rpm=self.config.nominal_rpm,
                sensor_groups=self.config.sensor_groups,
            )
            diag_dict = diag_v2.to_dict()
            telemetry = self.get_rolling_telemetry(force=True)

            saved_run_id: str | None = None
            stored_dict: dict[str, Any] | None = None
            if persist_run and storage is not None:
                asset_id = self.config.asset_id or "quick_bench"
                if storage.get_asset(asset_id) is None:
                    first_tgt = next(
                        (s for s in self.config.sensors if s.role == "TARGET"),
                        self.config.sensors[0],
                    )
                    first_anc = next(
                        (s for s in self.config.sensors if s.role == "STATIC_ANCHOR"),
                        first_tgt,
                    )
                    tx, ty, tw, th = first_tgt.bbox_xywh
                    ax, ay, aw, ah = first_anc.bbox_xywh
                    storage.create_asset(
                        name="Quick Bench Asset" if asset_id == "quick_bench" else asset_id,
                        target_roi=ROI(tx, ty, tw, th),
                        anchor_roi=ROI(ax, ay, aw, ah),
                        expected_fps=self.config.expected_fps,
                        nominal_speed_rpm=self.config.nominal_rpm,
                        description="Auto-generated asset for live V2 mesh monitoring runs.",
                        asset_id=asset_id,
                    )
                arrays = mesh_arrays_from_result(mesh_res)
                stored = storage.save_mesh_run(
                    summary=mesh_res,
                    arrays=arrays,
                    asset_id=asset_id,
                    calibration_id=self.config.calibration_id,
                    spatial_baseline_id=self.config.spatial_baseline_id,
                    diagnostics_v2=diag_dict,
                    run_id=run_id,
                    owner_id=self.config.owner_id,
                )
                saved_run_id = stored.run_id
                stored_dict = stored.to_dict()

            return {
                "session_id": self.config.session_id,
                "run_id": saved_run_id,
                "frames_analysed": int(mesh_res["frames_analysed"]),
                "telemetry": telemetry,
                "mesh_run": stored_dict,
                "diagnostics_v2": diag_dict,
                "measurement_validity": mesh_res["measurement_validity"],
                "ods_results": mesh_res["ods_results"],
                "sensors": mesh_res["sensors"],
            }

    def stop_and_persist(
        self,
        storage: StorageManager | None = None,
        *,
        persist_run: bool = True,
    ) -> dict[str, Any]:
        """Finalize V2 live mesh session and optionally persist final mesh run."""
        with self._lock:
            self.state = "STOPPING"
            if self.analyzer is None or len(self.archive_buffer) == 0:
                self.state = "PERSISTED" if persist_run else "STOPPED"
                return {
                    "session_id": self.config.session_id,
                    "session_mode": "live_mesh_v2",
                    "status": "NoData",
                    "frames_analysed": 0,
                    "run_id": None,
                }
            res = self.capture_snapshot(storage, persist_run=persist_run)
            self.state = "PERSISTED" if persist_run else "STOPPED"
            res["session_mode"] = "live_mesh_v2"
            res["state"] = self.state
            return res
