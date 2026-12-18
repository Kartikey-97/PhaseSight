"""Independent sparse virtual sensor mesh tracking for PhaseSight V2."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np

from phasesight.virtual_sensors.dic import (
    Directional1DDICTracker,
    ICGNDICTracker,
    PyrLKTemplateTracker,
    UpsampledZNCCTemplateTracker,
    VirtualSensorTracker,
    _ensure_gray_f32,
)
from phasesight.virtual_sensors.models import VirtualSensorSpec
from phasesight.virtual_sensors.selector import (
    DEFAULT_MAX_CORE_SIZE,
    TEXTURE_DIRECTIONAL_1D,
    TEXTURE_ICGN_2D,
    UNOBSERVABLE_APERTURE,
    TextureScore,
    resolve_sensor_subset,
)


@dataclass(frozen=True)
class VirtualSensorTimeSeries:
    """Synchronized multi-channel displacement time series across M virtual sensors."""

    timestamps_s: np.ndarray  # (T,) float64
    sensor_ids: list[str]
    roles: list[str]
    raw_px: np.ndarray  # (M, T, 2) float32
    zncc: np.ndarray  # (M, T) float32
    valid_mask: np.ndarray  # (M, T) bool
    dof_mode: list[str]
    valid_axis: list[tuple[float, float] | None]
    texture_scores: list[TextureScore]
    resolved_bboxes_xywh: list[tuple[int, int, int, int]]
    unobservable_axis_reasons: list[str | None]


class VirtualSensorMeshTracker:
    """Tracks M independent virtual sensors simultaneously against fixed T0 templates."""

    def __init__(
        self,
        first_frame: np.ndarray,
        sensors: Sequence[VirtualSensorSpec],
        *,
        auto_expand_subset: bool = True,
        min_zncc: float = 0.75,
        max_iters: int = 25,
        convergence_tol_px: float = 1e-4,
        coarse_search_radius_px: int = 16,
        upsample_factor: int = 100,
        record_history: bool = True,
        initial_history_capacity: int = 256,
        tau_2d: float | None = None,
        tau_1d: float | None = None,
        max_core_size: int | None = DEFAULT_MAX_CORE_SIZE,
    ) -> None:
        if not sensors:
            raise ValueError("VirtualSensorMeshTracker requires at least one VirtualSensorSpec")
        sensor_list = list(sensors)
        seen_ids: set[str] = set()
        for spec in sensor_list:
            if spec.sensor_id in seen_ids:
                raise ValueError(f"Duplicate sensor_id '{spec.sensor_id}' in VirtualSensorMeshTracker")
            seen_ids.add(spec.sensor_id)

        gray0 = _ensure_gray_f32(first_frame)
        self.frame_shape: tuple[int, int] = (int(gray0.shape[0]), int(gray0.shape[1]))
        self.auto_expand_subset = bool(auto_expand_subset)
        self.min_zncc = float(min_zncc)
        self.record_history = bool(record_history)

        self.sensors: list[VirtualSensorSpec] = []
        self.texture_scores: list[TextureScore] = []
        self._trackers: list[VirtualSensorTracker | None] = []
        self._unobservable_reasons: list[str | None] = []

        all_centers = [spec.ref_center_px for spec in sensor_list]
        for idx, spec in enumerate(sensor_list):
            other_centers = [c for j, c in enumerate(all_centers) if j != idx]
            resolved_box, score = resolve_sensor_subset(
                gray0,
                spec,
                other_centers=other_centers,
                auto_expand_subset=self.auto_expand_subset,
                max_core_size=max_core_size,
                tau_2d=tau_2d,
                tau_1d=tau_1d,
            )

            tracker_obj: VirtualSensorTracker | None = None
            eff_dof_mode = score.dof_mode
            eff_axis: tuple[float, float] | None = None
            unobs_reason: str | None = score.unobservable_axis_reason

            if score.dof_mode != "REJECTED":
                algo = spec.tracker_algo
                if algo == "AUTO":
                    if (
                        score.classification == TEXTURE_DIRECTIONAL_1D
                        or (spec.dof_mode == "1D_DIRECTIONAL" and spec.valid_axis_unit is not None)
                    ):
                        algo = "DIRECTIONAL_1D"
                    else:
                        algo = "ICGN_2D"

                if algo == "DIRECTIONAL_1D":
                    axis = spec.valid_axis_unit or score.e1
                    if axis is None:
                        eff_dof_mode = "REJECTED"
                    else:
                        try:
                            tracker_obj = Directional1DDICTracker(
                                gray0,
                                resolved_box,
                                axis,
                                min_zncc=self.min_zncc,
                                max_iters=max_iters,
                                convergence_tol_px=convergence_tol_px,
                                coarse_search_radius_px=coarse_search_radius_px,
                                max_core_size=None,
                            )
                            eff_dof_mode = "1D_DIRECTIONAL"
                            eff_axis = tracker_obj.axis_unit
                            unobs_reason = UNOBSERVABLE_APERTURE
                        except ValueError:
                            eff_dof_mode = "REJECTED"
                            tracker_obj = None
                elif algo == "UPSAMPLED_ZNCC":
                    tracker_obj = UpsampledZNCCTemplateTracker(
                        gray0,
                        resolved_box,
                        upsample_factor=upsample_factor,
                        min_zncc=self.min_zncc,
                    )
                    eff_dof_mode = "2D_FULL"
                    unobs_reason = None
                elif algo == "PYRLK":
                    tracker_obj = PyrLKTemplateTracker(
                        gray0,
                        resolved_box,
                        min_zncc=self.min_zncc,
                    )
                    eff_dof_mode = "2D_FULL"
                    unobs_reason = None
                else:
                    # ICGN_2D (explicit or AUTO when TEXTURE_ICGN_2D)
                    if score.classification == TEXTURE_ICGN_2D or spec.tracker_algo == "ICGN_2D":
                        try:
                            tracker_obj = ICGNDICTracker(
                                gray0,
                                resolved_box,
                                min_zncc=self.min_zncc,
                                max_iters=max_iters,
                                convergence_tol_px=convergence_tol_px,
                                coarse_search_radius_px=coarse_search_radius_px,
                                max_core_size=None,
                            )
                            eff_dof_mode = "2D_FULL"
                            unobs_reason = None
                        except ValueError:
                            eff_dof_mode = "REJECTED"
                            tracker_obj = None

            resolved_center = (
                (
                    float(resolved_box[0]) + float(resolved_box[2]) / 2.0,
                    float(resolved_box[1]) + float(resolved_box[3]) / 2.0,
                )
                if resolved_box != spec.bbox_xywh
                else spec.ref_center_px
            )
            resolved_spec = replace(
                spec,
                bbox_xywh=resolved_box,
                ref_center_px=resolved_center,
                dof_mode=eff_dof_mode,  # type: ignore[arg-type]
                valid_axis_unit=eff_axis,
            )
            self.sensors.append(resolved_spec)
            self.texture_scores.append(score)
            self._trackers.append(tracker_obj)
            self._unobservable_reasons.append(unobs_reason)

        # Explicitly drop reference to full first frame immediately after crop extraction
        del gray0

        self._sensor_count = len(self.sensors)
        self._frame_count = 0
        self._cap = max(16, int(initial_history_capacity))
        if self.record_history:
            self._hist_timestamps = np.empty(self._cap, dtype=np.float64)
            self._hist_raw_px = np.empty((self._sensor_count, self._cap, 2), dtype=np.float32)
            self._hist_zncc = np.empty((self._sensor_count, self._cap), dtype=np.float32)
            self._hist_valid = np.empty((self._sensor_count, self._cap), dtype=bool)
        else:
            self._hist_timestamps = np.empty(0, dtype=np.float64)
            self._hist_raw_px = np.empty((self._sensor_count, 0, 2), dtype=np.float32)
            self._hist_zncc = np.empty((self._sensor_count, 0), dtype=np.float32)
            self._hist_valid = np.empty((self._sensor_count, 0), dtype=bool)

    def _grow_history(self) -> None:
        new_cap = self._cap * 2
        ts_new = np.empty(new_cap, dtype=np.float64)
        ts_new[: self._cap] = self._hist_timestamps
        self._hist_timestamps = ts_new

        px_new = np.empty((self._sensor_count, new_cap, 2), dtype=np.float32)
        px_new[:, : self._cap, :] = self._hist_raw_px
        self._hist_raw_px = px_new

        z_new = np.empty((self._sensor_count, new_cap), dtype=np.float32)
        z_new[:, : self._cap] = self._hist_zncc
        self._hist_zncc = z_new

        v_new = np.empty((self._sensor_count, new_cap), dtype=bool)
        v_new[:, : self._cap] = self._hist_valid
        self._hist_valid = v_new

        self._cap = new_cap

    def process_frame(
        self, frame_gray: np.ndarray, timestamp_s: float
    ) -> list[tuple[float, float, float, bool]]:
        """Update all M virtual sensors on one frame and return (dx_px, dy_px, zncc, valid) per sensor."""
        if not math.isfinite(float(timestamp_s)):
            raise ValueError("timestamp_s must be finite")

        gray = _ensure_gray_f32(frame_gray)
        if gray.shape[:2] != self.frame_shape:
            raise ValueError(
                f"Frame dimensions {gray.shape[:2]} do not match initialized {self.frame_shape}"
            )

        results: list[tuple[float, float, float, bool]] = []
        if self.record_history and self._frame_count >= self._cap:
            self._grow_history()

        t_idx = self._frame_count
        if self.record_history:
            self._hist_timestamps[t_idx] = float(timestamp_s)

        for m, tracker in enumerate(self._trackers):
            if tracker is None:
                dx, dy, zncc, valid = float("nan"), float("nan"), 0.0, False
            else:
                sample = tracker.track(gray)
                dx, dy, zncc, valid = sample.dx_px, sample.dy_px, sample.zncc, sample.valid

            results.append((dx, dy, zncc, valid))
            if self.record_history:
                self._hist_raw_px[m, t_idx, 0] = dx
                self._hist_raw_px[m, t_idx, 1] = dy
                self._hist_zncc[m, t_idx] = zncc
                self._hist_valid[m, t_idx] = valid

        self._frame_count += 1
        return results

    def to_timeseries(self) -> VirtualSensorTimeSeries:
        """Return a trimmed VirtualSensorTimeSeries snapshot of all recorded frames."""
        n = self._frame_count
        return VirtualSensorTimeSeries(
            timestamps_s=self._hist_timestamps[:n].copy(),
            sensor_ids=[s.sensor_id for s in self.sensors],
            roles=[s.role for s in self.sensors],
            raw_px=self._hist_raw_px[:, :n, :].copy(),
            zncc=self._hist_zncc[:, :n].copy(),
            valid_mask=self._hist_valid[:, :n].copy(),
            dof_mode=[s.dof_mode for s in self.sensors],
            valid_axis=[s.valid_axis_unit for s in self.sensors],
            texture_scores=list(self.texture_scores),
            resolved_bboxes_xywh=[s.bbox_xywh for s in self.sensors],
            unobservable_axis_reasons=list(self._unobservable_reasons),
        )
