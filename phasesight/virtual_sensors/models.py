"""Core data models, contracts, and validation helpers for PhaseSight V2 virtual sensors."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Any, Literal, Mapping, Sequence


VALID_SHUTTER_MODES: tuple[str, ...] = ("GLOBAL", "ROLLING", "UNKNOWN")
VALID_CALIBRATION_LEVELS: tuple[str, ...] = (
    "PIXEL_ONLY",
    "SCALAR_LEGACY",
    "PLANAR_CALIBRATED",
)
VALID_SENSOR_ROLES: tuple[str, ...] = ("TARGET", "STATIC_ANCHOR")
VALID_TRACKER_ALGOS: tuple[str, ...] = (
    "AUTO",
    "ICGN_2D",
    "DIRECTIONAL_1D",
    "UPSAMPLED_ZNCC",
    "PYRLK",
)
VALID_DOF_MODES: tuple[str, ...] = ("2D_FULL", "1D_DIRECTIONAL", "REJECTED")
VALID_PLANE_RELATIONS: tuple[str, ...] = (
    "COPLANAR_VERIFIED",
    "OFF_PLANE_KNOWN_DEPTH",
    "UNKNOWN_DEPTH",
)


def _require_mapping(data: Any, cls_name: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls_name}.from_dict expects a mapping, got {type(data).__name__}")
    return data


def _require_key(data: Mapping[str, Any], key: str, cls_name: str) -> Any:
    if key not in data:
        raise ValueError(f"{cls_name} missing required field '{key}'")
    return data[key]


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _require_literal(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    ival = int(value)
    if min_value is not None and ival < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {ival}")
    return ival


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (numbers.Integral, numbers.Real)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strictly_greater and not (fval > min_value):
            raise ValueError(f"{name} must be > {min_value}, got {fval}")
        if not strictly_greater and fval < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def _require_point_2d(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be a 2-element sequence, got {value!r}")
    return (
        _require_finite_float(value[0], f"{name}[0]"),
        _require_finite_float(value[1], f"{name}[1]"),
    )


def _require_bbox_xywh(value: Any, name: str = "bbox_xywh") -> tuple[int, int, int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{name} must be a 4-element (x, y, width, height) sequence, got {value!r}")
    return (
        _require_int(value[0], f"{name}[0]", min_value=0),
        _require_int(value[1], f"{name}[1]", min_value=0),
        _require_int(value[2], f"{name}[2]", min_value=1),
        _require_int(value[3], f"{name}[3]", min_value=1),
    )


def _require_matrix(value: Any, rows: int, cols: int, name: str) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        raise ValueError(f"{name} must be a {rows}x{cols} matrix")
    matrix: list[list[float]] = []
    for r_idx, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"{name}[{r_idx}] must have length {cols}")
        matrix.append(
            [_require_finite_float(cell, f"{name}[{r_idx}][{c_idx}]") for c_idx, cell in enumerate(row)]
        )
    return matrix


def _require_float_sequence(
    value: Any,
    name: str,
    *,
    min_len: int = 1,
    min_value: float | None = None,
    max_value: float | None = None,
) -> list[float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of floats")
    if len(value) < min_len:
        raise ValueError(f"{name} must contain at least {min_len} element(s)")
    return [
        _require_finite_float(item, f"{name}[{idx}]", min_value=min_value, max_value=max_value)
        for idx, item in enumerate(value)
    ]


@dataclass(frozen=True)
class AcquisitionMetadata:
    """Measured frame-rate, timing jitter, and shutter metadata for one capture or video."""

    camera_id: str
    width: int
    height: int
    nominal_fps: float
    measured_fps: float
    timestamp_jitter_ratio: float
    dropped_frame_fraction: float
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"]
    exposure_us: float | None = None
    row_readout_us: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_id", _require_non_empty_str(self.camera_id, "camera_id"))
        object.__setattr__(self, "width", _require_int(self.width, "width", min_value=1))
        object.__setattr__(self, "height", _require_int(self.height, "height", min_value=1))
        object.__setattr__(
            self,
            "nominal_fps",
            _require_finite_float(self.nominal_fps, "nominal_fps", min_value=0.0, strictly_greater=True),
        )
        object.__setattr__(
            self,
            "measured_fps",
            _require_finite_float(self.measured_fps, "measured_fps", min_value=0.0, strictly_greater=True),
        )
        object.__setattr__(
            self,
            "timestamp_jitter_ratio",
            _require_finite_float(self.timestamp_jitter_ratio, "timestamp_jitter_ratio", min_value=0.0),
        )
        object.__setattr__(
            self,
            "dropped_frame_fraction",
            _require_finite_float(
                self.dropped_frame_fraction,
                "dropped_frame_fraction",
                min_value=0.0,
                max_value=1.0,
            ),
        )
        object.__setattr__(
            self,
            "shutter_mode",
            _require_literal(self.shutter_mode, VALID_SHUTTER_MODES, "shutter_mode"),
        )
        if self.exposure_us is not None:
            object.__setattr__(
                self,
                "exposure_us",
                _require_finite_float(self.exposure_us, "exposure_us", min_value=0.0, strictly_greater=True),
            )
        if self.row_readout_us is not None:
            object.__setattr__(
                self,
                "row_readout_us",
                _require_finite_float(
                    self.row_readout_us, "row_readout_us", min_value=0.0, strictly_greater=True
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize acquisition metadata to a JSON-safe dictionary."""
        return {
            "camera_id": self.camera_id,
            "width": self.width,
            "height": self.height,
            "nominal_fps": self.nominal_fps,
            "measured_fps": self.measured_fps,
            "timestamp_jitter_ratio": self.timestamp_jitter_ratio,
            "dropped_frame_fraction": self.dropped_frame_fraction,
            "shutter_mode": self.shutter_mode,
            "exposure_us": self.exposure_us,
            "row_readout_us": self.row_readout_us,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AcquisitionMetadata:
        """Construct and validate AcquisitionMetadata from a dictionary."""
        m = _require_mapping(data, "AcquisitionMetadata")
        return cls(
            camera_id=_require_key(m, "camera_id", "AcquisitionMetadata"),
            width=_require_key(m, "width", "AcquisitionMetadata"),
            height=_require_key(m, "height", "AcquisitionMetadata"),
            nominal_fps=_require_key(m, "nominal_fps", "AcquisitionMetadata"),
            measured_fps=_require_key(m, "measured_fps", "AcquisitionMetadata"),
            timestamp_jitter_ratio=_require_key(m, "timestamp_jitter_ratio", "AcquisitionMetadata"),
            dropped_frame_fraction=_require_key(m, "dropped_frame_fraction", "AcquisitionMetadata"),
            shutter_mode=_require_key(m, "shutter_mode", "AcquisitionMetadata"),
            exposure_us=m.get("exposure_us"),
            row_readout_us=m.get("row_readout_us"),
        )


@dataclass(frozen=True)
class CameraCalibration:
    """Geometric calibration hierarchy: pixel-only, legacy scalar, or planar homography."""

    calibration_id: str
    level: Literal["PIXEL_ONLY", "SCALAR_LEGACY", "PLANAR_CALIBRATED"]
    camera_matrix_k: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    homography_px_to_mm: list[list[float]] | None = None
    scalar_mm_per_px: float | None = None
    reprojection_rmse_px: float | None = None
    physical_scale_rel_unc: float | None = None
    plane_label: str = "primary_machine_plane"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "calibration_id", _require_non_empty_str(self.calibration_id, "calibration_id")
        )
        object.__setattr__(
            self, "level", _require_literal(self.level, VALID_CALIBRATION_LEVELS, "level")
        )
        if self.camera_matrix_k is not None:
            object.__setattr__(
                self, "camera_matrix_k", _require_matrix(self.camera_matrix_k, 3, 3, "camera_matrix_k")
            )
        if self.dist_coeffs is not None:
            object.__setattr__(
                self, "dist_coeffs", _require_float_sequence(self.dist_coeffs, "dist_coeffs", min_len=1)
            )
        if self.homography_px_to_mm is not None:
            object.__setattr__(
                self,
                "homography_px_to_mm",
                _require_matrix(self.homography_px_to_mm, 3, 3, "homography_px_to_mm"),
            )
        if self.scalar_mm_per_px is not None:
            object.__setattr__(
                self,
                "scalar_mm_per_px",
                _require_finite_float(
                    self.scalar_mm_per_px, "scalar_mm_per_px", min_value=0.0, strictly_greater=True
                ),
            )
        if self.reprojection_rmse_px is not None:
            object.__setattr__(
                self,
                "reprojection_rmse_px",
                _require_finite_float(self.reprojection_rmse_px, "reprojection_rmse_px", min_value=0.0),
            )
        if self.physical_scale_rel_unc is not None:
            object.__setattr__(
                self,
                "physical_scale_rel_unc",
                _require_finite_float(
                    self.physical_scale_rel_unc, "physical_scale_rel_unc", min_value=0.0
                ),
            )
        object.__setattr__(
            self, "plane_label", _require_non_empty_str(self.plane_label, "plane_label")
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration profile to a JSON-safe dictionary."""
        return {
            "calibration_id": self.calibration_id,
            "level": self.level,
            "camera_matrix_k": (
                [list(row) for row in self.camera_matrix_k]
                if self.camera_matrix_k is not None
                else None
            ),
            "dist_coeffs": list(self.dist_coeffs) if self.dist_coeffs is not None else None,
            "homography_px_to_mm": (
                [list(row) for row in self.homography_px_to_mm]
                if self.homography_px_to_mm is not None
                else None
            ),
            "scalar_mm_per_px": self.scalar_mm_per_px,
            "reprojection_rmse_px": self.reprojection_rmse_px,
            "physical_scale_rel_unc": self.physical_scale_rel_unc,
            "plane_label": self.plane_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CameraCalibration:
        """Construct and validate CameraCalibration from a dictionary."""
        m = _require_mapping(data, "CameraCalibration")
        return cls(
            calibration_id=_require_key(m, "calibration_id", "CameraCalibration"),
            level=_require_key(m, "level", "CameraCalibration"),
            camera_matrix_k=m.get("camera_matrix_k"),
            dist_coeffs=m.get("dist_coeffs"),
            homography_px_to_mm=m.get("homography_px_to_mm"),
            scalar_mm_per_px=m.get("scalar_mm_per_px"),
            reprojection_rmse_px=m.get("reprojection_rmse_px"),
            physical_scale_rel_unc=m.get("physical_scale_rel_unc", None),
            plane_label=m.get("plane_label", "primary_machine_plane"),
        )


@dataclass
class VirtualSensorSpec:
    """Independent labeled virtual measurement channel or stationary reference anchor."""

    sensor_id: str
    label: str
    role: Literal["TARGET", "STATIC_ANCHOR"]
    asset_id: str
    bbox_xywh: tuple[int, int, int, int]
    ref_center_px: tuple[float, float]
    tracker_algo: Literal["AUTO", "ICGN_2D", "DIRECTIONAL_1D", "UPSAMPLED_ZNCC", "PYRLK"] = "AUTO"
    dof_mode: Literal["2D_FULL", "1D_DIRECTIONAL", "REJECTED"] = "2D_FULL"
    valid_axis_unit: tuple[float, float] | None = None
    plane_relation: Literal["COPLANAR_VERIFIED", "OFF_PLANE_KNOWN_DEPTH", "UNKNOWN_DEPTH"] = (
        "UNKNOWN_DEPTH"
    )
    depth_ratio_za_over_zt: float | None = None
    physical_pos_mm: tuple[float, float] | None = None
    local_jacobian_mm_per_px: list[list[float]] | None = None

    def __post_init__(self) -> None:
        self.sensor_id = _require_non_empty_str(self.sensor_id, "sensor_id")
        self.label = _require_non_empty_str(self.label, "label")
        self.role = _require_literal(self.role, VALID_SENSOR_ROLES, "role")  # type: ignore[assignment]
        self.asset_id = _require_non_empty_str(self.asset_id, "asset_id")
        self.bbox_xywh = _require_bbox_xywh(self.bbox_xywh, "bbox_xywh")
        self.ref_center_px = _require_point_2d(self.ref_center_px, "ref_center_px")
        self.tracker_algo = _require_literal(  # type: ignore[assignment]
            self.tracker_algo, VALID_TRACKER_ALGOS, "tracker_algo"
        )
        self.dof_mode = _require_literal(  # type: ignore[assignment]
            self.dof_mode, VALID_DOF_MODES, "dof_mode"
        )
        if self.valid_axis_unit is not None:
            ux, uy = _require_point_2d(self.valid_axis_unit, "valid_axis_unit")
            if math.hypot(ux, uy) <= 1e-9:
                raise ValueError("valid_axis_unit must be a non-zero 2D vector")
            self.valid_axis_unit = (ux, uy)
        self.plane_relation = _require_literal(  # type: ignore[assignment]
            self.plane_relation, VALID_PLANE_RELATIONS, "plane_relation"
        )
        if self.depth_ratio_za_over_zt is not None:
            self.depth_ratio_za_over_zt = _require_finite_float(
                self.depth_ratio_za_over_zt,
                "depth_ratio_za_over_zt",
                min_value=0.0,
                strictly_greater=True,
            )
        if self.physical_pos_mm is not None:
            self.physical_pos_mm = _require_point_2d(self.physical_pos_mm, "physical_pos_mm")
        if self.local_jacobian_mm_per_px is not None:
            self.local_jacobian_mm_per_px = _require_matrix(
                self.local_jacobian_mm_per_px, 2, 2, "local_jacobian_mm_per_px"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize virtual sensor specification to a JSON-safe dictionary."""
        return {
            "sensor_id": self.sensor_id,
            "label": self.label,
            "role": self.role,
            "asset_id": self.asset_id,
            "bbox_xywh": list(self.bbox_xywh),
            "ref_center_px": list(self.ref_center_px),
            "tracker_algo": self.tracker_algo,
            "dof_mode": self.dof_mode,
            "valid_axis_unit": list(self.valid_axis_unit) if self.valid_axis_unit is not None else None,
            "plane_relation": self.plane_relation,
            "depth_ratio_za_over_zt": self.depth_ratio_za_over_zt,
            "physical_pos_mm": list(self.physical_pos_mm) if self.physical_pos_mm is not None else None,
            "local_jacobian_mm_per_px": (
                [list(row) for row in self.local_jacobian_mm_per_px]
                if self.local_jacobian_mm_per_px is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VirtualSensorSpec:
        """Construct and validate VirtualSensorSpec from a dictionary."""
        m = _require_mapping(data, "VirtualSensorSpec")
        raw_axis = m.get("valid_axis_unit")
        raw_phys = m.get("physical_pos_mm")
        return cls(
            sensor_id=_require_key(m, "sensor_id", "VirtualSensorSpec"),
            label=_require_key(m, "label", "VirtualSensorSpec"),
            role=_require_key(m, "role", "VirtualSensorSpec"),
            asset_id=_require_key(m, "asset_id", "VirtualSensorSpec"),
            bbox_xywh=tuple(_require_key(m, "bbox_xywh", "VirtualSensorSpec")),  # type: ignore[arg-type]
            ref_center_px=tuple(_require_key(m, "ref_center_px", "VirtualSensorSpec")),  # type: ignore[arg-type]
            tracker_algo=m.get("tracker_algo", "AUTO"),
            dof_mode=m.get("dof_mode", "2D_FULL"),
            valid_axis_unit=tuple(raw_axis) if raw_axis is not None else None,  # type: ignore[arg-type]
            plane_relation=m.get("plane_relation", "UNKNOWN_DEPTH"),
            depth_ratio_za_over_zt=m.get("depth_ratio_za_over_zt"),
            physical_pos_mm=tuple(raw_phys) if raw_phys is not None else None,  # type: ignore[arg-type]
            local_jacobian_mm_per_px=m.get("local_jacobian_mm_per_px"),
        )


@dataclass(frozen=True)
class OdsResult:
    """Complex Operational Deflection Shape (ODS) and cross-channel coherence snapshot."""

    frequency_hz: float
    order_multiple: float | None
    reference_sensor_id: str
    sensor_ids: list[str]
    amplitudes: list[float]
    phases_deg: list[float]
    phase_unc_deg: list[float | None]
    coherences: list[float]
    valid_mask: list[bool]
    baseline_mac: float | None = None
    amplitude_ratio_vs_baseline: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "frequency_hz",
            _require_finite_float(self.frequency_hz, "frequency_hz", min_value=0.0, strictly_greater=True),
        )
        if self.order_multiple is not None:
            object.__setattr__(
                self,
                "order_multiple",
                _require_finite_float(
                    self.order_multiple, "order_multiple", min_value=0.0, strictly_greater=True
                ),
            )
        ref_id = _require_non_empty_str(self.reference_sensor_id, "reference_sensor_id")
        object.__setattr__(self, "reference_sensor_id", ref_id)

        if isinstance(self.sensor_ids, (str, bytes)) or not isinstance(self.sensor_ids, Sequence):
            raise ValueError("sensor_ids must be a sequence of sensor IDs")
        if len(self.sensor_ids) == 0:
            raise ValueError("sensor_ids must not be empty")
        clean_ids = [_require_non_empty_str(s, f"sensor_ids[{i}]") for i, s in enumerate(self.sensor_ids)]
        if len(set(clean_ids)) != len(clean_ids):
            raise ValueError("sensor_ids must contain unique identifiers")
        if ref_id not in clean_ids:
            raise ValueError(f"reference_sensor_id '{ref_id}' must be present in sensor_ids")
        object.__setattr__(self, "sensor_ids", clean_ids)

        n = len(clean_ids)
        amps = _require_float_sequence(self.amplitudes, "amplitudes", min_len=n, min_value=0.0)
        phases = _require_float_sequence(self.phases_deg, "phases_deg", min_len=n)
        cohs = _require_float_sequence(
            self.coherences, "coherences", min_len=n, min_value=0.0, max_value=1.0
        )

        if isinstance(self.phase_unc_deg, (str, bytes)) or not isinstance(self.phase_unc_deg, Sequence):
            raise ValueError("phase_unc_deg must be a sequence")
        if isinstance(self.valid_mask, (str, bytes)) or not isinstance(self.valid_mask, Sequence):
            raise ValueError("valid_mask must be a sequence")

        for field_name, seq in (
            ("amplitudes", amps),
            ("phases_deg", phases),
            ("phase_unc_deg", self.phase_unc_deg),
            ("coherences", cohs),
            ("valid_mask", self.valid_mask),
        ):
            if len(seq) != n:
                raise ValueError(
                    f"{field_name} length ({len(seq)}) must match sensor_ids length ({n})"
                )

        clean_phase_unc: list[float | None] = [
            None
            if item is None
            else _require_finite_float(item, f"phase_unc_deg[{idx}]", min_value=0.0)
            for idx, item in enumerate(self.phase_unc_deg)
        ]
        clean_mask = [_require_bool(item, f"valid_mask[{idx}]") for idx, item in enumerate(self.valid_mask)]

        object.__setattr__(self, "amplitudes", amps)
        object.__setattr__(self, "phases_deg", phases)
        object.__setattr__(self, "phase_unc_deg", clean_phase_unc)
        object.__setattr__(self, "coherences", cohs)
        object.__setattr__(self, "valid_mask", clean_mask)

        if self.baseline_mac is not None:
            object.__setattr__(
                self,
                "baseline_mac",
                _require_finite_float(self.baseline_mac, "baseline_mac", min_value=0.0, max_value=1.0),
            )
        if self.amplitude_ratio_vs_baseline is not None:
            object.__setattr__(
                self,
                "amplitude_ratio_vs_baseline",
                _require_finite_float(
                    self.amplitude_ratio_vs_baseline, "amplitude_ratio_vs_baseline", min_value=0.0
                ),
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize ODS result to a JSON-safe dictionary."""
        return {
            "frequency_hz": self.frequency_hz,
            "order_multiple": self.order_multiple,
            "reference_sensor_id": self.reference_sensor_id,
            "sensor_ids": list(self.sensor_ids),
            "amplitudes": list(self.amplitudes),
            "phases_deg": list(self.phases_deg),
            "phase_unc_deg": list(self.phase_unc_deg),
            "coherences": list(self.coherences),
            "valid_mask": list(self.valid_mask),
            "baseline_mac": self.baseline_mac,
            "amplitude_ratio_vs_baseline": self.amplitude_ratio_vs_baseline,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OdsResult:
        """Construct and validate OdsResult from a dictionary."""
        m = _require_mapping(data, "OdsResult")
        return cls(
            frequency_hz=_require_key(m, "frequency_hz", "OdsResult"),
            order_multiple=m.get("order_multiple"),
            reference_sensor_id=_require_key(m, "reference_sensor_id", "OdsResult"),
            sensor_ids=list(_require_key(m, "sensor_ids", "OdsResult")),
            amplitudes=list(_require_key(m, "amplitudes", "OdsResult")),
            phases_deg=list(_require_key(m, "phases_deg", "OdsResult")),
            phase_unc_deg=list(_require_key(m, "phase_unc_deg", "OdsResult")),
            coherences=list(_require_key(m, "coherences", "OdsResult")),
            valid_mask=list(_require_key(m, "valid_mask", "OdsResult")),
            baseline_mac=m.get("baseline_mac"),
            amplitude_ratio_vs_baseline=m.get("amplitude_ratio_vs_baseline"),
        )
