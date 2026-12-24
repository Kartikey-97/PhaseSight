"""Pydantic schemas and JSON sanitization utilities for PhaseSight backend."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


def sanitize_json(obj: Any) -> Any:
    """Recursively converts non-finite floats and NumPy types to clean JSON-safe primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(x) for x in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return sanitize_json(obj.to_dict())
    if hasattr(obj, "__dict__"):
        return sanitize_json(vars(obj))
    return str(obj)


class ROISchema(BaseModel):
    x: int
    y: int
    width: int
    height: int

    def to_xywh_dict(self) -> dict[str, int]:
        return {
            "x": int(self.x),
            "y": int(self.y),
            "width": int(self.width),
            "height": int(self.height),
        }


class HealthResponse(BaseModel):
    status: str = "ok"
    python_version: str
    versions: dict[str, str]
    active_session_id: str | None
    storage_ready: bool = True
    asset_count: int
    run_count: int
    model_loaded: bool = False
    architecture: str = "PhysicsRuleFallback"
    hosted_demo_mode: bool = False


class ScaleCalibration(BaseModel):
    pixel_distance: float = Field(..., gt=0)
    physical_mm: float = Field(..., gt=0)
    mm_per_px: float | None = Field(default=None, gt=0)
    reference_label: str = "2-Point Fiducial"
    point_a: tuple[float, float] | None = None
    point_b: tuple[float, float] | None = None

    @model_validator(mode="after")
    def finalize_scale(self) -> "ScaleCalibration":
        if self.mm_per_px is None:
            self.mm_per_px = float(self.physical_mm) / float(self.pixel_distance)
        cleaned_label = (self.reference_label or "").strip()
        self.reference_label = cleaned_label or "2-Point Fiducial"
        return self


class AssetCreateRequest(BaseModel):
    name: str
    target_roi: ROISchema | None = None
    default_target_roi: ROISchema | None = None
    anchor_roi: ROISchema | None = None
    default_anchor_roi: ROISchema | None = None
    expected_fps: float = 60.0
    description: str = ""
    nominal_speed_rpm: float | None = None
    nominal_rpm: float | None = None
    scale_calibration: ScaleCalibration | None = None
    asset_id: str | None = None

    @model_validator(mode="after")
    def resolve_rois(self) -> "AssetCreateRequest":
        t = self.target_roi or self.default_target_roi or ROISchema(x=360, y=110, width=160, height=160)
        a = self.anchor_roi or self.default_anchor_roi or ROISchema(x=60, y=100, width=160, height=160)
        self.target_roi = t
        self.anchor_roi = a
        if self.nominal_speed_rpm is None and self.nominal_rpm is not None:
            self.nominal_speed_rpm = self.nominal_rpm
        return self


class AssetUpdateRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    nominal_speed_rpm: float | None = None
    nominal_rpm: float | None = None
    target_roi: ROISchema | None = None
    anchor_roi: ROISchema | None = None
    expected_fps: float | None = None
    scale_calibration: ScaleCalibration | None = None

    @model_validator(mode="after")
    def resolve_rpm(self) -> "AssetUpdateRequest":
        if self.nominal_speed_rpm is None and self.nominal_rpm is not None:
            self.nominal_speed_rpm = self.nominal_rpm
        return self


class AssetResponse(BaseModel):
    asset_id: str
    name: str
    description: str = ""
    nominal_speed_rpm: float | None = None
    nominal_rpm: float | None = None
    target_roi: dict[str, int]
    default_target_roi: dict[str, int] | None = None
    anchor_roi: dict[str, int]
    default_anchor_roi: dict[str, int] | None = None
    expected_fps: float = 60.0
    scale_calibration: ScaleCalibration | None = None
    created_at: str = ""
    updated_at: str = ""
    active_baseline: dict[str, Any] | None = None
    run_count: int = 0


class PresetResponse(BaseModel):
    preset_id: str
    label: str
    category: str  # "real_benchmark" | "synthetic_validation" | "rotor_benchmark"
    machine_type: Literal["ROTATING", "STRUCTURAL"] = "ROTATING"
    rel_path: str
    exists: bool
    recommended_fps_override: float | None
    recommended_playback_rate: float
    default_target_roi: dict[str, int]
    default_anchor_roi: dict[str, int]
    description: str
    recommended_nperseg: int | None = None
    recommended_exposure_us: float | None = None
    recommended_nominal_rpm: float | None = None
    default_sensors: list[dict[str, Any]] | None = None
    default_calibration: dict[str, Any] | None = None


class VideoPreviewResponse(BaseModel):
    upload_id: str | None = None
    preset_id: str | None = None
    width: int
    height: int
    container_fps: float
    frame_count: int
    duration_s: float
    preview_png_base64: str
    recommended_fps_override: float | None = None
    default_target_roi: dict[str, int] | None = None
    default_anchor_roi: dict[str, int] | None = None

    # Aliases for frontend compatibility
    frame_width: int | None = None
    frame_height: int | None = None
    fps: float | None = None
    total_frames: int | None = None
    preview_image_base64: str | None = None

    @model_validator(mode="before")
    @classmethod
    def populate_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "frame_width" not in data and "width" in data:
                data["frame_width"] = data["width"]
            if "frame_height" not in data and "height" in data:
                data["frame_height"] = data["height"]
            if "fps" not in data and "container_fps" in data:
                data["fps"] = data["container_fps"]
            if "total_frames" not in data and "frame_count" in data:
                data["total_frames"] = data["frame_count"]
            if "preview_image_base64" not in data and "preview_png_base64" in data:
                data["preview_image_base64"] = data["preview_png_base64"]
            if "width" not in data and "frame_width" in data:
                data["width"] = data["frame_width"]
            if "height" not in data and "frame_height" in data:
                data["height"] = data["frame_height"]
            if "container_fps" not in data and "fps" in data:
                data["container_fps"] = data["fps"]
            if "frame_count" not in data and "total_frames" in data:
                data["frame_count"] = data["total_frames"]
            if "preview_png_base64" not in data and "preview_image_base64" in data:
                data["preview_png_base64"] = data["preview_image_base64"]
        return data


class CheckROIsRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    target_roi: ROISchema
    anchor_roi: ROISchema


class CheckROIsResponse(BaseModel):
    valid: bool
    target_texture_std: float
    anchor_texture_std: float
    target_std: float | None = None
    anchor_std: float | None = None
    errors: list[str]

    @model_validator(mode="before")
    @classmethod
    def populate_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "target_std" not in data and "target_texture_std" in data:
                data["target_std"] = data["target_texture_std"]
            if "anchor_std" not in data and "anchor_texture_std" in data:
                data["anchor_std"] = data["anchor_texture_std"]
        return data


class RunAnalyzeResponse(BaseModel):
    run_id: str
    asset_id: str
    summary: dict[str, Any]
    baseline_assessment: dict[str, Any] | None
    arrays: dict[str, Any]


class BaselineBuildRequest(BaseModel):
    asset_id: str
    run_ids: list[str]
    require_valid_axes: list[str] | None = ["x", "y"]
    notes: str = ""


class StreamSnapshotRequest(BaseModel):
    stream_url: str
    timeout_s: float = Field(default=5.0, ge=0.5, le=20.0)


class SessionStartRequest(BaseModel):
    session_id: str | None = None
    source_type: str = "video_replay"  # "video_replay" | "browser_webcam" | "rtsp_stream"
    preset_id: str | None = None
    upload_id: str | None = None
    stream_url: str | None = None
    target_roi: ROISchema
    anchor_roi: ROISchema
    expected_fps: float = 30.0
    fps_override: float | None = None
    playback_rate: float = 1.0
    loop: bool = True
    buffer_capacity: int = 512
    nperseg_override: int | None = None
    asset_id: str | None = None
    min_texture_std: float = Field(default=2.0, ge=2.0)
    scale_calibration: ScaleCalibration | None = None


class SessionStopResponse(BaseModel):
    session_id: str
    run_id: str | None
    state: str
    report: dict[str, Any]


class DiagnosticsEvaluateRequest(BaseModel):
    run_id: str
    baseline_run_id: str | None = None
    nominal_rpm_override: float | None = Field(default=None, gt=0)
    force_evaluate: bool = False


class DiagnosticsEvaluateLiveRequest(BaseModel):
    session_id: str
    baseline_run_id: str | None = None
    nominal_rpm_override: float | None = Field(default=None, gt=0)
    force_evaluate: bool = False


class DiagnosticsCopilotRequest(BaseModel):
    diagnostic_result: dict[str, Any]
    question: str = ""
    model: str | None = None


class DiagnosticsMagnifyRequest(BaseModel):
    run_id: str
    harmonic_order: int = Field(default=2, ge=0, le=4)
    target_freq_hz: float | None = Field(default=None, gt=0)
    gain: float = Field(default=20.0, gt=0.0, le=60.0)
    nominal_rpm_override: float | None = Field(default=None, gt=0)


class DiagnosticsMagnifyPresetRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    harmonic_order: int = Field(default=2, ge=0, le=4)
    target_freq_hz: float | None = Field(default=None, gt=0)
    gain: float = Field(default=20.0, gt=0.0, le=60.0)
    nominal_rpm_override: float | None = Field(default=None, gt=0)
    fps_override: float | None = Field(default=None, gt=0)
    target_roi: ROISchema | None = None
    anchor_roi: ROISchema | None = None


class MagnifierRenderRequest(BaseModel):
    run_id: str | None = None
    preset_id: str | None = None
    upload_id: str | None = None
    harmonic_order: int | None = Field(default=None, ge=0, le=4)
    order: int | None = Field(default=None, ge=0, le=4)
    target_freq_hz: float | None = Field(default=None, gt=0)
    gain: float = Field(default=20.0, gt=0.0, le=60.0)
    nominal_rpm_override: float | None = Field(default=None, gt=0)
    fps_override: float | None = Field(default=None, gt=0)
    target_roi: ROISchema | None = None
    anchor_roi: ROISchema | None = None


class AnalyzeDemoPresetRequest(BaseModel):
    preset_id: Literal["misalignment_fault", "camera_shake_refusal", "industrial_rotor_1000"]


# ---------------------------------------------------------------------------
# PhaseSight V2 Schemas (Calibration, Virtual Sensor Mesh, ODS, Spatial Baseline)
# ---------------------------------------------------------------------------


class AcquisitionMetadataSchema(BaseModel):
    camera_id: str = Field(..., min_length=1)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    nominal_fps: float = Field(..., gt=0)
    measured_fps: float = Field(..., gt=0)
    timestamp_jitter_ratio: float = Field(..., ge=0)
    dropped_frame_fraction: float = Field(..., ge=0, le=1)
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"]
    exposure_us: float | None = Field(default=None, gt=0)
    row_readout_us: float | None = Field(default=None, gt=0)


class CameraCalibrationSchema(BaseModel):
    calibration_id: str = Field(..., min_length=1)
    level: Literal["PIXEL_ONLY", "SCALAR_LEGACY", "PLANAR_CALIBRATED"]
    camera_matrix_k: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None
    homography_px_to_mm: list[list[float]] | None = None
    scalar_mm_per_px: float | None = Field(default=None, gt=0)
    reprojection_rmse_px: float | None = Field(default=None, ge=0)
    physical_scale_rel_unc: float | None = Field(default=None, ge=0)
    plane_label: str = "primary_machine_plane"


class VirtualSensorSpecSchema(BaseModel):
    sensor_id: str = Field(..., min_length=1)
    label: str = Field(..., min_length=1)
    role: Literal["TARGET", "STATIC_ANCHOR"]
    asset_id: str = "default_asset"
    bbox_xywh: tuple[int, int, int, int]
    ref_center_px: tuple[float, float]
    tracker_algo: Literal["AUTO", "ICGN_2D", "DIRECTIONAL_1D", "UPSAMPLED_ZNCC", "PYRLK"] = "AUTO"
    dof_mode: Literal["2D_FULL", "1D_DIRECTIONAL", "REJECTED"] = "2D_FULL"
    valid_axis_unit: tuple[float, float] | None = None
    plane_relation: Literal["COPLANAR_VERIFIED", "OFF_PLANE_KNOWN_DEPTH", "UNKNOWN_DEPTH"] = "UNKNOWN_DEPTH"
    depth_ratio_za_over_zt: float | None = Field(default=None, gt=0)
    physical_pos_mm: tuple[float, float] | None = None
    local_jacobian_mm_per_px: list[list[float]] | None = None


class OdsResultSchema(BaseModel):
    frequency_hz: float = Field(..., gt=0)
    order_multiple: float | None = Field(default=None, gt=0)
    reference_sensor_id: str = Field(..., min_length=1)
    sensor_ids: list[str]
    amplitudes: list[float]
    phases_deg: list[float]
    phase_unc_deg: list[float | None]
    coherences: list[float]
    valid_mask: list[bool]
    baseline_mac: float | None = Field(default=None, ge=0, le=1)
    amplitude_ratio_vs_baseline: float | None = Field(default=None, ge=0)


class IntrinsicsCalibrationRequest(BaseModel):
    calibration_id: str = Field(..., min_length=1)
    camera_id: str = "default_camera"
    asset_id: str | None = None
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    frame_paths: list[str] | None = None
    board_size: tuple[int, int] = (7, 5)
    square_size_mm: float = Field(..., gt=0)
    max_views: int = Field(default=20, ge=3, le=60)
    min_valid_views: int = Field(default=3, ge=1)
    max_reprojection_rmse_px: float = Field(default=1.5, gt=0)
    fix_k3: bool = True


class PlanarCalibrationRequest(BaseModel):
    calibration_id: str = Field(..., min_length=1)
    asset_id: str | None = None
    image_points_px: list[tuple[float, float]] = Field(..., min_length=4)
    world_points_mm: list[tuple[float, float]] = Field(..., min_length=4)
    intrinsics_id: str | None = None
    max_reprojection_rmse_px: float = Field(default=1.5, gt=0)
    physical_scale_rel_unc: float | None = Field(default=None, ge=0)
    plane_label: str = "primary_machine_plane"


class CandidateTextureRoiSchema(BaseModel):
    sensor_id: str = Field(..., min_length=1)
    bbox_xywh: tuple[int, int, int, int]


class MeshTexturePreviewRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    image_base64: str | None = None
    frame_index: int = Field(default=0, ge=0)
    sensors: list[CandidateTextureRoiSchema] = Field(..., min_length=1)


class MeshRunRequest(BaseModel):
    run_id: str | None = None
    asset_id: str | None = None
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    sensors: list[VirtualSensorSpecSchema] = Field(..., min_length=1)
    calibration_id: str | None = None
    calibration: CameraCalibrationSchema | None = None
    spatial_baseline_id: str | None = None
    nominal_rpm: float | None = Field(default=None, gt=0)
    machine_type: Literal["ROTATING", "STRUCTURAL"] | None = None
    fps_override: float | None = Field(default=None, gt=0)
    nperseg: int = Field(default=256, ge=16)
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN"
    exposure_us: float | None = Field(default=None, gt=0)
    row_readout_us: float | None = Field(default=None, gt=0)
    ods_frequencies_hz: list[float] | None = None
    auto_expand_subset: bool = True
    min_zncc: float = Field(default=0.75, ge=0.0, le=1.0)
    min_valid_frame_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    sensor_groups: dict[str, str] | None = None
    force_evaluate: bool = False


class SpatialBaselineCreateRequest(BaseModel):
    baseline_id: str | None = None
    asset_id: str = Field(..., min_length=1)
    sensor_ids: list[str] | None = None
    reference_ods_by_freq: dict[str, OdsResultSchema] | None = None
    run_id: str | None = None
    mac_alert_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    amp_ratio_alert_threshold: float = Field(default=1.5, gt=0.0)
    notes: str = ""


class MeshSessionStartRequest(BaseModel):
    session_id: str | None = None
    source_type: Literal[
        "browser_webcam",
        "replay",
        "video_replay",
        "rtsp",
        "rtsp_stream",
        "webcam",
        "mock_stream",
    ] = "replay"
    sensors: list[VirtualSensorSpecSchema] = Field(..., min_length=1, max_length=8)
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    stream_url: str | None = None
    webcam_device_index: int = Field(default=0, ge=0)
    calibration_id: str | None = None
    calibration: CameraCalibrationSchema | None = None
    spatial_baseline_id: str | None = None
    asset_id: str | None = None
    nominal_rpm: float | None = Field(default=None, gt=0)
    expected_fps: float = Field(default=30.0, gt=0)
    fps_override: float | None = Field(default=None, gt=0)
    playback_rate: float = Field(default=1.0, gt=0)
    loop: bool = True
    buffer_capacity: int = Field(default=512, ge=32, le=4096)
    analysis_interval_s: float = Field(default=0.5, ge=0.05, le=10.0)
    min_frame_stride: int = Field(default=15, ge=1, le=240)
    nperseg_override: int | None = Field(default=None, ge=16)
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN"
    exposure_us: float | None = Field(default=None, gt=0)
    row_readout_us: float | None = Field(default=None, gt=0)
    auto_expand_subset: bool = True
    min_zncc: float = Field(default=0.75, ge=0.0, le=1.0)
    min_valid_frame_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    pinned_ods_freq_hz: float | None = Field(default=None, gt=0)
    sensor_groups: dict[str, str] | None = None
    force_replace: bool = True


class MeshSessionStopRequest(BaseModel):
    persist_run: bool = True


class MeshSessionOdsFreqRequest(BaseModel):
    freq_hz: float | None = Field(default=None, gt=0)


class AutoMeshProposeRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    image_base64: str | None = None
    frame_start: int = Field(default=0, ge=0)
    preview_frames: int = Field(default=30, ge=1, le=90)
    max_targets: int = Field(default=12, ge=1, le=32)
    max_anchors: int = Field(default=4, ge=0, le=12)
    min_spacing_px: int | None = Field(default=None, ge=8)
    candidate_subset_sizes: tuple[int, ...] = (21, 31, 45)
    sigma_intensity: float = Field(default=1.5, gt=0)
    crlb_target_px: float = Field(default=0.012, gt=0)
    asset_id: str = "automesh_asset"
    motion_threshold_px: float = Field(default=0.02, ge=0)


class VibeFieldRequest(BaseModel):
    freq_hz: float | None = Field(default=None, gt=0)
    grid_width: int = Field(default=96, ge=8, le=256)
    grid_height: int = Field(default=64, ge=8, le=256)
    baseline_run_id: str | None = None
    reference_sensor_id: str | None = None
    min_coherence: float = Field(default=0.70, ge=0.0, le=1.0)
    interpolation_method: Literal["linear", "cubic"] = "linear"


class TransientAnalyzeRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    sensors: list[VirtualSensorSpecSchema] = Field(..., min_length=1)
    calibration_id: str | None = None
    calibration: CameraCalibrationSchema | None = None
    fps_override: float | None = Field(default=None, gt=0)
    shutter_mode: Literal["GLOBAL", "ROLLING", "UNKNOWN"] = "UNKNOWN"
    exposure_us: float | None = Field(default=None, gt=0)
    row_readout_us: float | None = Field(default=None, gt=0)
    nperseg: int = Field(default=256, ge=16)
    overlap_frac: float = Field(default=0.75, ge=0.0, lt=1.0)
    f_max_hz: float | None = Field(default=None, gt=0)
    rpm_trace_t_s: list[float] | None = None
    rpm_trace_rpm: list[float] | None = None
    orders: list[float] = Field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0])
    include_complex_stft: bool = False


class TransientOdsSliceRequest(BaseModel):
    transient_id: str | None = None
    run_id: str | None = None
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    sensors: list[VirtualSensorSpecSchema] | None = None
    fps_override: float | None = Field(default=None, gt=0)
    time_s: float = Field(..., ge=0.0)
    freq_hz: float = Field(..., gt=0.0)
    neighbor_time_bins: int = Field(default=4, ge=0, le=16)
    reference_sensor_id: str | None = None
    min_coherence: float = Field(default=0.65, ge=0.0, le=1.0)
    order_multiple: float | None = Field(default=None, gt=0)
    grid_width: int = Field(default=96, ge=8, le=256)
    grid_height: int = Field(default=64, ge=8, le=256)
    interpolation_method: Literal["linear", "cubic"] = "linear"
    nperseg: int = Field(default=128, ge=16)
    overlap_frac: float = Field(default=0.75, ge=0.0, lt=1.0)


class DisturbanceConfigSchema(BaseModel):
    camera_shake_px: float = Field(default=0.0, ge=0.0)
    camera_roll_deg: float = Field(default=0.0, ge=0.0)
    blur_sigma_px: float = Field(default=0.0, ge=0.0)
    lighting_flicker_amp: float = Field(default=0.0, ge=0.0)
    frame_drop_rate: float = Field(default=0.0, ge=0.0, le=0.90)
    rolling_shutter_row_us: float | None = Field(default=None, gt=0.0)
    seed: int = 42


class DisturbanceLabRunRequest(BaseModel):
    preset_id: str | None = None
    upload_id: str | None = None
    video_path: str | None = None
    sensors: list[VirtualSensorSpecSchema] = Field(..., min_length=1)
    calibration_id: str | None = None
    calibration: CameraCalibrationSchema | None = None
    fps_override: float | None = Field(default=None, gt=0)
    nperseg: int = Field(default=128, ge=16)
    nominal_rpm: float | None = Field(default=None, gt=0)
    exposure_us: float | None = Field(default=500.0, gt=0)
    max_frames: int | None = Field(default=72, ge=32, le=300)
    config: DisturbanceConfigSchema = Field(default_factory=DisturbanceConfigSchema)
    sweep_param: Literal[
        "camera_shake_px",
        "camera_roll_deg",
        "blur_sigma_px",
        "lighting_flicker_amp",
        "frame_drop_rate",
        "rolling_shutter_row_us",
    ] | None = None
    sweep_values: list[float] | None = Field(default=None, max_length=12)

