"""Curated video presets for PhaseSight backend."""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

from backend.schemas import PresetResponse
from phasesight.env import is_hosted_environment

_SAFE_UPLOAD_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_client_media_path(
    raw_path: str,
    uploads_dir: Path,
    base_dir: Path | None = None,
) -> Path:
    """Resolve a client-supplied path safely, blocking '..' traversal and arbitrary FS access in hosted mode."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        raise ValueError("Media path must be non-empty")
    p = Path(cleaned)
    if ".." in p.parts:
        raise ValueError("Path traversal segments ('..') are not allowed")
    resolved = p.resolve()
    if is_hosted_environment():
        root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
        allowed_roots = [uploads_dir.resolve(), (root / "data").resolve()]
        if not any(resolved.is_relative_to(ar) for ar in allowed_roots):
            raise ValueError("Access to paths outside uploads or bundled data is forbidden in hosted mode")
    return resolved

def _make_sensor(
    sensor_id: str,
    label: str,
    role: str,
    bbox_xywh: tuple[int, int, int, int],
    *,
    plane_relation: str = "UNKNOWN_DEPTH",
    dof_mode: str = "2D_FULL",
    valid_axis_unit: tuple[float, float] | None = None,
) -> dict[str, Any]:
    bx, by, bw, bh = bbox_xywh
    return {
        "sensor_id": sensor_id,
        "label": label,
        "role": role,
        "asset_id": "preset_asset",
        "bbox_xywh": [bx, by, bw, bh],
        "ref_center_px": [bx + bw / 2.0, by + bh / 2.0],
        "tracker_algo": "AUTO",
        "dof_mode": dof_mode,
        "valid_axis_unit": list(valid_axis_unit) if valid_axis_unit is not None else None,
        "plane_relation": plane_relation,
    }


_LADISK_CALIBRATION_320: dict[str, Any] = {
    "calibration_id": "ladisk_view1_320",
    "level": "PLANAR_CALIBRATED",
    "camera_matrix_k": None,
    "dist_coeffs": None,
    "homography_px_to_mm": [
        [0.02405766175064173, 0.7658037290746103, -20.01121939132592],
        [0.7785645635575685, -0.019557429942387357, -11.590833677577677],
        [-0.00042032125023005383, -0.00031976435819345455, 1.0],
    ],
    "scalar_mm_per_px": None,
    "reprojection_rmse_px": 0.2171281705604955,
    "physical_scale_rel_unc": 0.005,
    "plane_label": "printer_bed_z0",
}

_LADISK_DEFAULT_SENSORS_320: list[dict[str, Any]] = [
    _make_sensor(
        f"T{k + 1}",
        f"Plate Node {k + 1}",
        "TARGET",
        (x, y, 25, 25),
        plane_relation="COPLANAR_VERIFIED",
    )
    for k, (x, y) in enumerate(
        [
            (70, 65),
            (150, 65),
            (235, 65),
            (70, 145),
            (150, 145),
            (235, 145),
            (70, 225),
            (150, 225),
            (235, 225),
        ]
    )
]

_KANG_1000_DEFAULT_SENSORS_1280: list[dict[str, Any]] = [
    _make_sensor("T1", "Shaft Hub Shoulder (Ch1)", "TARGET", (236, 456, 64, 64)),
    _make_sensor("T2", "Center Bearing Collar (Ch2)", "TARGET", (615, 456, 64, 64)),
    _make_sensor("T3", "Coupling Left Step (Ch3)", "TARGET", (865, 456, 64, 64)),
    _make_sensor("T4", "Coupling Right Step (Ch4)", "TARGET", (935, 456, 64, 64)),
    _make_sensor(
        "A1",
        "Bench Center Pedestal Anchor",
        "STATIC_ANCHOR",
        (597, 703, 60, 60),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "A2",
        "Bench Left Pedestal Anchor",
        "STATIC_ANCHOR",
        (105, 700, 60, 60),
        plane_relation="COPLANAR_VERIFIED",
    ),
]

_KANG_1000_FALLBACK_SENSORS_960: list[dict[str, Any]] = [
    _make_sensor("T1", "Shaft Hub Shoulder (Ch1)", "TARGET", (177, 342, 48, 48)),
    _make_sensor("T2", "Center Bearing Collar (Ch2)", "TARGET", (461, 342, 48, 48)),
    _make_sensor("T3", "Coupling Left Step (Ch3)", "TARGET", (649, 342, 48, 48)),
    _make_sensor("T4", "Coupling Right Step (Ch4)", "TARGET", (720, 342, 48, 48)),
    _make_sensor(
        "A1",
        "Bench Center Pedestal Anchor",
        "STATIC_ANCHOR",
        (448, 527, 45, 45),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "A2",
        "Bench Left Knob Anchor",
        "STATIC_ANCHOR",
        (200, 535, 48, 48),
        plane_relation="COPLANAR_VERIFIED",
    ),
]

_KANG_4S_DEFAULT_SENSORS_1280: list[dict[str, Any]] = [
    _make_sensor("T1", "Left Bearing Collar", "TARGET", (50, 336, 72, 72)),
    _make_sensor("T2", "Shaft Hub Shoulder", "TARGET", (250, 336, 72, 72)),
    _make_sensor("T3", "Coupling Left Flange", "TARGET", (870, 336, 72, 72)),
    _make_sensor("T4", "Right Bearing Collar", "TARGET", (1180, 336, 72, 72)),
    _make_sensor(
        "A1",
        "Bench Center Dial Anchor",
        "STATIC_ANCHOR",
        (564, 600, 80, 80),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "A2",
        "Bench Left Base Anchor",
        "STATIC_ANCHOR",
        (254, 632, 64, 64),
        plane_relation="COPLANAR_VERIFIED",
    ),
]

_KANG_4S_FALLBACK_SENSORS_640: list[dict[str, Any]] = [
    _make_sensor("T1", "Left Bearing Collar", "TARGET", (25, 168, 36, 36)),
    _make_sensor("T2", "Shaft Hub Shoulder", "TARGET", (125, 168, 36, 36)),
    _make_sensor("T3", "Coupling Left Flange", "TARGET", (435, 168, 36, 36)),
    _make_sensor("T4", "Right Bearing Collar", "TARGET", (595, 168, 36, 36)),
    _make_sensor(
        "A1",
        "Bench Center Dial Anchor",
        "STATIC_ANCHOR",
        (282, 300, 40, 40),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "A2",
        "Bench Left Table Anchor",
        "STATIC_ANCHOR",
        (240, 310, 40, 40),
        plane_relation="COPLANAR_VERIFIED",
    ),
]

_PORTABLE_DEFAULT_SENSORS: list[dict[str, Any]] = [
    _make_sensor(
        "T1",
        "Primary Rotor Bearing",
        "TARGET",
        (360, 110, 80, 80),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "T2",
        "Drive End Housing",
        "TARGET",
        (440, 190, 80, 80),
        plane_relation="COPLANAR_VERIFIED",
    ),
    _make_sensor(
        "A1",
        "Static Reference Anchor",
        "STATIC_ANCHOR",
        (60, 100, 80, 80),
        plane_relation="COPLANAR_VERIFIED",
    ),
]


CURATED_PRESETS: dict[str, dict[str, Any]] = {
    "ladisk_plate_2d": {
        "preset_id": "ladisk_plate_2d",
        "label": "2D Structural Plate (1,000 FPS)",
        "category": "real_benchmark",
        "machine_type": "STRUCTURAL",
        "rel_path": "data/hosted_samples/ladisk_plate_demo.mp4",
        "recommended_fps_override": 1000.0,
        "recommended_playback_rate": 0.05,
        "recommended_nperseg": 64,
        "recommended_exposure_us": 100.0,
        "recommended_nominal_rpm": None,
        "default_target_roi": {"x": 150, "y": 145, "width": 32, "height": 32},
        "default_anchor_roi": {"x": 150, "y": 145, "width": 32, "height": 32},
        "default_sensors": _LADISK_DEFAULT_SENSORS_320,
        "default_calibration": _LADISK_CALIBRATION_320,
        "description": "LADISK 320x320 Photron SA-Z swept-sine 2D speckle plate (1,000 FPS, frames 380-580) with verified ArUco planar calibration (0.22 px RMSE).",
    },
    "rotor_1000rpm_unb1": {
        "preset_id": "rotor_1000rpm_unb1",
        "label": "Steel Rotor — 1,000 RPM (500 FPS)",
        "category": "real_benchmark",
        "machine_type": "ROTATING",
        "rel_path": "data/rotor_dataset/Raw videos/1000rpm-Unb1.avi",
        "fallback_rel_path": "data/hosted_samples/kang_1000rpm_demo.mp4",
        "recommended_fps_override": 500.0,
        "fallback_recommended_fps_override": 500.0,
        "recommended_playback_rate": 0.08,
        "recommended_nperseg": 256,
        "recommended_exposure_us": 500.0,
        "recommended_nominal_rpm": 1000.0,
        "default_target_roi": {"x": 865, "y": 456, "width": 64, "height": 64},
        "default_anchor_roi": {"x": 597, "y": 703, "width": 60, "height": 60},
        "fallback_default_target_roi": {"x": 649, "y": 342, "width": 48, "height": 48},
        "fallback_default_anchor_roi": {"x": 448, "y": 527, "width": 45, "height": 45},
        "default_sensors": _KANG_1000_DEFAULT_SENSORS_1280,
        "fallback_default_sensors": _KANG_1000_FALLBACK_SENSORS_960,
        "description": "High-speed steel rotor test at 1000 RPM (fundamental 16.67 Hz) with curated shaft targets and quiet bench pedestal anchor.",
    },
    "rotor_4s_unb1": {
        "preset_id": "rotor_4s_unb1",
        "label": "Steel Rotor — Transient Run-Up",
        "category": "real_benchmark",
        "machine_type": "ROTATING",
        "rel_path": "data/rotor_dataset/Raw videos/4s-Unb1.avi",
        "fallback_rel_path": "data/hosted_samples/kang_4s_rampup_demo.mp4",
        "recommended_fps_override": 500.0,
        "fallback_recommended_fps_override": 250.0,
        "recommended_playback_rate": 0.10,
        "recommended_nperseg": 256,
        "recommended_exposure_us": 500.0,
        "recommended_nominal_rpm": 2100.0,
        "default_target_roi": {"x": 870, "y": 336, "width": 72, "height": 72},
        "default_anchor_roi": {"x": 564, "y": 600, "width": 80, "height": 80},
        "fallback_default_target_roi": {"x": 435, "y": 168, "width": 36, "height": 36},
        "fallback_default_anchor_roi": {"x": 282, "y": 300, "width": 40, "height": 40},
        "default_sensors": _KANG_4S_DEFAULT_SENSORS_1280,
        "fallback_default_sensors": _KANG_4S_FALLBACK_SENSORS_640,
        "description": "Transient speed run-up sweep across 35.6 Hz structural resonance (~3719 frames local / 1100 frames hosted).",
    },
    "rotor_2000rpm_unb1": {
        "preset_id": "rotor_2000rpm_unb1",
        "label": "Steel Rotor — 2,000 RPM (500 FPS)",
        "category": "real_benchmark",
        "machine_type": "ROTATING",
        "rel_path": "data/rotor_dataset/Raw videos/2000rpm-Unb1.avi",
        "fallback_rel_path": "data/hosted_samples/kang_2000rpm_demo.mp4",
        "recommended_fps_override": 500.0,
        "fallback_recommended_fps_override": 500.0,
        "recommended_playback_rate": 0.08,
        "recommended_nperseg": 256,
        "recommended_exposure_us": 500.0,
        "recommended_nominal_rpm": 2000.0,
        "default_target_roi": {"x": 850, "y": 460, "width": 64, "height": 64},
        "default_anchor_roi": {"x": 597, "y": 703, "width": 60, "height": 60},
        "fallback_default_target_roi": {"x": 649, "y": 342, "width": 48, "height": 48},
        "fallback_default_anchor_roi": {"x": 448, "y": 527, "width": 45, "height": 45},
        "default_sensors": _KANG_1000_DEFAULT_SENSORS_1280,
        "fallback_default_sensors": _KANG_1000_FALLBACK_SENSORS_960,
        "description": "High-speed rotor test at 2000 RPM (fundamental 33.33 Hz; near critical speed).",
    },
    "rotor_3000rpm_unb1": {
        "preset_id": "rotor_3000rpm_unb1",
        "label": "Steel Rotor — 3,000 RPM (500 FPS)",
        "category": "real_benchmark",
        "machine_type": "ROTATING",
        "rel_path": "data/rotor_dataset/Raw videos/3000rpm-Unb1.avi",
        "fallback_rel_path": "data/hosted_samples/kang_3000rpm_demo.mp4",
        "recommended_fps_override": 500.0,
        "fallback_recommended_fps_override": 500.0,
        "recommended_playback_rate": 0.08,
        "recommended_nperseg": 256,
        "recommended_exposure_us": 500.0,
        "recommended_nominal_rpm": 3000.0,
        "default_target_roi": {"x": 850, "y": 460, "width": 64, "height": 64},
        "default_anchor_roi": {"x": 597, "y": 703, "width": 60, "height": 60},
        "fallback_default_target_roi": {"x": 649, "y": 342, "width": 48, "height": 48},
        "fallback_default_anchor_roi": {"x": 448, "y": 527, "width": 45, "height": 45},
        "default_sensors": _KANG_1000_DEFAULT_SENSORS_1280,
        "fallback_default_sensors": _KANG_1000_FALLBACK_SENSORS_960,
        "description": "High-speed rotor test at 3000 RPM (fundamental 50.00 Hz).",
    },
    "portable_baseline": {
        "preset_id": "portable_baseline",
        "label": "Portable Rig — Healthy Baseline",
        "category": "synthetic_validation",
        "machine_type": "ROTATING",
        "rel_path": "data/portable/baseline.mp4",
        "recommended_fps_override": 60.0,
        "recommended_playback_rate": 1.0,
        "recommended_nperseg": 128,
        "recommended_exposure_us": 1000.0,
        "recommended_nominal_rpm": 510.0,
        "default_target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "default_anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "default_sensors": _PORTABLE_DEFAULT_SENSORS,
        "description": "Synthetic 8.5 Hz healthy baseline fixture with subpixel translation and lighting drift.",
    },
    "portable_changed": {
        "preset_id": "portable_changed",
        "label": "Portable Rig — Faulty/Changed",
        "category": "synthetic_validation",
        "machine_type": "ROTATING",
        "rel_path": "data/portable/changed.mp4",
        "recommended_fps_override": 60.0,
        "recommended_playback_rate": 1.0,
        "recommended_nperseg": 128,
        "recommended_exposure_us": 1000.0,
        "recommended_nominal_rpm": 510.0,
        "default_target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "default_anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "default_sensors": _PORTABLE_DEFAULT_SENSORS,
        "description": "Synthetic altered vibration fixture with elevated amplitude and 2X misalignment harmonic.",
    },
    "portable_camera_only": {
        "preset_id": "portable_camera_only",
        "label": "Portable Rig — Camera Shake (Rejected)",
        "category": "synthetic_validation",
        "machine_type": "ROTATING",
        "rel_path": "data/portable/camera_only.mp4",
        "recommended_fps_override": 60.0,
        "recommended_playback_rate": 1.0,
        "recommended_nperseg": 128,
        "recommended_exposure_us": 1000.0,
        "recommended_nominal_rpm": 510.0,
        "default_target_roi": {"x": 360, "y": 110, "width": 160, "height": 160},
        "default_anchor_roi": {"x": 60, "y": 100, "width": 160, "height": 160},
        "default_sensors": [
            _make_sensor("T1", "Primary Rotor Bearing", "TARGET", (360, 110, 80, 80), plane_relation="COPLANAR_VERIFIED"),
            _make_sensor("A1", "Top-Left Frame Anchor", "STATIC_ANCHOR", (40, 20, 80, 80), plane_relation="COPLANAR_VERIFIED"),
            _make_sensor("A2", "Bottom-Left Frame Anchor", "STATIC_ANCHOR", (40, 260, 80, 80), plane_relation="COPLANAR_VERIFIED"),
            _make_sensor("A3", "Top-Right Frame Anchor", "STATIC_ANCHOR", (520, 20, 80, 80), plane_relation="COPLANAR_VERIFIED"),
            _make_sensor("A4", "Bottom-Right Frame Anchor", "STATIC_ANCHOR", (520, 260, 80, 80), plane_relation="COPLANAR_VERIFIED"),
        ],
        "description": "Negative-control global camera shake clip verifying automated Hard AI Interlock.",
    },
}


def _resolve_preset_entry(raw: dict[str, Any], root: Path) -> dict[str, Any]:
    """Resolve primary local dataset path or compact hosted fallback when absent."""
    data = dict(raw)
    primary = (root / raw["rel_path"]).resolve()
    if primary.is_file():
        data["exists"] = True
        data["resolved_path"] = primary
        return data

    fb_rel = raw.get("fallback_rel_path")
    if fb_rel:
        fb_path = (root / str(fb_rel)).resolve()
        if fb_path.is_file():
            data["rel_path"] = str(fb_rel)
            data["recommended_fps_override"] = raw.get(
                "fallback_recommended_fps_override", raw["recommended_fps_override"]
            )
            data["default_target_roi"] = raw.get(
                "fallback_default_target_roi", raw["default_target_roi"]
            )
            data["default_anchor_roi"] = raw.get(
                "fallback_default_anchor_roi", raw["default_anchor_roi"]
            )
            if "fallback_default_sensors" in raw:
                data["default_sensors"] = raw["fallback_default_sensors"]
            data["exists"] = True
            data["resolved_path"] = fb_path
            return data

    data["exists"] = False
    data["resolved_path"] = primary
    return data


def get_preset(preset_id: str, base_dir: Path | None = None) -> dict[str, Any] | None:
    """Retrieve preset config by preset_id."""
    raw = CURATED_PRESETS.get(preset_id)
    if not raw:
        return None
    root = base_dir or Path.cwd()
    data = _resolve_preset_entry(raw, root)
    data.pop("resolved_path", None)
    return data


def list_presets(base_dir: Path | None = None) -> list[PresetResponse]:
    """List all curated presets with live existence checks."""
    root = base_dir or Path.cwd()
    results: list[PresetResponse] = []
    for raw in CURATED_PRESETS.values():
        resolved = _resolve_preset_entry(raw, root)
        results.append(
            PresetResponse(
                preset_id=resolved["preset_id"],
                label=resolved["label"],
                category=resolved["category"],
                machine_type=resolved.get("machine_type", "ROTATING"),
                rel_path=resolved["rel_path"],
                exists=bool(resolved["exists"]),
                recommended_fps_override=resolved["recommended_fps_override"],
                recommended_playback_rate=resolved["recommended_playback_rate"],
                default_target_roi=resolved["default_target_roi"],
                default_anchor_roi=resolved["default_anchor_roi"],
                description=resolved["description"],
                recommended_nperseg=resolved.get("recommended_nperseg"),
                recommended_exposure_us=resolved.get("recommended_exposure_us"),
                recommended_nominal_rpm=resolved.get("recommended_nominal_rpm"),
                default_sensors=resolved.get("default_sensors"),
                default_calibration=resolved.get("default_calibration"),
            )
        )
    return results


def resolve_video_path(
    preset_id: str | None,
    upload_id: str | None,
    uploads_dir: Path,
    base_dir: Path | None = None,
) -> Path:
    """Resolve an allowlisted preset path or uploaded video file safely."""
    root = base_dir or Path.cwd()
    clean_upload_id = (
        upload_id.strip()
        if upload_id and upload_id.strip() and upload_id.strip() != "null"
        else None
    )
    clean_preset_id = (
        preset_id.strip()
        if preset_id and preset_id.strip() and preset_id.strip() != "null"
        else None
    )

    # Prioritize uploaded video if upload_id is provided
    if clean_upload_id:
        if not _SAFE_UPLOAD_ID_RE.match(clean_upload_id):
            raise ValueError(f"Invalid upload_id '{clean_upload_id}'")
        resolved_uploads = uploads_dir.resolve()
        matches = sorted(resolved_uploads.glob(f"{clean_upload_id}.*"))
        safe_matches = [m.resolve() for m in matches if m.resolve().is_relative_to(resolved_uploads)]
        if not safe_matches:
            raise FileNotFoundError(f"Uploaded video '{clean_upload_id}' not found")
        return safe_matches[0]

    if clean_preset_id:
        raw = CURATED_PRESETS.get(clean_preset_id)
        if not raw:
            raise ValueError(f"Unknown preset_id '{clean_preset_id}'")
        resolved_entry = _resolve_preset_entry(raw, root)
        resolved = Path(resolved_entry["resolved_path"])
        if not resolved.is_file():
            raise FileNotFoundError(f"Preset file not found on disk: {resolved}")
        return resolved

    raise ValueError("Either preset_id or upload_id must be provided")
