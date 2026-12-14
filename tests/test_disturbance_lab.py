"""Tests verifying real pixel/timing physical fidelity and gating in Disturbance Lab."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from phasesight.metrology.disturbance_lab import (
    DisturbanceConfig,
    run_disturbance_experiment,
    run_disturbance_sweep,
)
from phasesight.metrology.validity import (
    REASON_EXCESSIVE_CAMERA_ROLL,
    REASON_EXCESSIVE_CAMERA_SHAKE,
)
from phasesight.virtual_sensors.models import CameraCalibration, VirtualSensorSpec


def _create_disturbance_test_clip(tmp_path: Path) -> tuple[Path, list[VirtualSensorSpec]]:
    """Build deterministic clip with crisp stationary corners and 10 Hz vibrating interior targets."""
    w, h = 256, 256
    fps = 100.0
    n_frames = 96
    rng = np.random.default_rng(123)

    bg = np.full((h, w), 128.0, dtype=np.float32)
    corner_patches = [(10, 10, 56, 56), (190, 10, 56, 56), (10, 190, 56, 56)]
    for x0, y0, pw, ph in corner_patches:
        bg[y0 : y0 + ph, x0 : x0 + pw] = np.clip(
            128.0 + rng.normal(0.0, 36.0, (ph, pw)), 15.0, 240.0
        )

    # Top and bottom target patches separated vertically by 110 px to expose rolling-shutter scanline skew
    top_box = (100, 32, 56, 56)
    bot_box = (100, 168, 56, 56)
    top_tex = np.clip(128.0 + rng.normal(0.0, 38.0, (56, 56)), 15.0, 240.0).astype(np.float32)
    bot_tex = np.clip(128.0 + rng.normal(0.0, 38.0, (56, 56)), 15.0, 240.0).astype(np.float32)

    vid_path = tmp_path / "disturbance_synth.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened()
    try:
        for k in range(n_frames):
            t_s = k / fps
            dy = 1.5 * math.sin(2.0 * math.pi * 10.0 * t_s)
            frame = bg.copy()
            for (tx, ty, tw, th), tex in ((top_box, top_tex), (bot_box, bot_tex)):
                patch_shifted = cv2.warpAffine(
                    tex,
                    np.array([[1.0, 0.0, 0.0], [0.0, 1.0, dy]], dtype=np.float32),
                    (tw, th),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                frame[ty : ty + th, tx : tx + tw] = patch_shifted
            u8 = np.clip(np.rint(frame), 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    sensors = [
        VirtualSensorSpec(
            sensor_id="T_top",
            label="Top Target",
            role="TARGET",
            asset_id="synth_plate",
            bbox_xywh=top_box,
            ref_center_px=(top_box[0] + 28.0, top_box[1] + 28.0),
            tracker_algo="AUTO",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="T_bot",
            label="Bottom Target",
            role="TARGET",
            asset_id="synth_plate",
            bbox_xywh=bot_box,
            ref_center_px=(bot_box[0] + 28.0, bot_box[1] + 28.0),
            tracker_algo="AUTO",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="A_tl",
            label="Anchor TL",
            role="STATIC_ANCHOR",
            asset_id="synth_plate",
            bbox_xywh=corner_patches[0],
            ref_center_px=(10 + 28.0, 10 + 28.0),
            tracker_algo="AUTO",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="A_tr",
            label="Anchor TR",
            role="STATIC_ANCHOR",
            asset_id="synth_plate",
            bbox_xywh=corner_patches[1],
            ref_center_px=(190 + 28.0, 10 + 28.0),
            tracker_algo="AUTO",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    return vid_path, sensors


def _planar_cal() -> CameraCalibration:
    return CameraCalibration(
        calibration_id="disturb_planar_cal",
        level="PLANAR_CALIBRATED",
        homography_px_to_mm=[[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 1.0]],
        reprojection_rmse_px=0.25,
        physical_scale_rel_unc=0.01,
    )


def test_disturbance_lab_transitions_from_valid_to_rejected_and_locks_ml(tmp_path: Path) -> None:
    vid_path, sensors = _create_disturbance_test_clip(tmp_path)
    cal = _planar_cal()

    clean = run_disturbance_experiment(
        vid_path, sensors, DisturbanceConfig(), calibration=cal, nperseg=64
    )
    assert clean.baseline_validity_state == "VALID"
    assert clean.perturbed_validity_state == "VALID"
    assert clean.baseline_dominant_freq_hz is not None
    assert abs(clean.baseline_dominant_freq_hz - 10.0) <= 2.0
    assert clean.perturbed_mean_zncc is not None and clean.perturbed_mean_zncc > 0.90
    assert clean.layer2_ml_status != "MEASUREMENT_REJECTED"
    assert len(clean.preview_corrupted_jpeg_b64) > 100

    # Heavy Gaussian blur degrades texture -> REJECTED + locked Layer 2 ML
    blurred = run_disturbance_experiment(
        vid_path, sensors, DisturbanceConfig(blur_sigma_px=6.0), calibration=cal, nperseg=64
    )
    assert blurred.perturbed_validity_state == "REJECTED"
    assert blurred.layer2_ml_status == "MEASUREMENT_REJECTED"

    # Excessive dropped frames -> REJECTED + UNSTABLE_TIMESTAMPS + locked Layer 2 ML
    dropped = run_disturbance_experiment(
        vid_path, sensors, DisturbanceConfig(frame_drop_rate=0.45), calibration=cal, nperseg=64
    )
    assert dropped.perturbed_validity_state == "REJECTED"
    assert dropped.layer2_ml_status == "MEASUREMENT_REJECTED"
    assert dropped.frames_kept < dropped.frames_total

    # UNKNOWN_DEPTH anchors + significant camera shake -> PARALLAX / REJECTED
    unknown_depth_sensors = [
        VirtualSensorSpec(
            **{
                **s.to_dict(),
                "plane_relation": "UNKNOWN_DEPTH" if s.role == "STATIC_ANCHOR" else s.plane_relation,
            }
        )
        for s in sensors
    ]
    shaken = run_disturbance_experiment(
        vid_path,
        unknown_depth_sensors,
        DisturbanceConfig(camera_shake_px=2.5),
        calibration=cal,
        nperseg=64,
    )
    assert shaken.perturbed_validity_state == "REJECTED"
    assert shaken.layer2_ml_status == "MEASUREMENT_REJECTED"


def test_disturbance_lab_rolling_shutter_physically_skews_pixels_and_strips_phase(tmp_path: Path) -> None:
    """Confirm rolling_shutter_row_us alters actual pixels row-wise and triggers CROSS_PHASE gating."""
    vid_path, sensors = _create_disturbance_test_clip(tmp_path)
    cal = _planar_cal()

    # Large row readout time across 136 px vertical target separation (120 us/row -> ~16 ms offset)
    rs_exp = run_disturbance_experiment(
        vid_path,
        sensors,
        DisturbanceConfig(rolling_shutter_row_us=120.0),
        calibration=cal,
        nperseg=32,
    )
    assert "CROSS_PHASE" in rs_exp.baseline_permitted_analyses
    assert "CROSS_PHASE" not in rs_exp.perturbed_permitted_analyses
    # Pixel intensities/motion genuinely changed compared to unperturbed video
    assert rs_exp.rms_error_px is not None and rs_exp.rms_error_px > 0.05


def test_disturbance_sweep_max_frames_and_boundary_curve(tmp_path: Path) -> None:
    vid_path, sensors = _create_disturbance_test_clip(tmp_path)
    cal = _planar_cal()
    curve = run_disturbance_sweep(
        vid_path,
        sensors,
        "blur_sigma_px",
        [0.0, 6.0],
        calibration=cal,
        nperseg=32,
        max_frames=64,
    )
    assert curve.param_name == "blur_sigma_px"
    assert len(curve.points) == 2
    assert curve.points[0].perturbed_validity_state == "VALID"
    assert curve.points[0].mean_valid_zncc is not None and curve.points[0].mean_valid_zncc > 0.9
    assert curve.points[1].perturbed_validity_state == "REJECTED"
    assert curve.points[1].layer2_ml_status == "MEASUREMENT_REJECTED"


def test_disturbance_lab_fast_in_memory_frames_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Confirm Disturbance Lab processes truncated frames in memory without disk video re-encoding."""
    import phasesight.metrology.disturbance_lab as dlab

    def _forbid_disk_encode(*args, **kwargs):
        raise AssertionError("Disturbance Lab should stream frames in memory via frames_override")

    monkeypatch.setattr(dlab, "_write_lossless_or_mjpg", _forbid_disk_encode)

    vid_path, sensors = _create_disturbance_test_clip(tmp_path)
    cal = _planar_cal()
    res = run_disturbance_experiment(
        vid_path,
        sensors,
        DisturbanceConfig(blur_sigma_px=5.5),
        calibration=cal,
        nperseg=32,
        max_frames=72,
    )
    assert res.frames_total == 72
    assert res.baseline_validity_state == "VALID"
    assert res.perturbed_validity_state == "REJECTED"
    assert res.layer2_ml_status == "MEASUREMENT_REJECTED"


def test_disturbance_lab_pure_camera_roll_triggers_roll_gate_not_shake(tmp_path: Path) -> None:
    """Pure camera roll (camera_roll_deg=3.5, camera_shake_px=0.0) flags rotational instability, not shake."""
    vid_path, sensors = _create_disturbance_test_clip(tmp_path)
    cal = _planar_cal()

    rolled = run_disturbance_experiment(
        vid_path,
        sensors,
        DisturbanceConfig(camera_roll_deg=3.5, camera_shake_px=0.0),
        calibration=cal,
        nperseg=64,
    )
    assert rolled.perturbed_validity_state in ("DEGRADED", "REJECTED")
    assert REASON_EXCESSIVE_CAMERA_ROLL in rolled.perturbed_reasons
    assert REASON_EXCESSIVE_CAMERA_SHAKE not in rolled.perturbed_reasons

    # Also verify pure rigid rotational anchor field directly through ego-motion + metrology evaluator
    from phasesight.capture import compute_frequency_envelope
    from phasesight.ego_motion.compensator import compensate_ego_motion
    from phasesight.metrology.uncertainty import evaluate_mesh_metrology
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries
    from phasesight.virtual_sensors.models import AcquisitionMetadata

    n_f = 80
    fps = 100.0
    t_s = np.arange(n_f, dtype=np.float64) / fps
    s_rot = [
        VirtualSensorSpec("T0", "Target", "TARGET", "r", (110, 110, 40, 40), (130.0, 130.0), plane_relation="COPLANAR_VERIFIED"),
        VirtualSensorSpec("A_L", "Anchor L", "STATIC_ANCHOR", "r", (20, 110, 40, 40), (40.0, 130.0), plane_relation="COPLANAR_VERIFIED"),
        VirtualSensorSpec("A_R", "Anchor R", "STATIC_ANCHOR", "r", (220, 110, 40, 40), (240.0, 130.0), plane_relation="COPLANAR_VERIFIED"),
    ]
    raw_px = np.zeros((3, n_f, 2), dtype=np.float64)
    theta = np.radians(2.2 * np.sin(2.0 * math.pi * 2.0 * t_s))
    center = np.array([140.0, 130.0])
    for idx_s, sp in enumerate(s_rot):
        p = np.asarray(sp.ref_center_px) - center
        raw_px[idx_s, :, 0] = (np.cos(theta) - 1.0) * p[0] - np.sin(theta) * p[1]
        raw_px[idx_s, :, 1] = np.sin(theta) * p[0] + (np.cos(theta) - 1.0) * p[1]
    raw_px[0, :, 1] += 1.2 * np.sin(2.0 * math.pi * 12.0 * t_s)
    ts = VirtualSensorTimeSeries(
        timestamps_s=t_s,
        sensor_ids=["T0", "A_L", "A_R"],
        roles=["TARGET", "STATIC_ANCHOR", "STATIC_ANCHOR"],
        raw_px=raw_px.astype(np.float32),
        zncc=np.full((3, n_f), 0.95, dtype=np.float32),
        valid_mask=np.ones((3, n_f), dtype=bool),
        dof_mode=["2D_FULL", "2D_FULL", "2D_FULL"],
        valid_axis=[None, None, None],
        texture_scores=[],
        resolved_bboxes_xywh=[sp.bbox_xywh for sp in s_rot],
        unobservable_axis_reasons=[None, None, None],
    )
    ego = compensate_ego_motion(ts, s_rot)
    assert ego.is_rotational_instability is True
    assert ego.anchor_roll_deg_rms > 0.5
    meta = AcquisitionMetadata(
        camera_id="cam",
        width=320,
        height=260,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.001,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    val_out, _, _ = evaluate_mesh_metrology(
        meta,
        compute_frequency_envelope(meta, window_duration_s=0.6),
        s_rot,
        ego_motion=ego,
        timeseries=ts,
        contaminated_target_ids=["T0"],
        has_uncontaminated_target_signal=False,
    )
    assert REASON_EXCESSIVE_CAMERA_ROLL in val_out.reasons
    assert REASON_EXCESSIVE_CAMERA_SHAKE not in val_out.reasons
