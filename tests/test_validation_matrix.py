from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from phasesight.baseline import NON_DIAGNOSTIC_INTERPRETATION
from phasesight.validation import (
    run_full_validation_matrix,
    run_validation_suite,
    validate_t1_synthetic_motion,
    validate_t2_static_negative_control,
    validate_t3_camera_shake_cancellation,
    validate_t4_baseline_repeatability,
    validate_t5_controlled_change_detection,
    validate_t6_image_quality_stress,
)


def test_t1_synthetic_motion():
    res = validate_t1_synthetic_motion()
    assert res["status"] == "PASS"

    clean = res["clean_case"]
    assert clean["frequency_error_hz"] is not None
    assert clean["frequency_error_hz"] <= 0.05
    assert clean["displacement_rmse_px"] <= 0.10
    assert clean["displacement_correlation"] >= 0.90
    assert clean["signal_quality"] == "VALID"

    harmonic = res["harmonic_case"]
    assert harmonic["frequency_error_hz"] is not None
    assert harmonic["frequency_error_hz"] <= 0.05
    assert harmonic["displacement_rmse_px"] <= 0.15
    assert harmonic["displacement_correlation"] >= 0.90
    assert harmonic["second_harmonic_ratio"] is not None
    assert harmonic["second_harmonic_ratio"] > 0.04
    assert harmonic["signal_quality"] == "VALID"


def test_t2_negative_control():
    res = validate_t2_static_negative_control()
    assert res["status"] == "PASS"

    static = res["pure_static"]
    assert static["measured_rms_px"] <= 0.08
    assert static["peak_to_median_db"] < 10.0
    assert static["signal_quality"] == "LOW_SIGNAL"

    null_case = res["camera_shake_null"]
    assert null_case["measured_rms_px"] <= 0.08
    assert null_case["peak_to_median_db"] < 10.0
    assert null_case["signal_quality"] == "LOW_SIGNAL"


def test_t3_camera_shake_cancellation():
    res = validate_t3_camera_shake_cancellation()
    assert res["status"] == "PASS"
    assert res["uncorrected_rmse_px"] > 0.40
    assert res["corrected_rmse_px"] < 0.16
    assert res["error_reduction_pct"] >= 60.0
    assert res["shake_suppression_db"] >= 10.0
    assert res["corrected_correlation"] >= 0.90
    assert res["corrected_correlation"] - res["uncorrected_correlation"] >= 0.30


def test_t4_baseline_repeatability():
    res = validate_t4_baseline_repeatability()
    assert res["status"] == "PASS"
    assert res["run_count"] >= 3
    assert res["dominant_frequency_mad_hz"] < 0.01
    assert res["rms_displacement_mad_px"] < 0.01
    assert all(st == "Normal" for st in res["screened_statuses"])
    assert res["false_review_triggers"] == 0


def test_t5_change_detection():
    res = validate_t5_controlled_change_detection()
    assert res["status"] == "PASS"
    assert res["evaluation_status"] == "Review"
    assert res["z_rms_displacement"] >= 3.0
    assert res["z_second_harmonic_ratio"] >= 3.0
    assert res["non_diagnostic_interpretation_verified"] is True


def test_t6_image_quality_stress():
    res = validate_t6_image_quality_stress()
    assert res["status"] == "PASS"
    assert res["t6a_low_texture"]["passed"] is True
    assert res["t6a_low_texture"]["std_px"] < 2.0
    assert len(res["t6a_low_texture"]["errors"]) > 0

    assert res["t6b_severe_blur"]["passed"] is True
    assert res["t6b_severe_blur"]["classified_quality"] == "LOW_SIGNAL"

    assert res["t6c_illumination_flicker"]["passed"] is True
    assert res["t6c_illumination_flicker"]["contaminated"] is True

    assert res["t6d_dropped_frames"]["passed"] is True
    assert res["t6d_dropped_frames"]["status"] == "REJECTED_UNSTABLE"


def test_run_full_validation_matrix():
    matrix = run_full_validation_matrix()
    assert matrix["summary"]["overall_status"] == "PASS"
    assert matrix["summary"]["total_protocols"] == 6
    assert matrix["summary"]["passed_protocols"] == 6
    assert set(matrix["protocols"].keys()) == {"T1", "T2", "T3", "T4", "T5", "T6"}


def test_cli_validate_matrix_stdout_and_json(tmp_path):
    json_out = tmp_path / "cli_val.json"
    cmd = [
        sys.executable,
        "-m",
        "phasesight.cli",
        "validate",
        "--json",
        str(json_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "PhaseSight Proposal Validation Matrix" in proc.stdout
    assert "Overall Verdict: ALL 6 PROPOSAL VALIDATION PROTOCOLS PASSED" in proc.stdout
    assert json_out.is_file()

    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["summary"]["overall_status"] == "PASS"
    assert data["summary"]["passed_protocols"] == 6


def test_cli_validate_single_test(tmp_path):
    json_out = tmp_path / "t3.json"
    cmd = [
        sys.executable,
        "-m",
        "phasesight.cli",
        "validate",
        "--test",
        "T3",
        "--json",
        str(json_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "[PASS] Protocol T3: Camera-Motion Control" in proc.stdout
    assert json_out.is_file()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["protocol"] == "T3"
    assert data["status"] == "PASS"


def test_cli_validate_legacy_flag(tmp_path):
    json_out = tmp_path / "legacy.json"
    cmd = [
        sys.executable,
        "-m",
        "phasesight.cli",
        "validate",
        "--legacy",
        "--json",
        str(json_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "clean target vibration" in proc.stdout
    assert json_out.is_file()
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 4


def test_v2_coplanar_4anchor_camera_shake_negative_control():
    """V2 Negative Control: 4 co-planar anchors stay on validated TIER2_SIMILARITY and cancel roll cleanly."""
    from phasesight.analysis import analyse_displacement, classify_signal_quality
    from phasesight.ego_motion import compensate_ego_motion
    from phasesight.synthetic import generate_camera_shake_mesh_scene

    scene = generate_camera_shake_mesh_scene(
        mode="clean_coplanar",
        roll_deg=0.3,
        translation_amp_px=(0.9, 0.6),
        target_vib_amp_px=0.0,
    )
    res = compensate_ego_motion(scene.timeseries, scene.sensors)
    assert res.tier_used == "TIER2_SIMILARITY"
    assert res.parallax_assessment.status == "OK_COPLANAR"

    import numpy as np

    raw_rms = float(np.sqrt(np.mean(np.sum(scene.timeseries.raw_px[0] ** 2, axis=1))))
    comp_rms = float(np.sqrt(np.mean(np.sum(res.compensated_px[0] ** 2, axis=1))))
    assert comp_rms <= 0.05 * raw_rms

    spec_x = analyse_displacement(scene.timestamps_s, res.compensated_px[0, :, 0], min_frequency_hz=0.5)
    spec_y = analyse_displacement(scene.timestamps_s, res.compensated_px[0, :, 1], min_frequency_hz=0.5)
    assert classify_signal_quality(spec_x) == "LOW_SIGNAL"
    assert classify_signal_quality(spec_y) == "LOW_SIGNAL"


def test_v2_parallax_trap_negative_control():
    """V2 Negative Control: UNKNOWN_DEPTH off-plane anchors under shake trigger REJECTED_PARALLAX."""
    from phasesight.ego_motion import compensate_ego_motion
    from phasesight.synthetic import generate_camera_shake_mesh_scene

    scene = generate_camera_shake_mesh_scene(
        mode="parallax_trap",
        roll_deg=0.0,
        translation_amp_px=(1.0, 0.5),
        target_vib_amp_px=0.0,
    )
    res = compensate_ego_motion(scene.timeseries, scene.sensors)
    assert res.anchor_rms_px > 0.05
    assert res.parallax_assessment.status == "REJECTED_PARALLAX"
    assert res.parallax_assessment.u_parallax_px > 0.10


def test_v2_rolling_shutter_phase_trap_negative_control(tmp_path):
    """V2 Negative Control: Rolling shutter (30 us/row, 400 px span, 20 Hz) strips CROSS_PHASE and ODS."""
    import math
    import cv2
    import numpy as np
    from scipy import ndimage as ndi
    from phasesight.calibration import fit_planar_homography
    from phasesight.metrology import CROSS_PHASE, ODS, REASON_ROLLING_SHUTTER_PHASE_GATED
    from phasesight.synthetic import _make_textured_patch, write_video
    from phasesight.video import analyse_video_mesh
    from phasesight.virtual_sensors import VirtualSensorSpec

    width, height = 320, 560
    fps = 120.0
    duration_s = 1.5
    n_frames = int(round(fps * duration_s))
    row_readout_us = 30.0
    freq_hz = 20.0
    rng = np.random.default_rng(77)

    # Top target center y=80, bottom target center y=480 -> vertical span = 400 px
    block_size = 71
    subset_size = 41
    off = (block_size - subset_size) // 2
    y_centers = (80, 480)
    cx = 160
    textures = [_make_textured_patch(rng, block_size, block_size) for _ in y_centers]
    sensors = []
    for idx, cy in enumerate(y_centers):
        sx = cx - subset_size // 2
        sy = cy - subset_size // 2
        sensors.append(
            VirtualSensorSpec(
                sensor_id=f"rs_target_{idx}",
                label=f"RS Target {idx}",
                role="TARGET",
                asset_id="rs_asset",
                bbox_xywh=(sx, sy, subset_size, subset_size),
                ref_center_px=(float(cx), float(cy)),
                plane_relation="COPLANAR_VERIFIED",
            )
        )

    bg = np.full((height, width), 120.0, dtype=np.float32)
    frames = []
    for k in range(n_frames):
        t_frame = k / fps
        canvas = bg.copy()
        for idx, cy in enumerate(y_centers):
            # Rolling shutter samples row cy at t_frame + cy * row_readout_us * 1e-6 (~86.4 deg phantom lag!)
            t_local = t_frame + cy * row_readout_us * 1e-6
            dx = 0.6 * math.sin(2.0 * math.pi * freq_hz * t_local)
            bx0 = cx - block_size // 2
            by0 = cy - block_size // 2
            warped = ndi.shift(textures[idx], (0.0, dx), order=3, mode="reflect", prefilter=True)
            canvas[by0 : by0 + block_size, bx0 : bx0 + block_size] = warped
        canvas += rng.normal(0.0, 0.1, canvas.shape).astype(np.float32)
        frames.append(cv2.cvtColor(np.clip(canvas, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))

    mp4_path = tmp_path / "rolling_shutter_trap.mp4"
    write_video(mp4_path, np.stack(frames), int(fps))

    cal = fit_planar_homography(
        np.array([[40.0, 40.0], [280.0, 40.0], [280.0, 520.0], [40.0, 520.0]]),
        np.array([[10.0, 10.0], [70.0, 10.0], [70.0, 130.0], [10.0, 130.0]]),
        calibration_id="cal_rs_trap",
    )
    report = analyse_video_mesh(
        mp4_path,
        sensors,
        output_dir=tmp_path / "rs_out",
        fps_override=fps,
        shutter_mode="ROLLING",
        exposure_us=500.0,
        row_readout_us=row_readout_us,
        calibration=cal,
        ods_frequencies_hz=[freq_hz],
    )

    validity = report["measurement_validity"]
    assert validity["frequency_envelope"]["phase_f_max_hz"] < 2.0
    assert CROSS_PHASE not in validity["permitted_analyses"]
    assert ODS not in validity["permitted_analyses"]
    assert REASON_ROLLING_SHUTTER_PHASE_GATED in validity["reasons"]

    # Non-reference ODS channel phase must be strictly masked (no 86 deg phantom leakage)
    ods = report["ods_results"][0]
    ref_idx = ods["sensor_ids"].index(ods["reference_sensor_id"])
    non_ref_idx = 1 - ref_idx
    assert ods["valid_mask"][non_ref_idx] is False
    assert ods["phase_unc_deg"][non_ref_idx] is None
    assert ods["phases_deg"][non_ref_idx] == 0.0
