"""Tests for GUM covariance uncertainty propagation, exposure sinc bounds, and coverage validation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phasesight.calibration import fit_planar_homography
from phasesight.capture import compute_frequency_envelope
from phasesight.ego_motion.compensator import EgoMotionResult
from phasesight.ego_motion.parallax import ParallaxAssessment
from phasesight.metrology import (
    CROSS_PHASE,
    ML_DIAGNOSTICS,
    ODS,
    PHYSICAL_DISPLACEMENT,
    PHYSICAL_VELOCITY,
    PIXEL_SPECTRUM,
    REASON_CALIBRATION_REPROJECTION_EXCEEDED,
    REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED,
    REASON_CONTAMINATED_ANCHOR,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    REASON_EXCESSIVE_CAMERA_SHAKE,
    REASON_EXPOSURE_UNQUANTIFIED,
    REASON_INSUFFICIENT_BANDWIDTH,
    REASON_PARALLAX_EXCEEDS_SNR,
    REASON_PIXEL_ONLY_UNCALIBRATED,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    REASON_ROLLING_SHUTTER_UNQUANTIFIED,
    REASON_TIMESTAMP_JITTER_EXCESSIVE,
    apply_exposure_sinc_correction,
    compute_coverage_report,
    evaluate_mesh_metrology,
    propagate_acceleration_uncertainty,
    propagate_amplitude_ratio_uncertainty,
    propagate_velocity_uncertainty,
)
from phasesight.virtual_sensors import AcquisitionMetadata, CameraCalibration, VirtualSensorSpec


def _sample_planar_cal() -> CameraCalibration:
    img = np.array([[50.0, 50.0], [590.0, 50.0], [590.0, 310.0], [50.0, 310.0]])
    wld = img * 0.25
    return fit_planar_homography(img, wld, calibration_id="cal_met_01", physical_scale_rel_unc=0.01)


def _sample_sensors() -> list[VirtualSensorSpec]:
    return [
        VirtualSensorSpec(
            sensor_id="s_top",
            label="Top",
            role="TARGET",
            asset_id="pump_1",
            bbox_xywh=(140, 40, 41, 41),
            ref_center_px=(160.0, 60.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="s_bot",
            label="Bottom",
            role="TARGET",
            asset_id="pump_1",
            bbox_xywh=(140, 440, 41, 41),
            ref_center_px=(160.0, 460.0),
            dof_mode="2D_FULL",
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]


def test_shared_scale_cancellation_in_amplitude_ratio():
    """Relative uncertainty of amplitude ratio A_i / A_j cancels shared calibration uncertainty."""
    res = propagate_amplitude_ratio_uncertainty(
        amp_i=0.80,
        amp_j=0.40,
        u_ind_i=0.004,  # 0.5% independent
        u_ind_j=0.003,  # 0.75% independent
        u_shared_rel=0.08,  # 8% shared scale uncertainty!
    )
    assert res.ratio == pytest.approx(2.0)
    expected_rel = math.hypot(0.004 / 0.80, 0.003 / 0.40)
    assert res.rel_uncertainty == pytest.approx(expected_rel, rel=1e-9)
    assert res.rel_uncertainty < 0.015
    assert res.single_channel_i_rel_unc > 0.08
    assert res.rel_uncertainty < res.single_channel_i_rel_unc


def test_exposure_sinc_correction_capped_at_minus3db():
    """Exposure sinc correction succeeds <= 0.443/T_exp (inflating uncertainty) and refuses > 0.443/T_exp."""
    t_exp_us = 4000.0  # 4 ms -> cutoff = 0.443 / 0.004 = 110.75 Hz
    f_safe = 80.0
    corr = apply_exposure_sinc_correction(amplitude=1.0, u_amplitude=0.02, frequency_hz=f_safe, exposure_us=t_exp_us)
    expected_att = float(np.sinc(f_safe * 4e-3))
    assert corr.f_cutoff_hz == pytest.approx(110.75)
    assert corr.attenuation_factor == pytest.approx(expected_att)
    assert corr.corrected_amplitude == pytest.approx(1.0 / expected_att)
    assert corr.corrected_uncertainty == pytest.approx(0.02 / expected_att)
    assert corr.corrected_uncertainty > 0.02

    with pytest.raises(ValueError, match="Refusing exposure sinc inversion"):
        apply_exposure_sinc_correction(amplitude=1.0, u_amplitude=0.02, frequency_hz=120.0, exposure_us=t_exp_us)


def test_velocity_and_acceleration_propagation_with_snr_gate():
    """Velocity and acceleration propagate both disp and freq uncertainties; SNR < 10 dB blocks accel."""
    vel = propagate_velocity_uncertainty(disp_mm=0.2, freq_hz=25.0, u_disp_mm=0.01, u_freq_hz=0.5, snr_db=20.0)
    assert vel.value == pytest.approx(2.0 * math.pi * 25.0 * 0.2)
    expected_uv = math.hypot(2.0 * math.pi * 25.0 * 0.01, 2.0 * math.pi * 0.2 * 0.5)
    assert vel.u_value == pytest.approx(expected_uv)
    assert vel.suppressed is False

    acc_ok = propagate_acceleration_uncertainty(
        disp_mm=0.2, freq_hz=25.0, u_disp_mm=0.01, u_freq_hz=0.5, snr_db=15.0
    )
    omega = 2.0 * math.pi * 25.0
    assert acc_ok.suppressed is False
    assert acc_ok.value == pytest.approx((omega ** 2) * 0.2)
    assert acc_ok.u_value is not None and acc_ok.u_value > 0.0

    acc_low = propagate_acceleration_uncertainty(
        disp_mm=0.2, freq_hz=25.0, u_disp_mm=0.01, u_freq_hz=0.5, snr_db=7.5
    )
    assert acc_low.suppressed is True
    assert acc_low.value is None
    assert acc_low.u_value is None


def test_evaluate_mesh_metrology_gates_and_welch_satterthwaite():
    """Metrology gate distinguishes VALID planar, PIXEL_ONLY, RS phase strip, and REJECTED states."""
    sensors = _sample_sensors()
    cal = _sample_planar_cal()
    rng = np.random.default_rng(33)
    n_frames = 360
    fps = 120.0
    comp_px = rng.normal(0.0, 0.008, size=(2, n_frames, 2))
    disp_mm = comp_px * 0.25

    meta_global = AcquisitionMetadata(
        camera_id="ov9281",
        width=640,
        height=520,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.004,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env_global = compute_frequency_envelope(meta_global, window_duration_s=3.0, max_vertical_sensor_span_px=400.0)
    ego_clean = EgoMotionResult(
        tier_used="TIER3_HOMOGRAPHY",
        compensated_px=comp_px,
        ego_predicted_px=np.zeros_like(comp_px),
        anchor_rms_px=0.01,
        loao_rmse_px=0.01,
        contaminated_anchor_ids=[],
        used_anchor_ids=["a0", "a1", "a2", "a3"],
        parallax_assessment=ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0, reasons=[]),
    )

    val_ok, budgets_ok, summary_ok = evaluate_mesh_metrology(
        meta_global,
        env_global,
        sensors,
        ego_motion=ego_clean,
        calibration=cal,
        compensated_px=comp_px,
        disp_mm=disp_mm,
        target_frequencies_hz=[20.0],
    )
    assert val_ok.validity_state == "VALID"
    assert val_ok.calibration_state == "CALIBRATED_PLANAR"
    assert val_ok.uncertainty_state == "MODEL_ESTIMATED_UNVALIDATED"
    assert {PIXEL_SPECTRUM, PHYSICAL_DISPLACEMENT, PHYSICAL_VELOCITY, CROSS_PHASE, ODS, ML_DIAGNOSTICS}.issubset(
        set(val_ok.permitted_analyses)
    )
    assert budgets_ok["s_top"].u_combined_disp_mm is not None
    assert budgets_ok["s_top"].u_expanded_95_disp_mm is not None
    assert 1.95 <= budgets_ok["s_top"].k_factor <= 2.30
    assert summary_ok["u_expanded_95_disp_mm_max"] > 0.0

    # PIXEL_ONLY emits an informational unit notice while keeping clean runs VALID (with mm outputs stripped)
    val_px, budgets_px, _ = evaluate_mesh_metrology(
        meta_global,
        env_global,
        sensors,
        ego_motion=ego_clean,
        calibration=None,
        compensated_px=comp_px,
        target_frequencies_hz=[20.0],
    )
    assert val_px.validity_state == "VALID"
    assert REASON_PIXEL_ONLY_UNCALIBRATED in val_px.reasons
    assert PHYSICAL_DISPLACEMENT not in val_px.permitted_analyses
    assert PHYSICAL_VELOCITY not in val_px.permitted_analyses
    assert budgets_px["s_top"].u_combined_disp_mm is None

    # Rolling shutter phase trap (row_readout_us=30, span=400 px, 20 Hz) strips CROSS_PHASE & ODS
    meta_rs = AcquisitionMetadata(
        camera_id="rs_cam",
        width=640,
        height=520,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.004,
        dropped_frame_fraction=0.0,
        shutter_mode="ROLLING",
        exposure_us=500.0,
        row_readout_us=30.0,
    )
    env_rs = compute_frequency_envelope(meta_rs, window_duration_s=3.0, max_vertical_sensor_span_px=400.0)
    val_rs, _, _ = evaluate_mesh_metrology(
        meta_rs,
        env_rs,
        sensors,
        ego_motion=ego_clean,
        calibration=cal,
        compensated_px=comp_px,
        target_frequencies_hz=[20.0],
    )
    assert val_rs.validity_state == "DEGRADED"
    assert REASON_ROLLING_SHUTTER_PHASE_GATED in val_rs.reasons
    assert CROSS_PHASE not in val_rs.permitted_analyses
    assert ODS not in val_rs.permitted_analyses
    assert PIXEL_SPECTRUM in val_rs.permitted_analyses

    # Severe jitter or REJECTED_PARALLAX rejects measurement & strips ML_DIAGNOSTICS
    meta_jit = AcquisitionMetadata(
        camera_id="bad_clk",
        width=640,
        height=520,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.18,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env_jit = compute_frequency_envelope(meta_jit, window_duration_s=3.0, max_vertical_sensor_span_px=400.0)
    val_jit, _, _ = evaluate_mesh_metrology(meta_jit, env_jit, sensors, calibration=cal)
    assert val_jit.validity_state == "REJECTED"
    assert REASON_TIMESTAMP_JITTER_EXCESSIVE in val_jit.reasons
    assert ML_DIAGNOSTICS not in val_jit.permitted_analyses

    ego_rej = EgoMotionResult(
        tier_used="TIER3_HOMOGRAPHY",
        compensated_px=comp_px,
        ego_predicted_px=comp_px,
        anchor_rms_px=1.0,
        loao_rmse_px=0.05,
        contaminated_anchor_ids=[],
        used_anchor_ids=["a0", "a1", "a2", "a3"],
        parallax_assessment=ParallaxAssessment(status="REJECTED_PARALLAX", u_parallax_px=0.28, reasons=["parallax"]),
    )
    val_par, _, _ = evaluate_mesh_metrology(meta_global, env_global, sensors, ego_motion=ego_rej, calibration=cal)
    assert val_par.validity_state == "REJECTED"
    assert REASON_PARALLAX_EXCEEDS_SNR in val_par.reasons
    assert ML_DIAGNOSTICS not in val_par.permitted_analyses
    assert PHYSICAL_DISPLACEMENT not in val_par.permitted_analyses

    # DEGRADED_PARALLAX_UNVERIFIED: keeps PIXEL_SPECTRUM screening, strips ODS/CROSS_PHASE/PHYSICAL_*
    ego_deg_par = EgoMotionResult(
        tier_used="TIER1_TRANSLATION",
        compensated_px=comp_px,
        ego_predicted_px=0.25 * comp_px,
        anchor_rms_px=0.35,
        loao_rmse_px=None,
        contaminated_anchor_ids=[],
        used_anchor_ids=["a0"],
        parallax_assessment=ParallaxAssessment(
            status="DEGRADED_PARALLAX_UNVERIFIED",
            u_parallax_px=0.10,
            reasons=["UNKNOWN_DEPTH heuristic screening"],
            parallax_bound_kind="UNVERIFIED_HEURISTIC",
        ),
    )
    val_deg_par, _, _ = evaluate_mesh_metrology(
        meta_global, env_global, sensors, ego_motion=ego_deg_par, calibration=cal
    )
    assert val_deg_par.validity_state == "DEGRADED"
    assert REASON_DEGRADED_PARALLAX_UNVERIFIED in val_deg_par.reasons
    assert PIXEL_SPECTRUM in val_deg_par.permitted_analyses
    assert CROSS_PHASE not in val_deg_par.permitted_analyses
    assert ODS not in val_deg_par.permitted_analyses
    assert PHYSICAL_DISPLACEMENT not in val_deg_par.permitted_analyses
    assert PHYSICAL_VELOCITY not in val_deg_par.permitted_analyses

    # Unspecified target tolerance omits silent 1% Type B term & records canonical reason
    cal_unspec = fit_planar_homography(
        np.array([[50.0, 50.0], [590.0, 50.0], [590.0, 310.0], [50.0, 310.0]]),
        np.array([[12.5, 12.5], [147.5, 12.5], [147.5, 77.5], [12.5, 77.5]]),
        calibration_id="cal_unspec_tol",
    )
    assert cal_unspec.physical_scale_rel_unc is None
    val_unspec, budgets_unspec, summary_unspec = evaluate_mesh_metrology(
        meta_global, env_global, sensors, ego_motion=ego_clean, calibration=cal_unspec, compensated_px=comp_px
    )
    assert REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED in val_unspec.reasons
    assert budgets_unspec["s_top"].u_calibration_rel == pytest.approx(0.0)
    assert summary_unspec["u_calibration_rel_max"] == pytest.approx(0.0)


def test_coverage_report_pass_and_overconfident_fail():
    """Coverage report passes calibrated 95% intervals and rejects overconfident U_95 (PICP < 0.90)."""
    rng = np.random.default_rng(2026)
    n = 120
    y_ref = rng.uniform(0.05, 1.20, size=n)
    sigma_opt = 0.025
    y_opt = y_ref + rng.normal(0.0, sigma_opt, size=n)
    u95_calibrated = np.full(n, 1.96 * sigma_opt)

    rep_ok = compute_coverage_report(y_opt, y_ref, u95_calibrated)
    assert 0.90 <= rep_ok.picp <= 0.98
    assert 0.95 <= rep_ok.ols_slope <= 1.05
    assert rep_ok.en_pass_fraction >= 0.90
    assert rep_ok.passed is True
    assert rep_ok.recommended_uncertainty_state == "EMPIRICALLY_VALIDATED"

    # Overconfident uncertainty intervals (0.45x true U_95 -> PICP well below 0.90)
    rep_bad = compute_coverage_report(y_opt, y_ref, 0.45 * u95_calibrated)
    assert rep_bad.picp < 0.90
    assert rep_bad.passed is False
    assert rep_bad.recommended_uncertainty_state == "MODEL_ESTIMATED_UNVALIDATED"


def test_rolling_shutter_gate_enforced_without_target_frequencies():
    """Rolling-shutter phase gate must still strip CROSS_PHASE/ODS when target_frequencies_hz is empty or None."""
    fps = 120.0
    n_frames = 360
    t = np.arange(n_frames, dtype=np.float64) / fps
    cal = fit_planar_homography(
        np.array([[20.0, 20.0], [620.0, 20.0], [620.0, 500.0], [20.0, 500.0]]),
        np.array([[0.0, 0.0], [300.0, 0.0], [300.0, 240.0], [0.0, 240.0]]),
        calibration_id="cal_rs_empty",
    )
    sensors = [
        VirtualSensorSpec(
            sensor_id="s_top",
            label="Top",
            role="TARGET",
            asset_id="rs_asset",
            bbox_xywh=(200, 40, 40, 40),
            ref_center_px=(220.0, 60.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="s_bot",
            label="Bot",
            role="TARGET",
            asset_id="rs_asset",
            bbox_xywh=(200, 440, 40, 40),
            ref_center_px=(220.0, 460.0),
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    meta_rs = AcquisitionMetadata(
        camera_id="rs_cam_empty",
        width=640,
        height=520,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.002,
        dropped_frame_fraction=0.0,
        shutter_mode="ROLLING",
        exposure_us=500.0,
        row_readout_us=30.0,
    )
    env_rs = compute_frequency_envelope(meta_rs, window_duration_s=3.0, max_vertical_sensor_span_px=400.0)
    assert env_rs.phase_f_max_hz is not None and env_rs.phase_f_max_hz < env_rs.f_max_hz

    # Case A: omitted target_frequencies_hz AND no traces -> still strips CROSS_PHASE & ODS
    val_empty, _, _ = evaluate_mesh_metrology(
        meta_rs,
        env_rs,
        sensors,
        calibration=cal,
        target_frequencies_hz=[],
    )
    assert val_empty.validity_state == "DEGRADED"
    assert REASON_ROLLING_SHUTTER_PHASE_GATED in val_empty.reasons
    assert CROSS_PHASE not in val_empty.permitted_analyses
    assert ODS not in val_empty.permitted_analyses

    # Case B: empty target_frequencies_hz with compensated_px traces auto-infers dominant frequency cleanly
    comp_px = np.zeros((2, n_frames, 2), dtype=np.float64)
    comp_px[0, :, 0] = 0.25 * np.sin(2.0 * np.pi * 20.0 * t)
    comp_px[1, :, 0] = 0.25 * np.sin(2.0 * np.pi * 20.0 * t)
    val_auto, _, _ = evaluate_mesh_metrology(
        meta_rs,
        env_rs,
        sensors,
        calibration=cal,
        compensated_px=comp_px,
        target_frequencies_hz=None,
    )
    assert REASON_ROLLING_SHUTTER_PHASE_GATED in val_auto.reasons
    assert CROSS_PHASE not in val_auto.permitted_analyses
    assert ODS not in val_auto.permitted_analyses


def test_common_mode_contaminated_targets_reject_ml_and_portable_camera_only():
    """All-contaminated targets strip ML_DIAGNOSTICS and reject camera_only.mp4 end-to-end."""
    from pathlib import Path
    from phasesight.diagnostics import run_two_layer_diagnostics
    from phasesight.video import analyse_video_mesh

    fps = 120.0
    sensors = [
        VirtualSensorSpec(
            sensor_id="t0",
            label="T0",
            role="TARGET",
            asset_id="cam_only",
            bbox_xywh=(120, 120, 40, 40),
            ref_center_px=(140.0, 140.0),
            plane_relation="COPLANAR_VERIFIED",
        )
    ]
    meta = AcquisitionMetadata(
        camera_id="cam",
        width=640,
        height=480,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.002,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env = compute_frequency_envelope(meta, window_duration_s=3.0)
    ego_shake = EgoMotionResult(
        tier_used="TIER1_TRANSLATION",
        compensated_px=np.zeros((1, 100, 2)),
        ego_predicted_px=np.zeros((1, 100, 2)),
        anchor_rms_px=0.14,
        loao_rmse_px=None,
        contaminated_anchor_ids=["a0"],
        used_anchor_ids=["a0"],
        parallax_assessment=ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0, reasons=[]),
    )
    val_unit, _, _ = evaluate_mesh_metrology(
        meta,
        env,
        sensors,
        ego_motion=ego_shake,
        contaminated_target_ids=["t0"],
        has_uncontaminated_target_signal=False,
    )
    assert val_unit.validity_state == "REJECTED"
    assert ML_DIAGNOSTICS not in val_unit.permitted_analyses
    assert REASON_CONTAMINATED_ANCHOR in val_unit.reasons
    assert REASON_EXCESSIVE_CAMERA_SHAKE in val_unit.reasons

    cam_only = Path("data/portable/camera_only.mp4")
    if cam_only.is_file():
        wide_specs = [
            VirtualSensorSpec("T1_top", "T1", "TARGET", "p", (360, 110, 80, 80), (400.0, 150.0), plane_relation="COPLANAR_VERIFIED"),
            VirtualSensorSpec("A_TL", "A_TL", "STATIC_ANCHOR", "p", (40, 20, 80, 80), (80.0, 60.0), plane_relation="COPLANAR_VERIFIED"),
            VirtualSensorSpec("A_BL", "A_BL", "STATIC_ANCHOR", "p", (40, 260, 80, 80), (80.0, 300.0), plane_relation="COPLANAR_VERIFIED"),
            VirtualSensorSpec("A_TR", "A_TR", "STATIC_ANCHOR", "p", (520, 20, 80, 80), (560.0, 60.0), plane_relation="COPLANAR_VERIFIED"),
            VirtualSensorSpec("A_BR", "A_BR", "STATIC_ANCHOR", "p", (520, 260, 80, 80), (560.0, 300.0), plane_relation="COPLANAR_VERIFIED"),
        ]
        res = analyse_video_mesh(cam_only, wide_specs, nperseg=128, shutter_mode="GLOBAL")
        diag = run_two_layer_diagnostics(res, nominal_rpm=510.0)
        assert res["sensors"][0]["x_axis"]["signal_quality"] == "CONTAMINATED"
        assert res["sensors"][0]["y_axis"]["signal_quality"] == "CONTAMINATED"
        assert res["measurement_validity"]["validity_state"] == "REJECTED"
        assert ML_DIAGNOSTICS not in res["measurement_validity"]["permitted_analyses"]
        assert REASON_CONTAMINATED_ANCHOR in res["measurement_validity"]["reasons"]
        assert diag.layer2_ml is not None and diag.layer2_ml["status"] == "MEASUREMENT_REJECTED"


def test_external_accelerometer_validation_runner_phyphox_and_mac(tmp_path: Path):
    """End-to-end verification of tools/benchmarks/validate_against_reference.py on Phyphox CSV."""
    import csv as _csv
    import json as _json
    from phasesight.synthetic import generate_multipoint_ods_video
    from tools.benchmarks.validate_against_reference import (
        load_reference_csv,
        validate_video_against_reference,
        write_validation_outputs,
    )

    fps = 60.0
    freq_hz = 6.0
    amp_px = 0.8
    scale_mm_per_px = 0.25  # 0.8 px * 0.25 = 0.20 mm peak

    mp4_path = tmp_path / "ext_ref_ods.mp4"
    scene = generate_multipoint_ods_video(
        mode_weights=(1.0, 0.5, -0.5, -1.0),
        fps=fps,
        duration_s=4.5,
        frequency_hz=freq_hz,
        base_amplitude_px=amp_px,
        include_static_anchor=True,
        output_path=mp4_path,
    )

    # Synthesize a Phyphox-format accelerometer CSV at 200 Hz (shifted by +0.12s start offset)
    # Matching s_target_0 (+1.0 -> +0.20 mm) and s_target_3 (-1.0 -> -0.20 mm antiphase)
    csv_path = tmp_path / "phyphox_accel.csv"
    t_ref = np.arange(0.0, 5.0, 1.0 / 200.0, dtype=np.float64)
    lag_s = 0.12
    omega = 2.0 * math.pi * freq_hz
    amp_mm = amp_px * scale_mm_per_px
    # Video frame k at t_cam has displacement amp_mm * weight * sin(omega * t_cam);
    # with t_cam = t_ref - lag_s, acceleration in m/s^2 is -(omega^2 * x_mm) / 1000.0
    phase = omega * (t_ref - lag_s)
    acc_x_m_s2 = -(omega ** 2) * (amp_mm * 1.0 * np.sin(phase)) / 1000.0
    acc_y_m_s2 = -(omega ** 2) * (amp_mm * (-1.0) * np.sin(phase)) / 1000.0

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f, delimiter=";")
        w.writerow(["Time (s)", "Acceleration x (m/s^2)", "Acceleration y (m/s^2)"])
        for ti, ax, ay in zip(t_ref, acc_x_m_s2, acc_y_m_s2):
            w.writerow([f"{ti:.6f}", f"{ax:.6f}", f"{ay:.6f}"])

    # Confirm Phyphox semicolon CSV parser detects acceleration and m/s^2 -> mm/s^2 scaling
    parsed_ref = load_reference_csv(csv_path)
    assert parsed_ref.quantity == "acceleration"
    assert parsed_ref.fs_hz == pytest.approx(200.0, abs=1.0)
    assert parsed_ref.channel_names == ["Acceleration x (m/s^2)", "Acceleration y (m/s^2)"]

    cal_json = tmp_path / "cal_planar.json"
    cal_json.write_text(
        _json.dumps(
            {
                "calibration_id": "cal_ext_ref",
                "image_points_px": [[40.0, 40.0], [600.0, 40.0], [600.0, 440.0], [40.0, 440.0]],
                "world_points_mm": [[10.0, 10.0], [150.0, 10.0], [150.0, 110.0], [10.0, 110.0]],
                "physical_scale_rel_unc": 0.01,
            }
        ),
        encoding="utf-8",
    )

    rep = validate_video_against_reference(
        mp4_path,
        scene.sensors,
        csv_path,
        calibration=cal_json,
        channel_map={
            "s_target_0": "Acceleration x (m/s^2)",
            "s_target_3": "Acceleration y (m/s^2)",
        },
        fps_override=fps,
        nperseg=64,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
        nominal_rpm=360.0,
        min_trials_coverage=30,
    )

    assert rep["validity_state"] == "VALID"
    assert rep["ods_units"] == "mm"
    assert rep["calibration_state"] == "CALIBRATED_PLANAR"
    assert len(rep["channels"]) == 2
    for ch in rep["channels"]:
        assert ch["freq_error_hz"] is not None and ch["freq_error_hz"] < 0.8
        assert ch["amplitude_ratio_opt_over_ref"] is not None
        assert 0.80 <= ch["amplitude_ratio_opt_over_ref"] <= 1.25
    assert rep["ods_mac"] is not None and rep["ods_mac"] >= 0.95
    assert rep["coverage_report"] is not None
    assert rep["coverage_report"]["n_trials"] >= 30
    assert rep["coverage_report"]["en_pass_fraction"] >= 0.90

    jp, mp = write_validation_outputs(rep, out_dir=tmp_path / "out", stem="phyphox_synth")
    assert jp.is_file() and mp.is_file()
    md_text = mp.read_text(encoding="utf-8")
    assert "Spatial ODS Modal Assurance Criterion" in md_text
    assert "GUM Empirical Coverage" in md_text

    # Also confirm headerless LADISK/PoliTo numeric multi-channel CSV & CLI main() work cleanly
    from tools.benchmarks.validate_against_reference import main as _ref_cli_main

    ladisk_csv = tmp_path / "ladisk_headerless.csv"
    with ladisk_csv.open("w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f, delimiter=",")
        for ax, ay in zip(acc_x_m_s2, acc_y_m_s2):
            w.writerow([f"{ax * 1000.0:.6f}", f"{ay * 1000.0:.6f}"])  # mm/s^2 headerless

    parsed_hl = load_reference_csv(ladisk_csv, fs_hz=200.0, quantity="acceleration", scale_to_mm_units=1.0)
    assert parsed_hl.source_format == "headerless_multichannel_csv"
    assert parsed_hl.channel_names == ["ch1", "ch2"]

    sensors_json = tmp_path / "sensors.json"
    sensors_json.write_text(_json.dumps([s.to_dict() for s in scene.sensors]), encoding="utf-8")
    cmap_json = tmp_path / "cmap.json"
    cmap_json.write_text(_json.dumps({"s_target_0": "ch1", "s_target_3": "ch2"}), encoding="utf-8")
    cli_out = tmp_path / "cli_out"
    rc = _ref_cli_main(
        [
            "--video", str(mp4_path),
            "--ref-csv", str(ladisk_csv),
            "--sensors-json", str(sensors_json),
            "--calibration-json", str(cal_json),
            "--channel-map-json", str(cmap_json),
            "--fps", str(fps),
            "--ref-fs", "200.0",
            "--ref-quantity", "acceleration",
            "--ref-scale", "1.0",
            "--nperseg", "64",
            "--out-dir", str(cli_out),
            "--out-stem", "ladisk_cli_check",
        ]
    )
    assert rc == 0
    assert (cli_out / "ladisk_cli_check_reference_validation.json").is_file()
    assert (cli_out / "ladisk_cli_check_REFERENCE_VALIDATION.md").is_file()


def test_polito_camelot_xlsx_schema_parser_and_blocked_report(tmp_path: Path):
    """Verify stdlib CAMELOT 15-row Excel parser and honest empty-dir fallback in validate_polito_camelot.py."""
    import zipfile
    from tools.benchmarks.validate_polito_camelot import (
        main as _camelot_main,
        parse_camelot_xlsx_sheet,
    )

    xlsx_path = tmp_path / "mini_camelot.xlsx"
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    wb_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}">'
        f'<sheets><sheet name="1_IMP_WO_Y" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    row_xml = [
        '<row r="4"><c r="B4"><v>1</v></c><c r="C4"><v>2</v></c><c r="D4"><v>3</v></c></row>',
        '<row r="5"><c r="B5"><v>1</v></c><c r="C5"><v>2</v></c><c r="D5"><v>3</v></c></row>',
        '<row r="9"><c r="B9"><v>2</v></c><c r="C9"><v>2</v></c><c r="D9"><v>2</v></c></row>',
        '<row r="14"><c r="B14"><v>0.1</v></c><c r="C14"><v>0.2</v></c><c r="D14"><v>0.3</v></c></row>',
    ]
    for idx in range(70):
        r_num = 16 + idx
        t_val = idx / 200.0
        s_val = math.sin(2.0 * math.pi * 5.0 * t_val)
        row_xml.append(
            f'<row r="{r_num}"><c r="A{r_num}"><v>{t_val:.6f}</v></c>'
            f'<c r="B{r_num}"><v>{s_val:.6f}</v></c>'
            f'<c r="C{r_num}"><v>{2.0 * s_val:.6f}</v></c>'
            f'<c r="D{r_num}"><v>{3.0 * s_val:.6f}</v></c></row>'
        )
    sh_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{ns_main}"><sheetData>{"".join(row_xml)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sh_xml)

    parsed = parse_camelot_xlsx_sheet(xlsx_path, sheet_name="1_IMP_WO_Y")
    assert parsed.fs_hz == pytest.approx(200.0, abs=0.5)
    assert parsed.floor_ids == [1, 2, 3]
    assert parsed.directions == [2, 2, 2]
    assert parsed.signals_scaled.shape == (3, 70)
    # Row 14 scales (0.1, 0.2, 0.3) * signal weights (1, 2, 3) -> RMS ratios 1 : 4 : 9
    rms = np.sqrt(np.mean(parsed.signals_scaled ** 2, axis=1))
    assert rms[1] / rms[0] == pytest.approx(4.0, rel=1e-4)
    assert rms[2] / rms[0] == pytest.approx(9.0, rel=1e-4)

    empty_ds = tmp_path / "empty_camelot"
    empty_ds.mkdir()
    out_rep = tmp_path / "camelot_out"
    rc_blk = _camelot_main(["--dataset-dir", str(empty_ds), "--out-dir", str(out_rep)])
    assert rc_blk == 0
    assert (out_rep / "POLITO_CAMELOT_VALIDATION.md").is_file()
    assert (out_rep / "polito_camelot_validation.json").is_file()


def test_global_shutter_never_emits_rolling_shutter_gated():
    """Global-shutter cameras must never emit rolling-shutter reason codes under above-fmax peaks or jitter."""
    cal = _sample_planar_cal()
    sensors = [
        VirtualSensorSpec(
            sensor_id="t_top",
            label="Top",
            role="TARGET",
            asset_id="a",
            bbox_xywh=(120, 40, 31, 31),
            ref_center_px=(135.5, 55.5),
            plane_relation="COPLANAR_VERIFIED",
        ),
        VirtualSensorSpec(
            sensor_id="t_bot",
            label="Bot",
            role="TARGET",
            asset_id="a",
            bbox_xywh=(120, 440, 31, 31),
            ref_center_px=(135.5, 455.5),
            plane_relation="COPLANAR_VERIFIED",
        ),
    ]
    ego_clean = EgoMotionResult(
        tier_used="NONE",
        compensated_px=np.zeros((2, 120, 2), dtype=np.float64),
        ego_predicted_px=np.zeros((2, 120, 2), dtype=np.float64),
        anchor_rms_px=0.0,
        loao_rmse_px=None,
        contaminated_anchor_ids=[],
        used_anchor_ids=[],
        parallax_assessment=ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0),
    )

    # 1. Global shutter with peak between f_max (25.2 Hz) and Nyquist (30 Hz) -> bandwidth gated, NEVER rolling-shutter gated
    meta_global = AcquisitionMetadata(
        camera_id="global_60fps",
        width=640,
        height=520,
        nominal_fps=60.0,
        measured_fps=60.0,
        timestamp_jitter_ratio=0.002,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env_global = compute_frequency_envelope(meta_global, window_duration_s=2.0, max_vertical_sensor_span_px=400.0)
    val_bw, _, _ = evaluate_mesh_metrology(
        meta_global,
        env_global,
        sensors,
        ego_motion=ego_clean,
        calibration=cal,
        target_frequencies_hz=[26.67],
    )
    assert val_bw.validity_state == "DEGRADED"
    assert REASON_ROLLING_SHUTTER_PHASE_GATED not in val_bw.reasons
    assert REASON_ROLLING_SHUTTER_UNQUANTIFIED not in val_bw.reasons
    assert REASON_INSUFFICIENT_BANDWIDTH in val_bw.reasons
    assert CROSS_PHASE not in val_bw.permitted_analyses
    assert ODS not in val_bw.permitted_analyses

    # 2. Global shutter with moderate timing jitter (phase_f_max_hz=None) -> jitter reason only, NEVER rolling-shutter unquantified
    meta_jitter = AcquisitionMetadata(
        camera_id="global_jitter",
        width=640,
        height=520,
        nominal_fps=60.0,
        measured_fps=60.0,
        timestamp_jitter_ratio=0.08,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env_jitter = compute_frequency_envelope(meta_jitter, window_duration_s=2.0, max_vertical_sensor_span_px=400.0)
    assert env_jitter.phase_f_max_hz is None
    val_jit, _, _ = evaluate_mesh_metrology(
        meta_jitter,
        env_jitter,
        sensors,
        ego_motion=ego_clean,
        calibration=cal,
        target_frequencies_hz=[16.0],
    )
    assert REASON_TIMESTAMP_JITTER_EXCESSIVE in val_jit.reasons
    assert REASON_ROLLING_SHUTTER_UNQUANTIFIED not in val_jit.reasons
    assert REASON_ROLLING_SHUTTER_PHASE_GATED not in val_jit.reasons


def test_camelot_merged_xlsx_forward_fill_and_hammer_skip(tmp_path):
    """Merged (X, Y) CAMELOT headers must forward-fill Floor/Point onto Y channels, skip HAMMER, and ignore empty trailing rows."""
    import math
    import zipfile
    from tools.benchmarks.validate_polito_camelot import parse_camelot_xlsx_sheet

    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    xlsx_path = tmp_path / "merged_camelot.xlsx"

    wb_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}">'
        f'<sheets><sheet name="1_IMP_WO_Y" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '</Relationships>'
    )
    # Columns B/C = Floor 1 (X,Y), D/E = Floor 2 (X,Y), F/G = Floor 3 (X,Y), H = HAMMER
    row_xml = [
        '<row r="2"><c r="G2"><v>9.806</v></c></row>',
        '<row r="4"><c r="B4"><v>1</v></c><c r="D4"><v>2</v></c><c r="F4"><v>3</v></c><c r="H4"><v>3</v></c></row>',
        '<row r="5"><c r="B5"><v>1</v></c><c r="D5"><v>2</v></c><c r="F5"><v>3</v></c><c r="H5"><v>3</v></c></row>',
        '<row r="9"><c r="B9"><v>1</v></c><c r="C9"><v>2</v></c><c r="D9"><v>1</v></c><c r="E9"><v>2</v></c><c r="F9"><v>1</v></c><c r="G9"><v>2</v></c><c r="H9"><v>2</v></c></row>',
        '<row r="12"><c r="H12" t="inlineStr"><is><t>HAMMER</t></is></c></row>',
        '<row r="13"><c r="B13"><v>1</v></c><c r="C13"><v>2</v></c><c r="D13"><v>3</v></c><c r="E13"><v>4</v></c><c r="F13"><v>5</v></c><c r="G13"><v>6</v></c><c r="H13"><v>7</v></c></row>',
        '<row r="14"><c r="B14"><v>-1</v></c><c r="C14"><v>1</v></c><c r="D14"><v>-1</v></c><c r="E14"><v>1</v></c><c r="F14"><v>-1</v></c><c r="G14"><v>1</v></c><c r="H14"><v>1</v></c></row>',
    ]
    for idx in range(70):
        r_num = 16 + idx
        t_val = idx / 200.0
        s_val = math.sin(2.0 * math.pi * 3.0 * t_val)
        row_xml.append(
            f'<row r="{r_num}"><c r="A{r_num}"><v>{t_val:.6f}</v></c>'
            f'<c r="C{r_num}"><v>{s_val:.6f}</v></c>'
            f'<c r="E{r_num}"><v>{2.0 * s_val:.6f}</v></c>'
            f'<c r="G{r_num}"><v>{3.0 * s_val:.6f}</v></c>'
            f'<c r="H{r_num}"><v>{50.0 if idx == 5 else 0.0:.6f}</v></c></row>'
        )
    # Trailing formatted empty cell row (as seen in real CAMELOT Excel exports)
    row_xml.append('<row r="86"><c r="A86"/></row>')
    sh_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{ns_main}"><sheetData>{"".join(row_xml)}</sheetData></worksheet>'
    )
    with zipfile.ZipFile(xlsx_path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sh_xml)

    parsed = parse_camelot_xlsx_sheet(xlsx_path, sheet_name="1_IMP_WO_Y")
    assert parsed.floor_ids == [1, 1, 2, 2, 3, 3]
    assert parsed.point_ids == [1, 1, 2, 2, 3, 3]
    assert parsed.directions == [1, 2, 1, 2, 1, 2]
    assert parsed.signals_scaled.shape == (6, 70)
    assert float(np.max(np.abs(parsed.signals_scaled))) < 4000.0  # HAMMER 50.0 excluded


def test_contaminated_anchor_floor_guard_ignores_sub_0025_noise():
    """Microscopic <=0.025 px H.264/bench floor noise must not falsely trigger CONTAMINATED_ANCHOR."""
    from phasesight.analysis import analyse_displacement, is_anchor_contaminated

    fs = 500.0
    t = np.arange(500, dtype=np.float64) / fs
    shaft = 0.155 * np.sin(2.0 * math.pi * 16.67 * t)  # ~0.110 px RMS
    micro_anchor = 0.021 * np.sin(2.0 * math.pi * 16.67 * t)  # ~0.015 px RMS (< 0.025 px & < 20% ratio)
    rel_spec = analyse_displacement(t, shaft, min_frequency_hz=1.0, max_frequency_hz=200.0, nperseg=256)
    anc_micro = analyse_displacement(t, micro_anchor, min_frequency_hz=1.0, max_frequency_hz=200.0, nperseg=256)
    assert not is_anchor_contaminated(rel_spec, anc_micro)

    # Real structural base shake (>= 0.025 px RMS and >= 20% of target RMS) still triggers contamination
    loud_anchor = 0.060 * np.sin(2.0 * math.pi * 16.67 * t)  # ~0.042 px RMS (>= 0.025 & ~0.39 ratio)
    anc_loud = analyse_displacement(t, loud_anchor, min_frequency_hz=1.0, max_frequency_hz=200.0, nperseg=256)
    assert is_anchor_contaminated(rel_spec, anc_loud)


def test_1d_directional_high_snr_shaft_stays_valid_even_pixel_only():
    """High-coverage 1D directional shaft tracking stays VALID with informational aperture/pixel scope notes."""
    from phasesight.metrology import REASON_UNOBSERVABLE_APERTURE
    from phasesight.virtual_sensors.mesh import VirtualSensorTimeSeries

    fps = 500.0
    n_frames = 500
    t = np.arange(n_frames, dtype=np.float64) / fps
    shaft_spec = VirtualSensorSpec(
        sensor_id="auto_T1",
        label="Shaft Radial",
        role="TARGET",
        asset_id="rotor_test",
        bbox_xywh=(320, 456, 31, 31),
        ref_center_px=(335.5, 471.5),
        dof_mode="1D_DIRECTIONAL",
        valid_axis_unit=(0.0, 1.0),
        plane_relation="UNKNOWN_DEPTH",
    )
    anchor_spec = VirtualSensorSpec(
        sensor_id="A1",
        label="Bench Anchor",
        role="STATIC_ANCHOR",
        asset_id="rotor_test",
        bbox_xywh=(597, 703, 60, 60),
        ref_center_px=(627.0, 733.0),
        dof_mode="2D_FULL",
        plane_relation="COPLANAR_VERIFIED",
    )
    sensors = [shaft_spec, anchor_spec]
    meta = AcquisitionMetadata(
        camera_id="rotor_cam",
        width=1280,
        height=800,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.001,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=500.0,
    )
    env = compute_frequency_envelope(meta, window_duration_s=1.0)
    ego = EgoMotionResult(
        tier_used="TIER1_TRANSLATION",
        compensated_px=np.zeros((1, n_frames, 2), dtype=np.float64),
        ego_predicted_px=np.zeros((1, n_frames, 2), dtype=np.float64),
        anchor_rms_px=0.008,
        loao_rmse_px=None,
        contaminated_anchor_ids=[],
        used_anchor_ids=["A1"],
        parallax_assessment=ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0, reasons=[]),
    )
    ts = VirtualSensorTimeSeries(
        timestamps_s=t,
        sensor_ids=["auto_T1", "A1"],
        roles=["TARGET", "STATIC_ANCHOR"],
        raw_px=np.zeros((2, n_frames, 2), dtype=np.float32),
        zncc=np.full((2, n_frames), 0.99, dtype=np.float32),
        valid_mask=np.ones((2, n_frames), dtype=bool),
        dof_mode=["1D_DIRECTIONAL", "2D_FULL"],
        valid_axis=[(0.0, 1.0), None],
        texture_scores=[],
        resolved_bboxes_xywh=[(320, 456, 31, 31), (597, 703, 60, 60)],
        unobservable_axis_reasons=[REASON_UNOBSERVABLE_APERTURE, None],
    )
    val, _, _ = evaluate_mesh_metrology(
        meta,
        env,
        sensors,
        ego_motion=ego,
        timeseries=ts,
        calibration=None,
        target_frequencies_hz=[16.67],
    )
    assert val.validity_state == "VALID"
    assert REASON_PIXEL_ONLY_UNCALIBRATED in val.reasons
    assert REASON_UNOBSERVABLE_APERTURE in val.reasons
