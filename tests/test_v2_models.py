"""Tests for PhaseSight V2 core virtual sensor and metrology data contracts."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from phasesight.metrology import (
    CROSS_PHASE,
    ML_DIAGNOSTICS,
    ODS,
    OMA_FDD,
    PERMITTED_ANALYSES,
    PHYSICAL_DISPLACEMENT,
    PHYSICAL_VELOCITY,
    PIXEL_SPECTRUM,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    REASON_EXPOSURE_UNQUANTIFIED,
    REASON_INCOHERENT_OR_PHASE_INVALID,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    REASON_UNOBSERVABLE_APERTURE,
    REASON_UNQUANTIFIED_PERSPECTIVE,
    REJECTION_AND_DEGRADATION_REASONS,
    FrequencyEnvelope,
    MeasurementValidity,
    UncertaintyBudget,
)
from phasesight.virtual_sensors import (
    AcquisitionMetadata,
    CameraCalibration,
    OdsResult,
    VirtualSensorSpec,
)


def _json_roundtrip(obj):
    raw = json.dumps(obj.to_dict(), allow_nan=False)
    return json.loads(raw)


def test_v2_core_modules_have_no_web_or_pydantic_imports():
    """phasesight/ core V2 contracts must never import FastAPI or Pydantic."""
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "phasesight" / "virtual_sensors" / "__init__.py",
        root / "phasesight" / "virtual_sensors" / "models.py",
        root / "phasesight" / "metrology" / "__init__.py",
        root / "phasesight" / "metrology" / "validity.py",
    ]
    forbidden = {"fastapi", "pydantic", "starlette"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden), f"{path} imported forbidden modules: {imported & forbidden}"


def test_canonical_metrology_constants():
    """Canonical permitted_analyses and reason codes are exposed and consistent."""
    expected_analyses = {
        "PIXEL_SPECTRUM",
        "PHYSICAL_DISPLACEMENT",
        "PHYSICAL_VELOCITY",
        "CROSS_PHASE",
        "ODS",
        "OMA_FDD",
        "ML_DIAGNOSTICS",
    }
    assert {
        PIXEL_SPECTRUM,
        PHYSICAL_DISPLACEMENT,
        PHYSICAL_VELOCITY,
        CROSS_PHASE,
        ODS,
        OMA_FDD,
        ML_DIAGNOSTICS,
    } == expected_analyses
    assert set(PERMITTED_ANALYSES) == expected_analyses
    assert REASON_DEGRADED_PARALLAX_UNVERIFIED in REJECTION_AND_DEGRADATION_REASONS
    assert REASON_EXPOSURE_UNQUANTIFIED in REJECTION_AND_DEGRADATION_REASONS
    assert REASON_INCOHERENT_OR_PHASE_INVALID in REJECTION_AND_DEGRADATION_REASONS
    assert REASON_ROLLING_SHUTTER_PHASE_GATED in REJECTION_AND_DEGRADATION_REASONS
    assert REASON_UNOBSERVABLE_APERTURE in REJECTION_AND_DEGRADATION_REASONS
    assert REASON_UNQUANTIFIED_PERSPECTIVE in REJECTION_AND_DEGRADATION_REASONS


def test_acquisition_metadata_roundtrip_and_validation():
    meta = AcquisitionMetadata(
        camera_id="ov9281_rig1",
        width=1280,
        height=720,
        nominal_fps=120.0,
        measured_fps=119.8,
        timestamp_jitter_ratio=0.008,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=1500.0,
        row_readout_us=None,
    )
    rebuilt = AcquisitionMetadata.from_dict(_json_roundtrip(meta))
    assert rebuilt == meta

    with pytest.raises(ValueError):
        AcquisitionMetadata(
            camera_id="",
            width=1280,
            height=720,
            nominal_fps=120.0,
            measured_fps=120.0,
            timestamp_jitter_ratio=0.0,
            dropped_frame_fraction=0.0,
            shutter_mode="GLOBAL",
        )
    with pytest.raises(ValueError):
        AcquisitionMetadata(
            camera_id="cam",
            width=1280,
            height=720,
            nominal_fps=-30.0,
            measured_fps=30.0,
            timestamp_jitter_ratio=0.0,
            dropped_frame_fraction=0.0,
            shutter_mode="GLOBAL",
        )
    with pytest.raises(ValueError):
        AcquisitionMetadata(
            camera_id="cam",
            width=1280,
            height=720,
            nominal_fps=30.0,
            measured_fps=30.0,
            timestamp_jitter_ratio=0.0,
            dropped_frame_fraction=0.0,
            shutter_mode="GLOBAL",
            exposure_us=-10.0,
        )
    with pytest.raises(ValueError):
        AcquisitionMetadata(
            camera_id="cam",
            width=1280,
            height=720,
            nominal_fps=30.0,
            measured_fps=30.0,
            timestamp_jitter_ratio=0.0,
            dropped_frame_fraction=0.0,
            shutter_mode="ELECTRONIC",  # type: ignore[arg-type]
        )


def test_camera_calibration_roundtrip_and_validation():
    cal = CameraCalibration(
        calibration_id="cal_planar_01",
        level="PLANAR_CALIBRATED",
        camera_matrix_k=[[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]],
        dist_coeffs=[-0.12, 0.03, 0.0, 0.0, 0.0],
        homography_px_to_mm=[[0.25, 0.01, -50.0], [0.0, 0.26, -30.0], [0.0, 0.0, 1.0]],
        scalar_mm_per_px=None,
        reprojection_rmse_px=0.35,
        physical_scale_rel_unc=0.01,
        plane_label="motor_drive_end",
    )
    rebuilt = CameraCalibration.from_dict(_json_roundtrip(cal))
    assert rebuilt == cal

    # Unspecified physical target tolerance defaults to None (never silent 1%), while legacy JSON preserves 0.01
    cal_default = CameraCalibration(
        calibration_id="cal_default_none",
        level="PLANAR_CALIBRATED",
        homography_px_to_mm=[[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 1.0]],
        reprojection_rmse_px=0.0,
    )
    assert cal_default.physical_scale_rel_unc is None
    rebuilt_default = CameraCalibration.from_dict(_json_roundtrip(cal_default))
    assert rebuilt_default.physical_scale_rel_unc is None
    legacy_payload = _json_roundtrip(cal_default)
    legacy_payload.pop("physical_scale_rel_unc", None)
    assert CameraCalibration.from_dict(legacy_payload).physical_scale_rel_unc is None
    legacy_numeric = {**legacy_payload, "physical_scale_rel_unc": 0.015}
    assert CameraCalibration.from_dict(legacy_numeric).physical_scale_rel_unc == pytest.approx(0.015)

    with pytest.raises(ValueError):
        CameraCalibration(calibration_id="c1", level="STEREO_3D")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CameraCalibration(
            calibration_id="c2",
            level="PLANAR_CALIBRATED",
            homography_px_to_mm=[[1.0, 0.0], [0.0, 1.0]],  # not 3x3
        )
    with pytest.raises(ValueError):
        CameraCalibration(
            calibration_id="c3",
            level="SCALAR_LEGACY",
            scalar_mm_per_px=0.0,
        )


def test_virtual_sensor_spec_roundtrip_and_validation():
    spec = VirtualSensorSpec(
        sensor_id="s_de_bearing",
        label="DE Bearing",
        role="TARGET",
        asset_id="ast_pump01",
        bbox_xywh=(120, 240, 41, 41),
        ref_center_px=(140.5, 260.5),
        tracker_algo="DIRECTIONAL_1D",
        dof_mode="1D_DIRECTIONAL",
        valid_axis_unit=(0.0, 1.0),
        plane_relation="COPLANAR_VERIFIED",
        depth_ratio_za_over_zt=1.0,
        physical_pos_mm=(45.2, 88.7),
        local_jacobian_mm_per_px=[[0.24, 0.002], [-0.001, 0.25]],
    )
    rebuilt = VirtualSensorSpec.from_dict(_json_roundtrip(spec))
    assert rebuilt == spec

    # Invalid bbox_xywh cases
    for bad_bbox in ((10, 10, 0, 32), (10, 10, 32, -5), (-1, 10, 32, 32), (10, 10, 32), (10.5, 10, 32, 32)):
        with pytest.raises(ValueError):
            VirtualSensorSpec(
                sensor_id="s1",
                label="S1",
                role="TARGET",
                asset_id="ast_1",
                bbox_xywh=bad_bbox,  # type: ignore[arg-type]
                ref_center_px=(20.0, 20.0),
            )

    # Unknown literals / zero vector / invalid depth ratio
    with pytest.raises(ValueError):
        VirtualSensorSpec(
            sensor_id="s1",
            label="S1",
            role="NOISE",  # type: ignore[arg-type]
            asset_id="ast_1",
            bbox_xywh=(10, 10, 32, 32),
            ref_center_px=(26.0, 26.0),
        )
    with pytest.raises(ValueError):
        VirtualSensorSpec(
            sensor_id="s1",
            label="S1",
            role="TARGET",
            asset_id="ast_1",
            bbox_xywh=(10, 10, 32, 32),
            ref_center_px=(26.0, 26.0),
            tracker_algo="OPTICAL_MAGIC",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        VirtualSensorSpec(
            sensor_id="s1",
            label="S1",
            role="TARGET",
            asset_id="ast_1",
            bbox_xywh=(10, 10, 32, 32),
            ref_center_px=(26.0, 26.0),
            valid_axis_unit=(0.0, 0.0),
        )
    with pytest.raises(ValueError):
        VirtualSensorSpec(
            sensor_id="s1",
            label="S1",
            role="STATIC_ANCHOR",
            asset_id="ast_1",
            bbox_xywh=(10, 10, 32, 32),
            ref_center_px=(26.0, 26.0),
            plane_relation="INVALID_PLANE",  # type: ignore[arg-type]
        )


def test_ods_result_roundtrip_and_validation():
    ods = OdsResult(
        frequency_hz=25.0,
        order_multiple=1.0,
        reference_sensor_id="s1",
        sensor_ids=["s1", "s2", "s3"],
        amplitudes=[0.18, 0.14, 0.03],
        phases_deg=[0.0, 178.5, 42.0],
        phase_unc_deg=[0.0, 2.4, None],
        coherences=[1.0, 0.96, 0.41],
        valid_mask=[True, True, False],
        baseline_mac=0.94,
        amplitude_ratio_vs_baseline=1.35,
    )
    rebuilt = OdsResult.from_dict(_json_roundtrip(ods))
    assert rebuilt == ods

    with pytest.raises(ValueError):
        OdsResult(
            frequency_hz=25.0,
            order_multiple=1.0,
            reference_sensor_id="missing_sensor",
            sensor_ids=["s1", "s2"],
            amplitudes=[0.1, 0.2],
            phases_deg=[0.0, 90.0],
            phase_unc_deg=[0.0, 3.0],
            coherences=[1.0, 0.9],
            valid_mask=[True, True],
        )
    with pytest.raises(ValueError):
        OdsResult(
            frequency_hz=25.0,
            order_multiple=1.0,
            reference_sensor_id="s1",
            sensor_ids=["s1", "s2"],
            amplitudes=[0.1],  # mismatched length
            phases_deg=[0.0, 90.0],
            phase_unc_deg=[0.0, 3.0],
            coherences=[1.0, 0.9],
            valid_mask=[True, True],
        )
    with pytest.raises(ValueError):
        OdsResult(
            frequency_hz=25.0,
            order_multiple=1.0,
            reference_sensor_id="s1",
            sensor_ids=["s1", "s2"],
            amplitudes=[0.1, 0.2],
            phases_deg=[0.0, 90.0],
            phase_unc_deg=[0.0, 3.0],
            coherences=[1.0, 1.2],  # coherence > 1.0
            valid_mask=[True, True],
        )


def test_metrology_contracts_roundtrip_and_validation():
    env = FrequencyEnvelope(
        f_min_hz=0.75,
        f_max_hz=219.24,
        nyquist_hz=261.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=219.24,
        exposure_attenuation_quantified=True,
    )
    assert FrequencyEnvelope.from_dict(_json_roundtrip(env)) == env

    budget = UncertaintyBudget(
        u_tracking_px=0.008,
        u_ego_residual_px=0.012,
        u_parallax_px=0.0,
        u_calibration_rel=0.01,
        u_combined_disp_mm=0.0042,
        u_expanded_95_disp_mm=0.0084,
        k_factor=2.0,
        dof_effective=32.0,
    )
    assert UncertaintyBudget.from_dict(_json_roundtrip(budget)) == budget

    validity = MeasurementValidity(
        calibration_state="CALIBRATED_PLANAR",
        validity_state="DEGRADED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env,
        permitted_analyses=[PIXEL_SPECTRUM, PHYSICAL_DISPLACEMENT, ML_DIAGNOSTICS],
        reasons=[REASON_EXPOSURE_UNQUANTIFIED],
    )
    rebuilt = MeasurementValidity.from_dict(_json_roundtrip(validity))
    assert rebuilt == validity

    with pytest.raises(ValueError):
        FrequencyEnvelope(
            f_min_hz=1.0,
            f_max_hz=300.0,
            nyquist_hz=261.0,  # f_max > nyquist
            limiting_factor="NYQUIST_GUARD",
            phase_f_max_hz=200.0,
            exposure_attenuation_quantified=False,
        )
    with pytest.raises(ValueError):
        FrequencyEnvelope(
            f_min_hz=1.0,
            f_max_hz=100.0,
            nyquist_hz=261.0,
            limiting_factor="UNKNOWN_LIMIT",  # type: ignore[arg-type]
            phase_f_max_hz=50.0,
            exposure_attenuation_quantified=False,
        )
    with pytest.raises(ValueError):
        MeasurementValidity(
            calibration_state="CALIBRATED_PLANAR",
            validity_state="VALID",
            uncertainty_state="EMPIRICALLY_VALIDATED",
            frequency_envelope=env,
            permitted_analyses=["UNKNOWN_ANALYSIS"],
            reasons=[],
        )
