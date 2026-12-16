"""Unit tests for Pass O audit fixes: prominence parity, 1X refinement, calibration sync, and Disturbance validity."""

from __future__ import annotations

import math
import re

import numpy as np

from phasesight.calibration.planar import fit_planar_homography
from phasesight.diagnostics.spatial_rules import evaluate_spatial_physics
from phasesight.metrology.disturbance_lab import DisturbanceConfig, run_disturbance_experiment
from phasesight.ml.features import extract_order_band_summary
from phasesight.modal.csd import CrossSpectralResult
from phasesight.virtual_sensors.models import VirtualSensorSpec


def test_refined_1x_frequency_uses_parabolic_interpolation() -> None:
    """Coarse Welch bins straddling 16.67 Hz (1000 RPM) refine near 16.67 Hz, not 15.625 Hz."""
    df = 500.0 / 256.0  # 1.953125 Hz bins -> 15.625 and 17.578 straddle 16.667 Hz
    freqs = np.arange(0, 129, dtype=np.float64) * df
    psd = 1e-6 + 1e-2 * np.exp(-0.5 * ((freqs - 16.67) / 0.9) ** 2)
    summary = extract_order_band_summary(
        freqs,
        psd,
        nominal_rpm=1000.0,
        f_usable_hz=210.0,
        f_min_hz=3.0,
    )
    assert abs(summary.f1_refined_hz - 16.67) < 0.35, (
        f"Expected parabolic-refined 1X near 16.67 Hz, got {summary.f1_refined_hz}"
    )


def test_prominence_delta_copy_matches_displayed_1x_and_2x_prominences() -> None:
    """2X interpretation lead margin must arithmetically match (1X prominence - 2X prominence)."""
    df = 500.0 / 256.0
    freqs = np.arange(0, 129, dtype=np.float64) * df
    psd = np.full_like(freqs, 1e-6)
    psd += 5e-4 * np.exp(-0.5 * ((freqs - 16.67) / 0.8) ** 2)
    psd += 3e-6 * np.exp(-0.5 * ((freqs - 33.33) / 0.8) ** 2)

    n_f = len(freqs)
    psd_mat = np.column_stack([psd, psd])
    csd_mat = np.zeros((n_f, 2, 2), dtype=np.complex128)
    csd_mat[:, 0, 0] = psd
    csd_mat[:, 1, 1] = psd
    csd_mat[:, 0, 1] = psd
    csd_mat[:, 1, 0] = psd
    coh_mat = np.ones((n_f, 2, 2), dtype=np.float64)
    phase_mat = np.zeros((n_f, 2, 2), dtype=np.float64)
    phase_unc = np.zeros((n_f, 2, 2), dtype=np.float64)

    csd = CrossSpectralResult(
        freqs_hz=freqs,
        sensor_ids=["T1", "T2"],
        csd_matrix=csd_mat,
        psd_matrix=psd_mat,
        coherence_matrix=coh_mat,
        phase_deg_matrix=phase_mat,
        phase_unc_deg_matrix=phase_unc,
        n_segments_eff=4.0,
        df_hz=df,
        enbw_hz=df * 1.5,
        channel_valid=[True, True],
    )

    mesh_result = {
        "fps_used": 500.0,
        "sensors": [
            {"spec": {"sensor_id": "T1", "role": "TARGET", "dof_mode": "2D_FULL"}},
            {"spec": {"sensor_id": "T2", "role": "TARGET", "dof_mode": "2D_FULL"}},
        ],
        "csd": csd,
        "ods_results": [],
        "measurement_validity": {
            "validity_state": "VALID",
            "calibration_state": "PIXEL_ONLY",
            "uncertainty_state": "MODEL_ESTIMATED_UNVALIDATED",
            "frequency_envelope": {
                "f_min_hz": 3.0,
                "f_max_hz": 210.0,
                "nyquist_hz": 250.0,
                "limiting_factor": "NYQUIST_GUARD",
                "phase_f_max_hz": 210.0,
                "exposure_attenuation_quantified": True,
            },
            "permitted_analyses": ["PIXEL_SPECTRUM", "CROSS_PHASE", "ODS", "OMA_FDD", "ML_DIAGNOSTICS"],
            "reasons": ["PIXEL_ONLY_UNCALIBRATED"],
        },
    }
    report = evaluate_spatial_physics(
        mesh_result,
        nominal_rpm=1000.0,
        machine_type="ROTATING",
    )
    ind_map = {i.indicator_name: i for i in report.indicators}
    p1 = ind_map["order_1x_prominence_db"]
    p2 = ind_map["order_2x_prominence_db"]
    assert p1.value is not None and p2.value is not None
    expected_margin = float(p1.value) - float(p2.value)
    m = re.search(r"leads 2X by ([0-9.]+) dB", p2.interpretation)
    assert m is not None, f"Unexpected 2X interpretation copy: {p2.interpretation}"
    stated_margin = float(m.group(1))
    assert math.isclose(stated_margin, expected_margin, abs_tol=0.15), (
        f"Displayed margin {stated_margin} dB != {p1.value:.2f} - {p2.value:.2f} ({expected_margin:.2f} dB)"
    )


def test_calibration_rectangle_bidirectional_math_consistency() -> None:
    """Planar homography preserves exact known width/height correspondence."""
    width_mm, height_mm = 240.0, 250.0
    img_pts = [(60.0, 55.0), (680.0, 55.0), (680.0, 700.0), (60.0, 700.0)]
    world_pts = [(0.0, 0.0), (width_mm, 0.0), (width_mm, height_mm), (0.0, height_mm)]
    cal = fit_planar_homography(img_pts, world_pts, calibration_id="test_rect_sync")
    assert cal.level == "PLANAR_CALIBRATED"
    assert cal.reprojection_rmse_px is not None and cal.reprojection_rmse_px < 1e-3
    assert cal.homography_px_to_mm is not None
    h = np.asarray(cal.homography_px_to_mm, dtype=np.float64)
    p3_h = h @ np.array([680.0, 700.0, 1.0])
    x3, y3 = p3_h[0] / p3_h[2], p3_h[1] / p3_h[2]
    assert math.isclose(x3, width_mm, abs_tol=1e-2)
    assert math.isclose(y3, height_mm, abs_tol=1e-2)


def test_disturbance_valid_state_never_maps_to_rejected() -> None:
    """Clean 0.0 disturbance experiment keeps perturbed_validity_state == VALID without rejection flags."""
    rng = np.random.default_rng(7)
    base = rng.integers(30, 225, size=(120, 160), dtype=np.uint8)
    frames = [base.copy() for _ in range(48)]
    specs = [
        VirtualSensorSpec("T1", "Target", "TARGET", "test_asset", (90, 40, 32, 32), (106.0, 56.0), "AUTO", "2D_FULL", None, "COPLANAR_VERIFIED"),
        VirtualSensorSpec("A1", "Anchor", "STATIC_ANCHOR", "test_asset", (20, 40, 32, 32), (36.0, 56.0), "AUTO", "2D_FULL", None, "COPLANAR_VERIFIED"),
    ]
    res = run_disturbance_experiment(
        "synthetic_clean.mp4",
        specs,
        DisturbanceConfig(),
        fps_override=60.0,
        nperseg=32,
        exposure_us=500.0,
        _preloaded_frames=(frames, 60.0, False),
    )
    assert res.perturbed_validity_state == "VALID", (
        f"Clean 0.0 disturbance must stay VALID, got {res.perturbed_validity_state} ({res.perturbed_reasons})"
    )
    assert "EXCESSIVE_CAMERA_SHAKE" not in res.perturbed_reasons
    assert "EXCESSIVE_CAMERA_ROLL" not in res.perturbed_reasons
