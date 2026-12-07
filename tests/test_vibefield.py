"""Tests and physics/metrology proofs for Convex-Hull VibeField spatial ODS interpolator."""

from __future__ import annotations

import json
import math

import numpy as np

from phasesight.metrology.validity import (
    ODS,
    PIXEL_SPECTRUM,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    FrequencyEnvelope,
    MeasurementValidity,
)
from phasesight.modal.vibefield import compute_vibefield
from phasesight.virtual_sensors.models import OdsResult


def _linear_complex_field(x: float, y: float) -> complex:
    re = 2.0 + 0.0025 * (x - 400.0) - 0.0015 * (y - 300.0)
    im = 0.4 + 0.0010 * (x - 400.0) + 0.0012 * (y - 300.0)
    return complex(re, im)


def _ods_from_positions(positions: dict[str, tuple[float, float]], scale: float = 1.0) -> OdsResult:
    sids = list(positions.keys())
    amps: list[float] = []
    phases: list[float] = []
    for sid in sids:
        z = scale * _linear_complex_field(*positions[sid])
        amps.append(float(abs(z)))
        phases.append(float(np.rad2deg(np.angle(z))))
    n = len(sids)
    return OdsResult(
        frequency_hz=18.5,
        order_multiple=None,
        reference_sensor_id=sids[0],
        sensor_ids=sids,
        amplitudes=amps,
        phases_deg=phases,
        phase_unc_deg=[0.5] * n,
        coherences=[0.99] * n,
        valid_mask=[True] * n,
    )


def test_vibefield_respects_convex_hull_masks_outside_nan_and_computes_lono() -> None:
    positions = {
        "N1": (200.0, 150.0),
        "N2": (600.0, 150.0),
        "N3": (600.0, 450.0),
        "N4": (200.0, 450.0),
        "N_mid": (400.0, 300.0),
    }
    ods = _ods_from_positions(positions)
    vf = compute_vibefield(
        ods,
        positions,
        grid_width=81,
        grid_height=61,
        frame_width=800,
        frame_height=600,
        interpolation_method="linear",
    )

    assert vf.status == "OK"
    assert vf.lono_method == "INTERIOR_RBF_LONO"
    assert vf.lono_evaluated_count == 1
    assert vf.lono_rel_error is not None and vf.lono_rel_error < 1e-6

    assert np.isnan(vf.amplitude_grid[0, 0])
    assert np.isnan(vf.real_grid[0, 0])
    assert np.isnan(vf.imag_grid[0, 0])
    assert np.isnan(vf.amplitude_grid[-1, -1])

    # Exact grid coordinate at (row=30, col=40) for fw=800, gw=81
    gx = 40.0 * (800.0 - 1.0) / (81.0 - 1.0)
    gy = 30.0 * (600.0 - 1.0) / (61.0 - 1.0)
    z_expected = _linear_complex_field(gx, gy)
    assert abs(vf.real_grid[30, 40] - z_expected.real) < 1e-12
    assert abs(vf.imag_grid[30, 40] - z_expected.imag) < 1e-12
    assert abs(vf.amplitude_grid[30, 40] - abs(z_expected)) < 1e-12

    payload = vf.to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["amplitude_grid"][0][0] is None
    assert payload["amplitude_grid"][30][40] is not None
    assert all(
        v is None or math.isfinite(v)
        for row in payload["amplitude_grid"]
        for v in row
    )


def test_vibefield_complex_interpolation_reproduces_zero_amplitude_nodal_line() -> None:
    """Two 180-deg out-of-phase sensors MUST cross through zero at midpoint (complex phasor cancellation)."""
    positions = {
        "L": (200.0, 200.0),
        "R": (600.0, 200.0),
        "Top": (400.0, 100.0),
        "Bot": (400.0, 300.0),
    }
    # Left = +2.0 (0 deg), Right = -2.0 (180 deg); orthogonal nodal axis at x = 400 has 0 amplitude
    ods = OdsResult(
        frequency_hz=25.0,
        order_multiple=None,
        reference_sensor_id="L",
        sensor_ids=["L", "R", "Top", "Bot"],
        amplitudes=[2.0, 2.0, 0.0, 0.0],
        phases_deg=[0.0, 180.0, 0.0, 0.0],
        phase_unc_deg=[0.0, 0.5, 0.5, 0.5],
        coherences=[1.0, 0.99, 0.99, 0.99],
        valid_mask=[True, True, True, True],
    )
    vf = compute_vibefield(ods, positions, grid_width=81, grid_height=41, frame_width=801, frame_height=401)
    assert vf.status == "OK"
    # Verify exact midpoint (row=20, col=40) -> x=400, y=200 sits on nodal line near 0.0 (not 2.0!)
    assert abs(vf.amplitude_grid[20, 40]) < 1e-12
    assert abs(vf.real_grid[20, 40]) < 1e-12
    # And confirm amplitude_grid == hypot(real_grid, imag_grid) across entire finite hull
    fin = np.isfinite(vf.amplitude_grid)
    assert np.allclose(vf.amplitude_grid[fin], np.hypot(vf.real_grid[fin], vf.imag_grid[fin]))


def test_vibefield_sliver_collinear_and_metrology_gate_blocking() -> None:
    positions = {
        "N1": (200.0, 150.0),
        "N2": (600.0, 150.0),
        "N3": (600.0, 450.0),
        "N4": (200.0, 450.0),
    }
    ods_base = _ods_from_positions(positions, scale=1.0)
    ods_cur = _ods_from_positions(positions, scale=2.0)

    vf = compute_vibefield(
        ods_cur,
        positions,
        grid_width=41,
        grid_height=31,
        frame_width=800,
        frame_height=600,
        baseline_ods=ods_base,
    )
    assert vf.status == "OK"
    assert vf.lono_method == "BOUNDARY_LINEAR_PLANE_LONO"
    assert vf.lono_rel_error is not None and vf.lono_rel_error < 1e-6
    assert vf.baseline_diff_mag_grid is not None
    assert np.isnan(vf.baseline_diff_mag_grid[0, 0])
    gx = 20.0 * (800.0 - 1.0) / (41.0 - 1.0)
    gy = 15.0 * (600.0 - 1.0) / (31.0 - 1.0)
    z_mid = _linear_complex_field(gx, gy)
    assert math.isclose(float(vf.baseline_amp_delta_grid[15, 20]), abs(z_mid), rel_tol=1e-12)

    # Purely collinear AND slightly staggered 1D rotor shaft sliver MUST trigger COLLINEAR_1D_SUPPORT
    collinear_pos = {"A": (100.0, 300.0), "B": (300.0, 300.0), "C": (500.0, 300.0)}
    vf_col = compute_vibefield(_ods_from_positions(collinear_pos), collinear_pos, grid_width=20, grid_height=20)
    assert vf_col.status == "COLLINEAR_1D_SUPPORT"
    assert np.all(np.isnan(vf_col.amplitude_grid))

    sliver_shaft_pos = {
        "S1": (150.0, 375.0),
        "S2": (350.0, 376.0),
        "S3": (550.0, 382.0),
        "S4": (750.0, 375.0),
    }
    vf_sliver = compute_vibefield(_ods_from_positions(sliver_shaft_pos), sliver_shaft_pos, grid_width=32, grid_height=20)
    assert vf_sliver.status == "COLLINEAR_1D_SUPPORT"
    assert len(vf_sliver.shaft_spine_nodes) == 4
    assert [n["sensor_id"] for n in vf_sliver.shaft_spine_nodes] == ["S1", "S2", "S3", "S4"]

    # Real Kang rotor geometry (~5.5% cross-axis ratio, ~2.8% area/span^2) must trigger COLLINEAR_1D_SUPPORT + ordered spine
    kang_shaft_pos = {
        "auto_T1": (963.5, 483.5),
        "auto_T2": (73.5, 483.5),
        "auto_T4": (653.5, 473.5),
        "auto_T5": (253.5, 433.5),
    }
    vf_kang = compute_vibefield(_ods_from_positions(kang_shaft_pos), kang_shaft_pos, frame_width=1280, frame_height=800)
    assert vf_kang.status == "COLLINEAR_1D_SUPPORT"
    assert np.all(np.isnan(vf_kang.amplitude_grid))
    assert [n["sensor_id"] for n in vf_kang.shaft_spine_nodes] == ["auto_T2", "auto_T5", "auto_T4", "auto_T1"]
    assert all("amp" in n and "phase_deg" in n and "real" in n and "imag" in n for n in vf_kang.shaft_spine_nodes)

    # Fewer than 3 valid sensors triggers INSUFFICIENT_VALID_SENSORS
    two_pos = {"A": (100.0, 100.0), "B": (400.0, 300.0)}
    assert compute_vibefield(_ods_from_positions(two_pos), two_pos).status == "INSUFFICIENT_VALID_SENSORS"

    # Metrology gates stripping CROSS_PHASE or DEGRADED_PARALLAX_UNVERIFIED trigger BLOCKED_BY_METROLOGY_GATE
    env_rs = FrequencyEnvelope(
        f_min_hz=1.0,
        f_max_hz=50.0,
        nyquist_hz=100.0,
        limiting_factor="ROLLING_SHUTTER_PHASE",
        phase_f_max_hz=10.0,
    )
    val_rs = MeasurementValidity(
        calibration_state="PIXEL_ONLY",
        validity_state="DEGRADED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_rs,
        permitted_analyses=[PIXEL_SPECTRUM],
        reasons=[REASON_ROLLING_SHUTTER_PHASE_GATED],
    )
    vf_blocked_rs = compute_vibefield(ods_cur, positions, validity=val_rs)
    assert vf_blocked_rs.status == "BLOCKED_BY_METROLOGY_GATE"
    assert np.all(np.isnan(vf_blocked_rs.amplitude_grid))

    env_ok = FrequencyEnvelope(
        f_min_hz=1.0,
        f_max_hz=50.0,
        nyquist_hz=100.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=50.0,
    )
    val_par = MeasurementValidity(
        calibration_state="PIXEL_ONLY",
        validity_state="DEGRADED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=env_ok,
        permitted_analyses=[PIXEL_SPECTRUM, ODS],
        reasons=[REASON_DEGRADED_PARALLAX_UNVERIFIED],
    )
    vf_blocked_par = compute_vibefield(ods_cur, positions, validity=val_par)
    assert vf_blocked_par.status == "BLOCKED_BY_METROLOGY_GATE"


def test_vibefield_rbf_smooth_dome_and_near_zero_node_lono_stability() -> None:
    """RBF thin-plate spline produces smooth C1 curved surface and field-RMS LONO never explodes near a zero node."""
    positions = {
        "C1": (100.0, 100.0),
        "C2": (500.0, 100.0),
        "C3": (500.0, 400.0),
        "C4": (100.0, 400.0),
        "Mid_peak": (300.0, 250.0),
        "Near_zero_node": (200.0, 200.0),
    }
    # Deliberately give Near_zero_node a tiny 0.005 px amplitude next to a 2.0 px peak
    sids = ["C1", "C2", "C3", "C4", "Mid_peak", "Near_zero_node"]
    amps = [0.2, 0.2, 0.2, 0.2, 2.0, 0.005]
    phases = [180.0, 180.0, 180.0, 180.0, 0.0, 10.0]
    ods = OdsResult(
        frequency_hz=22.0,
        order_multiple=None,
        reference_sensor_id="Mid_peak",
        sensor_ids=sids,
        amplitudes=amps,
        phases_deg=phases,
        phase_unc_deg=[0.4] * 6,
        coherences=[0.98] * 6,
        valid_mask=[True] * 6,
    )
    vf = compute_vibefield(ods, positions, grid_width=65, grid_height=49, frame_width=640, frame_height=480)
    assert vf.status == "OK"
    assert vf.lono_method == "INTERIOR_RBF_LONO"
    assert vf.lono_evaluated_count == 2
    # Must stay well-behaved (normalized by field RMS, never ~100x blowup!)
    assert vf.lono_rel_error is not None and 0.0 <= vf.lono_rel_error < 2.0
    # Strict zero outside hull
    assert np.isnan(vf.amplitude_grid[0, 0])
    assert np.isnan(vf.real_grid[-1, -1])
    # Finite interior & smooth peak inside center region
    fin = np.isfinite(vf.real_grid)
    assert np.any(fin)
    assert float(np.nanmax(vf.amplitude_grid)) > 1.2
