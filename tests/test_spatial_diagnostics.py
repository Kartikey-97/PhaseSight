"""Tests for V2 Layer 1 spatial physics diagnostics and two-layer ML fusion."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phasesight.baseline import SpatialBaseline
from phasesight.calibration import fit_planar_homography
from phasesight.capture import compute_frequency_envelope
from phasesight.diagnostics import (
    PROVENANCE_TAG_LAYER2_ML,
    evaluate_spatial_physics,
    run_two_layer_diagnostics,
)
from phasesight.metrology import (
    PIXEL_SPECTRUM,
    REASON_PARALLAX_EXCEEDS_SNR,
    FrequencyEnvelope,
    MeasurementValidity,
    evaluate_mesh_metrology,
)
from phasesight.ml import STATUS_MEASUREMENT_REJECTED, extract_order_band_summary
import phasesight.ml.inference as ml_inf
from phasesight.modal import compute_csd_matrix, extract_ods
from phasesight.virtual_sensors import AcquisitionMetadata, OdsResult, VirtualSensorSpec


def _build_synthetic_mesh_bundle(
    *,
    amplitudes_mm: list[float],
    phases_deg: list[float],
    baseline_amps_mm: list[float] | None = None,
    baseline_phases_deg: list[float] | None = None,
    sensor_specs: list[VirtualSensorSpec] | None = None,
    fps: float = 200.0,
    freq_hz: float = 20.0,
    duration_s: float = 4.0,
    half_order_amp_mm: float = 0.0,
    second_harmonic_amp_mm: float = 0.0,
    third_harmonic_amp_mm: float = 0.0,
):
    """Create valid mesh_result dict, SpatialBaseline, and baseline OrderBandSummary cleanly."""
    rng = np.random.default_rng(123)
    n_frames = int(round(fps * duration_s))
    t = np.arange(n_frames, dtype=np.float64) / fps

    if sensor_specs is None:
        sensor_specs = [
            VirtualSensorSpec(
                sensor_id="bearing_de",
                label="DE Bearing Housing",
                role="TARGET",
                asset_id="pump_1",
                bbox_xywh=(100, 100, 41, 41),
                ref_center_px=(120.0, 120.0),
                plane_relation="COPLANAR_VERIFIED",
            ),
            VirtualSensorSpec(
                sensor_id="bearing_nde",
                label="NDE Bearing Housing",
                role="TARGET",
                asset_id="pump_1",
                bbox_xywh=(220, 100, 41, 41),
                ref_center_px=(240.0, 120.0),
                plane_relation="COPLANAR_VERIFIED",
            ),
            VirtualSensorSpec(
                sensor_id="foot_mount",
                label="DE Mounting Foot",
                role="TARGET",
                asset_id="pump_1",
                bbox_xywh=(100, 220, 41, 41),
                ref_center_px=(120.0, 240.0),
                plane_relation="COPLANAR_VERIFIED",
            ),
            VirtualSensorSpec(
                sensor_id="baseplate_ref",
                label="Foundation Baseplate",
                role="TARGET",
                asset_id="pump_1",
                bbox_xywh=(220, 220, 41, 41),
                ref_center_px=(240.0, 240.0),
                plane_relation="COPLANAR_VERIFIED",
            ),
        ]

    sensor_ids = [s.sensor_id for s in sensor_specs]
    disp_mm = np.zeros((len(sensor_ids), n_frames, 2), dtype=np.float64)
    for m, (amp, ph) in enumerate(zip(amplitudes_mm, phases_deg)):
        sig = (
            amp * np.sin(2.0 * math.pi * freq_hz * t + math.radians(ph))
            + second_harmonic_amp_mm * np.sin(2.0 * math.pi * 2.0 * freq_hz * t)
            + third_harmonic_amp_mm * np.sin(2.0 * math.pi * 3.0 * freq_hz * t)
            + half_order_amp_mm * np.sin(2.0 * math.pi * 0.5 * freq_hz * t)
            + rng.normal(0.0, 0.002, n_frames)
        )
        disp_mm[m, :, 0] = sig

    comp_px = disp_mm / 0.25
    cal = fit_planar_homography(
        np.array([[40.0, 40.0], [320.0, 40.0], [320.0, 280.0], [40.0, 280.0]]),
        np.array([[10.0, 10.0], [80.0, 10.0], [80.0, 70.0], [10.0, 70.0]]),
        calibration_id="cal_diag",
    )
    meta = AcquisitionMetadata(
        camera_id="ov9281",
        width=400,
        height=320,
        nominal_fps=fps,
        measured_fps=fps,
        timestamp_jitter_ratio=0.002,
        dropped_frame_fraction=0.0,
        shutter_mode="GLOBAL",
        exposure_us=400.0,
    )
    env = compute_frequency_envelope(meta, window_duration_s=duration_s, max_vertical_sensor_span_px=120.0)
    csd = compute_csd_matrix(disp_mm[:, :, 0], fs_hz=fps, sensor_ids=sensor_ids, nperseg=128)
    validity, budgets, summary_met = evaluate_mesh_metrology(
        meta,
        env,
        sensor_specs,
        calibration=cal,
        compensated_px=comp_px,
        disp_mm=disp_mm,
        target_frequencies_hz=[freq_hz],
        n_segments_eff=csd.n_segments_eff,
    )
    ods_1x = extract_ods(csd, freq_hz, validity=validity, order_multiple=1.0)

    sensor_entries = []
    for m, sp in enumerate(sensor_specs):
        sensor_entries.append(
            {
                "spec": sp.to_dict(),
                "valid_frame_fraction": 1.0,
                "contaminated_anchor": False,
                "spectrum_status": "VALID",
                "x_axis": {
                    "dominant_frequency_hz": freq_hz,
                    "rms_displacement_px": float(np.std(comp_px[m, :, 0])),
                    "peak_to_median_db": 25.0,
                    "signal_quality": "VALID",
                },
                "y_axis": None,
            }
        )

    mesh_result = {
        "video": "synth_diag.mp4",
        "fps_used": fps,
        "frames_analysed": n_frames,
        "duration_s": duration_s,
        "acquisition_metadata": meta.to_dict(),
        "frequency_envelope": env.to_dict(),
        "calibration": cal.to_dict(),
        "measurement_validity": validity.to_dict(),
        "uncertainty_budgets": {k: v.to_dict() for k, v in budgets.items()},
        "metrology_summary": summary_met,
        "ods_results": [ods_1x.to_dict()],
        "target_sensor_ids": sensor_ids,
        "sensors": sensor_entries,
        "ego_compensated_px": comp_px,
        "disp_mm": disp_mm,
        "csd": csd,
    }

    sb = None
    base_sum = None
    base_freqs = None
    base_psd = None
    if baseline_amps_mm is not None and baseline_phases_deg is not None:
        base_disp = np.zeros_like(disp_mm)
        for m, (amp, ph) in enumerate(zip(baseline_amps_mm, baseline_phases_deg)):
            base_disp[m, :, 0] = (
                amp * np.sin(2.0 * math.pi * freq_hz * t + math.radians(ph))
                + 0.005 * np.sin(2.0 * math.pi * 2.0 * freq_hz * t)
                + rng.normal(0.0, 0.002, n_frames)
            )
        base_csd = compute_csd_matrix(base_disp[:, :, 0], fs_hz=fps, sensor_ids=sensor_ids, nperseg=128)
        base_ods = extract_ods(base_csd, freq_hz, validity=validity, order_multiple=1.0)
        sb = SpatialBaseline(
            baseline_id="sb_diag_test",
            asset_id="pump_1",
            sensor_ids=sensor_ids,
            reference_ods_by_freq={f"{freq_hz:.2f}": base_ods},
        )
        base_freqs = base_csd.freqs_hz
        base_psd = base_csd.psd_matrix[:, 0]
        base_sum = extract_order_band_summary(
            base_freqs, base_psd, nominal_rpm=freq_hz * 60.0, f_usable_hz=env.f_max_hz
        )

    return mesh_result, sb, base_sum, base_freqs, base_psd


def test_layer1_unbalance_vs_looseness_vs_healthy_and_fusion():
    """Layer 1 separates unbalance (1X + high MAC + stable phase) vs looseness (joint jump/MAC drop) vs healthy."""
    healthy_amps = [0.06, 0.055, 0.045, 0.040]
    healthy_phases = [0.0, 5.0, 2.0, 4.0]

    # 1. Unbalance: 4x scaled 1X with preserved mode shape (MAC ~ 1.0) & continuous foot-baseplate
    mesh_unb, sb, base_sum, base_f, base_p = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.24, 0.22, 0.18, 0.16],
        phases_deg=[0.0, 6.0, 3.0, 5.0],
        baseline_amps_mm=healthy_amps,
        baseline_phases_deg=healthy_phases,
        freq_hz=20.0,
    )
    fusion_unb = run_two_layer_diagnostics(
        mesh_unb,
        spatial_baseline=sb,
        nominal_rpm=1200.0,
        baseline_summary=base_sum,
        baseline_freqs=base_f,
        baseline_psd=base_p,
        force_evaluate=True,
    )
    l1_u = fusion_unb.layer1_physics
    assert l1_u.status == "EVIDENCE_AVAILABLE"
    assert l1_u.hypotheses[0].hypothesis_id == "mass_unbalance"
    assert l1_u.hypotheses[0].confidence_tier == "HIGH"
    ind_names = {i.indicator_name: i for i in l1_u.indicators}
    assert ind_names["ods_mac_1x"].value is not None and ind_names["ods_mac_1x"].value >= 0.99
    assert ind_names["structural_foot_baseplate_amp_ratio"].value is not None
    assert ind_names["structural_foot_baseplate_amp_ratio"].value < 2.0
    assert fusion_unb.layer2_ml is not None
    assert fusion_unb.layer2_ml["provenance_tag"] == PROVENANCE_TAG_LAYER2_ML

    # 2. Structural looseness: 8x foot-to-baseplate discontinuity + 165-deg phase jump + MAC drop + 0.5X/3X
    mesh_loose, sb_l, base_sum_l, base_fl, base_pl = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.40, 0.12, 0.35, 0.04],
        phases_deg=[0.0, 15.0, 170.0, 10.0],
        baseline_amps_mm=healthy_amps,
        baseline_phases_deg=healthy_phases,
        freq_hz=20.0,
        half_order_amp_mm=0.06,
        third_harmonic_amp_mm=0.08,
    )
    rep_loose = evaluate_spatial_physics(
        mesh_loose,
        spatial_baseline=sb_l,
        nominal_rpm=1200.0,
        baseline_summary=base_sum_l,
    )
    assert rep_loose.status == "EVIDENCE_AVAILABLE"
    hyp_ids = [h.hypothesis_id for h in rep_loose.hypotheses]
    assert "structural_looseness" in hyp_ids
    loose_h = next(h for h in rep_loose.hypotheses if h.hypothesis_id == "structural_looseness")
    assert loose_h.confidence_tier == "HIGH"
    ind_loose = {i.indicator_name: i for i in rep_loose.indicators}
    assert ind_loose["structural_foot_baseplate_amp_ratio"].value >= 2.5
    assert ind_loose["structural_foot_baseplate_phase_jump_deg"].value >= 45.0

    # 3. Healthy consistent run matching baseline closely
    mesh_ok, sb_ok, base_sum_ok, _, _ = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.062, 0.056, 0.046, 0.041],
        phases_deg=[0.0, 5.0, 2.0, 4.0],
        baseline_amps_mm=healthy_amps,
        baseline_phases_deg=healthy_phases,
        freq_hz=20.0,
    )
    rep_ok = evaluate_spatial_physics(
        mesh_ok,
        spatial_baseline=sb_ok,
        nominal_rpm=1200.0,
        baseline_summary=base_sum_ok,
    )
    assert rep_ok.status == "HEALTHY_CONSISTENT"
    assert rep_ok.hypotheses == []


def test_rejected_metrology_blocks_both_layer1_and_layer2(monkeypatch: pytest.MonkeyPatch):
    """When MeasurementValidity is REJECTED, Layer 1 blocks hypotheses and Layer 2 abstains cleanly."""
    mesh_unb, sb, base_sum, base_f, base_p = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.30, 0.25, 0.20, 0.15],
        phases_deg=[0.0, 5.0, 3.0, 4.0],
        baseline_amps_mm=[0.05, 0.04, 0.03, 0.02],
        baseline_phases_deg=[0.0, 5.0, 3.0, 4.0],
        freq_hz=20.0,
    )
    rej_env = FrequencyEnvelope(
        f_min_hz=0.75,
        f_max_hz=84.0,
        nyquist_hz=100.0,
        limiting_factor="NYQUIST_GUARD",
        phase_f_max_hz=84.0,
        exposure_attenuation_quantified=True,
    )
    rej_val = MeasurementValidity(
        calibration_state="CALIBRATED_PLANAR",
        validity_state="REJECTED",
        uncertainty_state="MODEL_ESTIMATED_UNVALIDATED",
        frequency_envelope=rej_env,
        permitted_analyses=[PIXEL_SPECTRUM],
        reasons=[REASON_PARALLAX_EXCEEDS_SNR],
    )
    mesh_unb["measurement_validity"] = rej_val.to_dict()

    def _forbid_load(*args, **kwargs):
        raise AssertionError("Layer 2 ML ranker must NEVER execute when metrology is REJECTED")

    monkeypatch.setattr(ml_inf, "load_fault_ranker", _forbid_load)

    fused = run_two_layer_diagnostics(
        mesh_unb,
        spatial_baseline=sb,
        nominal_rpm=1200.0,
        baseline_summary=base_sum,
        baseline_freqs=base_f,
        baseline_psd=base_p,
        force_evaluate=True,
    )
    assert fused.layer1_physics.status == "INSUFFICIENT_MEASUREMENT_VALIDITY"
    assert fused.layer1_physics.hypotheses == []
    assert fused.layer2_ml is not None
    assert fused.layer2_ml["status"] == STATUS_MEASUREMENT_REJECTED
    assert fused.layer2_ml["model_evidence"]["candidate_mechanisms"] == []
    assert REASON_PARALLAX_EXCEEDS_SNR in fused.layer2_ml["model_evidence"]["abstention_reason"]


def test_structural_machine_type_suppresses_rotating_shaft_misalignment():
    """STRUCTURAL mode extracts modal Hz peaks and never emits rotating misalignment hypotheses."""
    mesh, sb, base_sum, base_f, base_p = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.08, 0.16, 0.22, 0.14],
        phases_deg=[0.0, 2.0, 178.0, 175.0],
        baseline_amps_mm=[0.06, 0.05, 0.05, 0.04],
        baseline_phases_deg=[0.0, 4.0, 6.0, 5.0],
        freq_hz=20.0,
        second_harmonic_amp_mm=0.25,
    )
    fused = run_two_layer_diagnostics(
        mesh,
        spatial_baseline=sb,
        nominal_rpm=None,
        machine_type="STRUCTURAL",
        baseline_summary=base_sum,
        baseline_freqs=base_f,
        baseline_psd=base_p,
    )
    assert fused.machine_type == "STRUCTURAL"
    assert fused.layer1_physics.machine_type == "STRUCTURAL"
    # No rotating shaft misalignment / unbalance hypotheses emitted on a flat plate/frame
    for hyp in fused.layer1_physics.hypotheses:
        assert "shaft" not in hyp.hypothesis_id
        assert "misalignment" not in hyp.hypothesis_id
        assert "unbalance" not in hyp.hypothesis_id
    # Structural modes populated from real spectral peaks
    assert len(fused.layer1_physics.structural_modes) >= 1
    assert any(abs(m["freq_hz"] - 40.0) < 2.0 for m in fused.layer1_physics.structural_modes)
    # Layer 2 rotating-machine ML stays cleanly bypassed without complaining about missing RPM
    assert fused.layer2_ml is not None
    assert fused.layer2_ml["status"] == "OUTSIDE_ENVELOPE"
    assert fused.layer2_ml["model_evidence"]["candidate_mechanisms"] == []
    assert "structural" in fused.layer2_ml["model_evidence"]["abstention_reason"].lower()


def test_unbaselined_2x_does_not_emit_shaft_misalignment_and_baselined_does():
    """Standalone bare-shaft 2X glare never emits shaft_misalignment; baselined 2X >= +6 dB does."""
    # Standalone bare shaft with strong 2X optical harmonic (ratio 2X/1X >= 0 dB) and no baseline
    mesh_glare, _, _, _, _ = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.18, 0.22, 0.19, 0.02],
        phases_deg=[0.0, 5.0, 10.0, 2.0],
        second_harmonic_amp_mm=0.25,
    )
    standalone_res = run_two_layer_diagnostics(
        mesh_glare,
        nominal_rpm=1200.0,
        machine_type="ROTATING",
    )
    standalone_ids = [h.hypothesis_id for h in standalone_res.layer1_physics.hypotheses]
    standalone_labels = [h.label for h in standalone_res.layer1_physics.hypotheses]
    assert "shaft_misalignment" not in standalone_ids
    assert not any("Shaft Misalignment" in lbl for lbl in standalone_labels)
    assert "unbaselined_2x_optical_harmonic" in standalone_ids

    # With linked healthy baseline showing genuine >= +6 dB 2X growth -> emits shaft_misalignment
    mesh_mis, sb_m, base_sum_m, base_fm, base_pm = _build_synthetic_mesh_bundle(
        amplitudes_mm=[0.20, 0.24, 0.22, 0.02],
        phases_deg=[0.0, 12.0, 170.0, 5.0],
        baseline_amps_mm=[0.10, 0.11, 0.10, 0.02],
        baseline_phases_deg=[0.0, 5.0, 2.0, 3.0],
        second_harmonic_amp_mm=0.25,
    )
    baselined_res = run_two_layer_diagnostics(
        mesh_mis,
        spatial_baseline=sb_m,
        nominal_rpm=1200.0,
        baseline_summary=base_sum_m,
        baseline_freqs=base_fm,
        baseline_psd=base_pm,
        force_evaluate=True,
        machine_type="ROTATING",
    )
    baselined_ids = [h.hypothesis_id for h in baselined_res.layer1_physics.hypotheses]
    assert "shaft_misalignment" in baselined_ids

