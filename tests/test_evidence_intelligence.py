"""Unit tests for Evidence-Grounded AI Reasoning, Perturbation Sensitivity & Next-Inspection Actions."""

from __future__ import annotations

import math

import numpy as np

from phasesight.diagnostics import TwoLayerDiagnosticResult, build_next_inspection_plan
from phasesight.ml import (
    STATUS_CANDIDATE_MECHANISMS,
    STATUS_MEASUREMENT_REJECTED,
    STATUS_MECHANISM_UNCERTAIN,
    STATUS_OUTSIDE_ENVELOPE,
    STATUS_UNKNOWN_FAULT_PATTERN,
    diagnose_spectrum_pair,
)


def _synth_psd(
    freqs: np.ndarray,
    peaks: list[tuple[float, float]],
    floor: float = 1e-6,
) -> np.ndarray:
    psd = np.full_like(freqs, floor, dtype=np.float64)
    for center_hz, amp in peaks:
        psd += amp * np.exp(-0.5 * ((freqs - center_hz) / 0.8) ** 2)
    return psd


def test_evidence_reasoning_perturbation_sensitivity_on_clear_faults() -> None:
    """Clear 1X unbalance and 2X misalignment produce finite delta_rows, sensitivity, and why/challenges."""
    freqs = np.linspace(1.0, 200.0, 400)
    f1 = 20.0  # 1200 RPM
    base_psd = _synth_psd(freqs, [(f1, 1e-3), (2 * f1, 2e-4), (3 * f1, 1e-4)])
    unb_psd = _synth_psd(freqs, [(f1, 5e-2), (2 * f1, 2.2e-4), (3 * f1, 1.1e-4)])
    mis_psd = _synth_psd(freqs, [(f1, 1.2e-3), (2 * f1, 4e-2), (3 * f1, 1.5e-4)])

    res_unb = diagnose_spectrum_pair(
        freqs=freqs,
        psd=unb_psd,
        baseline_freqs=freqs,
        baseline_psd=base_psd,
        nominal_rpm=1200.0,
        f_usable_hz=200.0,
    )
    assert res_unb.status == STATUS_CANDIDATE_MECHANISMS
    er = res_unb.model_evidence.get("evidence_reasoning")
    assert isinstance(er, dict)
    assert er["gates"]["physics_gate"] == "PASS"
    assert er["gates"]["envelope_ood_gate"] == "PASS"
    assert er["gates"]["ensemble_gate"] == "ACTIVE"
    assert er["sensitivity_method"] == "baseline_zero_perturbation"
    rows = {r["feature"]: r for r in er["delta_rows"]}
    assert "delta_1x_db" in rows and rows["delta_1x_db"]["delta_db"] > 8.0
    assert rows["delta_1x_db"]["sensitivity_delta_prob"] is not None
    assert math.isfinite(rows["delta_1x_db"]["sensitivity_delta_prob"])
    assert "unbalance" in er["why_ranked"].lower() or "1x" in er["why_ranked"].lower()
    assert "accelerometer" in er["what_challenges"].lower()

    res_mis = diagnose_spectrum_pair(
        freqs=freqs,
        psd=mis_psd,
        baseline_freqs=freqs,
        baseline_psd=base_psd,
        nominal_rpm=1200.0,
        f_usable_hz=200.0,
    )
    assert res_mis.status == STATUS_CANDIDATE_MECHANISMS
    assert res_mis.model_evidence["candidate_mechanisms"][0]["mechanism"] == "misalignment"
    er_m = res_mis.model_evidence["evidence_reasoning"]
    assert er_m["gates"]["ensemble_gate"] == "ACTIVE"
    assert any(
        r["feature"] == "delta_2x_db" and r["delta_db"] > 8.0
        for r in er_m["delta_rows"]
    )


def test_evidence_reasoning_on_abstention_missing_baseline_and_rejection() -> None:
    """Abstentions expose explicit threshold gates; missing baseline & rejection populate gates cleanly."""
    freqs = np.linspace(1.0, 200.0, 400)
    f1 = 20.0
    base_psd = _synth_psd(freqs, [(f1, 5e-2), (2 * f1, 2e-4)])
    bb_psd = _synth_psd(freqs, [(f1, 5e-2), (2 * f1, 2e-4)], floor=2e-3)

    res_ood = diagnose_spectrum_pair(
        freqs=freqs,
        psd=bb_psd,
        baseline_freqs=freqs,
        baseline_psd=base_psd,
        nominal_rpm=1200.0,
        f_usable_hz=200.0,
    )
    assert res_ood.status in (STATUS_UNKNOWN_FAULT_PATTERN, STATUS_MECHANISM_UNCERTAIN)
    er_ood = res_ood.model_evidence["evidence_reasoning"]
    assert er_ood["gates"]["physics_gate"] == "PASS"
    assert er_ood["gates"]["envelope_ood_gate"] == "ABSTAINED"
    assert er_ood["gates"]["ensemble_gate"] == "ABSTAINED"

    res_no_base = diagnose_spectrum_pair(
        freqs=freqs,
        psd=_synth_psd(freqs, [(f1, 1e-2)]),
        nominal_rpm=1200.0,
        f_usable_hz=200.0,
    )
    assert res_no_base.status == STATUS_OUTSIDE_ENVELOPE
    assert res_no_base.model_evidence["evidence_reasoning"]["gates"]["envelope_ood_gate"] == "PENDING"

    res_rej = diagnose_spectrum_pair(
        freqs=freqs,
        psd=base_psd,
        signal_quality="CONTAMINATED",
        anchor_contaminated=True,
        nominal_rpm=1200.0,
        f_usable_hz=200.0,
    )
    assert res_rej.status == STATUS_MEASUREMENT_REJECTED
    assert res_rej.model_evidence["evidence_reasoning"]["gates"]["physics_gate"] == "LOCKED"


def test_next_inspection_plan_prioritizes_blockers_and_recommendations() -> None:
    """Next-inspection decision engine surfaces deterministic blockers, calibration, FPS, and verification hooks."""
    plan_anchor = build_next_inspection_plan(
        validity_state="REJECTED",
        validity_reasons=["CONTAMINATED_ANCHOR", "EXCESSIVE_CAMERA_SHAKE"],
        calibration_level="PIXEL_ONLY",
        nominal_rpm=2000.0,
        top_anchor_rms_px=0.1225,
    )
    assert plan_anchor[0]["priority"] == "BLOCKER"
    assert plan_anchor[0]["code"] == "RELOCATE_ANCHOR"
    assert "0.122" in plan_anchor[0]["detail"] or "0.123" in plan_anchor[0]["detail"]

    plan_nyq = build_next_inspection_plan(
        validity_state="REJECTED",
        validity_reasons=["FUNDAMENTAL_ABOVE_NYQUIST"],
        nominal_rpm=3000.0,
        f_usable_hz=12.6,
    )
    assert plan_nyq[0]["code"] == "INCREASE_CAMERA_FPS"
    assert "500 FPS" in plan_nyq[0]["title"]
    assert plan_nyq[0]["ui_action"] == "open_settings"

    plan_missing_base = build_next_inspection_plan(
        validity_state="DEGRADED",
        validity_reasons=["PIXEL_ONLY"],
        calibration_level="PIXEL_ONLY",
        machine_type="ROTATING",
        nominal_rpm=1000.0,
        f_usable_hz=210.0,
        layer2_status=STATUS_OUTSIDE_ENVELOPE,
        layer2_reason="No reference healthy baseline spectrum available for delta ranking.",
        has_baseline=False,
    )
    codes = [p["code"] for p in plan_missing_base]
    assert "ESTABLISH_BASELINE" in codes
    assert "CALIBRATE_PLANAR_SCALE" in codes

    plan_structural = build_next_inspection_plan(
        validity_state="VALID",
        validity_reasons=[],
        calibration_level="PLANAR_CALIBRATED",
        machine_type="STRUCTURAL",
    )
    assert plan_structural[0]["code"] == "COMPARE_MODAL_BASELINE"
    assert plan_structural[0]["ui_action"] == "save_baseline"


def test_two_layer_result_round_trips_next_inspection_plan() -> None:
    """TwoLayerDiagnosticResult preserves next_inspection_plan across dict serialization."""
    from phasesight.diagnostics import SpatialPhysicsReport

    orig = TwoLayerDiagnosticResult(
        layer1_physics=SpatialPhysicsReport(status="EVIDENCE_AVAILABLE"),
        layer2_ml={"status": "WITHIN_BASELINE"},
        validity_summary={"validity_state": "VALID"},
        machine_type="ROTATING",
        next_inspection_plan=[
            {
                "priority": "VERIFY",
                "code": "ROUTINE_RESCREEN",
                "title": "Continue Scheduled Optical Screening",
                "detail": "Ok",
                "unlocks": "Audit trail",
                "ui_action": None,
            }
        ],
    )
    restored = TwoLayerDiagnosticResult.from_dict(orig.to_dict())
    assert len(restored.next_inspection_plan) == 1
    assert restored.next_inspection_plan[0]["code"] == "ROUTINE_RESCREEN"
