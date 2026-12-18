"""Two-layer diagnostic fusion separating Layer 1 spatial physics from Layer 2 Order ML."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Literal, Mapping

import numpy as np

from phasesight.baseline import SpatialBaseline
from phasesight.diagnostics.next_action import NextInspectionAction, build_next_inspection_plan
from phasesight.diagnostics.spatial_rules import (
    SpatialPhysicsReport,
    _coerce_validity,
    _extract_primary_psd,
    _sensor_spec_dict,
    evaluate_spatial_physics,
)
from phasesight.metrology.validity import MeasurementValidity
from phasesight.ml.features import (
    OrderBandSummary,
    displacement_psd_to_velocity_psd,
    extract_order_band_summary,
)
from phasesight.ml.inference import diagnose_spectrum_pair


PROVENANCE_TAG_LAYER2_ML: str = (
    "Accelerometer-Trained Order Classifier (Domain-Transferred Prior)"
)


@dataclass(frozen=True)
class TwoLayerDiagnosticResult:
    """Cleanly separated Layer 1 spatial physics and Layer 2 gated Order ML verdict."""

    layer1_physics: SpatialPhysicsReport
    layer2_ml: dict[str, Any] | None
    validity_summary: dict[str, Any] = field(default_factory=dict)
    machine_type: Literal["ROTATING", "STRUCTURAL"] = "ROTATING"
    next_inspection_plan: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer1_physics": self.layer1_physics.to_dict(),
            "layer2_ml": dict(self.layer2_ml) if self.layer2_ml is not None else None,
            "validity_summary": dict(self.validity_summary),
            "machine_type": self.machine_type,
            "next_inspection_plan": [dict(item) for item in self.next_inspection_plan],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TwoLayerDiagnosticResult:
        raw_l2 = data.get("layer2_ml")
        l1 = SpatialPhysicsReport.from_dict(data["layer1_physics"])
        m_type = data.get("machine_type", l1.machine_type)
        raw_plan = data.get("next_inspection_plan") or ()
        return cls(
            layer1_physics=l1,
            layer2_ml=dict(raw_l2) if isinstance(raw_l2, Mapping) else None,
            validity_summary=dict(data.get("validity_summary", {})),
            machine_type=m_type if m_type in ("ROTATING", "STRUCTURAL") else "ROTATING",
            next_inspection_plan=[dict(item) for item in raw_plan if isinstance(item, Mapping)],
        )


def _signal_quality_for_sensor(mesh_result: Mapping[str, Any], sensor_id: str) -> str:
    for entry in mesh_result.get("sensors", []) or ():
        spec = _sensor_spec_dict(entry)
        if str(spec.get("sensor_id")) != sensor_id:
            continue
        if str(spec.get("dof_mode", "2D_FULL")) == "REJECTED":
            return "INVALID"
        if bool(entry.get("contaminated_anchor", False)):
            return "CONTAMINATED"
        x_ax = entry.get("x_axis") or {}
        y_ax = entry.get("y_axis") or {}
        xq = str(x_ax.get("signal_quality") or "")
        yq = str(y_ax.get("signal_quality") or "")
        x_rms = float(x_ax.get("rms_displacement_px") or 0.0)
        y_rms = float(y_ax.get("rms_displacement_px") or 0.0)
        dom_q = yq if y_rms > x_rms else (xq or yq)
        if dom_q == "CONTAMINATED":
            return "CONTAMINATED"
        if dom_q == "VALID":
            return "VALID"
        if xq == "VALID" and yq != "CONTAMINATED":
            return "VALID"
        if yq == "VALID" and xq != "CONTAMINATED":
            return "VALID"
        if xq == "CONTAMINATED" or yq == "CONTAMINATED":
            return "CONTAMINATED"
        return dom_q or "LOW_SIGNAL"
    return "INVALID"


def run_two_layer_diagnostics(
    mesh_result: Mapping[str, Any],
    spatial_baseline: SpatialBaseline | None = None,
    nominal_rpm: float | None = None,
    primary_sensor_id: str | None = None,
    baseline_summary: OrderBandSummary | Mapping[str, Any] | None = None,
    *,
    baseline_freqs: np.ndarray | None = None,
    baseline_psd: np.ndarray | None = None,
    sensor_groups: Mapping[str, str] | None = None,
    force_evaluate: bool = False,
    machine_type: Literal["ROTATING", "STRUCTURAL"] | None = None,
    model_path: Path | str | None = None,
    model_card_path: Path | str | None = None,
) -> TwoLayerDiagnosticResult:
    """Execute Layer 1 Spatial Physics Rules and Layer 2 Metrology-Gated Order ML."""
    validity: MeasurementValidity | None = _coerce_validity(mesh_result)
    valid_target_ids = [
        str(_sensor_spec_dict(entry)["sensor_id"])
        for entry in (mesh_result.get("sensors") or ())
        if _sensor_spec_dict(entry).get("role") == "TARGET"
        and _sensor_spec_dict(entry).get("dof_mode") != "REJECTED"
    ]
    psd_info = _extract_primary_psd(mesh_result, valid_target_ids, primary_sensor_id)

    freqs: np.ndarray | None = None
    psd: np.ndarray | None = None
    chosen_sid = primary_sensor_id or (valid_target_ids[0] if valid_target_ids else "")
    sig_qual = "INVALID"
    if psd_info is not None:
        freqs, psd, chosen_sid = psd_info
        sig_qual = _signal_quality_for_sensor(mesh_result, chosen_sid)

    fps_used = float(mesh_result.get("fps_used") or 0.0)
    f_usable = (
        float(validity.frequency_envelope.f_max_hz)
        if validity is not None
        else (0.42 * fps_used if fps_used > 0.0 else None)
    )
    if f_usable is not None and not math.isfinite(f_usable):
        f_usable = None

    eff_machine_hint = machine_type or str(mesh_result.get("machine_type") or "").upper()
    l1_baseline_summary = baseline_summary
    if (
        l1_baseline_summary is None
        and baseline_freqs is not None
        and baseline_psd is not None
        and len(baseline_freqs) >= 4
        and nominal_rpm is not None
        and math.isfinite(float(nominal_rpm))
        and float(nominal_rpm) > 0.0
        and f_usable is not None
        and f_usable > 0.0
        and eff_machine_hint != "STRUCTURAL"
    ):
        f1_hz = float(nominal_rpm) / 60.0
        eff_fmin = min(2.0, 0.5 * f1_hz) if f1_hz < 4.0 else 2.0
        if f_usable > max(eff_fmin, 1.2 * f1_hz):
            try:
                l1_baseline_summary = extract_order_band_summary(
                    np.asarray(baseline_freqs, dtype=np.float64),
                    np.asarray(baseline_psd, dtype=np.float64),
                    nominal_rpm=float(nominal_rpm),
                    f_usable_hz=min(float(f_usable), float(baseline_freqs[-1])),
                    f_min_hz=eff_fmin,
                )
            except ValueError:
                l1_baseline_summary = None

    layer1 = evaluate_spatial_physics(
        mesh_result,
        spatial_baseline=spatial_baseline,
        nominal_rpm=nominal_rpm,
        sensor_groups=sensor_groups,
        baseline_summary=l1_baseline_summary,
        primary_sensor_id=chosen_sid or primary_sensor_id,
        machine_type=machine_type,
    )

    if layer1.machine_type == "STRUCTURAL":
        if validity is not None and validity.validity_state == "REJECTED":
            ml_status = "MEASUREMENT_REJECTED"
            ml_reason = f"Measurement rejected by physical metrology gate: {', '.join(validity.reasons)}."
        else:
            ml_status = "OUTSIDE_ENVELOPE"
            ml_reason = (
                "Machine configured as STRUCTURAL (non-rotating structure); "
                "accelerometer-trained 1X–4X shaft order classifier is disabled."
            )
        ml_dict = {
            "status": ml_status,
            "physical_evidence": {
                "observability_tier": None,
                "axis_used": "none",
                "anchor_status": "CLEAN",
                "nominal_rpm": None,
                "f_usable_hz": f_usable,
            },
            "model_evidence": {
                "model_architecture": "StructuralModalBypass",
                "model_source": "rotating_order_only",
                "candidate_mechanisms": [],
                "abstention_label": ml_status,
                "abstention_reason": ml_reason,
                "inference_ms": 0.0,
                "knn_distance": None,
                "scope_disclosure": "Order-band ML applies strictly to rotating shafts with nominal RPM; non-rotating structures rely on Layer 1 structural modal physics.",
                "evidence_reasoning": {
                    "gates": {
                        "physics_gate": "LOCKED" if ml_status == "MEASUREMENT_REJECTED" else "PASS",
                        "envelope_ood_gate": "LOCKED" if ml_status == "MEASUREMENT_REJECTED" else "BYPASSED",
                        "ensemble_gate": "LOCKED",
                        "tier": None,
                        "knn_distance": None,
                        "knn_threshold": None,
                        "top_prob": None,
                        "margin": None,
                        "min_prob": 0.6,
                        "min_margin": 0.18,
                    },
                    "sensitivity_method": "baseline_zero_perturbation",
                    "delta_rows": [],
                    "why_ranked": ml_reason,
                    "what_challenges": "Non-rotating structural plates are evaluated via Layer 1 natural modes and nodal ODS.",
                },
            },
            "recommended_inspection": (
                layer1.hypotheses[0].required_verification
                if layer1.hypotheses
                else "Inspect Layer 1 structural natural modes, ODS amplitude hotspots, and nodal boundaries."
            ),
            "run_id": None,
            "reference_source": None,
            "reference_id": None,
            "baseline_status": None,
            "forced_evaluation": force_evaluate,
            "baseline_z_scores": None,
            "provenance_tag": PROVENANCE_TAG_LAYER2_ML,
            "primary_sensor_id": chosen_sid or None,
        }
    else:
        ml_psd = (
            displacement_psd_to_velocity_psd(freqs, psd)
            if (freqs is not None and psd is not None)
            else None
        )
        ml_base_psd = (
            displacement_psd_to_velocity_psd(baseline_freqs, baseline_psd)
            if (baseline_freqs is not None and baseline_psd is not None)
            else None
        )
        ml_base_summary = None if ml_base_psd is not None else baseline_summary
        within_spectral_envelope = True
        if (
            ml_psd is not None
            and ml_base_psd is not None
            and freqs is not None
            and baseline_freqs is not None
        ):
            f_cur = np.asarray(freqs, dtype=np.float64)
            p_cur = np.asarray(ml_psd, dtype=np.float64)
            f_bas = np.asarray(baseline_freqs, dtype=np.float64)
            p_bas = np.asarray(ml_base_psd, dtype=np.float64)
            f_lo = 0.5
            f_hi = float(f_usable) if (f_usable is not None and f_usable > f_lo) else float(np.max(f_cur))
            band = (
                (f_cur >= f_lo)
                & (f_cur <= f_hi)
                & np.isfinite(p_cur)
                & (p_cur >= 0.0)
            )
            if (
                np.any(band)
                and f_bas.size >= 2
                and np.all(np.isfinite(f_bas))
                and np.all(np.isfinite(p_bas))
            ):
                p_bas_interp = np.interp(f_cur[band], f_bas, np.maximum(p_bas, 0.0))
                p_cur_band = np.maximum(p_cur[band], 0.0)
                e_cur = float(np.sum(p_cur_band))
                e_bas = float(np.sum(p_bas_interp))
                if e_bas > 1e-24 and e_cur > 0.0:
                    total_shift_db = 10.0 * math.log10(e_cur / e_bas)
                    if total_shift_db >= 3.5:
                        within_spectral_envelope = False
                f_mid = 0.5 * (f_lo + f_hi)
                hi_mask = f_cur[band] >= f_mid
                if np.any(hi_mask):
                    hi_cur = float(np.sum(p_cur_band[hi_mask]))
                    hi_bas = float(np.sum(p_bas_interp[hi_mask]))
                    if hi_bas > 1e-24 and hi_cur > 0.0 and (10.0 * math.log10(hi_cur / hi_bas)) >= 3.5:
                        within_spectral_envelope = False
        ml_base_status = (
            "normal"
            if (
                spatial_baseline is not None
                and layer1.status == "HEALTHY_CONSISTENT"
                and within_spectral_envelope
                and not force_evaluate
            )
            else None
        )
        ml_res = diagnose_spectrum_pair(
            freqs=freqs,
            psd=ml_psd,
            signal_quality=sig_qual,
            anchor_contaminated=(sig_qual == "CONTAMINATED"),
            nominal_rpm=nominal_rpm,
            f_usable_hz=f_usable,
            baseline_summary=ml_base_summary,
            baseline_freqs=baseline_freqs,
            baseline_psd=ml_base_psd,
            baseline_status=ml_base_status,
            force_evaluate=force_evaluate,
            model_path=model_path,
            model_card_path=model_card_path,
            validity=validity,
        )
        ml_dict = ml_res.to_dict()
        ml_dict["provenance_tag"] = PROVENANCE_TAG_LAYER2_ML
        ml_dict["primary_sensor_id"] = chosen_sid or None

    validity_summary: dict[str, Any] = (
        validity.to_dict()
        if validity is not None
        else {
            "validity_state": "DEGRADED",
            "calibration_state": "PIXEL_ONLY",
            "uncertainty_state": "MODEL_ESTIMATED_UNVALIDATED",
            "permitted_analyses": [],
            "reasons": ["MeasurementValidity not supplied."],
        }
    )

    ego = mesh_result.get("ego_motion") if isinstance(mesh_result.get("ego_motion"), Mapping) else {}
    anchor_rms = ego.get("anchor_rms_px") if isinstance(ego, Mapping) else None
    top_anchor_rms_px = float(anchor_rms) if isinstance(anchor_rms, (int, float)) and math.isfinite(float(anchor_rms)) else None
    cal_level = (
        str(validity.calibration_state)
        if validity is not None
        else str(validity_summary.get("calibration_state") or "PIXEL_ONLY")
    )
    ml_phys = (ml_dict or {}).get("physical_evidence") or {}
    ml_mod = (ml_dict or {}).get("model_evidence") or {}
    cands = ml_mod.get("candidate_mechanisms") or []
    has_ref = bool(
        spatial_baseline is not None
        or baseline_summary is not None
        or (baseline_freqs is not None and baseline_psd is not None)
    )
    next_plan = build_next_inspection_plan(
        validity_state=str(validity_summary.get("validity_state") or "DEGRADED"),
        validity_reasons=[str(r) for r in (validity_summary.get("reasons") or ())],
        calibration_level=cal_level,
        machine_type=layer1.machine_type,
        nominal_rpm=nominal_rpm,
        f_usable_hz=f_usable,
        layer2_status=str((ml_dict or {}).get("status") or ""),
        layer2_reason=str(ml_mod.get("abstention_reason") or ""),
        observability_tier=ml_phys.get("observability_tier"),
        has_baseline=has_ref,
        top_candidate=str(cands[0]["mechanism"]) if cands else None,
        top_anchor_rms_px=top_anchor_rms_px,
    )

    return TwoLayerDiagnosticResult(
        layer1_physics=layer1,
        layer2_ml=ml_dict,
        validity_summary=validity_summary,
        machine_type=layer1.machine_type,
        next_inspection_plan=next_plan,
    )
