"""Two-layer diagnostic fusion separating Layer 1 spatial physics from Layer 2 Order ML."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from phasesight.baseline import SpatialBaseline
from phasesight.diagnostics.spatial_rules import (
    SpatialPhysicsReport,
    _coerce_validity,
    _extract_primary_psd,
    _sensor_spec_dict,
    evaluate_spatial_physics,
)
from phasesight.metrology.validity import MeasurementValidity
from phasesight.ml.features import OrderBandSummary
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer1_physics": self.layer1_physics.to_dict(),
            "layer2_ml": dict(self.layer2_ml) if self.layer2_ml is not None else None,
            "validity_summary": dict(self.validity_summary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TwoLayerDiagnosticResult:
        raw_l2 = data.get("layer2_ml")
        return cls(
            layer1_physics=SpatialPhysicsReport.from_dict(data["layer1_physics"]),
            layer2_ml=dict(raw_l2) if isinstance(raw_l2, Mapping) else None,
            validity_summary=dict(data.get("validity_summary", {})),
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
        if x_ax.get("signal_quality") == "VALID" or y_ax.get("signal_quality") == "VALID":
            return "VALID"
        if (
            x_ax.get("signal_quality") == "CONTAMINATED"
            or y_ax.get("signal_quality") == "CONTAMINATED"
        ):
            return "CONTAMINATED"
        return str(x_ax.get("signal_quality") or y_ax.get("signal_quality") or "LOW_SIGNAL")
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
    model_path: Path | str | None = None,
    model_card_path: Path | str | None = None,
) -> TwoLayerDiagnosticResult:
    """Execute Layer 1 Spatial Physics Rules and Layer 2 Metrology-Gated Order ML."""
    layer1 = evaluate_spatial_physics(
        mesh_result,
        spatial_baseline=spatial_baseline,
        nominal_rpm=nominal_rpm,
        sensor_groups=sensor_groups,
        baseline_summary=baseline_summary,
        primary_sensor_id=primary_sensor_id,
    )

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

    ml_res = diagnose_spectrum_pair(
        freqs=freqs,
        psd=psd,
        signal_quality=sig_qual,
        anchor_contaminated=(sig_qual == "CONTAMINATED"),
        nominal_rpm=nominal_rpm,
        f_usable_hz=f_usable,
        baseline_summary=baseline_summary,
        baseline_freqs=baseline_freqs,
        baseline_psd=baseline_psd,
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

    return TwoLayerDiagnosticResult(
        layer1_physics=layer1,
        layer2_ml=ml_dict,
        validity_summary=validity_summary,
    )
