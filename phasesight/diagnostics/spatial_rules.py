"""Layer 1 spatial physics evidence and fault-hypothesis generation for PhaseSight V2."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from scipy import signal

from phasesight.baseline import (
    SpatialBaseline,
    SpatialBaselineComparison,
    compare_ods_to_spatial_baseline,
)
from phasesight.metrology.uncertainty import propagate_amplitude_ratio_uncertainty
from phasesight.metrology.validity import (
    CROSS_PHASE,
    ODS,
    MeasurementValidity,
    UncertaintyBudget,
)
from phasesight.ml.features import (
    TIER_3X,
    TIER_4X,
    OrderBandSummary,
    compute_noise_clamped_delta_db,
    extract_order_band_summary,
    extract_standalone_order_features,
    tier_for_frequency_budget,
)
from phasesight.modal.csd import CrossSpectralResult
from phasesight.modal.ods import extract_ods
from phasesight.virtual_sensors.models import OdsResult


ConfidenceTier = Literal["LOW", "MODERATE", "HIGH"]
PhysicsReportStatus = Literal[
    "EVIDENCE_AVAILABLE",
    "HEALTHY_CONSISTENT",
    "INSUFFICIENT_MEASUREMENT_VALIDITY",
    "SINGLE_CHANNEL_LIMITED",
]

_FOOT_KEYWORDS = ("foot", "baseplate", "base", "foundation", "mount", "pedestal", "grout")
_HOUSING_KEYWORDS = ("bearing", "housing", "rotor", "motor", "pump", "de", "nde", "shaft", "casing")


@dataclass(frozen=True)
class PhysicalEvidenceItem:
    """Single interpretable physical indicator with propagated uncertainty and hypothesis links."""

    indicator_name: str
    value: float | None
    uncertainty: float | None
    unit: str
    interpretation: str
    supports: list[str] = field(default_factory=list)
    contradicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "indicator_name": self.indicator_name,
            "value": float(self.value) if self.value is not None else None,
            "uncertainty": float(self.uncertainty) if self.uncertainty is not None else None,
            "unit": self.unit,
            "interpretation": self.interpretation,
            "supports": list(self.supports),
            "contradicts": list(self.contradicts),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhysicalEvidenceItem:
        return cls(
            indicator_name=str(data["indicator_name"]),
            value=float(data["value"]) if data.get("value") is not None else None,
            uncertainty=float(data["uncertainty"]) if data.get("uncertainty") is not None else None,
            unit=str(data["unit"]),
            interpretation=str(data["interpretation"]),
            supports=[str(s) for s in data.get("supports", [])],
            contradicts=[str(c) for c in data.get("contradicts", [])],
        )


@dataclass(frozen=True)
class FaultHypothesis:
    """Transparent physical hypothesis supported and contradicted by optical indicators."""

    hypothesis_id: str
    label: str
    confidence_tier: ConfidenceTier
    supporting_evidence: list[str]
    contradicting_evidence: list[str]
    required_verification: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "label": self.label,
            "confidence_tier": self.confidence_tier,
            "supporting_evidence": list(self.supporting_evidence),
            "contradicting_evidence": list(self.contradicting_evidence),
            "required_verification": self.required_verification,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FaultHypothesis:
        return cls(
            hypothesis_id=str(data["hypothesis_id"]),
            label=str(data["label"]),
            confidence_tier=data["confidence_tier"],  # type: ignore[arg-type]
            supporting_evidence=[str(s) for s in data.get("supporting_evidence", [])],
            contradicting_evidence=[str(c) for c in data.get("contradicting_evidence", [])],
            required_verification=str(data["required_verification"]),
        )


@dataclass(frozen=True)
class SpatialPhysicsReport:
    """Complete Layer 1 measured spatial-physics report without ungrounded absolute phase diagnoses."""

    status: PhysicsReportStatus
    indicators: list[PhysicalEvidenceItem] = field(default_factory=list)
    hypotheses: list[FaultHypothesis] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "indicators": [item.to_dict() for item in self.indicators],
            "hypotheses": [hyp.to_dict() for hyp in self.hypotheses],
            "caveats": list(self.caveats),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpatialPhysicsReport:
        return cls(
            status=data["status"],  # type: ignore[arg-type]
            indicators=[PhysicalEvidenceItem.from_dict(i) for i in data.get("indicators", [])],
            hypotheses=[FaultHypothesis.from_dict(h) for h in data.get("hypotheses", [])],
            caveats=[str(c) for c in data.get("caveats", [])],
        )


def _wrap_180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _coerce_validity(mesh_result: Mapping[str, Any]) -> MeasurementValidity | None:
    raw = mesh_result.get("measurement_validity") or mesh_result.get("validity")
    if raw is None:
        return None
    if isinstance(raw, MeasurementValidity):
        return raw
    return MeasurementValidity.from_dict(raw)


def _coerce_ods_list(mesh_result: Mapping[str, Any]) -> list[OdsResult]:
    out: list[OdsResult] = []
    for item in mesh_result.get("ods_results", []) or ():
        if isinstance(item, OdsResult):
            out.append(item)
        elif isinstance(item, Mapping):
            out.append(OdsResult.from_dict(item))
    return out


def _coerce_budgets(mesh_result: Mapping[str, Any]) -> dict[str, UncertaintyBudget]:
    raw = mesh_result.get("uncertainty_budgets") or {}
    out: dict[str, UncertaintyBudget] = {}
    for sid, val in raw.items():
        if isinstance(val, UncertaintyBudget):
            out[str(sid)] = val
        elif isinstance(val, Mapping):
            out[str(sid)] = UncertaintyBudget.from_dict(val)
    return out


def _sensor_spec_dict(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    return entry["spec"] if "spec" in entry and isinstance(entry["spec"], Mapping) else entry


def _classify_sensor_group(
    sensor_id: str,
    label: str,
    sensor_groups: Mapping[str, str] | None,
) -> str | None:
    if sensor_groups and sensor_id in sensor_groups:
        g = str(sensor_groups[sensor_id]).strip().lower()
        if any(k in g for k in _FOOT_KEYWORDS):
            return "foot_baseplate"
        if any(k in g for k in _HOUSING_KEYWORDS):
            return "housing"
        return g
    combined = f"{sensor_id} {label}".lower()
    if any(k in combined for k in _FOOT_KEYWORDS):
        return "foot_baseplate"
    if any(k in combined for k in _HOUSING_KEYWORDS):
        return "housing"
    return None


def _extract_primary_psd(
    mesh_result: Mapping[str, Any],
    target_ids: Sequence[str],
    primary_sensor_id: str | None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Resolve (freqs_hz, psd, chosen_sensor_id) from CSD or target time series."""
    csd = mesh_result.get("csd")
    if isinstance(csd, CrossSpectralResult) and len(csd.freqs_hz) >= 4:
        cand_ids = [sid for sid in target_ids if sid in csd.sensor_ids]
        if primary_sensor_id and primary_sensor_id in csd.sensor_ids:
            chosen = primary_sensor_id
        elif cand_ids:
            # Pick highest-variance valid channel in CSD
            best_sid = cand_ids[0]
            best_pow = -1.0
            for sid in cand_ids:
                idx = csd.sensor_ids.index(sid)
                if idx < len(csd.channel_valid) and not csd.channel_valid[idx]:
                    continue
                p_tot = float(np.sum(csd.psd_matrix[:, idx]))
                if p_tot > best_pow:
                    best_pow = p_tot
                    best_sid = sid
            chosen = best_sid
        else:
            chosen = csd.sensor_ids[0]
        c_idx = csd.sensor_ids.index(chosen)
        return (
            np.asarray(csd.freqs_hz, dtype=np.float64),
            np.asarray(csd.psd_matrix[:, c_idx], dtype=np.float64),
            chosen,
        )

    # Fallback: compute Welch PSD from compensated displacement arrays if present
    fps = float(mesh_result.get("fps_used") or 0.0)
    disp_arr = mesh_result.get("disp_mm")
    if disp_arr is None:
        disp_arr = mesh_result.get("ego_compensated_px")
    all_target_ids = list(mesh_result.get("target_sensor_ids") or target_ids)
    if disp_arr is not None and fps > 0.0 and all_target_ids:
        arr = np.asarray(disp_arr, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[0] >= 1 and arr.shape[1] >= 32:
            chosen = primary_sensor_id if primary_sensor_id in all_target_ids else (target_ids[0] if target_ids else all_target_ids[0])
            ti = all_target_ids.index(chosen)
            trace_2d = arr[ti]
            valid_rows = np.all(np.isfinite(trace_2d), axis=1)
            if int(np.sum(valid_rows)) >= 16:
                valid_idx = np.flatnonzero(valid_rows)
                ux = np.interp(np.arange(len(trace_2d)), valid_idx, trace_2d[valid_idx, 0])
                uy = np.interp(np.arange(len(trace_2d)), valid_idx, trace_2d[valid_idx, 1])
                sig = ux if float(np.var(ux)) >= float(np.var(uy)) else uy
                nperseg = int(min(256, max(32, len(sig) // 3)))
                freqs, psd = signal.welch(
                    signal.detrend(sig, type="linear"),
                    fs=fps,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=nperseg // 2,
                    detrend="constant",
                    average="mean",
                )
                return np.asarray(freqs, dtype=np.float64), np.asarray(psd, dtype=np.float64), chosen

    spectra = mesh_result.get("spectra")
    if isinstance(spectra, Mapping) and spectra.get("frequencies_hz") and spectra.get("psd"):
        chosen = primary_sensor_id or (target_ids[0] if target_ids else "primary")
        return (
            np.asarray(spectra["frequencies_hz"], dtype=np.float64),
            np.asarray(spectra["psd"], dtype=np.float64),
            chosen,
        )

    return None


def evaluate_spatial_physics(
    mesh_result: Mapping[str, Any],
    spatial_baseline: SpatialBaseline | None = None,
    nominal_rpm: float | None = None,
    sensor_groups: Mapping[str, str] | None = None,
    *,
    baseline_summary: OrderBandSummary | Mapping[str, Any] | None = None,
    primary_sensor_id: str | None = None,
) -> SpatialPhysicsReport:
    """Compute Layer 1 optical physical indicators and conservative evidence-backed hypotheses."""
    validity = _coerce_validity(mesh_result)
    caveats: list[str] = [
        "Layer 1 uses relative optical indicators and cross-sensor deflection patterns; it never diagnoses faults from unreferenced raw absolute phase alone."
    ]

    if validity is not None:
        if validity.validity_state == "REJECTED":
            reasons_txt = "; ".join(validity.reasons) if validity.reasons else "REJECTED by metrology gate"
            return SpatialPhysicsReport(
                status="INSUFFICIENT_MEASUREMENT_VALIDITY",
                indicators=[],
                hypotheses=[],
                caveats=caveats + [f"Measurement rejected by metrology pre-gate: {reasons_txt}."],
            )
        if validity.calibration_state == "CALIBRATED_SCALAR_LEGACY":
            caveats.append("UNQUANTIFIED_PERSPECTIVE: scalar mm/px calibration omits plane tilt variation.")
        elif validity.calibration_state == "PIXEL_ONLY":
            caveats.append("PIXEL_ONLY calibration: amplitudes remain in pixels without physical mm/s scale.")
        if validity.uncertainty_state != "EMPIRICALLY_VALIDATED":
            caveats.append(
                f"Uncertainty bounds carry status {validity.uncertainty_state} pending >=30 empirical coverage trials."
            )
        if validity.reasons:
            caveats.append(f"Metrology notices: {', '.join(validity.reasons)}.")

    sensor_entries = mesh_result.get("sensors") or []
    valid_targets: list[Mapping[str, Any]] = []
    valid_target_ids: list[str] = []
    all_target_ids: list[str] = []
    for entry in sensor_entries:
        spec = _sensor_spec_dict(entry)
        if spec.get("role") != "TARGET":
            continue
        sid = str(spec["sensor_id"])
        all_target_ids.append(sid)
        dof = str(spec.get("dof_mode", "2D_FULL"))
        v_frac = float(entry.get("valid_frame_fraction", 1.0))
        if dof != "REJECTED" and v_frac >= 0.5:
            valid_targets.append(entry)
            valid_target_ids.append(sid)

    if not valid_targets:
        return SpatialPhysicsReport(
            status="INSUFFICIENT_MEASUREMENT_VALIDITY",
            indicators=[],
            hypotheses=[],
            caveats=caveats + ["Zero valid target virtual sensors survived quality/texture gates."],
        )

    indicators: list[PhysicalEvidenceItem] = []
    budgets = _coerce_budgets(mesh_result)
    fps_used = float(mesh_result.get("fps_used") or 0.0)
    f_usable_hz = (
        float(validity.frequency_envelope.f_max_hz)
        if validity is not None
        else (0.42 * fps_used if fps_used > 0.0 else 0.0)
    )

    # Track condition signals for hypothesis synthesis
    delta_1x_db: float | None = None
    delta_2x_db: float | None = None
    delta_3x_db: float | None = None
    delta_half_db: float | None = None
    prom_1x_db: float | None = None
    prom_2x_db: float | None = None
    ratio_2x_1x_db: float | None = None

    psd_info = _extract_primary_psd(mesh_result, valid_target_ids, primary_sensor_id)
    order_sum: OrderBandSummary | None = None
    if (
        psd_info is not None
        and nominal_rpm is not None
        and math.isfinite(float(nominal_rpm))
        and float(nominal_rpm) > 0.0
        and f_usable_hz > 0.0
    ):
        freqs, psd, chosen_sid = psd_info
        f1_hz = float(nominal_rpm) / 60.0
        eff_fmin = min(2.0, 0.5 * f1_hz) if f1_hz < 4.0 else 2.0
        if f_usable_hz > max(eff_fmin, 1.2 * f1_hz) and len(freqs) >= 4:
            try:
                order_sum = extract_order_band_summary(
                    freqs,
                    psd,
                    nominal_rpm=float(nominal_rpm),
                    f_usable_hz=min(f_usable_hz, float(freqs[-1])),
                    f_min_hz=eff_fmin,
                )
            except ValueError:
                order_sum = None

    if order_sum is not None:
        prom_1x_db = float(order_sum.prominence_1x_db)
        prom_2x_db = order_sum.prominence_2x_db
        tier = tier_for_frequency_budget(nominal_rpm, order_sum.f_usable_hz) or "TIER_2X"
        standalone = extract_standalone_order_features(order_sum, tier)
        ratio_2x_1x_db = standalone.get("ratio_2x_1x_db")

        base_sum: OrderBandSummary | None = None
        if isinstance(baseline_summary, OrderBandSummary):
            base_sum = baseline_summary
        elif isinstance(baseline_summary, Mapping):
            from phasesight.ml.features import order_band_summary_from_dict

            base_sum = order_band_summary_from_dict(baseline_summary)

        if base_sum is not None:
            def _delta(lbl: str) -> float:
                return compute_noise_clamped_delta_db(
                    order_sum.band_energies.get(lbl, 0.0),
                    base_sum.band_energies.get(lbl, 0.0),
                    order_sum.band_bin_counts.get(lbl, 0),
                    order_sum.df_hz,
                    base_sum.noise_floor_psd,
                    bin_count_base=base_sum.band_bin_counts.get(lbl),
                    df_hz_base=base_sum.df_hz,
                )

            delta_1x_db = _delta("1x")
            delta_2x_db = _delta("2x")
            if tier in (TIER_3X, TIER_4X) and "3x" in order_sum.band_energies:
                delta_3x_db = _delta("3x")
            e_h_now = order_sum.band_energies.get("0.5x", 0.0) + order_sum.band_energies.get("1.5x", 0.0)
            e_h_base = base_sum.band_energies.get("0.5x", 0.0) + base_sum.band_energies.get("1.5x", 0.0)
            m_h_now = order_sum.band_bin_counts.get("0.5x", 0) + order_sum.band_bin_counts.get("1.5x", 0)
            m_h_base = base_sum.band_bin_counts.get("0.5x", 0) + base_sum.band_bin_counts.get("1.5x", 0)
            delta_half_db = compute_noise_clamped_delta_db(
                e_h_now,
                e_h_base,
                m_h_now,
                order_sum.df_hz,
                base_sum.noise_floor_psd,
                bin_count_base=m_h_base if m_h_base > 0 else m_h_now,
                df_hz_base=base_sum.df_hz,
            )

            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="order_1x_delta_db",
                    value=delta_1x_db,
                    uncertainty=None,
                    unit="dB",
                    interpretation=f"Baseline-relative 1X synchronous order shift ({delta_1x_db:+.2f} dB).",
                    supports=["mass_unbalance"] if delta_1x_db >= 4.0 else [],
                    contradicts=["mass_unbalance"] if delta_1x_db < 1.5 else [],
                )
            )
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="order_2x_delta_db",
                    value=delta_2x_db,
                    uncertainty=None,
                    unit="dB",
                    interpretation=f"Baseline-relative 2X harmonic order shift ({delta_2x_db:+.2f} dB).",
                    supports=["shaft_misalignment"] if delta_2x_db >= 4.0 else [],
                    contradicts=["shaft_misalignment"] if delta_2x_db < 1.5 else [],
                )
            )
            if delta_3x_db is not None:
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="order_3x_delta_db",
                        value=delta_3x_db,
                        uncertainty=None,
                        unit="dB",
                        interpretation=f"Baseline-relative 3X harmonic shift ({delta_3x_db:+.2f} dB).",
                        supports=["structural_looseness"] if delta_3x_db >= 4.0 else [],
                        contradicts=[],
                    )
                )
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="order_half_x_delta_db",
                    value=delta_half_db,
                    uncertainty=None,
                    unit="dB",
                    interpretation=f"Baseline-relative half-order (0.5X+1.5X) shift ({delta_half_db:+.2f} dB).",
                    supports=["structural_looseness"] if delta_half_db >= 4.0 else [],
                    contradicts=[],
                )
            )
        else:
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="order_1x_prominence_db",
                    value=prom_1x_db,
                    uncertainty=None,
                    unit="dB",
                    interpretation=f"1X peak prominence over local noise floor ({prom_1x_db:.1f} dB at {order_sum.f1_refined_hz:.2f} Hz).",
                    supports=["mass_unbalance"] if (prom_1x_db >= 12.0 and (ratio_2x_1x_db or -60.0) < -6.0) else [],
                    contradicts=[],
                )
            )
            if prom_2x_db is not None:
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="order_2x_prominence_db",
                        value=float(prom_2x_db),
                        uncertainty=None,
                        unit="dB",
                        interpretation=f"2X harmonic prominence ({float(prom_2x_db):.1f} dB, 2X/1X={float(ratio_2x_1x_db or 0.0):+.1f} dB).",
                        supports=["shaft_misalignment"] if (prom_2x_db >= 10.0 and (ratio_2x_1x_db or -60.0) >= -3.0) else [],
                        contradicts=[],
                    )
                )

    # Resolve ODS results (use precomputed and optionally extract 1X/2X from CSD if available)
    ods_list = _coerce_ods_list(mesh_result)
    csd_obj = mesh_result.get("csd")
    if (
        isinstance(csd_obj, CrossSpectralResult)
        and nominal_rpm is not None
        and nominal_rpm > 0.0
    ):
        f1_hz = float(nominal_rpm) / 60.0
        for mult in (1.0, 2.0):
            fq = mult * f1_hz
            if f_usable_hz >= fq > 0.0 and not any(abs(o.frequency_hz - fq) <= max(csd_obj.df_hz * 1.5, 1.0) for o in ods_list):
                try:
                    ods_list.append(extract_ods(csd_obj, fq, validity=validity, order_multiple=mult))
                except ValueError:
                    pass

    cross_phase_allowed = validity is None or CROSS_PHASE in validity.permitted_analyses
    ods_allowed = validity is None or ODS in validity.permitted_analyses

    # Find best representative ODS (preferring 1X or highest valid count)
    valid_ods_list = [o for o in ods_list if sum(1 for v in o.valid_mask if v) >= 2]
    primary_ods: OdsResult | None = None
    ods_1x: OdsResult | None = None
    ods_2x: OdsResult | None = None
    if ods_list:
        if nominal_rpm is not None and nominal_rpm > 0.0:
            f1_hz = float(nominal_rpm) / 60.0
            c1 = min(ods_list, key=lambda o: abs(o.frequency_hz - f1_hz))
            if abs(c1.frequency_hz - f1_hz) <= 2.5:
                ods_1x = c1
            c2 = min(ods_list, key=lambda o: abs(o.frequency_hz - 2.0 * f1_hz))
            if abs(c2.frequency_hz - 2.0 * f1_hz) <= 2.5 and c2 is not ods_1x:
                ods_2x = c2
        primary_ods = ods_1x or (valid_ods_list[0] if valid_ods_list else ods_list[0])

    # SpatialBaseline comparisons (MAC, amplitude ratio, baseline-relative cross-bearing phase shift)
    cmp_1x: SpatialBaselineComparison | None = None
    cmp_2x: SpatialBaselineComparison | None = None
    mac_1x: float | None = None
    amp_ratio_1x: float | None = None
    max_phase_shift_deg: float | None = None

    if spatial_baseline is not None and primary_ods is not None and ods_allowed:
        try:
            cmp_1x = compare_ods_to_spatial_baseline(primary_ods, spatial_baseline)
            mac_1x = cmp_1x.mac
            amp_ratio_1x = cmp_1x.amplitude_ratio
            ind_name_mac = "ods_mac_1x" if (ods_1x is not None and primary_ods is ods_1x) else "ods_mac"
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name=ind_name_mac,
                    value=mac_1x,
                    uncertainty=None,
                    unit="MAC [0-1]",
                    interpretation=(
                        f"Modal Assurance Criterion vs healthy baseline ({mac_1x:.3f}, status={cmp_1x.status})."
                        if mac_1x is not None
                        else f"MAC unavailable ({cmp_1x.status})."
                    ),
                    supports=(
                        ["mass_unbalance"]
                        if (mac_1x is not None and mac_1x >= 0.90)
                        else (["structural_looseness"] if (mac_1x is not None and mac_1x < spatial_baseline.mac_alert_threshold) else [])
                    ),
                    contradicts=(
                        ["structural_looseness"]
                        if (mac_1x is not None and mac_1x >= 0.92)
                        else (["mass_unbalance"] if (mac_1x is not None and mac_1x < spatial_baseline.mac_alert_threshold) else [])
                    ),
                )
            )
            if amp_ratio_1x is not None:
                # Propagate independent tracking noise into baseline ratio (shared scale cancels)
                u_ind_cur = 0.0
                if budgets and cmp_1x.valid_sensor_ids:
                    u_ind_cur = float(
                        np.mean([budgets[s].u_tracking_px for s in cmp_1x.valid_sensor_ids if s in budgets])
                    ) if any(s in budgets for s in cmp_1x.valid_sensor_ids) else 0.0
                v_amps = [
                    primary_ods.amplitudes[primary_ods.sensor_ids.index(s)]
                    for s in cmp_1x.valid_sensor_ids
                    if s in primary_ods.sensor_ids
                ]
                norm_cur = float(np.linalg.norm(v_amps)) if v_amps else 1.0
                norm_base = norm_cur / max(amp_ratio_1x, 1e-12)
                ratio_unc = propagate_amplitude_ratio_uncertainty(
                    norm_cur,
                    max(norm_base, 1e-9),
                    u_ind_cur,
                    u_ind_cur,
                    u_shared_rel=0.0,
                )
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="amplitude_ratio_vs_baseline",
                        value=amp_ratio_1x,
                        uncertainty=ratio_unc.u_ratio,
                        unit="ratio",
                        interpretation=f"Spatial ODS L2 amplitude ratio vs baseline ({amp_ratio_1x:.2f}x).",
                        supports=["mass_unbalance"] if (amp_ratio_1x >= 1.4 and (mac_1x or 0.0) >= 0.90) else [],
                        contradicts=[],
                    )
                )

            non_ref_shifts = [
                (sid, abs(sh), sh)
                for sid, sh in cmp_1x.phase_shifts_deg.items()
                if sh is not None and sid != primary_ods.reference_sensor_id
            ]
            if non_ref_shifts:
                max_sid, max_abs, signed_shift = max(non_ref_shifts, key=lambda x: x[1])
                max_phase_shift_deg = max_abs
                unc_deg = None
                if max_sid in primary_ods.sensor_ids:
                    u_i = primary_ods.phase_unc_deg[primary_ods.sensor_ids.index(max_sid)]
                    if u_i is not None:
                        unc_deg = float(math.sqrt(2.0) * u_i)
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="baseline_relative_cross_bearing_phase_shift",
                        value=signed_shift,
                        uncertainty=unc_deg,
                        unit="deg",
                        interpretation=(
                            f"Max baseline-relative cross-sensor phase shift delta(delta_phi) at {max_sid}: {signed_shift:+.1f} deg."
                        ),
                        supports=(
                            ["shaft_misalignment", "structural_looseness"]
                            if max_abs >= 35.0
                            else (["mass_unbalance"] if max_abs <= 25.0 else [])
                        ),
                        contradicts=["shaft_misalignment"] if max_abs <= 15.0 else [],
                    )
                )
        except (KeyError, ValueError):
            cmp_1x = None

    if spatial_baseline is not None and ods_2x is not None and ods_allowed:
        try:
            cmp_2x = compare_ods_to_spatial_baseline(ods_2x, spatial_baseline)
            if cmp_2x.mac is not None:
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="ods_mac_2x",
                        value=cmp_2x.mac,
                        uncertainty=None,
                        unit="MAC [0-1]",
                        interpretation=f"2X ODS Modal Assurance Criterion vs baseline ({cmp_2x.mac:.3f}).",
                        supports=["shaft_misalignment"] if (cmp_2x.amplitude_ratio or 1.0) >= 1.4 else [],
                        contradicts=[],
                    )
                )
        except (KeyError, ValueError):
            cmp_2x = None

    # Structural Foot / Baseplate Amplitude Gradient & Phase Discontinuity
    housing_ids: list[str] = []
    foot_ids: list[str] = []
    for entry in valid_targets:
        spec = _sensor_spec_dict(entry)
        sid = str(spec["sensor_id"])
        lbl = str(spec.get("label", sid))
        grp = _classify_sensor_group(sid, lbl, sensor_groups)
        if grp == "housing":
            housing_ids.append(sid)
        elif grp == "foot_baseplate":
            foot_ids.append(sid)

    joint_amp_ratio: float | None = None
    joint_phase_jump_deg: float | None = None
    if housing_ids and foot_ids and primary_ods is not None:
        h_valid = [sid for sid in housing_ids if sid in primary_ods.sensor_ids]
        f_valid = [sid for sid in foot_ids if sid in primary_ods.sensor_ids]
        if h_valid and f_valid:
            # Evaluate worst-case amplitude gradient and phase discontinuity across housing-vs-foot pairs
            best_ratio_pair: tuple[str, str, float, float, float] | None = None
            best_phase_pair: tuple[str, str, float, float | None] | None = None
            for h_sid in h_valid:
                idx_h = primary_ods.sensor_ids.index(h_sid)
                amp_h = primary_ods.amplitudes[idx_h]
                for f_sid in f_valid:
                    idx_f = primary_ods.sensor_ids.index(f_sid)
                    amp_f = primary_ods.amplitudes[idx_f]
                    if amp_f > 1e-12:
                        r_val = float(amp_h / amp_f)
                        if best_ratio_pair is None or r_val > best_ratio_pair[4]:
                            best_ratio_pair = (h_sid, f_sid, amp_h, amp_f, r_val)
                    if (
                        cross_phase_allowed
                        and primary_ods.valid_mask[idx_h]
                        and primary_ods.valid_mask[idx_f]
                    ):
                        jump = abs(_wrap_180(primary_ods.phases_deg[idx_h] - primary_ods.phases_deg[idx_f]))
                        uh_deg = primary_ods.phase_unc_deg[idx_h]
                        uf_deg = primary_ods.phase_unc_deg[idx_f]
                        j_unc = (
                            float(math.hypot(uh_deg, uf_deg))
                            if (uh_deg is not None and uf_deg is not None)
                            else None
                        )
                        if best_phase_pair is None or jump > best_phase_pair[2]:
                            best_phase_pair = (h_sid, f_sid, jump, j_unc)

            if best_ratio_pair is not None:
                h_sid, f_sid, amp_h, amp_f, joint_amp_ratio = best_ratio_pair
                u_h = budgets[h_sid].u_tracking_px if h_sid in budgets else 0.005
                u_f = budgets[f_sid].u_tracking_px if f_sid in budgets else 0.005
                u_shared = budgets[h_sid].u_calibration_rel if h_sid in budgets else 0.0
                r_unc = propagate_amplitude_ratio_uncertainty(amp_h, amp_f, u_h, u_f, u_shared)
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="structural_foot_baseplate_amp_ratio",
                        value=joint_amp_ratio,
                        uncertainty=r_unc.u_ratio,
                        unit="ratio",
                        interpretation=(
                            f"Amplitude gradient across structural joint ({h_sid}/{f_sid} = {joint_amp_ratio:.2f}x; "
                            "shared calibration scale cancels in ratio)."
                        ),
                        supports=["structural_looseness"] if joint_amp_ratio >= 2.5 else [],
                        contradicts=["structural_looseness"] if joint_amp_ratio < 1.8 else [],
                    )
                )

            if best_phase_pair is not None:
                ph_h, ph_f, joint_phase_jump_deg, joint_phi_unc = best_phase_pair
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="structural_foot_baseplate_phase_jump_deg",
                        value=joint_phase_jump_deg,
                        uncertainty=joint_phi_unc,
                        unit="deg",
                        interpretation=(
                            f"Cross-joint ODS phase discontinuity |phi({ph_h}) - phi({ph_f})| = {joint_phase_jump_deg:.1f} deg."
                        ),
                        supports=["structural_looseness"] if joint_phase_jump_deg >= 45.0 else [],
                        contradicts=(
                            ["structural_looseness"]
                            if (joint_phase_jump_deg < 20.0 and (joint_amp_ratio or 0.0) < 2.5)
                            else []
                        ),
                    )
                )

    # Determine spatial sufficiency
    has_spatial_ods = bool(valid_ods_list) and ods_allowed and len(valid_target_ids) >= 2
    if not has_spatial_ods:
        caveats.append(
            "Single-channel or phase-limited regime: spatial ODS mode shape and cross-joint phase discontinuity unavailable."
        )

    # Synthesize evidence-backed physical hypotheses (never using raw absolute phase alone)
    hypotheses: list[FaultHypothesis] = []

    # 1. Structural / Mounting Looseness hypothesis
    loose_supp: list[str] = []
    loose_contra: list[str] = []
    if joint_amp_ratio is not None:
        if joint_amp_ratio >= 2.5:
            loose_supp.append(f"Foot/baseplate amplitude ratio {joint_amp_ratio:.2f}x >= 2.5x across mounting joint")
        else:
            loose_contra.append(f"Foot/baseplate amplitude ratio remains moderate ({joint_amp_ratio:.2f}x < 2.5x)")
    if joint_phase_jump_deg is not None:
        if joint_phase_jump_deg >= 45.0:
            loose_supp.append(f"Joint phase discontinuity {joint_phase_jump_deg:.1f} deg >= 45 deg")
        elif joint_amp_ratio is None or joint_amp_ratio < 2.5:
            loose_contra.append(f"Joint phase remains coherent/in-phase ({joint_phase_jump_deg:.1f} deg < 45 deg)")
    if mac_1x is not None and spatial_baseline is not None:
        if mac_1x < spatial_baseline.mac_alert_threshold:
            loose_supp.append(f"Spatial ODS shape deformed (MAC={mac_1x:.3f} < {spatial_baseline.mac_alert_threshold:.2f})")
        elif mac_1x >= 0.92:
            loose_contra.append(f"Spatial ODS shape closely matches healthy baseline (MAC={mac_1x:.3f})")
    if delta_half_db is not None and delta_half_db >= 4.0:
        loose_supp.append(f"Half-order (0.5X+1.5X) energy elevated ({delta_half_db:+.1f} dB)")
    if delta_3x_db is not None and delta_3x_db >= 4.0:
        loose_supp.append(f"3X harmonic elevated ({delta_3x_db:+.1f} dB)")

    if (
        (joint_amp_ratio is not None and joint_amp_ratio >= 2.5)
        or (joint_phase_jump_deg is not None and joint_phase_jump_deg >= 45.0)
        or (mac_1x is not None and spatial_baseline is not None and mac_1x < spatial_baseline.mac_alert_threshold)
        or (delta_half_db is not None and delta_half_db >= 4.0 and (delta_3x_db or 0.0) >= 4.0)
    ):
        tier_l: ConfidenceTier = (
            "HIGH" if len(loose_supp) >= 2 and not loose_contra else ("MODERATE" if len(loose_supp) >= 1 else "LOW")
        )
        hypotheses.append(
            FaultHypothesis(
                hypothesis_id="structural_looseness",
                label="Structural / Mounting Looseness Consistent",
                confidence_tier=tier_l,
                supporting_evidence=loose_supp,
                contradicting_evidence=loose_contra,
                required_verification="Inspect anchor bolt torque, pillow-block foot shims, soft-foot clearance, and baseplate grout.",
            )
        )

    # 2. Shaft Misalignment / Coupling Change hypothesis
    mis_supp: list[str] = []
    mis_contra: list[str] = []
    if delta_2x_db is not None and delta_2x_db >= 4.0:
        mis_supp.append(f"2X order elevated ({delta_2x_db:+.1f} dB)")
    elif prom_2x_db is not None and prom_2x_db >= 10.0 and (ratio_2x_1x_db or -60.0) >= -3.0:
        mis_supp.append(f"2X prominence {prom_2x_db:.1f} dB with elevated 2X/1X ratio ({float(ratio_2x_1x_db):+.1f} dB)")
    if max_phase_shift_deg is not None:
        if max_phase_shift_deg >= 35.0:
            mis_supp.append(f"Baseline-relative cross-bearing phase shift ({max_phase_shift_deg:.1f} deg)")
        elif max_phase_shift_deg <= 15.0:
            mis_contra.append(f"Cross-bearing phase stable wrt baseline ({max_phase_shift_deg:.1f} deg)")

    if mis_supp and not (joint_amp_ratio is not None and joint_amp_ratio >= 2.5 and delta_2x_db is None):
        tier_m: ConfidenceTier = "HIGH" if len(mis_supp) >= 2 and not mis_contra else "MODERATE"
        hypotheses.append(
            FaultHypothesis(
                hypothesis_id="shaft_misalignment",
                label="Shaft Misalignment / Coupling Change Consistent",
                confidence_tier=tier_m,
                supporting_evidence=mis_supp,
                contradicting_evidence=mis_contra,
                required_verification="Check laser shaft parallel/angular alignment, coupling insert wear, and thermal growth offsets.",
            )
        )

    # 3. Mass Unbalance hypothesis
    unb_supp: list[str] = []
    unb_contra: list[str] = []
    has_1x_growth = (
        (delta_1x_db is not None and delta_1x_db >= 4.0)
        or (amp_ratio_1x is not None and amp_ratio_1x >= 1.4)
        or (delta_1x_db is None and amp_ratio_1x is None and prom_1x_db is not None and prom_1x_db >= 12.0 and (ratio_2x_1x_db or -60.0) < -6.0)
    )
    if delta_1x_db is not None and delta_1x_db >= 4.0:
        unb_supp.append(f"1X order elevated ({delta_1x_db:+.1f} dB)")
    elif amp_ratio_1x is not None and amp_ratio_1x >= 1.4:
        unb_supp.append(f"1X spatial ODS amplitude increased {amp_ratio_1x:.2f}x with respect to healthy baseline")
    elif has_1x_growth and prom_1x_db is not None:
        unb_supp.append(f"Dominant 1X spectral prominence ({prom_1x_db:.1f} dB) without strong higher harmonics")

    if mac_1x is not None:
        if mac_1x >= 0.90:
            unb_supp.append(f"Preserved spatial deflection mode shape (MAC={mac_1x:.3f} >= 0.90)")
        elif spatial_baseline is not None and mac_1x < spatial_baseline.mac_alert_threshold:
            unb_contra.append(f"ODS mode shape diverged from baseline (MAC={mac_1x:.3f})")
    if max_phase_shift_deg is not None and max_phase_shift_deg <= 25.0:
        unb_supp.append(f"Baseline-relative cross-bearing phase shift remained stable ({max_phase_shift_deg:.1f} deg)")
    if delta_2x_db is not None and delta_1x_db is not None and (delta_2x_db - delta_1x_db) >= 3.0:
        unb_contra.append(f"2X shift exceeds 1X shift by {delta_2x_db - delta_1x_db:+.1f} dB")
    if joint_amp_ratio is not None and joint_amp_ratio >= 2.5:
        unb_contra.append(f"Sharp structural foot-to-housing discontinuity ({joint_amp_ratio:.2f}x)")

    if has_1x_growth and (delta_2x_db is None or delta_1x_db is None or (delta_2x_db - delta_1x_db) < 3.0) and not hypotheses_conflict_only(joint_amp_ratio, mac_1x, spatial_baseline):
        tier_u: ConfidenceTier = (
            "HIGH"
            if (mac_1x is not None and mac_1x >= 0.90 and not unb_contra and len(unb_supp) >= 2)
            else ("MODERATE" if not unb_contra else "LOW")
        )
        hypotheses.append(
            FaultHypothesis(
                hypothesis_id="mass_unbalance",
                label="Rotor Mass Unbalance Increase Consistent",
                confidence_tier=tier_u,
                supporting_evidence=unb_supp,
                contradicting_evidence=unb_contra,
                required_verification="Verify rotor cleanliness/buildup, keyway seating, and balance trim weights across operating speed.",
            )
        )

    if not has_spatial_ods:
        final_status: PhysicsReportStatus = "SINGLE_CHANNEL_LIMITED"
    elif hypotheses:
        final_status = "EVIDENCE_AVAILABLE"
    else:
        final_status = "HEALTHY_CONSISTENT"

    return SpatialPhysicsReport(
        status=final_status,
        indicators=indicators,
        hypotheses=hypotheses,
        caveats=caveats,
    )


def hypotheses_conflict_only(
    joint_amp_ratio: float | None,
    mac_1x: float | None,
    spatial_baseline: SpatialBaseline | None,
) -> bool:
    """Suppress unbalance promotion when clear structural discontinuity or MAC collapse is present."""
    if joint_amp_ratio is not None and joint_amp_ratio >= 2.5:
        return True
    if spatial_baseline is not None and mac_1x is not None and mac_1x < spatial_baseline.mac_alert_threshold:
        return True
    return False
