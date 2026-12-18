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
    machine_type: Literal["ROTATING", "STRUCTURAL"] = "ROTATING"
    structural_modes: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "machine_type": self.machine_type,
            "indicators": [item.to_dict() for item in self.indicators],
            "hypotheses": [hyp.to_dict() for hyp in self.hypotheses],
            "caveats": list(self.caveats),
            "structural_modes": [dict(m) for m in self.structural_modes],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SpatialPhysicsReport:
        m_type = data.get("machine_type", "ROTATING")
        return cls(
            status=data["status"],  # type: ignore[arg-type]
            machine_type=m_type if m_type in ("ROTATING", "STRUCTURAL") else "ROTATING",
            indicators=[PhysicalEvidenceItem.from_dict(i) for i in data.get("indicators", [])],
            hypotheses=[FaultHypothesis.from_dict(h) for h in data.get("hypotheses", [])],
            caveats=[str(c) for c in data.get("caveats", [])],
            structural_modes=[dict(m) for m in data.get("structural_modes", [])],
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


def _extract_combined_target_psd(
    mesh_result: Mapping[str, Any],
    target_ids: Sequence[str],
    primary_sensor_id: str | None,
) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Average valid target PSDs in CSD so structural resonance modes near nodal lines stay visible."""
    csd = mesh_result.get("csd")
    if isinstance(csd, CrossSpectralResult) and len(csd.freqs_hz) >= 4:
        valid_cols: list[int] = []
        for sid in target_ids:
            if sid in csd.sensor_ids:
                idx = csd.sensor_ids.index(sid)
                if idx >= len(csd.channel_valid) or csd.channel_valid[idx]:
                    valid_cols.append(idx)
        if valid_cols:
            mean_psd = np.mean(csd.psd_matrix[:, valid_cols], axis=1)
            chosen = primary_sensor_id or csd.sensor_ids[valid_cols[0]]
            return np.asarray(csd.freqs_hz, dtype=np.float64), np.asarray(mean_psd, dtype=np.float64), chosen
    return _extract_primary_psd(mesh_result, target_ids, primary_sensor_id)


def _extract_structural_modes(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_min_hz: float,
    f_max_hz: float,
    *,
    max_modes: int = 4,
) -> list[dict[str, float]]:
    """Detect top non-rotating structural resonance peaks and local prominence in dB."""
    if len(freqs) < 4 or len(psd) != len(freqs) or f_max_hz <= f_min_hz:
        return []
    mask = (freqs >= max(0.5, float(f_min_hz))) & (freqs <= float(f_max_hz))
    idxs = np.flatnonzero(mask)
    if len(idxs) < 3:
        return []
    pos_vals = psd[idxs]
    pos_vals = pos_vals[np.isfinite(pos_vals) & (pos_vals > 0.0)]
    if len(pos_vals) == 0:
        return []
    med_psd = max(float(np.median(pos_vals)), 1e-18)
    df = float(np.median(np.diff(freqs))) if len(freqs) >= 2 else 1.0
    min_sep = max(2.5 * df, 3.0)

    peaks: list[tuple[float, float, float]] = []
    for pos in range(1, len(idxs) - 1):
        i = int(idxs[pos])
        p_val = float(psd[i])
        if not math.isfinite(p_val) or p_val <= 0.0:
            continue
        if p_val > float(psd[i - 1]) and p_val >= float(psd[i + 1]):
            prom_db = max(0.0, 10.0 * math.log10(p_val / med_psd))
            if prom_db >= 2.0:
                peaks.append((prom_db, float(freqs[i]), p_val))
    peaks.sort(key=lambda t: t[0], reverse=True)

    chosen: list[dict[str, float]] = []
    for prom_db, f_hz, p_val in peaks:
        if any(abs(f_hz - m["freq_hz"]) < min_sep for m in chosen):
            continue
        chosen.append(
            {
                "rank": float(len(chosen) + 1),
                "freq_hz": round(f_hz, 3),
                "prominence_db": round(prom_db, 2),
                "psd": p_val,
            }
        )
        if len(chosen) >= max_modes:
            break
    chosen.sort(key=lambda m: m["freq_hz"])
    for idx_m, m in enumerate(chosen):
        m["rank"] = float(idx_m + 1)
    return chosen


def evaluate_spatial_physics(
    mesh_result: Mapping[str, Any],
    spatial_baseline: SpatialBaseline | None = None,
    nominal_rpm: float | None = None,
    sensor_groups: Mapping[str, str] | None = None,
    *,
    baseline_summary: OrderBandSummary | Mapping[str, Any] | None = None,
    primary_sensor_id: str | None = None,
    machine_type: Literal["ROTATING", "STRUCTURAL"] | None = None,
) -> SpatialPhysicsReport:
    """Compute Layer 1 optical physical indicators and conservative evidence-backed hypotheses."""
    eff_machine_type: Literal["ROTATING", "STRUCTURAL"] = (
        machine_type
        if machine_type in ("ROTATING", "STRUCTURAL")
        else (
            "ROTATING"
            if nominal_rpm is not None
            and math.isfinite(float(nominal_rpm))
            and float(nominal_rpm) > 0.0
            else "STRUCTURAL"
        )
    )
    validity = _coerce_validity(mesh_result)
    caveats: list[str] = [
        "Layer 1 uses relative optical indicators and cross-sensor deflection patterns; it never diagnoses faults from unreferenced raw absolute phase alone."
    ]
    if eff_machine_type == "STRUCTURAL":
        caveats.append(
            "Structural modal screening mode (non-rotating structure): shaft rotational orders (1X–4X) are suppressed."
        )

    if validity is not None:
        if validity.validity_state == "REJECTED":
            reasons_txt = "; ".join(validity.reasons) if validity.reasons else "REJECTED by metrology gate"
            return SpatialPhysicsReport(
                status="INSUFFICIENT_MEASUREMENT_VALIDITY",
                machine_type=eff_machine_type,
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
            machine_type=eff_machine_type,
            indicators=[],
            hypotheses=[],
            caveats=caveats + ["Zero valid target virtual sensors survived quality/texture gates."],
        )

    indicators: list[PhysicalEvidenceItem] = []
    budgets = _coerce_budgets(mesh_result)
    sensor_by_id = {
        str(_sensor_spec_dict(entry).get("sensor_id")): entry
        for entry in sensor_entries
    }

    def _u_tracking_in_ods_units(sid: str, target_units: str | None) -> float:
        b = budgets.get(sid)
        u_px = float(b.u_tracking_px) if b is not None else 0.005
        if str(target_units or "px").lower() != "mm":
            return u_px
        s_entry = sensor_by_id.get(sid)
        if isinstance(s_entry, Mapping):
            for ax_key in ("y_axis", "x_axis"):
                ax = s_entry.get(ax_key)
                if isinstance(ax, Mapping):
                    rm_mm = ax.get("rms_displacement_mm")
                    rm_px = ax.get("rms_displacement_px")
                    if rm_mm is not None and rm_px is not None:
                        rm_mm_f = float(rm_mm)
                        rm_px_f = float(rm_px)
                        if math.isfinite(rm_mm_f) and math.isfinite(rm_px_f) and rm_px_f > 1e-9:
                            return u_px * abs(rm_mm_f / rm_px_f)
        if b is not None and b.u_combined_disp_mm is not None and math.isfinite(float(b.u_combined_disp_mm)):
            u_tot_px = math.hypot(u_px, float(b.u_ego_residual_px), float(b.u_parallax_px))
            if u_tot_px > 1e-9:
                return u_px * (float(b.u_combined_disp_mm) / u_tot_px)
        return u_px

    ods_units = str(mesh_result.get("ods_units") or "px")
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
    structural_modes: list[dict[str, float]] = []
    order_sum: OrderBandSummary | None = None
    if eff_machine_type == "STRUCTURAL":
        comb_psd = _extract_combined_target_psd(mesh_result, valid_target_ids, primary_sensor_id)
        if comb_psd is not None and f_usable_hz > 0.0:
            s_freqs, s_psd, _ = comb_psd
            f_lo_struct = float(validity.frequency_envelope.f_min_hz) if validity is not None else 2.0
            structural_modes = _extract_structural_modes(
                s_freqs,
                s_psd,
                f_lo_struct,
                min(f_usable_hz, float(s_freqs[-1])),
                max_modes=4,
            )
            for idx_m, mode in enumerate(structural_modes[:3]):
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name=f"structural_mode_{idx_m + 1}_hz",
                        value=float(mode["freq_hz"]),
                        uncertainty=None,
                        unit="Hz",
                        interpretation=f"Detected structural mode f{idx_m + 1} at {mode['freq_hz']:.2f} Hz ({mode['prominence_db']:.1f} dB prominence above median floor).",
                        supports=[],
                        contradicts=[],
                    )
                )
            if structural_modes:
                top_mode = max(structural_modes, key=lambda m: m["prominence_db"])
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="structural_modal_prominence_db",
                        value=float(top_mode["prominence_db"]),
                        uncertainty=None,
                        unit="dB",
                        interpretation=f"Dominant structural resonance prominence ({top_mode['prominence_db']:.1f} dB at {top_mode['freq_hz']:.2f} Hz).",
                        supports=[],
                        contradicts=[],
                    )
                )
    elif (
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
            disp_1x_hz = float(order_sum.f1_refined_hz)
            if psd_info is not None and len(psd_info[0]) >= 3:
                _freqs_arr, _psd_arr, _ = psd_info
                _idx = int(np.argmin(np.abs(_freqs_arr - disp_1x_hz)))
                # Only apply parabolic bin refinement if f1_refined_hz sits directly on a discrete FFT bin
                if (
                    abs(disp_1x_hz - float(_freqs_arr[_idx])) < 1e-6
                    and 0 < _idx < len(_freqs_arr) - 1
                    and _psd_arr[_idx] >= _psd_arr[_idx - 1]
                    and _psd_arr[_idx] >= _psd_arr[_idx + 1]
                ):
                    _y0 = math.log(max(float(_psd_arr[_idx - 1]), 1e-30))
                    _y1 = math.log(max(float(_psd_arr[_idx]), 1e-30))
                    _y2 = math.log(max(float(_psd_arr[_idx + 1]), 1e-30))
                    _denom = _y0 - 2.0 * _y1 + _y2
                    if abs(_denom) > 1e-12:
                        _off = max(-0.5, min(0.5, 0.5 * (_y0 - _y2) / _denom))
                        disp_1x_hz = float(_freqs_arr[_idx]) + _off * float(_freqs_arr[_idx + 1] - _freqs_arr[_idx])
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="order_1x_prominence_db",
                    value=prom_1x_db,
                    uncertainty=None,
                    unit="dB",
                    interpretation=f"1X peak prominence over local noise floor ({prom_1x_db:.1f} dB at {disp_1x_hz:.2f} Hz).",
                    supports=["mass_unbalance"] if (prom_1x_db >= 12.0 and (ratio_2x_1x_db or -60.0) < -6.0) else [],
                    contradicts=[],
                )
            )
            if prom_2x_db is not None:
                prom_margin_db = float(prom_1x_db) - float(prom_2x_db)
                if prom_margin_db > 3.0:
                    interp_2x = (
                        f"1X peak prominence leads 2X by {prom_margin_db:.1f} dB — "
                        f"low 2X harmonic activity."
                    )
                elif abs(prom_margin_db) <= 3.0:
                    interp_2x = (
                        f"Matched 1X/2X peak prominence ({-prom_margin_db:+.1f} dB) — "
                        f"link a healthy baseline to track 2X growth."
                    )
                else:
                    interp_2x = (
                        f"2X peak prominence exceeds 1X by +{-prom_margin_db:.1f} dB — "
                        f"link baseline to separate coupling offset from optical glare."
                    )
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="order_2x_prominence_db",
                        value=float(prom_2x_db),
                        uncertainty=None,
                        unit="dB",
                        interpretation=interp_2x,
                        supports=[],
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
            ind_name_mac = (
                "structural_ods_mac"
                if eff_machine_type == "STRUCTURAL"
                else ("ods_mac_1x" if (ods_1x is not None and primary_ods is ods_1x) else "ods_mac")
            )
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
                        if (eff_machine_type == "ROTATING" and mac_1x is not None and mac_1x >= 0.90)
                        else (["structural_looseness"] if (mac_1x is not None and mac_1x < spatial_baseline.mac_alert_threshold) else [])
                    ),
                    contradicts=(
                        ["structural_looseness"]
                        if (mac_1x is not None and mac_1x >= 0.92)
                        else (["mass_unbalance"] if (eff_machine_type == "ROTATING" and mac_1x is not None and mac_1x < spatial_baseline.mac_alert_threshold) else [])
                    ),
                )
            )
            if (
                eff_machine_type == "STRUCTURAL"
                and cmp_1x.matched_baseline_freq_hz > 0
                and cmp_1x.frequency_hz > 0
            ):
                freq_shift_rel = (
                    cmp_1x.frequency_hz - cmp_1x.matched_baseline_freq_hz
                ) / cmp_1x.matched_baseline_freq_hz
                shift_pct = float(freq_shift_rel) * 100.0
                indicators.append(
                    PhysicalEvidenceItem(
                        indicator_name="structural_freq_shift_pct",
                        value=shift_pct,
                        uncertainty=None,
                        unit="%",
                        interpretation=f"Primary modal frequency shift vs structural baseline ({shift_pct:+.2f}%).",
                        supports=["structural_resonance_shift"] if abs(freq_shift_rel) >= 0.05 else [],
                        contradicts=[],
                    )
                )
            if amp_ratio_1x is not None:
                # Propagate independent tracking noise into baseline ratio (shared scale cancels)
                u_ind_cur = 0.0
                if budgets and cmp_1x.valid_sensor_ids:
                    vals_u = [
                        _u_tracking_in_ods_units(s, ods_units)
                        for s in cmp_1x.valid_sensor_ids
                        if s in budgets
                    ]
                    u_ind_cur = float(np.mean(vals_u)) if vals_u else 0.0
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

    if eff_machine_type == "ROTATING" and spatial_baseline is not None and ods_2x is not None and ods_allowed:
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
                u_h = _u_tracking_in_ods_units(h_sid, ods_units)
                u_f = _u_tracking_in_ods_units(f_sid, ods_units)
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

    if eff_machine_type == "STRUCTURAL" and primary_ods is not None:
        valid_cohs = [
            float(c)
            for c, ok in zip(primary_ods.coherences, primary_ods.valid_mask)
            if ok and math.isfinite(float(c))
        ]
        if valid_cohs:
            mean_coh = float(sum(valid_cohs) / len(valid_cohs))
            indicators.append(
                PhysicalEvidenceItem(
                    indicator_name="mean_modal_coherence",
                    value=mean_coh,
                    uncertainty=None,
                    unit="γ² [0-1]",
                    interpretation=f"Mean cross-sensor modal coherence at {primary_ods.frequency_hz:.2f} Hz across {len(valid_cohs)} coherent targets.",
                    supports=[],
                    contradicts=[],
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

    # 2. Shaft Misalignment / Coupling Change hypothesis (rotating machinery only; baseline/phase confirmed)
    mis_supp: list[str] = []
    mis_contra: list[str] = []
    if eff_machine_type == "ROTATING":
        has_2x_baseline_growth = delta_2x_db is not None and delta_2x_db >= 6.0
        has_coupling_phase_confirm = max_phase_shift_deg is not None and max_phase_shift_deg >= 35.0
        if has_2x_baseline_growth and delta_2x_db is not None:
            mis_supp.append(f"Baseline-relative 2X harmonic growth ({delta_2x_db:+.1f} dB >= +6.0 dB)")
        if has_coupling_phase_confirm and max_phase_shift_deg is not None:
            mis_supp.append(f"Baseline-relative cross-bearing phase shift ({max_phase_shift_deg:.1f} deg)")
        elif max_phase_shift_deg is not None and max_phase_shift_deg <= 15.0:
            mis_contra.append(f"Cross-bearing phase stable wrt baseline ({max_phase_shift_deg:.1f} deg)")

        if (has_2x_baseline_growth or has_coupling_phase_confirm) and not (
            joint_amp_ratio is not None and joint_amp_ratio >= 2.5 and delta_2x_db is None
        ):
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

    # 3. Mass Unbalance hypothesis (rotating machinery only)
    unb_supp: list[str] = []
    unb_contra: list[str] = []
    has_baselined_1x_growth = (
        (delta_1x_db is not None and delta_1x_db >= 4.0)
        or (amp_ratio_1x is not None and amp_ratio_1x >= 1.4)
    )
    has_matched_1x_2x = (
        delta_1x_db is None
        and delta_2x_db is None
        and amp_ratio_1x is None
        and prom_1x_db is not None
        and prom_2x_db is not None
        and prom_1x_db >= 10.0
        and prom_2x_db >= 10.0
        and ratio_2x_1x_db is not None
        and abs(float(ratio_2x_1x_db)) <= 3.0
    )
    has_standalone_1x = (
        delta_1x_db is None
        and amp_ratio_1x is None
        and prom_1x_db is not None
        and prom_1x_db >= 10.0
        and (ratio_2x_1x_db is None or ratio_2x_1x_db < 3.0)
        and not has_matched_1x_2x
    )
    has_1x_growth = eff_machine_type == "ROTATING" and (has_baselined_1x_growth or has_standalone_1x)
    if eff_machine_type == "ROTATING":
        if delta_1x_db is not None and delta_1x_db >= 4.0:
            unb_supp.append(f"1X order elevated ({delta_1x_db:+.1f} dB)")
        elif amp_ratio_1x is not None and amp_ratio_1x >= 1.4:
            unb_supp.append(f"1X spatial ODS amplitude increased {amp_ratio_1x:.2f}x with respect to healthy baseline")
        elif has_standalone_1x and prom_1x_db is not None:
            unb_supp.append(f"Synchronous 1X spectral prominence ({prom_1x_db:.1f} dB at operating speed)")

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

        if has_matched_1x_2x and not hypotheses_conflict_only(joint_amp_ratio, mac_1x, spatial_baseline):
            f1_lbl = (
                float(nominal_rpm) / 60.0
                if nominal_rpm is not None and float(nominal_rpm) > 0.0
                else (float(order_sum.f1_refined_hz) if order_sum is not None else 0.0)
            )
            hypotheses.append(
                FaultHypothesis(
                    hypothesis_id="mixed_1x_2x_screening",
                    label="Elevated 1X & 2X Vibration — Unbalance / Possible Misalignment",
                    confidence_tier="MODERATE",
                    supporting_evidence=[
                        f"Matched 1X ({f1_lbl:.1f} Hz, {float(prom_1x_db):.1f} dB) and 2X ({2.0 * f1_lbl:.1f} Hz, {float(prom_2x_db):.1f} dB) energy (ratio {float(ratio_2x_1x_db):+.1f} dB)"
                    ],
                    contradicting_evidence=[
                        "No healthy reference baseline attached to separate coupling misalignment from unbalance or optical glare",
                    ],
                    required_verification="Link a healthy baseline run or verify coupling alignment and rotor balance.",
                )
            )
        elif has_1x_growth and (delta_2x_db is None or delta_1x_db is None or (delta_2x_db - delta_1x_db) < 3.0) and not hypotheses_conflict_only(joint_amp_ratio, mac_1x, spatial_baseline):
            tier_u: ConfidenceTier = (
                "HIGH"
                if (mac_1x is not None and mac_1x >= 0.90 and not unb_contra and len(unb_supp) >= 2)
                else ("MODERATE" if not unb_contra else "LOW")
            )
            hypotheses.append(
                FaultHypothesis(
                    hypothesis_id="mass_unbalance",
                    label=(
                        "Rotor Mass Unbalance Increase Consistent"
                        if has_baselined_1x_growth
                        else "Synchronous 1X Unbalance / Runout Signature"
                    ),
                    confidence_tier=tier_u,
                    supporting_evidence=unb_supp,
                    contradicting_evidence=unb_contra,
                    required_verification=(
                        "Verify rotor cleanliness/buildup, keyway seating, and balance trim weights across operating speed."
                        if has_baselined_1x_growth
                        else "Confirm mechanical balance/runout physically or link a healthy baseline run to track severity growth."
                    ),
                )
            )
        elif (
            delta_2x_db is None
            and prom_2x_db is not None
            and prom_2x_db >= 10.0
            and (ratio_2x_1x_db or -60.0) >= 0.0
        ):
            hypotheses.append(
                FaultHypothesis(
                    hypothesis_id="unbaselined_2x_optical_harmonic",
                    label="Unbaselined 2X Optical Harmonic — Link Baseline to Rule Out Specular Glare",
                    confidence_tier="LOW",
                    supporting_evidence=[
                        f"Standalone 2X optical prominence ({float(prom_2x_db):.1f} dB, 2X/1X={float(ratio_2x_1x_db or 0.0):+.1f} dB)",
                    ],
                    contradicting_evidence=[
                        "No healthy reference baseline attached to confirm 2X vibration growth vs cylindrical shaft specular modulation",
                    ],
                    required_verification="Link a healthy baseline run or verify coupling alignment physically to rule out shaft surface glare.",
                )
            )
    elif cmp_1x is not None:
        freq_shift_rel = (
            (cmp_1x.frequency_hz - cmp_1x.matched_baseline_freq_hz)
            / cmp_1x.matched_baseline_freq_hz
            if cmp_1x.matched_baseline_freq_hz > 0 and cmp_1x.frequency_hz > 0
            else None
        )
        if (freq_shift_rel is not None and abs(freq_shift_rel) >= 0.05) or (
            amp_ratio_1x is not None and amp_ratio_1x >= 1.5
        ):
            shift_supp: list[str] = []
            if freq_shift_rel is not None and abs(freq_shift_rel) >= 0.05:
                shift_supp.append(f"Resonance frequency shifted {freq_shift_rel * 100.0:+.1f}% wrt baseline")
            if amp_ratio_1x is not None and amp_ratio_1x >= 1.5:
                shift_supp.append(f"Structural deflection amplitude scaled {amp_ratio_1x:.2f}x vs reference")
            if mac_1x is not None:
                shift_supp.append(f"Mode-shape spatial MAC={mac_1x:.3f}")
            hypotheses.append(
                FaultHypothesis(
                    hypothesis_id="structural_resonance_shift",
                    label="Structural Stiffness / Modal Response Shift",
                    confidence_tier="HIGH" if len(shift_supp) >= 2 else "MODERATE",
                    supporting_evidence=shift_supp,
                    contradicting_evidence=[],
                    required_verification="Inspect structural fasteners, welds, boundary restraints, or added/lost mass on the vibrating member.",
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
        machine_type=eff_machine_type,
        indicators=indicators,
        hypotheses=hypotheses,
        caveats=caveats,
        structural_modes=structural_modes,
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
