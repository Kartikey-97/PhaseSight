"""Metrology validity gates, frequency envelopes, and uncertainty contracts for PhaseSight V2."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from phasesight.virtual_sensors.models import (
    _require_bool,
    _require_finite_float,
    _require_key,
    _require_literal,
    _require_mapping,
    _require_non_empty_str,
)


# Canonical permitted analysis gates
PIXEL_SPECTRUM = "PIXEL_SPECTRUM"
PHYSICAL_DISPLACEMENT = "PHYSICAL_DISPLACEMENT"
PHYSICAL_VELOCITY = "PHYSICAL_VELOCITY"
CROSS_PHASE = "CROSS_PHASE"
ODS = "ODS"
OMA_FDD = "OMA_FDD"
ML_DIAGNOSTICS = "ML_DIAGNOSTICS"

PERMITTED_ANALYSES: tuple[str, ...] = (
    PIXEL_SPECTRUM,
    PHYSICAL_DISPLACEMENT,
    PHYSICAL_VELOCITY,
    CROSS_PHASE,
    ODS,
    OMA_FDD,
    ML_DIAGNOSTICS,
)

VALID_LIMITING_FACTORS: tuple[str, ...] = (
    "NYQUIST_GUARD",
    "EXPOSURE_SINC",
    "JITTER",
    "ROLLING_SHUTTER_PHASE",
)
VALID_CALIBRATION_STATES: tuple[str, ...] = (
    "CALIBRATED_PLANAR",
    "CALIBRATED_SCALAR_LEGACY",
    "PIXEL_ONLY",
)
VALID_VALIDITY_STATES: tuple[str, ...] = ("VALID", "DEGRADED", "REJECTED")
VALID_UNCERTAINTY_STATES: tuple[str, ...] = (
    "EMPIRICALLY_VALIDATED",
    "MODEL_ESTIMATED_UNVALIDATED",
    "INSUFFICIENT_EVIDENCE",
)

# Canonical rejection and degradation reason codes
REASON_PIXEL_ONLY_UNCALIBRATED = "PIXEL_ONLY_UNCALIBRATED"
REASON_UNQUANTIFIED_PERSPECTIVE = "UNQUANTIFIED_PERSPECTIVE"
REASON_CALIBRATION_REPROJECTION_EXCEEDED = "CALIBRATION_REPROJECTION_EXCEEDED"
REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED = "CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED"
REASON_EXPOSURE_UNQUANTIFIED = "EXPOSURE_UNQUANTIFIED"
REASON_TIMESTAMP_JITTER_EXCESSIVE = "TIMESTAMP_JITTER_EXCESSIVE"
REASON_DROPPED_FRAMES_EXCESSIVE = "DROPPED_FRAMES_EXCESSIVE"
REASON_ROLLING_SHUTTER_PHASE_GATED = "ROLLING_SHUTTER_PHASE_GATED"
REASON_ROLLING_SHUTTER_UNQUANTIFIED = "ROLLING_SHUTTER_UNQUANTIFIED"
REASON_DEGRADED_PARALLAX_UNVERIFIED = "DEGRADED_PARALLAX_UNVERIFIED"
REASON_PARALLAX_EXCEEDS_SNR = "PARALLAX_EXCEEDS_SNR"
REASON_CONTAMINATED_ANCHOR = "CONTAMINATED_ANCHOR"
REASON_EXCESSIVE_CAMERA_SHAKE = "EXCESSIVE_CAMERA_SHAKE"
REASON_EXCESSIVE_CAMERA_ROLL = "EXCESSIVE_CAMERA_ROLL"
REASON_INSUFFICIENT_ANCHORS = "INSUFFICIENT_ANCHORS"
REASON_REJECTED_LOW_TEXTURE = "REJECTED_LOW_TEXTURE"
REASON_REJECTED_SATURATED = "REJECTED_SATURATED"
REASON_UNOBSERVABLE_APERTURE = "UNOBSERVABLE_APERTURE"
REASON_TRACKING_CORRELATION_LOW = "TRACKING_CORRELATION_LOW"
REASON_INCOHERENT_OR_PHASE_INVALID = "INCOHERENT_OR_PHASE_INVALID"
REASON_INSUFFICIENT_WELCH_AVERAGES = "INSUFFICIENT_WELCH_AVERAGES"
REASON_NO_VALID_SENSORS = "NO_VALID_SENSORS"
REASON_INSUFFICIENT_BANDWIDTH = "INSUFFICIENT_BANDWIDTH"
REASON_FUNDAMENTAL_ABOVE_NYQUIST = "FUNDAMENTAL_ABOVE_NYQUIST"

REJECTION_AND_DEGRADATION_REASONS: tuple[str, ...] = (
    REASON_PIXEL_ONLY_UNCALIBRATED,
    REASON_UNQUANTIFIED_PERSPECTIVE,
    REASON_CALIBRATION_REPROJECTION_EXCEEDED,
    REASON_CALIBRATION_TARGET_TOLERANCE_UNSPECIFIED,
    REASON_EXPOSURE_UNQUANTIFIED,
    REASON_TIMESTAMP_JITTER_EXCESSIVE,
    REASON_DROPPED_FRAMES_EXCESSIVE,
    REASON_ROLLING_SHUTTER_PHASE_GATED,
    REASON_ROLLING_SHUTTER_UNQUANTIFIED,
    REASON_DEGRADED_PARALLAX_UNVERIFIED,
    REASON_PARALLAX_EXCEEDS_SNR,
    REASON_CONTAMINATED_ANCHOR,
    REASON_EXCESSIVE_CAMERA_SHAKE,
    REASON_EXCESSIVE_CAMERA_ROLL,
    REASON_INSUFFICIENT_ANCHORS,
    REASON_REJECTED_LOW_TEXTURE,
    REASON_REJECTED_SATURATED,
    REASON_UNOBSERVABLE_APERTURE,
    REASON_TRACKING_CORRELATION_LOW,
    REASON_INCOHERENT_OR_PHASE_INVALID,
    REASON_INSUFFICIENT_WELCH_AVERAGES,
    REASON_NO_VALID_SENSORS,
    REASON_INSUFFICIENT_BANDWIDTH,
    REASON_FUNDAMENTAL_ABOVE_NYQUIST,
)


@dataclass(frozen=True)
class FrequencyEnvelope:
    """Dynamic per-acquisition usable frequency and cross-channel phase bounds."""

    f_min_hz: float
    f_max_hz: float
    nyquist_hz: float
    limiting_factor: Literal[
        "NYQUIST_GUARD",
        "EXPOSURE_SINC",
        "JITTER",
        "ROLLING_SHUTTER_PHASE",
    ]
    phase_f_max_hz: float | None = None
    exposure_attenuation_quantified: bool = False

    def __post_init__(self) -> None:
        nyq = _require_finite_float(self.nyquist_hz, "nyquist_hz", min_value=0.0, strictly_greater=True)
        f_min = _require_finite_float(self.f_min_hz, "f_min_hz", min_value=0.0, strictly_greater=True)
        f_max = _require_finite_float(
            self.f_max_hz,
            "f_max_hz",
            min_value=0.0,
            strictly_greater=True,
            max_value=nyq + 1e-9,
        )
        factor = _require_literal(self.limiting_factor, VALID_LIMITING_FACTORS, "limiting_factor")
        phase_max: float | None = None
        if self.phase_f_max_hz is not None:
            phase_max = _require_finite_float(
                self.phase_f_max_hz,
                "phase_f_max_hz",
                min_value=0.0,
                strictly_greater=True,
                max_value=f_max + 1e-9,
            )
        exp_quant = _require_bool(
            self.exposure_attenuation_quantified, "exposure_attenuation_quantified"
        )

        object.__setattr__(self, "f_min_hz", f_min)
        object.__setattr__(self, "f_max_hz", f_max)
        object.__setattr__(self, "nyquist_hz", nyq)
        object.__setattr__(self, "limiting_factor", factor)
        object.__setattr__(self, "phase_f_max_hz", phase_max)
        object.__setattr__(self, "exposure_attenuation_quantified", exp_quant)

    def to_dict(self) -> dict[str, Any]:
        """Serialize frequency envelope to a JSON-safe dictionary."""
        return {
            "f_min_hz": self.f_min_hz,
            "f_max_hz": self.f_max_hz,
            "nyquist_hz": self.nyquist_hz,
            "limiting_factor": self.limiting_factor,
            "phase_f_max_hz": self.phase_f_max_hz,
            "exposure_attenuation_quantified": self.exposure_attenuation_quantified,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrequencyEnvelope:
        """Construct and validate FrequencyEnvelope from a dictionary."""
        m = _require_mapping(data, "FrequencyEnvelope")
        return cls(
            f_min_hz=_require_key(m, "f_min_hz", "FrequencyEnvelope"),
            f_max_hz=_require_key(m, "f_max_hz", "FrequencyEnvelope"),
            nyquist_hz=_require_key(m, "nyquist_hz", "FrequencyEnvelope"),
            limiting_factor=_require_key(m, "limiting_factor", "FrequencyEnvelope"),
            phase_f_max_hz=m.get("phase_f_max_hz"),
            exposure_attenuation_quantified=m.get("exposure_attenuation_quantified", False),
        )


@dataclass(frozen=True)
class UncertaintyBudget:
    """Combined Type A/B uncertainty components and expanded 95% displacement uncertainty."""

    u_tracking_px: float
    u_ego_residual_px: float
    u_parallax_px: float
    u_calibration_rel: float
    u_combined_disp_mm: float | None
    u_expanded_95_disp_mm: float | None
    k_factor: float
    dof_effective: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "u_tracking_px", _require_finite_float(self.u_tracking_px, "u_tracking_px", min_value=0.0)
        )
        object.__setattr__(
            self,
            "u_ego_residual_px",
            _require_finite_float(self.u_ego_residual_px, "u_ego_residual_px", min_value=0.0),
        )
        object.__setattr__(
            self, "u_parallax_px", _require_finite_float(self.u_parallax_px, "u_parallax_px", min_value=0.0)
        )
        object.__setattr__(
            self,
            "u_calibration_rel",
            _require_finite_float(self.u_calibration_rel, "u_calibration_rel", min_value=0.0),
        )
        if self.u_combined_disp_mm is not None:
            object.__setattr__(
                self,
                "u_combined_disp_mm",
                _require_finite_float(self.u_combined_disp_mm, "u_combined_disp_mm", min_value=0.0),
            )
        if self.u_expanded_95_disp_mm is not None:
            object.__setattr__(
                self,
                "u_expanded_95_disp_mm",
                _require_finite_float(
                    self.u_expanded_95_disp_mm, "u_expanded_95_disp_mm", min_value=0.0
                ),
            )
        object.__setattr__(
            self,
            "k_factor",
            _require_finite_float(self.k_factor, "k_factor", min_value=0.0, strictly_greater=True),
        )
        object.__setattr__(
            self,
            "dof_effective",
            _require_finite_float(self.dof_effective, "dof_effective", min_value=0.0, strictly_greater=True),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize uncertainty budget to a JSON-safe dictionary."""
        return {
            "u_tracking_px": self.u_tracking_px,
            "u_ego_residual_px": self.u_ego_residual_px,
            "u_parallax_px": self.u_parallax_px,
            "u_calibration_rel": self.u_calibration_rel,
            "u_combined_disp_mm": self.u_combined_disp_mm,
            "u_expanded_95_disp_mm": self.u_expanded_95_disp_mm,
            "k_factor": self.k_factor,
            "dof_effective": self.dof_effective,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> UncertaintyBudget:
        """Construct and validate UncertaintyBudget from a dictionary."""
        m = _require_mapping(data, "UncertaintyBudget")
        return cls(
            u_tracking_px=_require_key(m, "u_tracking_px", "UncertaintyBudget"),
            u_ego_residual_px=_require_key(m, "u_ego_residual_px", "UncertaintyBudget"),
            u_parallax_px=_require_key(m, "u_parallax_px", "UncertaintyBudget"),
            u_calibration_rel=_require_key(m, "u_calibration_rel", "UncertaintyBudget"),
            u_combined_disp_mm=m.get("u_combined_disp_mm"),
            u_expanded_95_disp_mm=m.get("u_expanded_95_disp_mm"),
            k_factor=_require_key(m, "k_factor", "UncertaintyBudget"),
            dof_effective=_require_key(m, "dof_effective", "UncertaintyBudget"),
        )


@dataclass(frozen=True)
class MeasurementValidity:
    """Metrology gate governing permitted analyses and hard ML abstention."""

    calibration_state: Literal["CALIBRATED_PLANAR", "CALIBRATED_SCALAR_LEGACY", "PIXEL_ONLY"]
    validity_state: Literal["VALID", "DEGRADED", "REJECTED"]
    uncertainty_state: Literal[
        "EMPIRICALLY_VALIDATED",
        "MODEL_ESTIMATED_UNVALIDATED",
        "INSUFFICIENT_EVIDENCE",
    ]
    frequency_envelope: FrequencyEnvelope
    permitted_analyses: list[str]
    reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        cal_state = _require_literal(
            self.calibration_state, VALID_CALIBRATION_STATES, "calibration_state"
        )
        val_state = _require_literal(self.validity_state, VALID_VALIDITY_STATES, "validity_state")
        unc_state = _require_literal(
            self.uncertainty_state, VALID_UNCERTAINTY_STATES, "uncertainty_state"
        )
        if not isinstance(self.frequency_envelope, FrequencyEnvelope):
            raise ValueError("frequency_envelope must be a FrequencyEnvelope instance")

        if isinstance(self.permitted_analyses, (str, bytes)) or not isinstance(
            self.permitted_analyses, Sequence
        ):
            raise ValueError("permitted_analyses must be a sequence of canonical analysis names")
        clean_permitted: list[str] = []
        seen_analyses: set[str] = set()
        for idx, item in enumerate(self.permitted_analyses):
            name = _require_literal(item, PERMITTED_ANALYSES, f"permitted_analyses[{idx}]")
            if name not in seen_analyses:
                seen_analyses.add(name)
                clean_permitted.append(name)

        if isinstance(self.reasons, (str, bytes)) or not isinstance(self.reasons, Sequence):
            raise ValueError("reasons must be a sequence of reason strings")
        clean_reasons = [
            _require_non_empty_str(item, f"reasons[{idx}]") for idx, item in enumerate(self.reasons)
        ]

        object.__setattr__(self, "calibration_state", cal_state)
        object.__setattr__(self, "validity_state", val_state)
        object.__setattr__(self, "uncertainty_state", unc_state)
        object.__setattr__(self, "permitted_analyses", clean_permitted)
        object.__setattr__(self, "reasons", clean_reasons)

    def to_dict(self) -> dict[str, Any]:
        """Serialize measurement validity verdict to a JSON-safe dictionary."""
        return {
            "calibration_state": self.calibration_state,
            "validity_state": self.validity_state,
            "uncertainty_state": self.uncertainty_state,
            "frequency_envelope": self.frequency_envelope.to_dict(),
            "permitted_analyses": list(self.permitted_analyses),
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MeasurementValidity:
        """Construct and validate MeasurementValidity from a dictionary."""
        m = _require_mapping(data, "MeasurementValidity")
        raw_env = _require_key(m, "frequency_envelope", "MeasurementValidity")
        env = (
            raw_env
            if isinstance(raw_env, FrequencyEnvelope)
            else FrequencyEnvelope.from_dict(raw_env)
        )
        return cls(
            calibration_state=_require_key(m, "calibration_state", "MeasurementValidity"),
            validity_state=_require_key(m, "validity_state", "MeasurementValidity"),
            uncertainty_state=_require_key(m, "uncertainty_state", "MeasurementValidity"),
            frequency_envelope=env,
            permitted_analyses=list(_require_key(m, "permitted_analyses", "MeasurementValidity")),
            reasons=list(m.get("reasons", [])),
        )
