"""Parallax uncertainty bounds and co-planar verification gate for ego-motion compensation."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Sequence

from phasesight.virtual_sensors.models import VirtualSensorSpec


VALID_PARALLAX_STATUSES: tuple[str, ...] = (
    "OK_COPLANAR",
    "BOUNDED_OFF_PLANE",
    "DEGRADED_PARALLAX_UNVERIFIED",
    "REJECTED_PARALLAX",
)


@dataclass(frozen=True)
class ParallaxAssessment:
    """Audit result quantifying off-plane parallax exposure during ego-motion subtraction."""

    status: Literal[
        "OK_COPLANAR",
        "BOUNDED_OFF_PLANE",
        "DEGRADED_PARALLAX_UNVERIFIED",
        "REJECTED_PARALLAX",
    ]
    u_parallax_px: float
    reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in VALID_PARALLAX_STATUSES:
            raise ValueError(
                f"Invalid ParallaxAssessment status {self.status!r}; expected one of {VALID_PARALLAX_STATUSES}"
            )
        val = float(self.u_parallax_px)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"u_parallax_px must be finite and >= 0, got {self.u_parallax_px}")
        object.__setattr__(self, "u_parallax_px", val)
        object.__setattr__(self, "reasons", [str(r) for r in self.reasons])

    def to_dict(self) -> dict[str, Any]:
        """Serialize parallax assessment to a JSON-safe dictionary."""
        return {
            "status": self.status,
            "u_parallax_px": self.u_parallax_px,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ParallaxAssessment:
        """Construct ParallaxAssessment from a dictionary."""
        return cls(
            status=data["status"],
            u_parallax_px=float(data["u_parallax_px"]),
            reasons=list(data.get("reasons", [])),
        )


def assess_parallax(
    used_anchors: Sequence[VirtualSensorSpec],
    anchor_rms_px: float,
    target_compensated_rms_px: float | None = None,
    *,
    ego_residual_r2: float | None = None,
    shake_threshold_px: float = 0.05,
    default_depth_uncertainty_beta: float = 0.5,
) -> ParallaxAssessment:
    """Evaluate anchor plane relations against measured camera translation for parallax risk."""
    rms = max(0.0, float(anchor_rms_px)) if math.isfinite(anchor_rms_px) else 0.0
    if not used_anchors:
        return ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0, reasons=[])

    unknown = [a for a in used_anchors if a.plane_relation == "UNKNOWN_DEPTH"]
    off_plane = [a for a in used_anchors if a.plane_relation == "OFF_PLANE_KNOWN_DEPTH"]

    if not unknown and not off_plane:
        return ParallaxAssessment(status="OK_COPLANAR", u_parallax_px=0.0, reasons=[])

    reasons: list[str] = []
    if unknown:
        ids = ", ".join(a.sensor_id for a in unknown)
        u_parallax = float(default_depth_uncertainty_beta * rms / math.sqrt(3.0))
        if rms > float(shake_threshold_px):
            reasons.append(
                f"UNKNOWN_DEPTH anchors ({ids}) active under camera motion ({rms:.3f} px RMS > {shake_threshold_px:.2f} px); "
                f"propagated Type B parallax uncertainty u_parallax={u_parallax:.3f} px."
            )
            has_tgt_rms = target_compensated_rms_px is not None and math.isfinite(
                target_compensated_rms_px
            )
            u_parallax_exceeded = bool(
                has_tgt_rms and u_parallax > 0.5 * max(float(target_compensated_rms_px), 1e-12)
            )
            r2_exceeded = bool(
                has_tgt_rms
                and float(target_compensated_rms_px) > float(shake_threshold_px)
                and ego_residual_r2 is not None
                and math.isfinite(ego_residual_r2)
                and float(ego_residual_r2) >= 0.35
            )
            if u_parallax_exceeded or r2_exceeded:
                if u_parallax_exceeded:
                    reasons.append(
                        f"Estimated parallax uncertainty ({u_parallax:.3f} px) exceeds 50% of compensated target RMS "
                        f"({float(target_compensated_rms_px):.3f} px)."
                    )
                if r2_exceeded:
                    reasons.append(
                        f"Compensated target residual correlates with ego-motion estimate "
                        f"(R^2={float(ego_residual_r2):.3f} >= 0.35), indicating uncompensated depth parallax."
                    )
                return ParallaxAssessment(
                    status="REJECTED_PARALLAX",
                    u_parallax_px=u_parallax,
                    reasons=reasons,
                )
            return ParallaxAssessment(
                status="DEGRADED_PARALLAX_UNVERIFIED",
                u_parallax_px=u_parallax,
                reasons=reasons,
            )

        reasons.append(
            f"UNKNOWN_DEPTH anchors ({ids}) have unverified co-planarity, though camera shake is <= {shake_threshold_px:.2f} px RMS."
        )
        return ParallaxAssessment(
            status="BOUNDED_OFF_PLANE",
            u_parallax_px=u_parallax,
            reasons=reasons,
        )

    # OFF_PLANE_KNOWN_DEPTH anchors only
    factors = [
        abs(float(a.depth_ratio_za_over_zt) - 1.0)
        if a.depth_ratio_za_over_zt is not None
        else float(default_depth_uncertainty_beta)
        for a in off_plane
    ]
    max_factor = max(factors) if factors else 0.0
    u_parallax = float(max_factor * rms / math.sqrt(3.0))
    ids = ", ".join(a.sensor_id for a in off_plane)
    reasons.append(
        f"OFF_PLANE_KNOWN_DEPTH anchors ({ids}) bounded with max |Za/Zt - 1|={max_factor:.3f}, "
        f"u_parallax={u_parallax:.3f} px."
    )
    if (
        target_compensated_rms_px is not None
        and math.isfinite(target_compensated_rms_px)
        and rms > float(shake_threshold_px)
        and u_parallax > 0.5 * max(float(target_compensated_rms_px), 1e-12)
    ):
        reasons.append(
            f"Bounded off-plane parallax ({u_parallax:.3f} px) exceeds 50% of compensated target RMS "
            f"({float(target_compensated_rms_px):.3f} px)."
        )
        return ParallaxAssessment(
            status="REJECTED_PARALLAX",
            u_parallax_px=u_parallax,
            reasons=reasons,
        )

    return ParallaxAssessment(
        status="BOUNDED_OFF_PLANE",
        u_parallax_px=u_parallax,
        reasons=reasons,
    )
