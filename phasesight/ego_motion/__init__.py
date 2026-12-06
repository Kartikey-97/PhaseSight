"""Multi-anchor camera ego-motion compensation and parallax gating for PhaseSight V2."""

from .compensator import EgoMotionResult, EgoMotionTier, compensate_ego_motion
from .parallax import (
    VALID_PARALLAX_BOUND_KINDS,
    VALID_PARALLAX_STATUSES,
    ParallaxAssessment,
    ParallaxBoundKind,
    assess_parallax,
)

__all__ = [
    "EgoMotionResult",
    "EgoMotionTier",
    "ParallaxAssessment",
    "ParallaxBoundKind",
    "VALID_PARALLAX_BOUND_KINDS",
    "VALID_PARALLAX_STATUSES",
    "assess_parallax",
    "compensate_ego_motion",
]
