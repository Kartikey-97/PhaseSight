"""Two-layer diagnostic engine: Layer 1 spatial physics rules and Layer 2 ML fusion."""

from __future__ import annotations

from .fusion import PROVENANCE_TAG_LAYER2_ML, TwoLayerDiagnosticResult, run_two_layer_diagnostics
from .spatial_rules import (
    FaultHypothesis,
    PhysicalEvidenceItem,
    SpatialPhysicsReport,
    evaluate_spatial_physics,
)

__all__ = [
    "FaultHypothesis",
    "PROVENANCE_TAG_LAYER2_ML",
    "PhysicalEvidenceItem",
    "SpatialPhysicsReport",
    "TwoLayerDiagnosticResult",
    "evaluate_spatial_physics",
    "run_two_layer_diagnostics",
]
