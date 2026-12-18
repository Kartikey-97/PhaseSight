"""Two-layer diagnostic engine: Layer 1 spatial physics rules and Layer 2 ML fusion."""

from __future__ import annotations

from .fusion import PROVENANCE_TAG_LAYER2_ML, TwoLayerDiagnosticResult, run_two_layer_diagnostics
from .next_action import NextInspectionAction, build_next_inspection_plan
from .spatial_rules import (
    FaultHypothesis,
    PhysicalEvidenceItem,
    SpatialPhysicsReport,
    evaluate_spatial_physics,
)

__all__ = [
    "FaultHypothesis",
    "NextInspectionAction",
    "PROVENANCE_TAG_LAYER2_ML",
    "PhysicalEvidenceItem",
    "SpatialPhysicsReport",
    "TwoLayerDiagnosticResult",
    "build_next_inspection_plan",
    "evaluate_spatial_physics",
    "run_two_layer_diagnostics",
]
