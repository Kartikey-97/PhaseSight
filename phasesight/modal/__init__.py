"""Multichannel spatial dynamics (CSD, Coherence, ODS, Basic FDD) for PhaseSight V2."""

from __future__ import annotations

from .csd import CrossSpectralResult, complete_csd_result_from_matrix, compute_csd_matrix
from .fdd import FddModeCandidate, FddResult, compute_basic_fdd
from .ods import compute_mac, extract_ods, ods_to_complex_vector
from .transient import (
    CampbellResult,
    MultipointStftResult,
    OrderCurve,
    ResonanceCrossing,
    build_campbell_analysis,
    compute_multipoint_stft,
    extract_transient_ods_at_time,
    project_target_displacements,
)
from .vibefield import VibeFieldResult, compute_vibefield

__all__ = [
    "CampbellResult",
    "CrossSpectralResult",
    "FddModeCandidate",
    "FddResult",
    "MultipointStftResult",
    "OrderCurve",
    "ResonanceCrossing",
    "VibeFieldResult",
    "build_campbell_analysis",
    "complete_csd_result_from_matrix",
    "compute_basic_fdd",
    "compute_csd_matrix",
    "compute_mac",
    "compute_multipoint_stft",
    "compute_vibefield",
    "extract_ods",
    "extract_transient_ods_at_time",
    "ods_to_complex_vector",
    "project_target_displacements",
]
