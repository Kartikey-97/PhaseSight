"""Sparse virtual sensor mesh contracts and trackers for PhaseSight V2."""

from .automesh import (
    AutoMeshProposal,
    ProposedSensorCandidate,
    propose_virtual_sensor_mesh,
)
from .dic import (
    DICTrackSample,
    Directional1DDICTracker,
    ICGNDICTracker,
    PyrLKTemplateTracker,
    UpsampledZNCCTemplateTracker,
    VirtualSensorTracker,
)
from .mesh import VirtualSensorMeshTracker, VirtualSensorTimeSeries
from .models import (
    VALID_CALIBRATION_LEVELS,
    VALID_DOF_MODES,
    VALID_PLANE_RELATIONS,
    VALID_SENSOR_ROLES,
    VALID_SHUTTER_MODES,
    VALID_TRACKER_ALGOS,
    AcquisitionMetadata,
    CameraCalibration,
    OdsResult,
    VirtualSensorSpec,
)
from .selector import (
    TEXTURE_DIRECTIONAL_1D,
    TEXTURE_ICGN_2D,
    TEXTURE_REJECTED_LOW_TEXTURE,
    TEXTURE_REJECTED_SATURATED,
    UNOBSERVABLE_APERTURE,
    TextureScore,
    resolve_sensor_subset,
    score_patch_texture,
    select_best_texture_core,
)

__all__ = [
    "AutoMeshProposal",
    "ProposedSensorCandidate",
    "TEXTURE_DIRECTIONAL_1D",
    "TEXTURE_ICGN_2D",
    "TEXTURE_REJECTED_LOW_TEXTURE",
    "TEXTURE_REJECTED_SATURATED",
    "UNOBSERVABLE_APERTURE",
    "VALID_CALIBRATION_LEVELS",
    "VALID_DOF_MODES",
    "VALID_PLANE_RELATIONS",
    "VALID_SENSOR_ROLES",
    "VALID_SHUTTER_MODES",
    "VALID_TRACKER_ALGOS",
    "AcquisitionMetadata",
    "CameraCalibration",
    "DICTrackSample",
    "Directional1DDICTracker",
    "ICGNDICTracker",
    "OdsResult",
    "PyrLKTemplateTracker",
    "TextureScore",
    "UpsampledZNCCTemplateTracker",
    "VirtualSensorMeshTracker",
    "VirtualSensorSpec",
    "VirtualSensorTimeSeries",
    "VirtualSensorTracker",
    "propose_virtual_sensor_mesh",
    "resolve_sensor_subset",
    "score_patch_texture",
    "select_best_texture_core",
]
