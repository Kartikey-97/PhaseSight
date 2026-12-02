"""Health check endpoint."""

from __future__ import annotations

import os
import sys
import cv2
import fastapi
import numpy as np
import scipy
from fastapi import APIRouter, Depends

from backend.deps import get_manager, get_storage
from backend.manager import MonitoringManager
from backend.schemas import HealthResponse
from phasesight.ml import get_model_card_info
from phasesight.storage import StorageManager

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
def get_health(
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> HealthResponse:
    """Return system readiness, component versions, ML load status, and active session status."""
    info = storage.get_db_info()
    card = get_model_card_info()
    demo_env = any(
        os.environ.get(var, "").strip().lower() in ("1", "true", "yes")
        for var in ("PHASESIGHT_HOSTED_DEMO", "PHASESIGHT_DEMO_MODE")
    )
    return HealthResponse(
        status="ok",
        python_version=sys.version.split()[0],
        versions={
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "cv2": cv2.__version__,
            "fastapi": fastapi.__version__,
        },
        active_session_id=manager.active_session_id,
        storage_ready=True,
        asset_count=info.get("asset_count", 0),
        run_count=info.get("run_count", 0),
        model_loaded=bool(card.get("artifact_loaded", False)),
        architecture=str(card.get("selected_model", "PhysicsRuleFallback")),
        hosted_demo_mode=demo_env,
    )
