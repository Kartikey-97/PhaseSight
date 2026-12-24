"""PhaseSight V2 geometric calibration endpoints (intrinsics & planar homography)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from backend.deps import get_client_id, get_manager, get_storage
from backend.manager import MonitoringManager
from backend.presets import resolve_video_path, validate_client_media_path
from backend.schemas import (
    IntrinsicsCalibrationRequest,
    PlanarCalibrationRequest,
    sanitize_json,
)
from phasesight.calibration import (
    CalibrationGeometryError,
    calibrate_camera_intrinsics,
    compute_local_jacobian,
    fit_planar_homography,
)
from phasesight.storage import StorageManager

router = APIRouter(prefix="/calibrations", tags=["calibrations"])


def _load_calibration_frames(
    req: IntrinsicsCalibrationRequest, uploads_dir: Path
) -> list[np.ndarray]:
    if req.frame_paths:
        frames: list[np.ndarray] = []
        for raw_p in req.frame_paths:
            try:
                p = validate_client_media_path(raw_p, uploads_dir)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            if not p.is_file():
                raise HTTPException(status_code=400, detail=f"Calibration image not found: {raw_p}")
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise HTTPException(status_code=400, detail=f"Could not decode image: {raw_p}")
            frames.append(img)
        return frames

    if req.video_path:
        try:
            v_path = validate_client_media_path(req.video_path, uploads_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not v_path.is_file():
            raise HTTPException(status_code=400, detail=f"Video file not found: {req.video_path}")
    else:
        try:
            v_path = resolve_video_path(req.preset_id, req.upload_id, uploads_dir)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Could not open video: {v_path}")

    sampled: list[np.ndarray] = []
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        step = max(1, total // max(1, req.max_views))
        idx = 0
        while len(sampled) < req.max_views:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                sampled.append(gray)
            idx += 1
    finally:
        cap.release()
    return sampled


@router.post("/intrinsics")
def create_intrinsics_calibration(
    request: IntrinsicsCalibrationRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Run checkerboard intrinsic calibration K/D and persist the CameraCalibration."""
    if request.asset_id and storage.get_asset(request.asset_id) is None:
        raise HTTPException(status_code=404, detail=f"Asset '{request.asset_id}' not found")
    if request.upload_id and not storage.can_access_upload(request.upload_id, client_id):
        raise HTTPException(status_code=404, detail=f"Upload '{request.upload_id}' not found")
    frames = _load_calibration_frames(request, manager.uploads_dir)
    try:
        cal = calibrate_camera_intrinsics(
            frames,
            board_size=request.board_size,
            square_size_mm=request.square_size_mm,
            camera_id=request.camera_id,
            calibration_id=request.calibration_id,
            min_valid_views=request.min_valid_views,
            max_reprojection_rmse_px=request.max_reprojection_rmse_px,
            fix_k3=request.fix_k3,
        )
    except CalibrationGeometryError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    try:
        stored = storage.save_calibration(cal, asset_id=request.asset_id, owner_id=client_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    return sanitize_json(
        {
            "calibration": cal.to_dict(),
            "reprojection_rmse_px": cal.reprojection_rmse_px,
            "stored": stored.to_dict(),
        }
    )


@router.post("/planar")
def create_planar_calibration(
    request: PlanarCalibrationRequest,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Fit target-plane homography H_px_to_mm, verify RMSE <= gate, and persist."""
    if request.asset_id and storage.get_asset(request.asset_id) is None:
        raise HTTPException(status_code=404, detail=f"Asset '{request.asset_id}' not found")
    intrinsics = None
    if request.intrinsics_id:
        intr_rec = storage.get_calibration(request.intrinsics_id, owner_id=client_id)
        if intr_rec is None:
            raise HTTPException(
                status_code=404,
                detail=f"Intrinsics calibration '{request.intrinsics_id}' not found",
            )
        intrinsics = intr_rec.calibration

    try:
        cal = fit_planar_homography(
            request.image_points_px,
            request.world_points_mm,
            calibration_id=request.calibration_id,
            intrinsics=intrinsics,
            max_reprojection_rmse_px=request.max_reprojection_rmse_px,
            physical_scale_rel_unc=request.physical_scale_rel_unc,
            plane_label=request.plane_label,
        )
        centroid = np.mean(np.asarray(request.image_points_px, dtype=np.float64), axis=0)
        sample_j = compute_local_jacobian((float(centroid[0]), float(centroid[1])), cal)
        sample_scale = float(np.sqrt(0.5 * np.sum(sample_j * sample_j)))
    except CalibrationGeometryError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    try:
        stored = storage.save_calibration(cal, asset_id=request.asset_id, owner_id=client_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))
    return sanitize_json(
        {
            "calibration": cal.to_dict(),
            "sample_jacobian_mm_per_px": sample_j.tolist(),
            "sample_scale_mm_per_px": sample_scale,
            "stored": stored.to_dict(),
        }
    )


@router.get("")
def list_calibrations(
    asset_id: str | None = Query(default=None),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> list[dict[str, Any]]:
    """List persisted V2 calibrations scoped to this browser workspace."""
    return sanitize_json(
        [
            rec.to_dict()
            for rec in storage.list_calibrations(asset_id=asset_id, owner_id=client_id)
        ]
    )


@router.get("/{calibration_id}")
def get_calibration(
    calibration_id: str,
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Retrieve a persisted V2 calibration by ID."""
    rec = storage.get_calibration(calibration_id, owner_id=client_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Calibration '{calibration_id}' not found")
    return sanitize_json(rec.to_dict())
