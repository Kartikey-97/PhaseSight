"""Asset management endpoints."""

from __future__ import annotations

from typing import Any
from fastapi import APIRouter, Depends, HTTPException, status

from backend.deps import get_storage
from backend.schemas import AssetCreateRequest, AssetResponse, AssetUpdateRequest
from phasesight.storage import AssetRecord, StorageManager
from phasesight.tracker import ROI

router = APIRouter(prefix="/assets", tags=["assets"])


def _to_asset_response(
    asset: AssetRecord, storage: StorageManager
) -> AssetResponse:
    """Serialize an AssetRecord with its latest baseline and run count."""
    baseline = storage.get_latest_baseline_for_asset(asset.asset_id)
    run_count = len(storage.list_inspection_runs(asset_id=asset.asset_id, limit=1000))
    return AssetResponse(
        asset_id=asset.asset_id,
        name=asset.name,
        description=asset.description,
        nominal_speed_rpm=asset.nominal_speed_rpm,
        target_roi=asset.target_roi,
        anchor_roi=asset.anchor_roi,
        expected_fps=asset.expected_fps,
        scale_calibration=asset.scale_calibration,
        created_at=asset.created_at,
        updated_at=asset.updated_at,
        active_baseline=baseline.to_dict() if baseline else None,
        run_count=run_count,
    )


@router.get("", response_model=list[AssetResponse])
def list_assets(storage: StorageManager = Depends(get_storage)) -> list[AssetResponse]:
    """List all registered assets."""
    return [_to_asset_response(a, storage) for a in storage.list_assets()]


@router.post("", response_model=AssetResponse, status_code=status.HTTP_201_CREATED)
def create_asset(
    request: AssetCreateRequest, storage: StorageManager = Depends(get_storage)
) -> AssetResponse:
    """Create a new machine asset."""
    target_roi = ROI(
        x=request.target_roi.x,
        y=request.target_roi.y,
        width=request.target_roi.width,
        height=request.target_roi.height,
    )
    anchor_roi = ROI(
        x=request.anchor_roi.x,
        y=request.anchor_roi.y,
        width=request.anchor_roi.width,
        height=request.anchor_roi.height,
    )
    scale_dict = (
        request.scale_calibration.model_dump()
        if request.scale_calibration is not None
        else None
    )
    try:
        rec = storage.create_asset(
            name=request.name,
            target_roi=target_roi,
            anchor_roi=anchor_roi,
            expected_fps=request.expected_fps,
            description=request.description,
            nominal_speed_rpm=request.nominal_speed_rpm,
            scale_calibration=scale_dict,
            asset_id=request.asset_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return _to_asset_response(rec, storage)


@router.get("/{asset_id}", response_model=AssetResponse)
def get_asset(
    asset_id: str, storage: StorageManager = Depends(get_storage)
) -> AssetResponse:
    """Fetch an asset by ID with its latest baseline and run count."""
    a = storage.get_asset(asset_id)
    if not a:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{asset_id}' not found.",
        )
    return _to_asset_response(a, storage)


@router.patch("/{asset_id}", response_model=AssetResponse)
def update_asset(
    asset_id: str,
    request: AssetUpdateRequest,
    storage: StorageManager = Depends(get_storage),
) -> AssetResponse:
    """Update asset metadata, ROIs, or persisted 2-point scale calibration."""
    existing = storage.get_asset(asset_id)
    if not existing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{asset_id}' not found.",
        )

    scale_provided = "scale_calibration" in request.model_fields_set
    scale_dict = (
        request.scale_calibration.model_dump()
        if scale_provided and request.scale_calibration is not None
        else None
    )
    clear_scale = scale_provided and request.scale_calibration is None

    try:
        updated = storage.update_asset(
            asset_id=asset_id,
            name=request.name,
            description=request.description,
            nominal_speed_rpm=request.nominal_speed_rpm,
            target_roi=request.target_roi.to_xywh_dict() if request.target_roi else None,
            anchor_roi=request.anchor_roi.to_xywh_dict() if request.anchor_roi else None,
            expected_fps=request.expected_fps,
            scale_calibration=scale_dict,
            clear_scale_calibration=clear_scale,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    return _to_asset_response(updated, storage)


@router.delete("/{asset_id}")
def delete_asset(
    asset_id: str, storage: StorageManager = Depends(get_storage)
) -> dict[str, Any]:
    """Delete asset and its cascaded baselines and runs (protects system-seeded benchmark assets)."""
    if asset_id == "portable_rotor_bench":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="System-seeded benchmark asset 'portable_rotor_bench' cannot be deleted.",
        )
    deleted = storage.delete_asset(asset_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset '{asset_id}' not found.",
        )
    return {"status": "deleted", "asset_id": asset_id}
