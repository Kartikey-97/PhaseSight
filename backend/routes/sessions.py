"""Continuous monitoring session endpoints."""

from __future__ import annotations

import asyncio
from typing import Any
from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse

from backend.deps import get_manager, get_storage
from backend.manager import MonitoringManager
from backend.schemas import (
    MeshSessionOdsFreqRequest,
    MeshSessionStartRequest,
    MeshSessionStopRequest,
    SessionStartRequest,
    SessionStopResponse,
    sanitize_json,
)
from phasesight.storage import StorageManager

router = APIRouter(prefix="/sessions", tags=["sessions"])


@router.get("/active")
def get_active_session(
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Check currently active session status across V1 ROI and V2 mesh modes."""
    manager.reap_stale_sessions(storage)
    if manager.active_session is not None:
        return {
            "active": True,
            "mode": "v1_roi",
            "session_id": manager.active_session.config.session_id,
            "state": manager.active_session.state,
            "source_type": manager.active_session.config.source_type,
            "metadata": manager.active_metadata,
        }
    if manager.active_mesh_session is not None:
        return {
            "active": True,
            "mode": "v2_mesh",
            "session_id": manager.active_mesh_session.config.session_id,
            "state": manager.active_mesh_session.state,
            "source_type": manager.active_mesh_session.config.source_type,
            "sensor_count": len(manager.active_mesh_session.config.sensors),
            "metadata": manager.active_metadata,
        }
    return {"active": False, "session_id": None, "mode": None}


@router.post("/stop-active")
def stop_active_session_route(
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Force-stop whichever monitoring session is currently active (orphaned or explicit)."""
    return sanitize_json(manager.stop_active_session(storage, persist_run=False))


@router.post("/mesh/start", status_code=status.HTTP_201_CREATED)
def start_mesh_session(
    request: MeshSessionStartRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Start a real-time V2 multi-sensor mesh monitoring session (M <= 8)."""
    session = manager.start_mesh_session(request, storage)
    return {
        "session_id": session.config.session_id,
        "state": session.state,
        "source_type": session.config.source_type,
        "mode": "v2_mesh",
        "sensor_count": len(session.config.sensors),
    }


@router.get("/mesh/{session_id}")
def get_mesh_session_info(
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Fetch current V2 mesh session rolling telemetry or cached completed report."""
    session = manager.get_mesh_session(session_id)
    if session is not None:
        session.touch_activity()
        return sanitize_json(session.get_rolling_telemetry(force=False))

    for cached_id, rep in manager.recent_mesh_reports:
        if cached_id == session_id:
            return sanitize_json(
                {
                    "session_id": session_id,
                    "state": "PERSISTED",
                    "report": rep.get("report"),
                    "run_id": rep.get("run_id"),
                }
            )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Mesh session '{session_id}' not found.",
    )


@router.post("/mesh/{session_id}/recalibrate")
def recalibrate_mesh_session(
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Request reference T0 template re-capture on the next frame."""
    manager.recalibrate_mesh_session(session_id)
    return {"status": "recalibration_requested", "session_id": session_id}


@router.post("/mesh/{session_id}/ods-freq")
def set_mesh_ods_frequency(
    session_id: str,
    request: MeshSessionOdsFreqRequest,
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Dynamically set or clear the pinned live ODS frequency for a V2 mesh session."""
    return sanitize_json(manager.set_mesh_ods_frequency(session_id, request.freq_hz))


@router.post("/mesh/{session_id}/snapshot")
def capture_mesh_snapshot(
    session_id: str,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Save the current rolling mesh window as a persisted V2 mesh run without stopping."""
    return sanitize_json(manager.capture_mesh_snapshot(session_id, storage))


@router.post("/mesh/{session_id}/stop")
def stop_mesh_session(
    session_id: str,
    request: MeshSessionStopRequest | None = Body(default=None),
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Stop active V2 mesh session and optionally persist final V2 mesh run."""
    persist_run = request.persist_run if request is not None else True
    result = manager.stop_mesh_session(session_id, storage, persist_run=persist_run)
    return sanitize_json(result)


@router.get("/mesh/{session_id}/frame.jpg")
def get_mesh_latest_frame(
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> Response:
    """Fetch the latest frame from an active V2 mesh session as JPEG."""
    session = manager.get_mesh_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active mesh session '{session_id}' not found.",
        )

    jpeg_bytes = session.get_latest_frame_jpeg()
    if jpeg_bytes is None and manager.active_adapter is not None:
        jpeg_bytes = manager.active_adapter.get_latest_frame_jpeg()
    if not jpeg_bytes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frame not available yet.",
        )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/mesh/{session_id}/mjpeg")
def stream_mesh_mjpeg(
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> StreamingResponse:
    """Stream live multipart/x-mixed-replace JPEG feed from an active V2 mesh session."""
    session = manager.get_mesh_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active mesh session '{session_id}' not found.",
        )

    adapter = manager.active_adapter
    if session.config.source_type in ("replay", "rtsp", "webcam") and adapter is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active video adapter for this mesh session.",
        )

    async def mjpeg_generator():
        try:
            while manager.active_mesh_session is session:
                if adapter is not None and not adapter.is_running:
                    break
                jpeg = session.get_latest_frame_jpeg()
                if jpeg is None and adapter is not None:
                    jpeg = adapter.get_latest_frame_jpeg()
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.05)
        except (asyncio.CancelledError, GeneratorExit):
            pass

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@router.post("", status_code=status.HTTP_201_CREATED)
def start_session(
    request: SessionStartRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> dict[str, Any]:
    """Start a new continuous monitoring session."""
    session = manager.start_session(request, storage)
    return {
        "session_id": session.config.session_id,
        "state": session.state,
        "source_type": session.config.source_type,
    }


@router.get("/{session_id}")
def get_session_info(
    session_id: str, manager: MonitoringManager = Depends(get_manager)
) -> dict[str, Any]:
    """Fetch current session telemetry or cached completed report."""
    session = manager.get_session(session_id)
    if session:
        session.touch_activity()
        telem = session.get_rolling_telemetry(force=False)
        return sanitize_json(telem)

    for cached_id, report in manager.recent_reports:
        if cached_id == session_id:
            return sanitize_json(
                {
                    "session_id": session_id,
                    "state": "PERSISTED",
                    "report": report,
                }
            )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Session '{session_id}' not found.",
    )


@router.post("/{session_id}/recalibrate")
def recalibrate_session(
    session_id: str, manager: MonitoringManager = Depends(get_manager)
) -> dict[str, Any]:
    """Request zero-offset recalibration on the next ingested frame."""
    manager.recalibrate_session(session_id)
    return {"status": "recalibration_requested", "session_id": session_id}


@router.post("/{session_id}/stop", response_model=SessionStopResponse)
def stop_session(
    session_id: str,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
) -> SessionStopResponse:
    """Stop active session and persist inspection run to storage."""
    result = manager.stop_session(session_id, storage)
    return SessionStopResponse(
        session_id=result["session_id"],
        run_id=result["run_id"],
        state=result["state"],
        report=sanitize_json(result["report"]),
    )


@router.get("/{session_id}/frame.jpg")
def get_latest_frame(
    session_id: str, manager: MonitoringManager = Depends(get_manager)
) -> Response:
    """Fetch the latest frame from the video replay adapter as JPEG."""
    session = manager.get_session(session_id)
    if not session or not manager.active_adapter:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active video replay stream for this session.",
        )

    jpeg_bytes = manager.active_adapter.get_latest_frame_jpeg()
    if not jpeg_bytes:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Frame not available yet.",
        )

    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/{session_id}/mjpeg")
def stream_mjpeg(
    session_id: str, manager: MonitoringManager = Depends(get_manager)
) -> StreamingResponse:
    """Stream live multipart/x-mixed-replace JPEG video feed."""
    session = manager.get_session(session_id)
    if not session or not manager.active_adapter:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active video replay stream for this session.",
        )

    adapter = manager.active_adapter

    async def mjpeg_generator():
        try:
            while (
                manager.active_session_id == session_id
                and adapter.is_running
            ):
                jpeg = adapter.get_latest_frame_jpeg()
                if jpeg:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                await asyncio.sleep(0.05)  # ~20 FPS emission
        except (asyncio.CancelledError, GeneratorExit):
            pass

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )
