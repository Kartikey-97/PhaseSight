"""Continuous monitoring session endpoints."""

from __future__ import annotations

import asyncio
from typing import Any
from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse

from backend.deps import get_client_id, get_manager, get_storage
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
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Check currently active session status scoped strictly to this browser workspace."""
    return sanitize_json(manager.get_active_session_info(storage, owner_id=client_id))


@router.post("/stop-active")
def stop_active_session_route(
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Force-stop only this workspace's currently active monitoring session."""
    return sanitize_json(
        manager.stop_active_session(storage, persist_run=False, owner_id=client_id)
    )


@router.post("/mesh/start", status_code=status.HTTP_201_CREATED)
def start_mesh_session(
    request: MeshSessionStartRequest,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Start a real-time V2 multi-sensor mesh monitoring session (M <= 8)."""
    session = manager.start_mesh_session(request, storage, owner_id=client_id)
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
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Fetch current V2 mesh session rolling telemetry or cached completed report."""
    session = manager.get_mesh_session(session_id, owner_id=client_id)
    if session is not None:
        session.touch_activity()
        return sanitize_json(session.get_rolling_telemetry(force=False))

    rep = manager.get_recent_mesh_report(session_id, owner_id=client_id)
    if rep is not None:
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
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Request reference T0 template re-capture on the next frame."""
    manager.recalibrate_mesh_session(session_id, owner_id=client_id)
    return {"status": "recalibration_requested", "session_id": session_id}


@router.post("/mesh/{session_id}/ods-freq")
def set_mesh_ods_frequency(
    session_id: str,
    request: MeshSessionOdsFreqRequest,
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Dynamically set or clear the pinned live ODS frequency for a V2 mesh session."""
    return sanitize_json(
        manager.set_mesh_ods_frequency(session_id, request.freq_hz, owner_id=client_id)
    )


@router.post("/mesh/{session_id}/snapshot")
def capture_mesh_snapshot(
    session_id: str,
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Save the current rolling mesh window as a persisted V2 mesh run without stopping."""
    return sanitize_json(
        manager.capture_mesh_snapshot(session_id, storage, owner_id=client_id)
    )


@router.post("/mesh/{session_id}/stop")
def stop_mesh_session(
    session_id: str,
    request: MeshSessionStopRequest | None = Body(default=None),
    storage: StorageManager = Depends(get_storage),
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> dict[str, Any]:
    """Stop active V2 mesh session and optionally persist final V2 mesh run."""
    persist_run = request.persist_run if request is not None else True
    result = manager.stop_mesh_session(
        session_id, storage, persist_run=persist_run, owner_id=client_id
    )
    return sanitize_json(result)


@router.get("/mesh/{session_id}/frame.jpg")
def get_mesh_latest_frame(
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
    client_id: str = Depends(get_client_id),
) -> Response:
    """Fetch the latest frame from this workspace's active V2 mesh session as JPEG."""
    session = manager.get_mesh_session(session_id, owner_id=client_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active mesh session '{session_id}' not found.",
        )

    adapter = manager.get_mesh_adapter(session_id, owner_id=client_id)
    jpeg_bytes = session.get_latest_frame_jpeg()
    if jpeg_bytes is None and adapter is not None:
        jpeg_bytes = adapter.get_latest_frame_jpeg()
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
    client_id: str = Depends(get_client_id),
) -> StreamingResponse:
    """Stream live multipart/x-mixed-replace JPEG feed from this workspace's V2 mesh session."""
    session = manager.get_mesh_session(session_id, owner_id=client_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Active mesh session '{session_id}' not found.",
        )

    adapter = manager.get_mesh_adapter(session_id, owner_id=client_id)
    if session.config.source_type in ("replay", "rtsp", "webcam") and adapter is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active video adapter for this mesh session.",
        )

    async def mjpeg_generator():
        try:
            while manager.get_mesh_session(session_id, owner_id=client_id) is session:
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
