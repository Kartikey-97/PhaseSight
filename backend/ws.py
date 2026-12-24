"""WebSocket endpoints for binary ROI ingestion and live telemetry streaming."""

from __future__ import annotations

import asyncio
from collections import deque
import json
import math
import struct
import threading
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, status

from backend.deps import get_manager, normalize_client_id
from backend.manager import MonitoringManager
from backend.schemas import sanitize_json

router = APIRouter(prefix="/ws/v1/sessions", tags=["websockets"])
mesh_ws_router = APIRouter(prefix="/ws/v1/mesh", tags=["websockets"])

_MESH_PROGRESS_LOCK = threading.Lock()
_MESH_PROGRESS_EVENTS: dict[str, deque[dict[str, Any]]] = {}


def publish_mesh_progress(
    run_id: str,
    stage: str,
    frame_idx: int,
    total_frames: int,
    eta_s: float | None = None,
) -> None:
    """Record a mesh batch analysis progress event for connected WebSocket observers."""
    event = sanitize_json(
        {
            "run_id": run_id,
            "stage": stage,
            "frame_idx": int(frame_idx),
            "total_frames": int(total_frames),
            "eta_s": float(eta_s) if eta_s is not None else None,
        }
    )
    with _MESH_PROGRESS_LOCK:
        if run_id not in _MESH_PROGRESS_EVENTS and len(_MESH_PROGRESS_EVENTS) >= 128:
            oldest_key = next(iter(_MESH_PROGRESS_EVENTS))
            _MESH_PROGRESS_EVENTS.pop(oldest_key, None)
        buf = _MESH_PROGRESS_EVENTS.setdefault(run_id, deque(maxlen=64))
        buf.append(event)


def drain_mesh_progress(run_id: str) -> list[dict[str, Any]]:
    """Drain queued progress updates for one mesh run."""
    with _MESH_PROGRESS_LOCK:
        buf = _MESH_PROGRESS_EVENTS.get(run_id)
        if not buf:
            return []
        items = list(buf)
        buf.clear()
        return items


@mesh_ws_router.websocket("/{run_id}/progress")
async def websocket_mesh_progress(websocket: WebSocket, run_id: str) -> None:
    """Stream progress events for background/active V2 mesh batch runs."""
    await websocket.accept()
    completed = False
    try:
        while True:
            items = drain_mesh_progress(run_id)
            for item in items:
                await websocket.send_json(item)
                if item.get("stage") in ("completed", "failed"):
                    completed = True
                    return
            await asyncio.sleep(0.05)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if completed:
            with _MESH_PROGRESS_LOCK:
                _MESH_PROGRESS_EVENTS.pop(run_id, None)
        try:
            await websocket.close()
        except Exception:
            pass

HEADER_FORMAT = "<dIHHHHI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 24 bytes


@router.websocket("/{session_id}/ingest")
async def websocket_ingest(
    websocket: WebSocket,
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> None:
    """Ingest raw binary grayscale ROI crops from browser webcam."""
    session = manager.get_session(session_id)
    if not session:
        await websocket.close(code=4404, reason=f"Session '{session_id}' not found.")
        return

    if session.config.source_type != "browser_webcam":
        await websocket.close(
            code=4400,
            reason=f"Session source_type is '{session.config.source_type}', expected 'browser_webcam'.",
        )
        return

    await websocket.accept()

    expected_t_w = session.config.target_roi.width
    expected_t_h = session.config.target_roi.height
    expected_a_w = session.config.anchor_roi.width
    expected_a_h = session.config.anchor_roi.height

    try:
        while True:
            data = await websocket.receive_bytes()
            if len(data) < HEADER_SIZE:
                await websocket.send_json(
                    {
                        "type": "ingest_error",
                        "detail": f"Packet too short ({len(data)} < {HEADER_SIZE} header bytes)",
                    }
                )
                continue

            (
                media_time_s,
                seq_num,
                target_w,
                target_h,
                anchor_w,
                anchor_h,
                flags,
            ) = struct.unpack(HEADER_FORMAT, data[:HEADER_SIZE])

            target_bytes_len = target_w * target_h
            anchor_bytes_len = anchor_w * anchor_h
            expected_total_len = HEADER_SIZE + target_bytes_len + anchor_bytes_len

            if len(data) != expected_total_len:
                await websocket.send_json(
                    {
                        "type": "ingest_error",
                        "detail": f"Buffer length mismatch: got {len(data)}, expected {expected_total_len}",
                    }
                )
                continue

            if (
                target_w != expected_t_w
                or target_h != expected_t_h
                or anchor_w != expected_a_w
                or anchor_h != expected_a_h
            ):
                await websocket.send_json(
                    {
                        "type": "ingest_error",
                        "detail": (
                            f"ROI dimension mismatch: packet ({target_w}x{target_h}, {anchor_w}x{anchor_h}) "
                            f"!= config ({expected_t_w}x{expected_t_h}, {expected_a_w}x{expected_a_h})"
                        ),
                    }
                )
                continue

            # Flag bit 0: recalibration request
            if flags & 1:
                session.request_recalibration()

            t_payload = data[HEADER_SIZE : HEADER_SIZE + target_bytes_len]
            a_payload = data[HEADER_SIZE + target_bytes_len :]

            target_patch = np.frombuffer(t_payload, dtype=np.uint8).reshape(
                (target_h, target_w)
            )
            anchor_patch = np.frombuffer(a_payload, dtype=np.uint8).reshape(
                (anchor_h, anchor_w)
            )

            try:
                session.ingest_patches(target_patch, anchor_patch, media_time_s)
            except ValueError as val_err:
                await websocket.send_json(
                    {
                        "type": "ingest_error",
                        "detail": str(val_err),
                        "seq_num": seq_num,
                    }
                )
            except Exception as exc:
                await websocket.send_json(
                    {
                        "type": "ingest_error",
                        "detail": f"Ingestion error: {exc}",
                        "seq_num": seq_num,
                    }
                )

    except WebSocketDisconnect:
        pass
    except Exception:
        pass


@router.websocket("/{session_id}/telemetry")
async def websocket_telemetry(
    websocket: WebSocket,
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> None:
    """Stream live trace batches and periodic rolling spectral analysis updates."""
    session = manager.get_session(session_id)
    if not session:
        await websocket.close(code=4404, reason=f"Session '{session_id}' not found.")
        return

    await websocket.accept()
    session.increment_ws_clients()

    try:
        # Initial snapshot
        initial_telem = session.get_rolling_telemetry(force=True)
        if initial_telem:
            await websocket.send_json(
                sanitize_json({"type": "snapshot", **initial_telem})
            )

        while True:
            # 1. Drain trace points
            batch = session.drain_trace_batch()
            if batch:
                await websocket.send_json(
                    sanitize_json(
                        {
                            "type": "trace_batch",
                            "session_id": session_id,
                            "state": session.state,
                            "samples": batch,
                        }
                    )
                )

            # 2. Rolling spectral analysis update
            telem = session.get_rolling_telemetry(force=False)
            if telem:
                await websocket.send_json(
                    sanitize_json({"type": "rolling_update", **telem})
                )

            # 3. Check termination
            if session.state in ("STOPPED", "PERSISTED", "ERROR"):
                await websocket.send_json(
                    sanitize_json(
                        {
                            "type": "session_ended",
                            "session_id": session_id,
                            "state": session.state,
                            "error": session.error_message,
                        }
                    )
                )
                break

            await asyncio.sleep(0.10)

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        session.decrement_ws_clients()
        try:
            await websocket.close()
        except Exception:
            pass


MESH_FRAME_HEADER_FORMAT = "<dI"
MESH_FRAME_HEADER_SIZE = struct.calcsize(MESH_FRAME_HEADER_FORMAT)  # 12 bytes


def _mesh_telemetry_key(telem: dict[str, Any]) -> tuple[Any, ...]:
    seq = int(telem.get("seq", 0))
    warmup_bucket = int(telem.get("buffer_filled", 0)) // 8 if seq == 0 else -1
    return (
        seq,
        str(telem.get("state", "")),
        telem.get("active_ods_freq_hz"),
        telem.get("pinned_ods_freq_hz"),
        warmup_bucket,
    )


@router.websocket("/mesh/{session_id}")
async def websocket_mesh_session(
    websocket: WebSocket,
    session_id: str,
    manager: MonitoringManager = Depends(get_manager),
) -> None:
    """Bidirectional WebSocket for V2 mesh JPEG ingestion (webcam) + live telemetry streaming."""
    client_id = normalize_client_id(
        websocket.query_params.get("client_id")
        or websocket.headers.get("x-phasesight-client")
    )
    session = manager.get_mesh_session(session_id, owner_id=client_id)
    if session is None:
        await websocket.close(code=4404, reason=f"Mesh session '{session_id}' not found.")
        return

    await websocket.accept()
    session.increment_ws_clients()
    send_lock = asyncio.Lock()

    async def safe_send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_json(sanitize_json(payload))

    try:
        initial_telem = await asyncio.to_thread(session.get_rolling_telemetry, True)
        await safe_send_json({"type": "snapshot", **initial_telem})
        last_sent_key = _mesh_telemetry_key(initial_telem)

        async def recv_loop() -> None:
            while manager.get_mesh_session(session_id, owner_id=client_id) is session:
                msg = await websocket.receive()
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    return

                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    if session.config.source_type != "browser_webcam":
                        await safe_send_json(
                            {
                                "type": "ingest_error",
                                "detail": "Binary JPEG ingestion is only permitted for browser_webcam sessions.",
                            }
                        )
                        continue
                    session.touch_activity()
                    data = bytes(raw_bytes)
                    recalibrate = False
                    if len(data) >= 2 and data[:2] == b"\xff\xd8":
                        media_time_s = time.perf_counter()
                        jpeg_bytes = data
                    elif len(data) > MESH_FRAME_HEADER_SIZE:
                        media_time_s, flags = struct.unpack(
                            MESH_FRAME_HEADER_FORMAT,
                            data[:MESH_FRAME_HEADER_SIZE],
                        )
                        recalibrate = bool(flags & 1)
                        jpeg_bytes = data[MESH_FRAME_HEADER_SIZE:]
                        if not math.isfinite(media_time_s):
                            media_time_s = time.perf_counter()
                    else:
                        await safe_send_json(
                            {
                                "type": "ingest_error",
                                "detail": "Invalid mesh binary JPEG payload.",
                            }
                        )
                        continue

                    try:
                        await asyncio.to_thread(
                            session.ingest_jpeg,
                            jpeg_bytes,
                            media_time_s,
                            recalibrate=recalibrate,
                        )
                    except ValueError as val_err:
                        await safe_send_json(
                            {
                                "type": "ingest_error",
                                "detail": str(val_err),
                            }
                        )
                    except Exception as exc:
                        await safe_send_json(
                            {
                                "type": "ingest_error",
                                "detail": f"Mesh frame ingestion error: {exc}",
                            }
                        )
                    continue

                text_payload = msg.get("text")
                if text_payload is not None:
                    try:
                        cmd = json.loads(text_payload)
                    except Exception:
                        continue
                    if not isinstance(cmd, dict):
                        continue
                    cmd_type = cmd.get("type")
                    if cmd_type == "set_ods_freq":
                        freq_raw = cmd.get("freq_hz")
                        try:
                            freq_val = float(freq_raw) if freq_raw is not None else None
                            if freq_val is not None and (not math.isfinite(freq_val) or freq_val <= 0):
                                continue
                        except (TypeError, ValueError):
                            continue
                        session.set_ods_frequency(freq_val)
                        forced = await asyncio.to_thread(session.get_rolling_telemetry, True)
                        await safe_send_json({"type": "mesh_telemetry", **forced})
                    elif cmd_type == "recalibrate":
                        session.request_recalibration()

        async def send_loop() -> None:
            nonlocal last_sent_key
            while True:
                batch = session.drain_trace_batch()
                if batch:
                    await safe_send_json(
                        {
                            "type": "trace_batch",
                            "session_id": session_id,
                            "state": session.state,
                            "samples": batch,
                        }
                    )

                telem = await asyncio.to_thread(session.get_rolling_telemetry, False)
                cur_key = _mesh_telemetry_key(telem)
                if cur_key != last_sent_key:
                    last_sent_key = cur_key
                    await safe_send_json({"type": "mesh_telemetry", **telem})

                if session.state in ("STOPPED", "PERSISTED", "ERROR"):
                    await safe_send_json(
                        {
                            "type": "session_ended",
                            "session_id": session_id,
                            "state": session.state,
                            "error": session.error_message,
                        }
                    )
                    return

                await asyncio.sleep(0.10)

        recv_task = asyncio.create_task(recv_loop())
        send_task = asyncio.create_task(send_loop())
        done, pending = await asyncio.wait(
            {recv_task, send_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            try:
                task.result()
            except (WebSocketDisconnect, asyncio.CancelledError):
                pass

    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        session.decrement_ws_clients()
        try:
            await websocket.close()
        except Exception:
            pass
