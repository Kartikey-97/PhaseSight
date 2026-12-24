"""Video inspection, preview, and ROI validation endpoints."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from backend.deps import get_client_id, get_manager, get_storage
from phasesight.storage import StorageManager
from backend.manager import MonitoringManager
from backend.presets import get_preset, list_presets, resolve_video_path
from backend.schemas import (
    CheckROIsRequest,
    CheckROIsResponse,
    PresetResponse,
    StreamSnapshotRequest,
    VideoPreviewResponse,
)
from phasesight.monitoring.rtsp_adapter import grab_single_stream_frame
from phasesight.tracker import ROI, check_roi_texture, validate_rois

router = APIRouter(prefix="/videos", tags=["videos"])

_STREAM_TRANSCODE_LOCKS_GUARD = threading.Lock()
_STREAM_TRANSCODE_LOCKS: dict[str, threading.Lock] = {}


def _get_transcode_lock(key: str) -> threading.Lock:
    with _STREAM_TRANSCODE_LOCKS_GUARD:
        lock = _STREAM_TRANSCODE_LOCKS.get(key)
        if lock is None:
            if len(_STREAM_TRANSCODE_LOCKS) >= 256:
                idle_keys = [k for k, lk in _STREAM_TRANSCODE_LOCKS.items() if not lk.locked()]
                for k in idle_keys[: max(1, len(idle_keys) // 2)]:
                    _STREAM_TRANSCODE_LOCKS.pop(k, None)
            lock = threading.Lock()
            _STREAM_TRANSCODE_LOCKS[key] = lock
        return lock


async def stream_upload_to_path(
    upload: Any,
    dest_path: Path,
    max_upload_mb: int | None = None,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Stream a FastAPI/Starlette UploadFile to disk in chunks while enforcing PHASESIGHT_MAX_UPLOAD_MB."""
    limit_mb = (
        max(1, int(max_upload_mb))
        if max_upload_mb is not None
        else max(1, int(os.environ.get("PHASESIGHT_MAX_UPLOAD_MB", "150")))
    )
    limit_bytes = limit_mb * 1024 * 1024
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    bytes_written = 0
    try:
        with dest_path.open("wb") as fh:
            while True:
                chunk = await upload.read(chunk_size)
                if not chunk:
                    break
                bytes_written += len(chunk)
                if bytes_written > limit_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded video exceeds {limit_mb} MB limit — trim clip to 3-10 seconds and retry.",
                    )
                fh.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise
    return dest_path


def _extract_video_preview(video_path: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = float(count / fps) if fps > 0 and count > 0 else 0.0

        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError("Could not read first frame from video")

        # Use decoded upright pixel dimensions (honors phone rotation metadata via OpenCV orientation)
        height, width = int(frame.shape[0]), int(frame.shape[1])

        ret_png, buf = cv2.imencode(".png", frame)
        if not ret_png:
            raise ValueError("Could not encode frame to PNG")
        b64_png = base64.b64encode(buf.tobytes()).decode("ascii")

        return {
            "width": width,
            "height": height,
            "container_fps": fps,
            "frame_count": count,
            "duration_s": duration,
            "preview_png_base64": b64_png,
        }
    finally:
        cap.release()


def _normalize_uploaded_video(video_path: Path) -> Path:
    """Downscale oversized (>720p/1280px) or non-standard uploaded videos once at ingest to keep RAM bounded."""
    max_dim = max(480, int(os.environ.get("PHASESIGHT_MAX_UPLOAD_DIM", "1280")))
    max_frames = max(60, int(os.environ.get("PHASESIGHT_MAX_UPLOAD_FRAMES", "600")))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ret, frame = cap.read()
        if not ret or frame is None:
            return video_path
        h, w = int(frame.shape[0]), int(frame.shape[1])
        # Note: WebM/MKV clips often report total_frames <= 0; still normalize those to enforce max_frames cap!
        if max(w, h) <= max_dim and 0 < total_frames <= max_frames:
            return video_path

        scale = min(1.0, float(max_dim) / float(max(w, h)))
        out_w = max(2, int(round(w * scale)) & ~1)
        out_h = max(2, int(round(h * scale)) & ~1)
    finally:
        cap.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        norm_mp4 = video_path.with_name(f"{video_path.stem}.norm.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(video_path),
            "-vf",
            f"scale={out_w}:{out_h}",
            "-vframes",
            str(max_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-preset",
            "ultrafast",
            str(norm_mp4),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
        except subprocess.TimeoutExpired:
            norm_mp4.unlink(missing_ok=True)
            proc = None
        if proc is not None and proc.returncode == 0 and norm_mp4.exists() and norm_mp4.stat().st_size > 0:
            video_path.unlink(missing_ok=True)
            final_mp4 = video_path.with_suffix(".mp4")
            os.replace(norm_mp4, final_mp4)
            return final_mp4
        norm_mp4.unlink(missing_ok=True)

    # Lightweight OpenCV MJPG fallback when ffmpeg is absent
    norm_avi = video_path.with_name(f"{video_path.stem}.norm.avi")
    cap2 = cv2.VideoCapture(str(video_path))
    if not cap2.isOpened():
        return video_path
    writer = cv2.VideoWriter(
        str(norm_avi),
        cv2.VideoWriter_fourcc(*"MJPG"),
        min(max(fps, 1.0), 1000.0),
        (out_w, out_h),
    )
    if not writer.isOpened():
        cap2.release()
        return video_path
    written = 0
    try:
        while written < max_frames:
            ok, frm = cap2.read()
            if not ok or frm is None:
                break
            if frm.shape[1] != out_w or frm.shape[0] != out_h:
                frm = cv2.resize(frm, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(frm)
            written += 1
    finally:
        cap2.release()
        writer.release()
    if written > 0 and norm_avi.exists() and norm_avi.stat().st_size > 0:
        video_path.unlink(missing_ok=True)
        final_avi = video_path.with_suffix(".avi")
        os.replace(norm_avi, final_avi)
        return final_avi
    norm_avi.unlink(missing_ok=True)
    return video_path


def _check_rois_on_video(
    video_path: Path, target_roi: ROI, anchor_roi: ROI
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    try:
        ret, frame = cap.read()
        if not ret or frame is None:
            raise ValueError("Could not read first frame from video")

        errors = validate_rois(frame, target_roi, anchor_roi)
        has_t, t_std = check_roi_texture(frame, target_roi)
        has_a, a_std = check_roi_texture(frame, anchor_roi)

        return {
            "valid": len(errors) == 0,
            "target_texture_std": float(t_std),
            "anchor_texture_std": float(a_std),
            "errors": errors,
        }
    finally:
        cap.release()


@router.get("/presets", response_model=list[PresetResponse])
def get_presets() -> list[PresetResponse]:
    """List allowlisted video presets with availability status."""
    return list_presets()


def _prune_old_files(directory: Path, *, max_files: int = 25) -> None:
    """Keep ephemeral uploads/stream_cache bounded on Render free-tier disk."""
    try:
        if not directory.is_dir():
            return
        files = sorted(
            (p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[max_files:]:
            stale.unlink(missing_ok=True)
    except Exception:
        pass


@router.post("/preview", response_model=VideoPreviewResponse)
async def preview_video(
    request: Request,
    manager: MonitoringManager = Depends(get_manager),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> VideoPreviewResponse:
    """Generate preview metadata and base64 PNG of frame 0."""
    content_type = request.headers.get("content-type", "")
    preset_id: str | None = None
    upload_id: str | None = None
    file: UploadFile | None = None

    if "application/json" in content_type:
        try:
            body = await request.json()
            preset_id = body.get("preset_id")
            upload_id = body.get("upload_id")
        except Exception:
            pass
    else:
        try:
            form = await request.form()
            preset_id = form.get("preset_id")
            upload_id = form.get("upload_id")
            raw_file = form.get("file")
            if raw_file is not None and hasattr(raw_file, "filename") and hasattr(raw_file, "read"):
                file = raw_file
        except Exception:
            pass

    saved_upload_id = upload_id
    if file is not None and file.filename:
        saved_upload_id = f"upl_{uuid.uuid4().hex[:10]}"
        ext = Path(file.filename).suffix or ".mp4"
        dest_path = manager.uploads_dir / f"{saved_upload_id}{ext}"
        await stream_upload_to_path(file, dest_path)
        resolved_path = await asyncio.to_thread(_normalize_uploaded_video, dest_path)
        storage.register_upload(saved_upload_id, owner_id=client_id, filename=file.filename)
        _prune_old_files(manager.uploads_dir, max_files=25)
        preset_id = None
    else:
        if upload_id and not storage.can_access_upload(upload_id, client_id):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Upload '{upload_id}' not found.",
            )
        try:
            resolved_path = resolve_video_path(
                preset_id, upload_id, manager.uploads_dir
            )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            )

    try:
        meta = await asyncio.to_thread(_extract_video_preview, resolved_path)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode video preview: {exc}",
        )

    preset_info = get_preset(preset_id) if preset_id else None
    rec_fps = preset_info.get("recommended_fps_override") if preset_info else None
    def_target = preset_info.get("default_target_roi") if preset_info else None
    def_anchor = preset_info.get("default_anchor_roi") if preset_info else None

    return VideoPreviewResponse(
        upload_id=saved_upload_id,
        preset_id=preset_id,
        width=meta["width"],
        height=meta["height"],
        container_fps=meta["container_fps"],
        frame_count=meta["frame_count"],
        duration_s=meta["duration_s"],
        preview_png_base64=meta["preview_png_base64"],
        recommended_fps_override=rec_fps,
        default_target_roi=def_target,
        default_anchor_roi=def_anchor,
        frame_width=meta["width"],
        frame_height=meta["height"],
        fps=meta["container_fps"],
        total_frames=meta["frame_count"],
        preview_image_base64=meta["preview_png_base64"],
    )


@router.post("/check-rois", response_model=CheckROIsResponse)
async def check_rois(
    request: CheckROIsRequest, manager: MonitoringManager = Depends(get_manager)
) -> CheckROIsResponse:
    """Validate ROI geometry and visible surface texture on frame 0."""
    try:
        resolved_path = resolve_video_path(
            request.preset_id, request.upload_id, manager.uploads_dir
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        )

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

    try:
        result = await asyncio.to_thread(
            _check_rois_on_video, resolved_path, target_roi, anchor_roi
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        )

    return CheckROIsResponse(
        valid=result["valid"],
        target_texture_std=result["target_texture_std"],
        anchor_texture_std=result["anchor_texture_std"],
        errors=result["errors"],
    )


@router.post("/stream-snapshot", response_model=VideoPreviewResponse)
async def stream_snapshot(request: StreamSnapshotRequest) -> VideoPreviewResponse:
    """Grab a single JPEG snapshot from an RTSP/HTTP stream URL for ROI selection."""
    try:
        jpeg_bytes = await asyncio.to_thread(
            grab_single_stream_frame, request.stream_url, request.timeout_s
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        )

    decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to decode grabbed stream snapshot frame.",
        )
    height, width = decoded.shape[:2]
    data_url = f"data:image/jpeg;base64,{base64.b64encode(jpeg_bytes).decode('ascii')}"

    return VideoPreviewResponse(
        width=int(width),
        height=int(height),
        container_fps=30.0,
        frame_count=1,
        duration_s=0.0,
        preview_png_base64=data_url,
        frame_width=int(width),
        frame_height=int(height),
        fps=30.0,
        total_frames=1,
        preview_image_base64=data_url,
    )


def _fourcc_str(cap: cv2.VideoCapture) -> str:
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00").lower()


def _ensure_browser_stream(video_path: Path, cache_dir: Path) -> tuple[Path, str]:
    """Return a browser-playable (path, media_type) stream, caching transcoded copies."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    try:
        fourcc = _fourcc_str(cap)
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not np.isfinite(src_fps) or src_fps <= 0.0:
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    if video_path.suffix.lower() == ".mp4" and fourcc in {"avc1", "h264", "x264"} and src_fps <= 120.0:
        return video_path, "video/mp4"

    cache_dir.mkdir(parents=True, exist_ok=True)
    st = video_path.stat()
    key = hashlib.sha256(
        f"{video_path.resolve()}:{st.st_mtime_ns}:{st.st_size}:v1".encode("utf-8")
    ).hexdigest()[:16]

    target_mp4 = cache_dir / f"{key}.mp4"
    target_webm = cache_dir / f"{key}.webm"
    if target_mp4.exists() and target_mp4.stat().st_size > 0:
        return target_mp4, "video/mp4"
    if target_webm.exists() and target_webm.stat().st_size > 0:
        return target_webm, "video/webm"

    with _get_transcode_lock(key):
        if target_mp4.exists() and target_mp4.stat().st_size > 0:
            return target_mp4, "video/mp4"
        if target_webm.exists() and target_webm.stat().st_size > 0:
            return target_webm, "video/webm"
        return _transcode_browser_stream_locked(
            video_path, cache_dir, key, src_fps, total_frames, width, height, target_mp4, target_webm
        )


def _transcode_browser_stream_locked(
    video_path: Path,
    cache_dir: Path,
    key: str,
    src_fps: float,
    total_frames: int,
    width: int,
    height: int,
    target_mp4: Path,
    target_webm: Path,
) -> tuple[Path, str]:
    max_stream_frames = 300
    stride = max(1, total_frames // max_stream_frames) if total_frames > max_stream_frames else 1
    out_w = min(640, width) if width > 640 else width
    if width > 0 and height > 0:
        out_h = max(2, int(round(height * (out_w / float(width)))))
        out_w = max(2, out_w - (out_w % 2))
        out_h = max(2, out_h - (out_h % 2))
    else:
        out_w, out_h = 640, 360

    uniq = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_mp4 = cache_dir / f"{key}.{uniq}.part.mp4"
        pts_factor = src_fps / (30.0 * float(stride))
        vf_parts = []
        if stride > 1:
            vf_parts.append(f"select='not(mod(n\\,{stride}))'")
        vf_parts.append(f"scale={out_w}:{out_h}")
        vf_parts.append(f"setpts=({pts_factor:.6f})*PTS")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-threads",
            "1",
            "-i",
            str(video_path),
            "-vf",
            ",".join(vf_parts),
            "-r",
            "30",
            "-vframes",
            str(max_stream_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-preset",
            "ultrafast",
            str(tmp_mp4),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
        except subprocess.TimeoutExpired:
            tmp_mp4.unlink(missing_ok=True)
            proc = None
        if proc is not None and proc.returncode == 0 and tmp_mp4.exists() and tmp_mp4.stat().st_size > 0:
            os.replace(tmp_mp4, target_mp4)
            return target_mp4, "video/mp4"
        if tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)

    # macOS VideoToolbox H.264 (.mp4) + faststart when ffmpeg is unavailable locally.
    avconvert_bin = shutil.which("avconvert")
    if avconvert_bin:
        tmp_avc_raw = cache_dir / f"{key}.{uniq}.raw.mp4"
        tmp_fast_mp4 = cache_dir / f"{key}.{uniq}.fast.mp4"
        cap_avc = cv2.VideoCapture(str(video_path))
        writer_avc = (
            cv2.VideoWriter(
                str(tmp_avc_raw),
                cv2.VideoWriter_fourcc(*"avc1"),
                30.0,
                (out_w, out_h),
            )
            if cap_avc.isOpened()
            else None
        )
        if writer_avc is not None and writer_avc.isOpened():
            written_avc = 0
            idx_avc = 0
            try:
                while written_avc < max_stream_frames:
                    ok, frame = cap_avc.read()
                    if not ok or frame is None:
                        break
                    if idx_avc % stride == 0:
                        if frame.shape[1] != out_w or frame.shape[0] != out_h:
                            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                        writer_avc.write(frame)
                        written_avc += 1
                    idx_avc += 1
            finally:
                cap_avc.release()
                writer_avc.release()
            if written_avc > 0 and tmp_avc_raw.exists() and tmp_avc_raw.stat().st_size > 0:
                try:
                    proc_pass = subprocess.run(
                        [
                            avconvert_bin,
                            "--source",
                            str(tmp_avc_raw),
                            "--preset",
                            "PresetPassthrough",
                            "--output",
                            str(tmp_fast_mp4),
                            "--replace",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=90,
                    )
                except subprocess.TimeoutExpired:
                    tmp_fast_mp4.unlink(missing_ok=True)
                    proc_pass = None
                if proc_pass is not None and proc_pass.returncode == 0 and tmp_fast_mp4.exists() and tmp_fast_mp4.stat().st_size > 0:
                    tmp_avc_raw.unlink(missing_ok=True)
                    os.replace(tmp_fast_mp4, target_mp4)
                    return target_mp4, "video/mp4"
                tmp_fast_mp4.unlink(missing_ok=True)
                os.replace(tmp_avc_raw, target_mp4)
                return target_mp4, "video/mp4"
        else:
            if cap_avc.isOpened():
                cap_avc.release()
            if writer_avc is not None:
                writer_avc.release()
        tmp_avc_raw.unlink(missing_ok=True)
        tmp_fast_mp4.unlink(missing_ok=True)

    # OpenCV software VP80 fallback (.webm) when ffmpeg/libx264 and avc1 are unavailable.
    tmp_webm = cache_dir / f"{key}.{uniq}.part.webm"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not reopen video file: {video_path}")
    writer = cv2.VideoWriter(
        str(tmp_webm),
        cv2.VideoWriter_fourcc(*"VP80"),
        30.0,
        (out_w, out_h),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Unable to initialize browser stream encoder for {video_path.name}")

    written = 0
    idx = 0
    try:
        while written < max_stream_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % stride == 0:
                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
            idx += 1
    finally:
        cap.release()
        writer.release()

    if written == 0 or not tmp_webm.exists() or tmp_webm.stat().st_size == 0:
        tmp_webm.unlink(missing_ok=True)
        raise RuntimeError(f"Encoded empty stream for {video_path.name}")

    os.replace(tmp_webm, target_webm)
    return target_webm, "video/webm"


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int] | None:
    if not range_header or not range_header.startswith("bytes=") or file_size <= 0:
        return None
    spec = range_header[len("bytes=") :].split(",", 1)[0].strip()
    if "-" not in spec:
        return None
    start_s, end_s = spec.split("-", 1)
    if not start_s:
        suffix = int(end_s)
        if suffix <= 0:
            raise ValueError("Empty suffix range")
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else file_size - 1
    if start < 0 or start >= file_size or end < start:
        raise ValueError("Range outside file size")
    end = min(end, file_size - 1)
    return start, end


def _iter_file_chunks(path: Path, start: int, end: int, chunk_size: int = 65536):
    with open(path, "rb") as fh:
        fh.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            chunk = fh.read(min(chunk_size, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def _serve_range_file(path: Path, media_type: str, request: Request) -> Response:
    file_size = path.stat().st_size
    base_headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=3600",
    }
    range_header = request.headers.get("range")
    if range_header:
        try:
            parsed = _parse_range_header(range_header, file_size)
        except ValueError:
            return Response(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                headers={**base_headers, "Content-Range": f"bytes */{file_size}"},
            )
        if parsed is not None:
            start, end = parsed
            length = end - start + 1
            headers = {
                **base_headers,
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Content-Length": str(length),
                "Content-Type": media_type,
            }
            if request.method == "HEAD":
                return Response(
                    status_code=status.HTTP_206_PARTIAL_CONTENT,
                    headers=headers,
                    media_type=media_type,
                )
            return StreamingResponse(
                _iter_file_chunks(path, start, end),
                status_code=status.HTTP_206_PARTIAL_CONTENT,
                headers=headers,
                media_type=media_type,
            )

    headers = {
        **base_headers,
        "Content-Length": str(file_size),
    }
    if request.method == "HEAD":
        return Response(status_code=status.HTTP_200_OK, headers=headers, media_type=media_type)
    return StreamingResponse(
        _iter_file_chunks(path, 0, max(0, file_size - 1)),
        status_code=status.HTTP_200_OK,
        headers=headers,
        media_type=media_type,
    )


@router.api_route("/stream", methods=["GET", "HEAD"])
async def stream_video(
    request: Request,
    preset_id: str | None = None,
    upload_id: str | None = None,
    manager: MonitoringManager = Depends(get_manager),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> Response:
    if not preset_id and not upload_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either preset_id or upload_id must be provided.",
        )
    if upload_id and not storage.can_access_upload(upload_id, client_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Upload '{upload_id}' not found.",
        )
    try:
        video_path = resolve_video_path(preset_id, upload_id, manager.uploads_dir)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    cache_dir = manager.uploads_dir.parent / "stream_cache"
    try:
        stream_path, media_type = await asyncio.to_thread(_ensure_browser_stream, video_path, cache_dir)
        _prune_old_files(cache_dir, max_files=25)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return _serve_range_file(stream_path, media_type, request)


@router.api_route("/{video_id}/stream", methods=["GET", "HEAD"])
async def stream_video_by_id(
    video_id: str,
    request: Request,
    manager: MonitoringManager = Depends(get_manager),
    storage: StorageManager = Depends(get_storage),
    client_id: str = Depends(get_client_id),
) -> Response:
    from backend.presets import CURATED_PRESETS, _SAFE_UPLOAD_ID_RE

    if video_id in CURATED_PRESETS:
        return await stream_video(
            request=request,
            preset_id=video_id,
            upload_id=None,
            manager=manager,
            storage=storage,
            client_id=client_id,
        )
    if not _SAFE_UPLOAD_ID_RE.match(video_id):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid video_id '{video_id}'")
    is_upload = video_id.startswith("upl_") or (manager.uploads_dir / f"{video_id}.mp4").exists() or bool(
        list(manager.uploads_dir.glob(f"{video_id}.*"))
    )
    preset_id = None if is_upload else video_id
    upload_id = video_id if is_upload else None
    return await stream_video(
        request=request,
        preset_id=preset_id,
        upload_id=upload_id,
        manager=manager,
        storage=storage,
        client_id=client_id,
    )
