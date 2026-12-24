"""Single-session lifecycle manager for continuous monitoring."""

from __future__ import annotations

import collections
import dataclasses
import datetime
from pathlib import Path
import threading
from typing import Any
import uuid

from fastapi import HTTPException, status

from backend.presets import resolve_video_path, validate_client_media_path
from backend.schemas import MeshSessionStartRequest, SessionStartRequest
from phasesight.baseline import BaselineRecord, SpatialBaseline
from phasesight.monitoring.replay_adapter import PacedVideoReplayAdapter
from phasesight.monitoring.rtsp_adapter import (
    LocalCameraAdapter,
    RtspStreamAdapter,
    validate_stream_url,
)
from phasesight.monitoring.session import (
    MeshMonitoringConfig,
    MeshMonitoringSession,
    MonitoringConfig,
    MonitoringSession,
)
from phasesight.storage import StorageManager
from phasesight.tracker import ROI
from phasesight.virtual_sensors import CameraCalibration, VirtualSensorSpec


class MonitoringManager:
    """Thread-safe lifecycle manager enforcing a single active session (V1 or V2 mesh)."""

    def __init__(
        self,
        uploads_dir: Path | None = None,
        idle_timeout_s: float = 120.0,
        max_concurrent_mesh_sessions: int = 4,
    ) -> None:
        self._lock = threading.RLock()
        self.idle_timeout_s: float = float(idle_timeout_s)
        self.max_concurrent_mesh_sessions: int = max(1, int(max_concurrent_mesh_sessions))
        self.active_session: MonitoringSession | None = None
        self._v1_owner_id: str = "default"
        self._mesh_sessions: dict[
            str,
            tuple[
                MeshMonitoringSession,
                PacedVideoReplayAdapter | RtspStreamAdapter | LocalCameraAdapter | None,
                dict[str, Any],
                str,
            ],
        ] = {}
        self.active_mesh_session: MeshMonitoringSession | None = None
        self.active_adapter: (
            PacedVideoReplayAdapter | RtspStreamAdapter | LocalCameraAdapter | None
        ) = None
        self.active_metadata: dict[str, Any] = {}
        self.recent_reports: collections.deque[tuple[str, dict[str, Any]]] = (
            collections.deque(maxlen=20)
        )
        self.recent_mesh_reports: collections.deque[tuple[str, dict[str, Any], str]] = (
            collections.deque(maxlen=20)
        )
        self.uploads_dir = (
            uploads_dir.resolve() if uploads_dir else Path("data/storage/uploads").resolve()
        )
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    def _sync_compat_active_refs_locked(self) -> None:
        """Keep legacy single-session attributes synced to the most recent mesh session for test compat."""
        if self._mesh_sessions:
            last_sid = next(reversed(self._mesh_sessions))
            sess, adapter, meta, _ = self._mesh_sessions[last_sid]
            self.active_mesh_session = sess
            self.active_adapter = adapter
            self.active_metadata = meta
        else:
            self.active_mesh_session = None
            if self.active_session is None:
                self.active_adapter = None
                self.active_metadata = {}

    def _reap_stale_sessions_locked(self, storage: StorageManager | None = None) -> bool:
        """Stop and clear any monitoring session idle beyond idle_timeout_s without incoming frames/clients."""
        reaped = False
        stale_ids = [
            sid
            for sid, (sess, _ad, _meta, _own) in list(self._mesh_sessions.items())
            if sess.idle_seconds() >= self.idle_timeout_s
        ]
        for sid in stale_ids:
            sess, adapter, _meta, _own = self._mesh_sessions.pop(sid)
            if adapter is not None:
                try:
                    adapter.stop()
                except Exception:
                    pass
            try:
                sess.stop_and_persist(storage, persist_run=False)
            except Exception:
                pass
            reaped = True
        if stale_ids:
            self._sync_compat_active_refs_locked()

        if (
            self.active_session is not None
            and self.active_session.idle_seconds() >= self.idle_timeout_s
        ):
            v1_sess = self.active_session
            if self.active_adapter is not None and not self._mesh_sessions:
                try:
                    self.active_adapter.stop()
                except Exception:
                    pass
                self.active_adapter = None
            try:
                v1_sess.state = "STOPPED"
            except Exception:
                pass
            self.active_session = None
            if not self._mesh_sessions:
                self.active_metadata = {}
            reaped = True
        return reaped

    def reap_stale_sessions(self, storage: StorageManager | None = None) -> bool:
        """Public idle-reaper trigger called by health/session status endpoints."""
        with self._lock:
            return self._reap_stale_sessions_locked(storage)

    def get_active_session_info(
        self,
        storage: StorageManager | None = None,
        *,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Thread-safe lookup of active session scoped strictly to owner_id when provided."""
        with self._lock:
            self._reap_stale_sessions_locked(storage)
            if self.active_session is not None and (
                owner_id is None or self._v1_owner_id == owner_id
            ):
                return {
                    "active": True,
                    "mode": "v1_roi",
                    "session_id": self.active_session.config.session_id,
                    "state": self.active_session.state,
                    "source_type": self.active_session.config.source_type,
                    "metadata": dict(self.active_metadata),
                }
            for sid in reversed(list(self._mesh_sessions.keys())):
                sess, _adapter, meta, rec_owner = self._mesh_sessions[sid]
                if owner_id is not None and rec_owner != owner_id:
                    continue
                return {
                    "active": True,
                    "mode": "v2_mesh",
                    "session_id": sess.config.session_id,
                    "state": sess.state,
                    "source_type": sess.config.source_type,
                    "sensor_count": len(sess.config.sensors),
                    "metadata": dict(meta),
                }
            return {"active": False, "session_id": None, "mode": None}

    def stop_active_session(
        self,
        storage: StorageManager | None = None,
        *,
        persist_run: bool = False,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Cleanly terminate the active session owned by owner_id (never killing another user's session)."""
        with self._lock:
            target_sid: str | None = None
            for sid in reversed(list(self._mesh_sessions.keys())):
                _sess, _ad, _meta, rec_owner = self._mesh_sessions[sid]
                if owner_id is None or rec_owner == owner_id:
                    target_sid = sid
                    break
            if target_sid is not None:
                sess, adapter, _meta, rec_owner = self._mesh_sessions.pop(target_sid)
                if adapter is not None:
                    adapter.stop()
                report = sess.stop_and_persist(
                    storage, persist_run=bool(persist_run and storage is not None)
                )
                result = {
                    "stopped": True,
                    "mode": "v2_mesh",
                    "session_id": target_sid,
                    "run_id": report.get("run_id"),
                    "state": sess.state,
                    "report": report,
                }
                self.recent_mesh_reports.append((target_sid, result, rec_owner))
                self._sync_compat_active_refs_locked()
                return result

            if self.active_session is not None and (
                owner_id is None or self._v1_owner_id == owner_id
            ):
                sid = self.active_session.config.session_id
                if self.active_adapter is not None and not self._mesh_sessions:
                    self.active_adapter.stop()
                    self.active_adapter = None
                if persist_run and storage is not None:
                    return self.stop_session(sid, storage)
                self.active_session.state = "STOPPED"
                self.active_session = None
                if not self._mesh_sessions:
                    self.active_metadata = {}
                return {
                    "stopped": True,
                    "mode": "v1_roi",
                    "session_id": sid,
                    "run_id": None,
                    "state": "STOPPED",
                }

            return {"stopped": False, "mode": None, "session_id": None, "state": "IDLE"}

    @property
    def active_session_id(self) -> str | None:
        with self._lock:
            self._reap_stale_sessions_locked()
            if self.active_session is not None:
                return self.active_session.config.session_id
            if self._mesh_sessions:
                return next(reversed(self._mesh_sessions))
            return None

    def get_session(self, session_id: str) -> MonitoringSession | None:
        with self._lock:
            self._reap_stale_sessions_locked()
            if self.active_session and self.active_session.config.session_id == session_id:
                return self.active_session
            return None

    def get_mesh_session(
        self, session_id: str, *, owner_id: str | None = None
    ) -> MeshMonitoringSession | None:
        with self._lock:
            self._reap_stale_sessions_locked()
            entry = self._mesh_sessions.get(session_id)
            if entry is None:
                return None
            sess, _adapter, _meta, rec_owner = entry
            if owner_id is not None and rec_owner != owner_id:
                return None
            return sess

    def get_mesh_adapter(
        self, session_id: str, *, owner_id: str | None = None
    ) -> PacedVideoReplayAdapter | RtspStreamAdapter | LocalCameraAdapter | None:
        with self._lock:
            entry = self._mesh_sessions.get(session_id)
            if entry is None:
                return None
            _sess, adapter, _meta, rec_owner = entry
            if owner_id is not None and rec_owner != owner_id:
                return None
            return adapter

    def get_recent_mesh_report(
        self, session_id: str, *, owner_id: str | None = None
    ) -> dict[str, Any] | None:
        with self._lock:
            for cached_id, rep, rec_owner in self.recent_mesh_reports:
                if cached_id == session_id and (owner_id is None or rec_owner == owner_id):
                    return rep
            return None

    def start_session(
        self,
        request: SessionStartRequest,
        storage: StorageManager,
        base_dir: Path | None = None,
    ) -> MonitoringSession:
        """Initialize and start a monitoring session."""
        with self._lock:
            self._reap_stale_sessions_locked(storage)
            if self.active_session is not None or self.active_mesh_session is not None:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"A session is already active (id='{self.active_session_id}'). Stop it before starting a new one.",
                )

            session_id = request.session_id or f"sess_{uuid.uuid4().hex[:10]}"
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

            # Check for active baseline and scale calibration if asset_id is provided
            baseline_rec: BaselineRecord | None = None
            active_baseline_id: str | None = None
            asset_scale_calibration: dict[str, Any] | None = None
            if request.asset_id:
                asset_rec = storage.get_asset(request.asset_id)
                if asset_rec is not None:
                    asset_scale_calibration = asset_rec.scale_calibration
                stored_b = storage.get_latest_baseline_for_asset(request.asset_id)
                if stored_b:
                    baseline_rec = stored_b.baseline_record
                    active_baseline_id = stored_b.baseline_id

            resolved_scale_calibration = (
                request.scale_calibration.model_dump()
                if request.scale_calibration is not None
                else asset_scale_calibration
            )

            video_file_path: Path | None = None
            validated_stream_url: str | None = None
            if request.source_type == "video_replay":
                try:
                    video_file_path = resolve_video_path(
                        request.preset_id,
                        request.upload_id,
                        self.uploads_dir,
                        base_dir=base_dir,
                    )
                except Exception as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Failed to resolve replay video: {exc}",
                    )
            elif request.source_type == "rtsp_stream":
                if not request.stream_url:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="stream_url is required when source_type is 'rtsp_stream'.",
                    )
                try:
                    validated_stream_url = validate_stream_url(request.stream_url)
                except ValueError as exc:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=str(exc),
                    )
            elif request.source_type not in ("browser_webcam", "mock_stream"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported source_type '{request.source_type}'.",
                )

            if request.source_type == "browser_webcam":
                effective_fps_override = None
                timebase_source = "browser_media_time"
            elif request.source_type == "rtsp_stream":
                effective_fps_override = None
                timebase_source = "rtsp_arrival_clock"
            else:
                effective_fps_override = request.fps_override
                timebase_source = (
                    "explicit_fps_override"
                    if effective_fps_override is not None
                    else "measured"
                )

            config = MonitoringConfig(
                session_id=session_id,
                source_type=request.source_type,
                target_roi=target_roi,
                anchor_roi=anchor_roi,
                expected_fps=effective_fps_override or request.expected_fps,
                timebase_source=timebase_source,
                buffer_capacity=request.buffer_capacity,
                nperseg_override=request.nperseg_override,
                asset_id=request.asset_id,
                video_path=str(video_file_path)
                if video_file_path
                else validated_stream_url,
                baseline=baseline_rec,
                baseline_id=active_baseline_id,
                min_texture_std=request.min_texture_std,
                scale_calibration=resolved_scale_calibration,
            )

            session = MonitoringSession(config)

            adapter: PacedVideoReplayAdapter | RtspStreamAdapter | None = None
            if request.source_type == "video_replay" and video_file_path:
                adapter = PacedVideoReplayAdapter(
                    video_path=video_file_path,
                    session=session,
                    fps_override=request.fps_override,
                    playback_rate=request.playback_rate,
                    loop=request.loop,
                )
                adapter.start()
            elif request.source_type == "rtsp_stream" and validated_stream_url:
                adapter = RtspStreamAdapter(
                    stream_url=validated_stream_url,
                    session=session,
                )
                adapter.start()

            self.active_session = session
            self.active_adapter = adapter
            self.active_metadata = {
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "preset_id": request.preset_id,
                "upload_id": request.upload_id,
                "stream_url": validated_stream_url,
                "loop": request.loop,
                "playback_rate": request.playback_rate,
            }
            return session

    def recalibrate_session(self, session_id: str) -> None:
        """Trigger recalibration on the next frame."""
        with self._lock:
            session = self.get_session(session_id)
            if not session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active session '{session_id}' not found.",
                )
            session.request_recalibration()

    def stop_session(
        self, session_id: str, storage: StorageManager
    ) -> dict[str, Any]:
        """Stop active session, stop adapter, persist run, and clear active slot."""
        with self._lock:
            session = self.get_session(session_id)
            if not session:
                # Check recent reports cache
                for cached_id, rep in self.recent_reports:
                    if cached_id == session_id:
                        return {
                            "session_id": session_id,
                            "run_id": rep.get("run_id"),
                            "state": "PERSISTED",
                            "report": rep,
                        }
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active session '{session_id}' not found.",
                )

            # Stop replay adapter if running
            if self.active_adapter is not None:
                self.active_adapter.stop()
                self.active_adapter = None

            # Ensure asset exists in storage for foreign key integrity
            if not session.config.asset_id or not storage.get_asset(session.config.asset_id):
                fallback_id = session.config.asset_id or "quick_bench"
                if not storage.get_asset(fallback_id):
                    storage.create_asset(
                        name="Quick Bench Asset"
                        if fallback_id == "quick_bench"
                        else fallback_id,
                        target_roi=session.config.target_roi,
                        anchor_roi=session.config.anchor_roi,
                        expected_fps=session.config.expected_fps,
                        description="Auto-generated default asset for ad-hoc inspection sessions.",
                        asset_id=fallback_id,
                    )
                session.config = dataclasses.replace(
                    session.config, asset_id=fallback_id
                )

            report = session.stop_and_persist(storage)
            if not report.get("measured_fps") or report.get("measured_fps") <= 0:
                report["measured_fps"] = report.get("fps_used") or (
                    session.config.expected_fps if session.config.expected_fps else 30.0
                )
            report["fps_used"] = report["measured_fps"]
            if not report.get("timebase_source"):
                report["timebase_source"] = session.config.timebase_source
            if not report.get("timestamp_source"):
                report["timestamp_source"] = session.config.timebase_source
            run_id = report.get("run_id")

            self.recent_reports.append((session_id, report))
            self.active_session = None
            self.active_metadata = {}

            return {
                "session_id": session_id,
                "run_id": run_id,
                "state": "PERSISTED",
                "report": report,
            }

    def start_mesh_session(
        self,
        request: MeshSessionStartRequest,
        storage: StorageManager,
        base_dir: Path | None = None,
        *,
        owner_id: str = "default",
    ) -> MeshMonitoringSession:
        """Initialize and start a V2 real-time multi-sensor mesh monitoring session (M <= 8)."""
        eff_owner = str(owner_id or "default")
        with self._lock:
            self._reap_stale_sessions_locked(storage)
            owner_existing = [
                sid for sid, (_s, _a, _m, rec_own) in self._mesh_sessions.items() if rec_own == eff_owner
            ]
            if owner_existing or (self.active_session is not None and self._v1_owner_id == eff_owner):
                if request.force_replace:
                    self.stop_active_session(storage, persist_run=False, owner_id=eff_owner)
                else:
                    existing_id = owner_existing[-1] if owner_existing else self.active_session_id
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=f"A session is already active (id='{existing_id}'). Stop it before starting a new one.",
                    )
            if len(self._mesh_sessions) >= self.max_concurrent_mesh_sessions:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="All live monitoring slots are currently in use. Please try again shortly.",
                )

            session_id = request.session_id or f"mesh_sess_{uuid.uuid4().hex[:10]}"
            try:
                sensors = [VirtualSensorSpec.from_dict(s.model_dump()) for s in request.sensors]
            except ValueError as exc:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

            # Normalize source_type aliases ("video_replay" -> "replay", "rtsp_stream" -> "rtsp")
            raw_source = request.source_type
            source_type = (
                "replay"
                if raw_source == "video_replay"
                else ("rtsp" if raw_source == "rtsp_stream" else raw_source)
            )

            cal: CameraCalibration | None = None
            cal_id = request.calibration_id
            if request.calibration is not None:
                try:
                    cal = CameraCalibration.from_dict(request.calibration.model_dump())
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid calibration: {exc}")
                cal_id = cal.calibration_id
            elif cal_id:
                stored_cal = storage.get_calibration(cal_id, owner_id=eff_owner)
                if stored_cal is None:
                    raise HTTPException(status_code=404, detail=f"Calibration '{cal_id}' not found")
                cal = stored_cal.calibration

            spatial_baseline: SpatialBaseline | None = None
            if request.spatial_baseline_id:
                stored_sb = storage.get_spatial_baseline(
                    request.spatial_baseline_id, owner_id=eff_owner
                )
                if stored_sb is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Spatial baseline '{request.spatial_baseline_id}' not found",
                    )
                spatial_baseline = stored_sb.spatial_baseline

            nominal_rpm = request.nominal_rpm
            if nominal_rpm is None and request.asset_id:
                asset_rec = storage.get_asset(request.asset_id)
                if asset_rec is not None:
                    nominal_rpm = asset_rec.nominal_speed_rpm

            video_file_path: Path | None = None
            validated_stream_url: str | None = None
            if source_type == "replay":
                if request.upload_id and not storage.can_access_upload(request.upload_id, eff_owner):
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail=f"Upload '{request.upload_id}' not found.",
                    )
                if request.video_path:
                    try:
                        cand = validate_client_media_path(
                            request.video_path, self.uploads_dir, base_dir=base_dir
                        )
                    except ValueError as exc:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=str(exc),
                        )
                    if not cand.is_file():
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Replay video not found: {request.video_path}",
                        )
                    video_file_path = cand
                else:
                    try:
                        video_file_path = resolve_video_path(
                            request.preset_id,
                            request.upload_id,
                            self.uploads_dir,
                            base_dir=base_dir,
                        )
                    except Exception as exc:
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail=f"Failed to resolve replay video: {exc}",
                        )
            elif source_type == "rtsp":
                if not request.stream_url:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="stream_url is required when source_type is 'rtsp'.",
                    )
                try:
                    validated_stream_url = validate_stream_url(request.stream_url)
                except ValueError as exc:
                    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
            elif source_type not in ("browser_webcam", "webcam", "mock_stream"):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported source_type '{request.source_type}'.",
                )

            if source_type == "browser_webcam":
                effective_fps_override = None
                timebase_source = "browser_media_time"
            elif source_type in ("rtsp", "webcam"):
                effective_fps_override = None
                timebase_source = "rtsp_arrival_clock" if source_type == "rtsp" else "measured"
            else:
                effective_fps_override = request.fps_override
                timebase_source = (
                    "explicit_fps_override" if effective_fps_override is not None else "measured"
                )

            config = MeshMonitoringConfig(
                session_id=session_id,
                source_type=source_type,
                sensors=sensors,
                expected_fps=effective_fps_override or request.expected_fps,
                timebase_source=timebase_source,
                shutter_mode=request.shutter_mode,
                exposure_us=request.exposure_us,
                row_readout_us=request.row_readout_us,
                buffer_capacity=request.buffer_capacity,
                analysis_interval_s=request.analysis_interval_s,
                min_frame_stride=request.min_frame_stride,
                nperseg_override=request.nperseg_override,
                min_zncc=request.min_zncc,
                auto_expand_subset=request.auto_expand_subset,
                min_valid_frame_fraction=request.min_valid_frame_fraction,
                asset_id=request.asset_id,
                video_path=str(video_file_path) if video_file_path else validated_stream_url,
                calibration=cal,
                calibration_id=cal_id,
                spatial_baseline=spatial_baseline,
                spatial_baseline_id=request.spatial_baseline_id,
                nominal_rpm=nominal_rpm,
                pinned_ods_freq_hz=request.pinned_ods_freq_hz,
                sensor_groups=request.sensor_groups,
                owner_id=eff_owner,
            )

            session = MeshMonitoringSession(config)
            adapter: PacedVideoReplayAdapter | RtspStreamAdapter | LocalCameraAdapter | None = None
            if source_type == "replay" and video_file_path:
                adapter = PacedVideoReplayAdapter(
                    video_path=video_file_path,
                    session=session,
                    fps_override=request.fps_override,
                    playback_rate=request.playback_rate,
                    loop=request.loop,
                )
                adapter.start()
            elif source_type == "rtsp" and validated_stream_url:
                adapter = RtspStreamAdapter(
                    stream_url=validated_stream_url,
                    session=session,
                )
                adapter.start()
            elif source_type == "webcam":
                adapter = LocalCameraAdapter(
                    session=session,
                    device_index=request.webcam_device_index,
                    expected_fps=request.expected_fps,
                )
                adapter.start()

            meta = {
                "mode": "v2_mesh",
                "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "preset_id": request.preset_id,
                "upload_id": request.upload_id,
                "stream_url": validated_stream_url,
                "loop": request.loop,
                "playback_rate": request.playback_rate,
                "sensor_count": len(sensors),
            }
            self._mesh_sessions[session_id] = (session, adapter, meta, eff_owner)
            self._sync_compat_active_refs_locked()
            return session

    def set_mesh_ods_frequency(
        self, session_id: str, freq_hz: float | None, *, owner_id: str | None = None
    ) -> dict[str, Any]:
        """Dynamically change or clear the live ODS target frequency for a running mesh session."""
        with self._lock:
            session = self.get_mesh_session(session_id, owner_id=owner_id)
            if not session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active mesh session '{session_id}' not found.",
                )
            session.set_ods_frequency(freq_hz)
            telem = session.get_rolling_telemetry(force=True)
            return {"session_id": session_id, "pinned_ods_freq_hz": freq_hz, "telemetry": telem}

    def recalibrate_mesh_session(
        self, session_id: str, *, owner_id: str | None = None
    ) -> None:
        """Trigger V2 mesh reference re-capture on the next frame."""
        with self._lock:
            session = self.get_mesh_session(session_id, owner_id=owner_id)
            if not session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active mesh session '{session_id}' not found.",
                )
            session.request_recalibration()

    def capture_mesh_snapshot(
        self, session_id: str, storage: StorageManager, *, owner_id: str | None = None
    ) -> dict[str, Any]:
        """Persist current live mesh window as a V2 mesh_runs record while keeping the stream active."""
        with self._lock:
            session = self.get_mesh_session(session_id, owner_id=owner_id)
            if not session:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active mesh session '{session_id}' not found.",
                )
            return session.capture_snapshot(storage, persist_run=True)

    def stop_mesh_session(
        self,
        session_id: str,
        storage: StorageManager,
        *,
        persist_run: bool = True,
        owner_id: str | None = None,
    ) -> dict[str, Any]:
        """Stop active V2 mesh session and adapter, optionally persisting a V2 mesh run."""
        with self._lock:
            session = self.get_mesh_session(session_id, owner_id=owner_id)
            if not session:
                cached = self.get_recent_mesh_report(session_id, owner_id=owner_id)
                if cached is not None:
                    return cached
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Active mesh session '{session_id}' not found.",
                )

            sess, adapter, _meta, rec_owner = self._mesh_sessions.pop(session_id)
            if adapter is not None:
                adapter.stop()

            report = sess.stop_and_persist(storage, persist_run=persist_run)
            result = {
                "session_id": session_id,
                "run_id": report.get("run_id"),
                "state": sess.state,
                "report": report,
            }
            self.recent_mesh_reports.append((session_id, result, rec_owner))
            self._sync_compat_active_refs_locked()
            return result

    def shutdown(self) -> None:
        """Clean shutdown invoked during application lifespan termination."""
        with self._lock:
            for sid in list(self._mesh_sessions.keys()):
                sess, adapter, _meta, _own = self._mesh_sessions.pop(sid)
                if adapter is not None:
                    try:
                        adapter.stop()
                    except Exception:
                        pass
                try:
                    sess.mark_stopped()
                except Exception:
                    pass
            if self.active_adapter is not None:
                try:
                    self.active_adapter.stop()
                except Exception:
                    pass
                self.active_adapter = None
            if self.active_session is not None:
                self.active_session.state = "STOPPED"
                self.active_session = None
            self.active_mesh_session = None
            self.active_metadata = {}
