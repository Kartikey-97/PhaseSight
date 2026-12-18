from __future__ import annotations

from collections.abc import Callable
import ipaddress
import os
from pathlib import Path
import socket
import threading
import time
from typing import Any
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from phasesight.env import is_hosted_environment
from phasesight.monitoring.session import MonitoringSession

SUPPORTED_STREAM_SCHEMES = {"rtsp", "rtsps", "http", "https"}
SUPPORTED_LOCAL_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
DEFAULT_BACKOFF_SCHEDULE_S: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)
_BLOCKED_METADATA_HOSTS = {"169.254.169.254", "169.254.170.2", "metadata.google.internal", "metadata"}


def _redact_url(url: str) -> str:
    """Mask embedded credentials in RTSP/HTTP URLs before emitting errors or telemetry."""
    try:
        parsed = urlparse(url)
    except Exception:
        return url
    if parsed.username is None and parsed.password is None:
        return url
    host_part = parsed.hostname or ""
    if ":" in host_part and not host_part.startswith("["):
        host_part = f"[{host_part}]"
    port_part = f":{parsed.port}" if parsed.port is not None else ""
    return parsed._replace(netloc=f"***@{host_part}{port_part}").geturl()


def _check_ssrf_host(host: str | None, *, block_private: bool) -> None:
    if not host:
        return
    clean_host = host.strip().lower().strip("[]").rstrip(".")
    if clean_host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked metadata/link-local host in stream URL: '{host}'")
    try:
        ip = ipaddress.ip_address(clean_host)
        if ip.is_link_local or str(ip) in _BLOCKED_METADATA_HOSTS:
            raise ValueError(f"Blocked link-local IP in stream URL: '{host}'")
        if block_private and not ip.is_global:
            raise ValueError(f"Non-public IP stream URLs are blocked in hosted mode: '{host}'")
        return
    except ValueError as exc:
        if "Blocked" in str(exc) or "blocked" in str(exc):
            raise
    if block_private and (
        clean_host == "localhost" or clean_host.endswith(".local") or clean_host.endswith(".internal")
    ):
        raise ValueError(f"Local/internal hostnames are blocked in hosted mode: '{host}'")
    try:
        infos = socket.getaddrinfo(clean_host, None)
    except socket.gaierror as exc:
        if block_private:
            raise ValueError(f"Could not resolve stream host '{host}' in hosted mode.") from exc
        return
    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if ip.is_link_local or str(ip) in _BLOCKED_METADATA_HOSTS:
            raise ValueError(f"Resolved stream host '{host}' -> blocked link-local IP '{addr}'")
        if block_private and not ip.is_global:
            raise ValueError(f"Resolved stream host '{host}' -> non-public IP '{addr}' is blocked")


def validate_stream_url(stream_url: str) -> str:
    """Validate an RTSP/HTTP stream URL or existing local test video path."""
    cleaned = (stream_url or "").strip()
    if not cleaned:
        raise ValueError(
            "stream_url is required and must be an rtsp://, rtsps://, http://, https:// URL, "
            "or a local video file path."
        )

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    hosted = is_hosted_environment()

    if scheme in SUPPORTED_STREAM_SCHEMES:
        if not parsed.netloc or not parsed.hostname:
            raise ValueError(f"Stream URL '{cleaned}' is missing a host/netloc.")
        _check_ssrf_host(parsed.hostname, block_private=hosted)
        return cleaned

    if scheme == "file":
        if hosted:
            raise ValueError("file:// stream URLs are disabled in hosted mode.")
        candidate = Path(unquote(parsed.path))
        if candidate.is_file():
            return str(candidate)
        raise ValueError(f"Local file stream URL does not exist: {candidate}")

    if scheme == "":
        if hosted:
            raise ValueError("Local filesystem video paths are disabled in hosted mode.")
        candidate = Path(cleaned)
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_LOCAL_SUFFIXES:
            return str(candidate)
        raise ValueError(
            f"Unsupported stream_url '{cleaned}'. Provide rtsp://, rtsps://, http://, https://, "
            "or an existing local video file (.mp4/.avi/.mov/.mkv)."
        )

    raise ValueError(
        f"Unsupported stream protocol '{scheme}://'. Expected rtsp://, rtsps://, http://, or https://."
    )


def is_local_stream_source(validated_url: str) -> bool:
    """Return True if the validated stream source points to a local file on disk."""
    parsed = urlparse(validated_url)
    return parsed.scheme.lower() == "" and Path(validated_url).is_file()


def _open_capture(
    source: str,
    *,
    timeout_s: float | None = None,
    capture_factory: Callable[[str], Any] | None = None,
) -> Any:
    """Open an OpenCV capture preferring CAP_FFMPEG with clean fallback."""
    if capture_factory is not None:
        return capture_factory(source)

    cap = None
    ffmpeg_backend = getattr(cv2, "CAP_FFMPEG", None)
    if ffmpeg_backend is not None:
        try:
            cap = cv2.VideoCapture(source, ffmpeg_backend)
        except Exception:
            cap = None

    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        cap = cv2.VideoCapture(source)

    if cap is not None and cap.isOpened():
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        if timeout_s is not None:
            timeout_ms = max(500, int(float(timeout_s) * 1000))
            for prop_name in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
                prop_id = getattr(cv2, prop_name, None)
                if prop_id is not None:
                    try:
                        cap.set(prop_id, timeout_ms)
                    except Exception:
                        pass
    return cap


def grab_single_stream_frame(
    stream_url: str,
    timeout_s: float = 5.0,
    *,
    capture_factory: Callable[[str], Any] | None = None,
    jpeg_quality: int = 85,
) -> bytes:
    """Connect to an RTSP/HTTP/local stream briefly, decode one frame, and return JPEG bytes."""
    validated = validate_stream_url(stream_url)
    deadline = time.perf_counter() + max(0.25, float(timeout_s))
    cap = None
    try:
        cap = _open_capture(
            validated,
            timeout_s=timeout_s,
            capture_factory=capture_factory,
        )
        if cap is None or not cap.isOpened():
            raise RuntimeError(f"Unable to open camera stream '{_redact_url(validated)}'.")

        frame: np.ndarray | None = None
        while time.perf_counter() < deadline:
            ret, candidate = cap.read()
            if ret and candidate is not None and getattr(candidate, "size", 0) > 0:
                frame = candidate
                break
            time.sleep(0.02)

        if frame is None:
            raise RuntimeError(
                f"Timed out waiting for a video frame from '{_redact_url(validated)}' after {timeout_s:.1f}s."
            )

        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        )
        if not ok:
            raise RuntimeError("Failed to encode snapshot frame as JPEG.")
        return buf.tobytes()
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass


class RtspStreamAdapter:
    """Streams live frames from an RTSP/HTTP camera (or local video source) into MonitoringSession."""

    def __init__(
        self,
        stream_url: str,
        session: MonitoringSession,
        *,
        max_retries: int = 5,
        backoff_schedule_s: tuple[float, ...] = DEFAULT_BACKOFF_SCHEDULE_S,
        open_timeout_s: float = 5.0,
        capture_factory: Callable[[str], Any] | None = None,
        loop_local_file: bool = True,
    ) -> None:
        self.stream_url = validate_stream_url(stream_url)
        self.session = session
        self.max_retries = max(0, int(max_retries))
        self.backoff_schedule_s = tuple(float(x) for x in backoff_schedule_s) or DEFAULT_BACKOFF_SCHEDULE_S
        self.open_timeout_s = max(0.5, float(open_timeout_s))
        self._capture_factory = capture_factory
        self._is_local_file = (capture_factory is None) and is_local_stream_source(self.stream_url)
        self._loop_local_file = bool(loop_local_file)

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None

        self._reconnect_count: int = 0
        self._last_error: str | None = None
        self._frames_ingested: int = 0
        self._terminated_due_to_error: bool = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def frames_ingested(self) -> int:
        with self._lock:
            return self._frames_ingested

    def start(self) -> None:
        """Start RTSP capture loop in a background daemon thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._terminated_due_to_error = False
        self._thread = threading.Thread(
            target=self._run_loop, name="RtspStreamAdapter", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the stream thread to stop and wait for termination."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_latest_frame_jpeg(self, quality: int = 75) -> bytes | None:
        """Encode the most recent received frame as JPEG bytes for live MJPEG preview."""
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()

        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        return buf.tobytes() if ok else None

    def _backoff_delay(self, retry_index: int) -> float:
        idx = min(retry_index, len(self.backoff_schedule_s) - 1)
        return self.backoff_schedule_s[idx]

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._last_error = message

    def _run_loop(self) -> None:
        retries_in_streak = 0
        cap: Any | None = None
        local_frame_idx = 0
        local_wall_start: float | None = None
        local_fps: float = 30.0

        try:
            while not self._stop_event.is_set():
                if cap is None or not cap.isOpened():
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                        cap = None

                    cap = _open_capture(
                        self.stream_url,
                        timeout_s=self.open_timeout_s,
                        capture_factory=self._capture_factory,
                    )
                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            try:
                                cap.release()
                            except Exception:
                                pass
                            cap = None
                        err = f"Failed to connect to stream '{_redact_url(self.stream_url)}'."
                        self._record_error(err)
                        if retries_in_streak >= self.max_retries:
                            self._terminated_due_to_error = True
                            self.session.mark_error(
                                f"{err} Exhausted {self.max_retries} reconnect retries."
                            )
                            break
                        delay = self._backoff_delay(retries_in_streak)
                        retries_in_streak += 1
                        with self._lock:
                            self._reconnect_count += 1
                        if self._stop_event.wait(timeout=delay):
                            break
                        continue

                    if self._is_local_file:
                        fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                        local_fps = fps_val if fps_val > 0 and np.isfinite(fps_val) else 30.0
                        local_frame_idx = 0
                        local_wall_start = time.perf_counter()

                if self._is_local_file and local_wall_start is not None:
                    target_wall_t = local_wall_start + (local_frame_idx / local_fps)
                    sleep_s = target_wall_t - time.perf_counter()
                    if sleep_s > 0 and self._stop_event.wait(timeout=sleep_s):
                        break

                ret, frame = cap.read()
                if not ret or frame is None or getattr(frame, "size", 0) == 0:
                    if self._is_local_file and self._loop_local_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret_rewind, frame_rewind = cap.read()
                        if ret_rewind and frame_rewind is not None and getattr(frame_rewind, "size", 0) > 0:
                            frame = frame_rewind
                        else:
                            self._is_local_file = False
                            frame = None
                    else:
                        frame = None

                if frame is None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    err = f"Stream frame read interrupted on '{_redact_url(self.stream_url)}'."
                    self._record_error(err)
                    if retries_in_streak >= self.max_retries:
                        self._terminated_due_to_error = True
                        self.session.mark_error(
                            f"{err} Exhausted {self.max_retries} reconnect retries."
                        )
                        break
                    delay = self._backoff_delay(retries_in_streak)
                    retries_in_streak += 1
                    with self._lock:
                        self._reconnect_count += 1
                    if self._stop_event.wait(timeout=delay):
                        break
                    continue

                retries_in_streak = 0
                local_frame_idx += 1
                arrival_t = time.perf_counter()

                with self._lock:
                    self._latest_frame = frame
                    self._frames_ingested += 1

                self.session.ingest_frame(frame, timestamp_s=arrival_t)
        except Exception as exc:
            self._record_error(str(exc))
            self._terminated_due_to_error = True
            self.session.mark_error(f"RTSP stream error: {exc}")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


class LocalCameraAdapter:
    """Streams live frames from a local OpenCV camera device into MonitoringSession / MeshMonitoringSession."""

    def __init__(
        self,
        session: Any,
        *,
        device_index: int = 0,
        expected_fps: float = 30.0,
        width: int | None = None,
        height: int | None = None,
        capture_factory: Callable[[int], Any] | None = None,
    ) -> None:
        self.session = session
        self.device_index = int(device_index)
        self.expected_fps = max(1.0, float(expected_fps))
        self.width = int(width) if width is not None else None
        self.height = int(height) if height is not None else None
        self._capture_factory = capture_factory

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._frames_ingested: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start local OpenCV camera capture loop in a background daemon thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="LocalCameraAdapter", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal local camera capture thread to stop and wait."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def get_latest_frame_jpeg(self, quality: int = 75) -> bytes | None:
        """Encode the most recent camera frame as JPEG bytes for live preview."""
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()

        ok, buf = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        )
        return buf.tobytes() if ret_ok(ok) else None

    def _run_loop(self) -> None:
        cap = (
            self._capture_factory(self.device_index)
            if self._capture_factory is not None
            else cv2.VideoCapture(self.device_index)
        )
        try:
            if cap is None or not cap.isOpened():
                self.session.mark_error(f"Unable to open local webcam device {self.device_index}.")
                return
            if self.width is not None:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            if self.height is not None:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.expected_fps)

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None or getattr(frame, "size", 0) == 0:
                    if self._stop_event.wait(timeout=0.02):
                        break
                    continue
                t_now = time.perf_counter()
                with self._lock:
                    self._latest_frame = frame
                    self._frames_ingested += 1
                self.session.ingest_frame(frame, t_now)
        except Exception as exc:
            self.session.mark_error(f"Local webcam error: {exc}")
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


def ret_ok(ok: bool) -> bool:
    return bool(ok)
