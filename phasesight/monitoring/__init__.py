"""PhaseSight Continuous Vibration Monitoring Engine.

Provides O(1) circular motion buffering, online rolling Welch PSD analysis,
thread-safe live session lifecycle orchestration, and paced video stream adapters.
Zero-coupling with web UI frameworks, FastAPI, or Matplotlib.
"""

from __future__ import annotations

from phasesight.monitoring.replay_adapter import PacedVideoReplayAdapter
from phasesight.monitoring.ring_buffer import (
    BufferSnapshot,
    MeshBufferSnapshot,
    MeshRingBuffer,
    RollingMotionBuffer,
)
from phasesight.monitoring.rolling_analysis import (
    MeshTelemetryPacket,
    RollingAnalysisResult,
    RollingAxisMetrics,
    RollingMeshAnalyzer,
    analyze_rolling_window,
    select_adaptive_nperseg,
)
from phasesight.monitoring.rtsp_adapter import LocalCameraAdapter, RtspStreamAdapter
from phasesight.monitoring.session import (
    MeshMonitoringConfig,
    MeshMonitoringSession,
    MonitoringConfig,
    MonitoringSession,
)

__all__ = [
    "BufferSnapshot",
    "RollingMotionBuffer",
    "MeshBufferSnapshot",
    "MeshRingBuffer",
    "RollingAxisMetrics",
    "RollingAnalysisResult",
    "MeshTelemetryPacket",
    "RollingMeshAnalyzer",
    "select_adaptive_nperseg",
    "analyze_rolling_window",
    "MonitoringConfig",
    "MonitoringSession",
    "MeshMonitoringConfig",
    "MeshMonitoringSession",
    "PacedVideoReplayAdapter",
    "RtspStreamAdapter",
    "LocalCameraAdapter",
]
