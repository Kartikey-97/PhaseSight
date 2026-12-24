import { useEffect, useRef, useState, useCallback } from "react";
import { WS_BASE } from "./config";
import { getPhaseSightClientId } from "./clientSession";
import type {
  BaselineAssessment,
  MeshLiveTraceSampleV2,
  MeshTelemetryPacketV2,
  RollingUpdate,
  ScaleCalibration,
  SessionReport,
  SpectralMetrics,
  TelemetrySnapshot,
  TraceSample,
} from "./types";

const TERMINAL_WS_CLOSE_CODES = new Set([1000, 4400, 4404]);
const MAX_WS_RECONNECT_ATTEMPTS = 6;

function wsBackoffDelayMs(attempt: number): number {
  return 1000 * 2 ** Math.min(attempt, 3);
}

type JsonObj = Record<string, unknown>;

function asObj(val: unknown): JsonObj | null {
  return typeof val === "object" && val !== null ? (val as JsonObj) : null;
}

interface UseTelemetrySocketOptions {
  sessionId: string | null;
  onSnapshot?: (snapshot: TelemetrySnapshot) => void;
  onTraceBatch?: (samples: TraceSample[]) => void;
  onRollingUpdate?: (update: RollingUpdate) => void;
  onSessionEnded?: (report?: SessionReport) => void;
  onError?: (err: Event | Error) => void;
}

export function normalizeTraceSample(raw: unknown): TraceSample {
  const s = asObj(raw) ?? {};
  const t = s.t ?? s.timestamp_s ?? 0;
  const rel_dx_px = s.rel_dx_px ?? s.relative_dx_px ?? 0;
  const rel_dy_px = s.rel_dy_px ?? s.relative_dy_px ?? 0;
  const target_corr = s.target_corr ?? s.target_response ?? 0.8;
  const anchor_corr = s.anchor_corr ?? s.anchor_response ?? 0.8;
  const raw_target_dx = s.raw_target_dx ?? s.target_dx_px ?? 0;
  const raw_target_dy = s.raw_target_dy ?? s.target_dy_px ?? 0;
  const raw_anchor_dx = s.raw_anchor_dx ?? s.anchor_dx_px ?? 0;
  const raw_anchor_dy = s.raw_anchor_dy ?? s.anchor_dy_px ?? 0;
  return {
    t: Number(t),
    rel_dx_px: Number.isNaN(Number(rel_dx_px)) ? 0 : Number(rel_dx_px),
    rel_dy_px: Number.isNaN(Number(rel_dy_px)) ? 0 : Number(rel_dy_px),
    target_corr: Number(target_corr),
    anchor_corr: Number(anchor_corr),
    raw_target_dx: Number(raw_target_dx),
    raw_target_dy: Number(raw_target_dy),
    raw_anchor_dx: Number(raw_anchor_dx),
    raw_anchor_dy: Number(raw_anchor_dy),
  };
}

function normalizeRollingUpdate(raw: unknown, sessionId: string): RollingUpdate {
  const data = asObj(raw) ?? {};
  const xAxisObj = asObj(data.x_axis);
  const yAxisObj = asObj(data.y_axis);

  const xMetrics = (data.x_metrics as SpectralMetrics | null | undefined) || (
    xAxisObj
      ? ({
          ...xAxisObj,
          frequencies: data.frequencies_hz,
          psd: data.x_psd,
          nyquist_hz: data.nyquist_hz,
          usable_max_hz: data.usable_max_hz,
        } as unknown as SpectralMetrics)
      : null
  );

  const yMetrics = (data.y_metrics as SpectralMetrics | null | undefined) || (
    yAxisObj
      ? ({
          ...yAxisObj,
          frequencies: data.frequencies_hz,
          psd: data.y_psd,
          nyquist_hz: data.nyquist_hz,
          usable_max_hz: data.usable_max_hz,
        } as unknown as SpectralMetrics)
      : null
  );

  const req = typeof data.required_warmup_samples === "number" ? data.required_warmup_samples : 512;
  const warmupObj = asObj(data.warmup_progress);
  const filled =
    typeof data.buffer_filled === "number"
      ? data.buffer_filled
      : typeof warmupObj?.filled_samples === "number"
        ? warmupObj.filled_samples
        : 0;
  const pct =
    typeof warmupObj?.percentage === "number"
      ? warmupObj.percentage
      : typeof data.warmup_progress === "number"
        ? Math.round(data.warmup_progress * 100)
        : req > 0
          ? Math.min(100, Math.round((filled / req) * 100))
          : 100;

  const warmupProgress = {
    filled_samples: filled,
    required_samples: req,
    percentage: pct,
  };

  let baselineAssessment: BaselineAssessment | null = null;
  const rawBa = asObj(data.baseline_assessment);
  if (rawBa) {
    const rawOverall = typeof rawBa.overall_status === "string" ? rawBa.overall_status : undefined;
    const rawStatus = typeof rawBa.status === "string" ? rawBa.status : undefined;
    const status = (rawOverall || rawStatus || "NORMAL").toUpperCase();
    const triggerFeatures = Array.isArray(rawBa.triggered_features)
      ? (rawBa.triggered_features as string[])
      : Array.isArray(rawBa.trigger_features)
        ? (rawBa.trigger_features as string[])
        : [];
    let maxZ = typeof rawBa.max_z_score === "number" ? rawBa.max_z_score : undefined;
    const deviations = asObj(rawBa.deviations);
    if (maxZ === undefined && deviations) {
      maxZ = 0;
      for (const devRaw of Object.values(deviations)) {
        const dev = asObj(devRaw);
        if (!dev) continue;
        const rawScore = Number(dev.z_robust ?? dev.z_score ?? 0);
        const z = Number.isFinite(rawScore) ? Math.abs(rawScore) : 0;
        if (z > maxZ) maxZ = z;
      }
    }
    baselineAssessment = {
      ...(rawBa as unknown as BaselineAssessment),
      status: rawStatus || status,
      overall_status: status,
      max_z_score: maxZ ?? 0,
      triggered_features: triggerFeatures,
      trigger_features: triggerFeatures,
    };
  }

  return {
    message_type: "rolling_update",
    session_id: typeof data.session_id === "string" ? data.session_id : sessionId,
    seq: typeof data.seq === "number" ? data.seq : 0,
    state: (typeof data.state === "string" ? data.state : "BUFFERING") as RollingUpdate["state"],
    warmup_progress: warmupProgress,
    measured_fps: typeof data.measured_fps === "number" ? data.measured_fps : undefined,
    timebase_source: typeof data.timebase_source === "string" ? data.timebase_source : undefined,
    timing_status: typeof data.timing_status === "string" ? data.timing_status : undefined,
    jitter_ratio: typeof data.jitter_ratio === "number" ? data.jitter_ratio : undefined,
    dropped_frames: typeof data.dropped_frames === "number" ? data.dropped_frames : undefined,
    x_metrics: xMetrics,
    y_metrics: yMetrics,
    baseline_assessment: baselineAssessment,
    scale_calibration: (data.scale_calibration as ScaleCalibration | null | undefined) ?? null,
    warnings: Array.isArray(data.warnings) ? (data.warnings as string[]) : [],
    timestamp: Date.now(),
  };
}

export function useTelemetrySocket({
  sessionId,
  onSnapshot,
  onTraceBatch,
  onRollingUpdate,
  onSessionEnded,
  onError,
}: UseTelemetrySocketOptions) {
  const [connectedSid, setConnectedSid] = useState<string | null>(null);
  const [telemetryState, setTelemetryState] = useState<{
    sid: string | null;
    update: RollingUpdate | null;
    samples: TraceSample[];
  }>({
    sid: null,
    update: null,
    samples: [],
  });
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);

  const callbacksRef = useRef({
    onSnapshot,
    onTraceBatch,
    onRollingUpdate,
    onSessionEnded,
    onError,
  });

  useEffect(() => {
    callbacksRef.current = {
      onSnapshot,
      onTraceBatch,
      onRollingUpdate,
      onSessionEnded,
      onError,
    };
  });

  const closeSocketOnly = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onopen = null;
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.onmessage = null;
      try {
        if (
          wsRef.current.readyState === WebSocket.OPEN ||
          wsRef.current.readyState === WebSocket.CONNECTING
        ) {
          wsRef.current.close();
        }
      } catch {
        // Ignore close error
      }
      wsRef.current = null;
    }
  }, []);

  const cleanup = useCallback(() => {
    closeSocketOnly();
    setConnectedSid(null);
  }, [closeSocketOnly]);

  useEffect(() => {
    closeSocketOnly();
    if (!sessionId || typeof window === "undefined") {
      return;
    }

    let isSubscribed = true;
    let attempt = 0;

    function connect() {
      if (!sessionId || !isSubscribed) return;
      const activeSid = sessionId;
      const url = `${WS_BASE}/ws/v1/sessions/${encodeURIComponent(activeSid)}/telemetry`;
      const ws = new WebSocket(url);
      wsRef.current = ws;

      ws.onopen = () => {
        if (!isSubscribed) return;
        attempt = 0;
        setConnectedSid(activeSid);
      };

      ws.onmessage = (event) => {
        if (!isSubscribed) return;
        try {
          const data = asObj(JSON.parse(String(event.data)));
          if (!data) return;
          const msgType = data.type || data.message_type;

          if (msgType === "snapshot") {
            const raw = data.latest_update ?? data;
            const normalized = normalizeRollingUpdate(raw, activeSid);
            const rawRecent = Array.isArray(data.recent_samples) ? data.recent_samples : [];
            const normalizedSamples = rawRecent.map(normalizeTraceSample);
            setTelemetryState((prev) => ({
              sid: activeSid,
              update: normalized,
              samples: normalizedSamples.length
                ? normalizedSamples
                : prev.sid === activeSid
                  ? prev.samples
                  : [],
            }));
            callbacksRef.current.onSnapshot?.({
              message_type: "snapshot",
              type: "snapshot",
              session_id: activeSid,
              state: typeof data.state === "string" ? data.state : "ACTIVE",
              source_type: typeof data.source_type === "string" ? data.source_type : "unknown",
              target_roi: data.target_roi as TelemetrySnapshot["target_roi"],
              anchor_roi: data.anchor_roi as TelemetrySnapshot["anchor_roi"],
              latest_update: normalized,
              recent_samples: normalizedSamples,
            });
          } else if (msgType === "trace_batch") {
            const rawBatch = Array.isArray(data.samples) ? data.samples : [];
            const batch = rawBatch.map(normalizeTraceSample);
            if (batch.length) {
              setTelemetryState((prev) => ({
                sid: activeSid,
                update: prev.sid === activeSid ? prev.update : null,
                samples: batch,
              }));
              callbacksRef.current.onTraceBatch?.(batch);
            }
          } else if (msgType === "rolling_update") {
            const normalizedUpdate = normalizeRollingUpdate(data, activeSid);
            setTelemetryState((prev) => ({
              sid: activeSid,
              update: normalizedUpdate,
              samples: prev.sid === activeSid ? prev.samples : [],
            }));
            callbacksRef.current.onRollingUpdate?.(normalizedUpdate);
          } else if (msgType === "session_ended") {
            isSubscribed = false;
            callbacksRef.current.onSessionEnded?.(
              data.report as SessionReport | undefined,
            );
            cleanup();
          }
        } catch (err) {
          console.error("Telemetry message parse error:", err);
        }
      };

      ws.onerror = (e) => {
        if (!isSubscribed) return;
        callbacksRef.current.onError?.(e);
      };

      ws.onclose = (event) => {
        if (!isSubscribed) return;
        setConnectedSid((prev) => (prev === activeSid ? null : prev));
        if (
          TERMINAL_WS_CLOSE_CODES.has(event.code) ||
          attempt >= MAX_WS_RECONNECT_ATTEMPTS
        ) {
          return;
        }
        const delayMs = wsBackoffDelayMs(attempt);
        attempt += 1;
        reconnectTimeoutRef.current = setTimeout(() => {
          if (isSubscribed) connect();
        }, delayMs);
      };
    }

    connect();

    return () => {
      isSubscribed = false;
      closeSocketOnly();
    };
  }, [sessionId, cleanup, closeSocketOnly]);

  const isConnected = Boolean(sessionId && connectedSid === sessionId);
  const latestUpdate =
    sessionId && telemetryState.sid === sessionId ? telemetryState.update : null;
  const latestSamples =
    sessionId && telemetryState.sid === sessionId ? telemetryState.samples : [];

  return {
    isConnected,
    latestUpdate,
    latestSamples,
    disconnect: cleanup,
  };
}

export interface UseMeshTelemetrySocketOptions {
  sessionId: string | null;
  onSnapshot?: (packet: MeshTelemetryPacketV2) => void;
  onTraceBatch?: (samples: MeshLiveTraceSampleV2[]) => void;
  onTelemetry?: (packet: MeshTelemetryPacketV2) => void;
  onSessionEnded?: (info: { session_id: string; state: string; error?: string | null }) => void;
  onIngestError?: (detail: string) => void;
  onError?: (err: Event | Error) => void;
}

export function useMeshTelemetrySocket({
  sessionId,
  onSnapshot,
  onTraceBatch,
  onTelemetry,
  onSessionEnded,
  onIngestError,
  onError,
}: UseMeshTelemetrySocketOptions) {
  const [connectedSid, setConnectedSid] = useState<string | null>(null);
  const [meshState, setMeshState] = useState<{
    sid: string | null;
    telemetry: MeshTelemetryPacketV2 | null;
    samples: MeshLiveTraceSampleV2[];
  }>({
    sid: null,
    telemetry: null,
    samples: [],
  });

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<NodeJS.Timeout | null>(null);

  const callbacksRef = useRef({
    onSnapshot,
    onTraceBatch,
    onTelemetry,
    onSessionEnded,
    onIngestError,
    onError,
  });

  useEffect(() => {
    callbacksRef.current = {
      onSnapshot,
      onTraceBatch,
      onTelemetry,
      onSessionEnded,
      onIngestError,
      onError,
    };
  });

  const closeSocketOnly = useCallback(() => {
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.onopen = null;
      wsRef.current.onmessage = null;
      wsRef.current.onerror = null;
      wsRef.current.onclose = null;
      try {
        if (
          wsRef.current.readyState === WebSocket.OPEN ||
          wsRef.current.readyState === WebSocket.CONNECTING
        ) {
          wsRef.current.close();
        }
      } catch {
        // Ignore close error
      }
      wsRef.current = null;
    }
  }, []);

  const cleanup = useCallback(() => {
    closeSocketOnly();
    setConnectedSid(null);
  }, [closeSocketOnly]);

  useEffect(() => {
    closeSocketOnly();
    if (!sessionId || typeof window === "undefined") {
      return;
    }

    let isSubscribed = true;
    let attempt = 0;

    function connect() {
      if (!isSubscribed || !sessionId) return;
      const activeSid = sessionId;
      const cid = encodeURIComponent(getPhaseSightClientId());
      const url = `${WS_BASE}/ws/v1/sessions/mesh/${encodeURIComponent(activeSid)}?client_id=${cid}`;
      const ws = new WebSocket(url);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        if (!isSubscribed) return;
        attempt = 0;
        setConnectedSid(activeSid);
      };

      ws.onmessage = (event) => {
        if (!isSubscribed) return;
        try {
          const msg = asObj(JSON.parse(String(event.data)));
          if (!msg) return;
          if (msg.type === "snapshot") {
            const pkt = msg as unknown as MeshTelemetryPacketV2;
            setMeshState((prev) => ({
              sid: activeSid,
              telemetry: pkt,
              samples: prev.sid === activeSid ? prev.samples : [],
            }));
            callbacksRef.current.onSnapshot?.(pkt);
          } else if (msg.type === "trace_batch") {
            const samples = (Array.isArray(msg.samples) ? msg.samples : []) as MeshLiveTraceSampleV2[];
            setMeshState((prev) => ({
              sid: activeSid,
              telemetry: prev.sid === activeSid ? prev.telemetry : null,
              samples,
            }));
            callbacksRef.current.onTraceBatch?.(samples);
          } else if (msg.type === "mesh_telemetry") {
            const pkt = msg as unknown as MeshTelemetryPacketV2;
            setMeshState((prev) => ({
              sid: activeSid,
              telemetry: pkt,
              samples: prev.sid === activeSid ? prev.samples : [],
            }));
            callbacksRef.current.onTelemetry?.(pkt);
          } else if (msg.type === "session_ended") {
            isSubscribed = false;
            callbacksRef.current.onSessionEnded?.(
              msg as unknown as { session_id: string; state: string; error?: string | null },
            );
            cleanup();
          } else if (msg.type === "ingest_error") {
            callbacksRef.current.onIngestError?.(
              typeof msg.detail === "string" ? msg.detail : "Mesh ingestion error",
            );
          }
        } catch (err) {
          console.error("Failed to parse mesh telemetry message:", err);
        }
      };

      ws.onerror = (e) => {
        if (!isSubscribed) return;
        callbacksRef.current.onError?.(e);
      };

      ws.onclose = (event) => {
        if (!isSubscribed) return;
        setConnectedSid((prev) => (prev === activeSid ? null : prev));
        if (
          TERMINAL_WS_CLOSE_CODES.has(event.code) ||
          attempt >= MAX_WS_RECONNECT_ATTEMPTS
        ) {
          return;
        }
        const delayMs = wsBackoffDelayMs(attempt);
        attempt += 1;
        reconnectTimerRef.current = setTimeout(() => {
          if (isSubscribed) connect();
        }, delayMs);
      };
    }

    connect();

    return () => {
      isSubscribed = false;
      closeSocketOnly();
    };
  }, [sessionId, cleanup, closeSocketOnly]);

  const effectiveConnected = Boolean(sessionId && connectedSid === sessionId);
  const latestTelemetry =
    sessionId && meshState.sid === sessionId ? meshState.telemetry : null;
  const latestSamples =
    sessionId && meshState.sid === sessionId ? meshState.samples : [];

  const sendCommand = useCallback((cmd: Record<string, unknown>) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(cmd));
      return true;
    }
    return false;
  }, []);

  const sendBinary = useCallback((buf: ArrayBuffer): { sent: boolean; bufferedAmount: number } => {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      return { sent: false, bufferedAmount: 0 };
    }
    if (ws.bufferedAmount > 512_000) {
      return { sent: false, bufferedAmount: ws.bufferedAmount };
    }
    ws.send(buf);
    return { sent: true, bufferedAmount: ws.bufferedAmount };
  }, []);

  return {
    isConnected: effectiveConnected,
    latestTelemetry,
    latestSamples,
    sendCommand,
    sendBinary,
    disconnect: cleanup,
  };
}
