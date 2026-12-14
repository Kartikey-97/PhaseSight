"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import type {
  Asset,
  CameraCalibrationV2,
  MeasurementValidityV2,
  MeshLiveSourceTypeV2,
  MeshLiveTraceSampleV2,
  MeshSensorSummaryEntryV2,
  MeshTelemetryPacketV2,
  Preset,
  ShutterModeV2,
  StoredMeshRunV2,
  UncertaintyBudgetV2,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { api } from "@/lib/api";
import { API_BASE } from "@/lib/config";
import { computeWelchSpectralMetrics } from "@/lib/meshBundle";
import { useMeshTelemetrySocket } from "@/lib/useTelemetrySocket";
import { MeshWebcamStreamer } from "@/lib/webcamStreamer";
import { OKABE_ITO_PALETTE } from "@/lib/colormaps";
import {
  Activity,
  AlertTriangle,
  BookmarkCheck,
  Camera,
  Loader2,
  Pin,
  Play,
  Radio,
  Sparkles,
  Square,
  Upload,
  Video,
} from "lucide-react";

interface LiveWorkspaceProps {
  presets: Preset[];
  activeAsset: Asset | null;
  sensors: VirtualSensorSpecV2[];
  activeCalibration: CameraCalibrationV2 | null;
  calibrationSourceKey?: string | null;
  inspectPresetId?: string;
  inspectUploadId?: string | null;
  activeSpatialBaselineId: string | null;
  theme?: "dark" | "light";
  onValidityChange?: (val: MeasurementValidityV2 | null) => void;
  onSnapshotSaved?: (runId: string) => void;
  onOpenRunInInspect?: (run: StoredMeshRunV2) => void;
}

function buildRotor1000LiveSensors(assetId: string, fw = 1280, fh = 800): VirtualSensorSpecV2[] {
  const sx = fw > 0 ? fw / 1280 : 1;
  const sy = fh > 0 ? fh / 800 : 1;
  const scaleBox = (x: number, y: number, w: number, h: number): [number, number, number, number] => [
    Math.round(x * sx),
    Math.round(y * sy),
    Math.max(21, Math.round(w * sx)),
    Math.max(21, Math.round(h * sy)),
  ];
  const t1 = scaleBox(58, 463, 45, 45);
  const t2 = scaleBox(958, 463, 45, 45);
  const t3 = scaleBox(231, 411, 45, 45);
  const a1 = scaleBox(598, 703, 45, 45);
  return [
    {
      sensor_id: "T1",
      label: "Drive Flywheel (Left Disk)",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: t1,
      ref_center_px: [t1[0] + t1[2] / 2, t1[1] + t1[3] / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    },
    {
      sensor_id: "T2",
      label: "Coupling Bearing (Right)",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: t2,
      ref_center_px: [t2[0] + t2[2] / 2, t2[1] + t2[3] / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    },
    {
      sensor_id: "T3",
      label: "Rotor Inertia Hub",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: t3,
      ref_center_px: [t3[0] + t3[2] / 2, t3[1] + t3[3] / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    },
    {
      sensor_id: "A1",
      label: "Bench Pedestal Anchor",
      role: "STATIC_ANCHOR",
      asset_id: assetId,
      bbox_xywh: a1,
      ref_center_px: [a1[0] + a1[2] / 2, a1[1] + a1[3] / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
  ];
}

function buildWebcamDefaultSensors(assetId: string, fw: number, fh: number): VirtualSensorSpecV2[] {
  const w = Math.max(240, fw);
  const h = Math.max(180, fh);
  const box = Math.max(28, Math.min(44, Math.round(Math.min(w, h) * 0.09)));
  const mk = (
    sensor_id: string,
    label: string,
    role: "TARGET" | "STATIC_ANCHOR",
    rx: number,
    ry: number,
  ): VirtualSensorSpecV2 => {
    const bx = Math.max(0, Math.min(w - box, Math.round(w * rx - box / 2)));
    const by = Math.max(0, Math.min(h - box, Math.round(h * ry - box / 2)));
    return {
      sensor_id,
      label,
      role,
      asset_id: assetId,
      bbox_xywh: [bx, by, box, box],
      ref_center_px: [bx + box / 2, by + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: role === "STATIC_ANCHOR" ? "COPLANAR_VERIFIED" : "UNKNOWN_DEPTH",
    };
  };
  return [
    mk("T1", "Webcam Target T1 (Left)", "TARGET", 0.34, 0.44),
    mk("T2", "Webcam Target T2 (Center)", "TARGET", 0.50, 0.44),
    mk("T3", "Webcam Target T3 (Right)", "TARGET", 0.66, 0.44),
    mk("A1", "Webcam Bench Anchor", "STATIC_ANCHOR", 0.16, 0.78),
  ];
}

const emptySubscribe = () => () => {};

export const LiveWorkspace: React.FC<LiveWorkspaceProps> = ({
  presets,
  activeAsset,
  sensors,
  activeCalibration,
  calibrationSourceKey = null,
  inspectPresetId,
  inspectUploadId = null,
  activeSpatialBaselineId,
  theme = "dark",
  onValidityChange,
  onSnapshotSaved,
  onOpenRunInInspect,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const webcamRef = useRef<MeshWebcamStreamer | null>(null);
  const leftSlotRef = useRef<HTMLDivElement | null>(null);
  const viewfinderWrapRef = useRef<HTMLDivElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const oscCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fftCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const traceBufRef = useRef<MeshLiveTraceSampleV2[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [slotSize, setSlotSize] = useState<{ w: number; h: number }>({ w: 720, h: 520 });
  const [viewfinderSize, setViewfinderSize] = useState<{ w: number; h: number }>({ w: 640, h: 480 });

  const [sourceType, setSourceType] = useState<MeshLiveSourceTypeV2>("replay");
  const isHostedOrigin = useSyncExternalStore(
    emptySubscribe,
    () =>
      typeof window !== "undefined" &&
      !/^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location.hostname),
    () => false,
  );
  const [presetId, setPresetId] = useState<string>("rotor_1000rpm_unb1");
  const [uploadId, setUploadId] = useState<string | null>(null);
  const [streamUrl, setStreamUrl] = useState<string>("");
  const [shutterOverride, setShutterOverride] = useState<{
    key: string;
    mode: ShutterModeV2;
  } | null>(null);
  const [rpmOverride, setRpmOverride] = useState<{ presetId: string; val: string } | null>(null);
  const [exposureOverride, setExposureOverride] = useState<{ presetId: string; val: string } | null>(null);
  const [nperseg, setNperseg] = useState<number>(128);
  const [pinFreqInput, setPinFreqInput] = useState<string>("");

  const effectivePresetId = useMemo(() => {
    const found = presets.find((p) => p.preset_id === presetId);
    if (!found || found.exists) return presetId;
    return presets.find((p) => p.exists)?.preset_id || "portable_baseline";
  }, [presets, presetId]);

  const currentShutterKey =
    sourceType === "browser_webcam"
      ? "webcam"
      : sourceType === "rtsp"
        ? "rtsp"
        : uploadId
          ? `upload:${uploadId}`
          : `preset:${effectivePresetId}`;

  const shutterMode: ShutterModeV2 =
    shutterOverride?.key === currentShutterKey
      ? shutterOverride.mode
      : sourceType === "browser_webcam"
        ? "ROLLING"
        : sourceType === "replay" &&
            !uploadId &&
            (effectivePresetId.startsWith("rotor_") || effectivePresetId.startsWith("portable_"))
          ? "GLOBAL"
          : "UNKNOWN";

  const nominalRpm =
    rpmOverride?.presetId === effectivePresetId
      ? rpmOverride.val
      : effectivePresetId === "rotor_1000rpm_unb1"
        ? "1000"
        : effectivePresetId === "rotor_2000rpm_unb1"
          ? "2000"
          : effectivePresetId === "rotor_3000rpm_unb1"
            ? "3000"
            : effectivePresetId.startsWith("rotor_")
              ? "1500"
              : "510";

  const exposureUs =
    exposureOverride?.presetId === effectivePresetId
      ? exposureOverride.val
      : effectivePresetId.startsWith("rotor_")
        ? "500"
        : "1000";

  const [sessionId, setSessionId] = useState<string | null>(null);
  const [liveState, setLiveState] = useState<string>("IDLE");
  const [starting, setStarting] = useState<boolean>(false);
  const [stopping, setStopping] = useState<boolean>(false);
  const [snapBusy, setSnapBusy] = useState<boolean>(false);
  const [snapNotice, setSnapNotice] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);
  const [persistedReportRun, setPersistedReportRun] = useState<StoredMeshRunV2 | null>(null);
  const [serverActiveSessionId, setServerActiveSessionId] = useState<string | null>(null);
  const [webcamDims, setWebcamDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });
  const [webcamReady, setWebcamReady] = useState<boolean>(false);
  const [webcamSensorsOverride, setWebcamSensorsOverride] = useState<VirtualSensorSpecV2[] | null>(
    null,
  );
  const [replaySensorsOverride, setReplaySensorsOverride] = useState<{
    key: string;
    sensors: VirtualSensorSpecV2[];
  } | null>(null);
  const [autoPlacing, setAutoPlacing] = useState<boolean>(false);
  const [draggingSensorId, setDraggingSensorId] = useState<string | null>(null);
  const activeSessionIdRef = useRef<string | null>(null);
  useEffect(() => {
    activeSessionIdRef.current = sessionId;
  }, [sessionId]);

  // Poll server active session status & ensure orphaned sessions are cleanly surfaced / stoppable
  useEffect(() => {
    let cancelled = false;
    const checkActive = async () => {
      try {
        const res = await api.getActiveSession();
        if (!cancelled) {
          setServerActiveSessionId(res?.active && res.session_id ? res.session_id : null);
        }
      } catch {
        // Ignore transient poll error
      }
    };
    checkActive();
    const id = setInterval(checkActive, 5000);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, [sessionId]);

  // Clean unmount + page unload stop so closing Live never leaves orphaned backend sessions
  useEffect(() => {
    const beaconStop = () => {
      const activeId = activeSessionIdRef.current;
      if (!activeId) return;
      const url = `${API_BASE}/api/v1/sessions/mesh/${encodeURIComponent(activeId)}/stop`;
      const body = JSON.stringify({ persist_run: false });
      try {
        if (typeof navigator !== "undefined" && navigator.sendBeacon) {
          navigator.sendBeacon(url, new Blob([body], { type: "application/json" }));
        } else {
          fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body,
            keepalive: true,
          }).catch(() => {});
        }
      } catch {
        // Ignore unload beacon failure
      }
    };
    window.addEventListener("beforeunload", beaconStop);
    return () => {
      window.removeEventListener("beforeunload", beaconStop);
      webcamRef.current?.stopStreaming();
      webcamRef.current?.stopCamera();
      if (activeSessionIdRef.current) {
        api.stopMeshSession(activeSessionIdRef.current, false).catch(() => {});
      }
    };
  }, []);

  const cappedSensors = useMemo(() => sensors.slice(0, 8), [sensors]);
  const wasTruncated = sensors.length > 8;

  const [telemetry, setTelemetry] = useState<MeshTelemetryPacketV2 | null>(null);
  const [traceSamples, setTraceSamples] = useState<MeshLiveTraceSampleV2[]>([]);
  const [sourceDims, setSourceDims] = useState<{ w: number; h: number }>({ w: 1280, h: 800 });

  useEffect(() => {
    if (sourceType !== "replay") return;
    let cancelled = false;
    api
      .getPreview(uploadId ? { upload_id: uploadId } : { preset_id: effectivePresetId })
      .then((res) => {
        if (!cancelled) {
          setSourceDims({
            w: res.frame_width || res.width || 640,
            h: res.frame_height || res.height || 480,
          });
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sourceType, effectivePresetId, uploadId]);

  const liveSourceKey = uploadId ? `upload:${uploadId}` : `preset:${effectivePresetId}`;
  const inspectSourceKey = inspectUploadId
    ? `upload:${inspectUploadId}`
    : inspectPresetId
      ? `preset:${inspectPresetId}`
      : null;

  // Scope calibration strictly to matching video source so unrelated calibrations never leak
  const scopedCalibration = useMemo(() => {
    if (!activeCalibration || sourceType !== "replay") return null;
    if (calibrationSourceKey && calibrationSourceKey === liveSourceKey) {
      return activeCalibration;
    }
    return null;
  }, [activeCalibration, calibrationSourceKey, liveSourceKey, sourceType]);

  // Guard against out-of-bounds or wrong-clip sensors when switching presets / webcam
  const safeLiveSensors = useMemo(() => {
    if (sourceType === "browser_webcam") {
      const fw = Math.max(240, webcamDims.w);
      const fh = Math.max(180, webcamDims.h);
      if (
        webcamSensorsOverride &&
        webcamSensorsOverride.length > 0 &&
        webcamSensorsOverride.every((s) => {
          const [bx, by, bw, bh] = s.bbox_xywh;
          return bx >= 0 && by >= 0 && bx + bw <= fw && by + bh <= fh;
        })
      ) {
        return webcamSensorsOverride.slice(0, 8);
      }
      return buildWebcamDefaultSensors(activeAsset?.asset_id || "webcam_asset", fw, fh);
    }

    if (
      sourceType === "replay" &&
      replaySensorsOverride?.key === liveSourceKey &&
      replaySensorsOverride.sensors.length > 0
    ) {
      return replaySensorsOverride.sensors.slice(0, 8);
    }

    const fw = sourceType === "replay" ? sourceDims.w : 640;
    const fh = sourceType === "replay" ? sourceDims.h : 480;
    const fitsAll =
      cappedSensors.length > 0 &&
      cappedSensors.every((s) => {
        const [bx, by, bw, bh] = s.bbox_xywh;
        return bx >= 0 && by >= 0 && bx + bw <= fw && by + bh <= fh;
      });
    if (fitsAll && inspectSourceKey === liveSourceKey) return cappedSensors;
    const preset = presets.find((p) => p.preset_id === effectivePresetId);
    if (sourceType === "replay" && !uploadId && preset?.default_sensors?.length) {
      const presetFits = preset.default_sensors.every((s) => {
        const [bx, by, bw, bh] = s.bbox_xywh;
        return bx >= 0 && by >= 0 && bx + bw <= fw && by + bh <= fh;
      });
      if (presetFits) {
        return preset.default_sensors.slice(0, 8);
      }
    }
    if (sourceType === "replay" && !uploadId && effectivePresetId.startsWith("rotor_") && fw >= 600) {
      return buildRotor1000LiveSensors(activeAsset?.asset_id || "default_asset", fw, fh);
    }
    const tRoi = preset?.default_target_roi || { x: Math.round(fw * 0.48), y: Math.round(fh * 0.3), width: 64, height: 64 };
    const aRoi = preset?.default_anchor_roi || { x: Math.round(fw * 0.12), y: Math.round(fh * 0.28), width: 64, height: 64 };
    return [
      {
        sensor_id: "T1",
        label: "Live Target T1",
        role: "TARGET" as const,
        asset_id: activeAsset?.asset_id || "default_asset",
        bbox_xywh: [tRoi.x, tRoi.y, Math.min(64, tRoi.width), Math.min(64, tRoi.height)] as [number, number, number, number],
        ref_center_px: [tRoi.x + Math.min(64, tRoi.width) / 2, tRoi.y + Math.min(64, tRoi.height) / 2] as [number, number],
        tracker_algo: "AUTO" as const,
        dof_mode: "2D_FULL" as const,
        plane_relation: "UNKNOWN_DEPTH" as const,
      },
      {
        sensor_id: "A1",
        label: "Live Anchor A1",
        role: "STATIC_ANCHOR" as const,
        asset_id: activeAsset?.asset_id || "default_asset",
        bbox_xywh: [aRoi.x, aRoi.y, Math.min(64, aRoi.width), Math.min(64, aRoi.height)] as [number, number, number, number],
        ref_center_px: [aRoi.x + Math.min(64, aRoi.width) / 2, aRoi.y + Math.min(64, aRoi.height) / 2] as [number, number],
        tracker_algo: "AUTO" as const,
        dof_mode: "2D_FULL" as const,
        plane_relation: "COPLANAR_VERIFIED" as const,
      },
    ];
  }, [
    cappedSensors,
    sourceType,
    sourceDims,
    webcamDims,
    webcamSensorsOverride,
    replaySensorsOverride,
    presets,
    effectivePresetId,
    uploadId,
    inspectSourceKey,
    liveSourceKey,
    activeAsset?.asset_id,
  ]);

  const { sendBinary, disconnect } = useMeshTelemetrySocket({
    sessionId,
    onSnapshot: (pkt) => {
      setTelemetry(pkt);
      if (pkt.state) setLiveState(pkt.state);
      onValidityChange?.(pkt.validity ?? null);
    },
    onTelemetry: (pkt) => {
      setTelemetry(pkt);
      if (pkt.state) setLiveState(pkt.state);
      onValidityChange?.(pkt.validity ?? null);
    },
    onTraceBatch: (batch) => {
      if (batch.length > 0) {
        const buf = traceBufRef.current;
        for (const s of batch) {
          buf.push(s);
          if (buf.length > 240) buf.shift();
        }
        setTraceSamples([...buf]);
      }
    },
    onSessionEnded: () => {
      setLiveState("ENDED");
    },
    onIngestError: (detail) => {
      setErrMsg(detail);
    },
  });

  useEffect(() => {
    const streamer = new MeshWebcamStreamer();
    streamer.onStreamError = (msg) => setErrMsg(msg);
    webcamRef.current = streamer;
    return () => {
      streamer.stopCamera();
    };
  }, []);

  const isMm = Boolean(
    scopedCalibration &&
      (scopedCalibration.level === "PLANAR_CALIBRATED" ||
        (scopedCalibration.level === "SCALAR_LEGACY" &&
          scopedCalibration.scalar_mm_per_px != null)),
  );
  const unitLabel = isMm ? "mm" : "px";

  useEffect(() => {
    const slotEl = leftSlotRef.current;
    if (!slotEl || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 40 && e.contentRect.height > 40) {
          setSlotSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(slotEl);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = viewfinderWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 20 && e.contentRect.height > 20) {
          setViewfinderSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const videoAspect = Math.max(
    0.25,
    (sourceType === "browser_webcam" ? webcamDims.w : sourceDims.w) /
      Math.max(1, sourceType === "browser_webcam" ? webcamDims.h : sourceDims.h),
  );
  const fittedW = Math.max(240, Math.floor(Math.min(slotSize.w, slotSize.h * videoAspect)));
  const fittedH = Math.max(180, Math.floor(fittedW / videoAspect));

  const openWebcamPreview = useCallback(async () => {
    if (!webcamRef.current) return null;
    if (
      typeof navigator === "undefined" ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia
    ) {
      throw new Error(
        "Browser camera API unavailable (requires HTTPS or localhost with getUserMedia support).",
      );
    }
    const stream = await webcamRef.current.openCamera(
      undefined,
      isHostedOrigin ? { maxWidth: 480, maxHeight: 360, maxFps: 15 } : undefined,
    );
    if (videoRef.current) {
      webcamRef.current.attachVideoElement(videoRef.current);
    }
    const settings = webcamRef.current.getTrackSettings();
    const actualW =
      (isHostedOrigin && settings?.width && settings.width > 480
        ? 480
        : settings?.width) || 640;
    const actualH =
      settings?.width && settings?.height && isHostedOrigin && settings.width > 480
        ? Math.max(180, Math.round((settings.height * 480) / settings.width))
        : settings?.height || 480;
    setWebcamDims({ w: actualW, h: actualH });
    setWebcamReady(true);
    return { stream, width: actualW, height: actualH };
  }, [isHostedOrigin]);

  // Draw live optical sensor reticles & ODS phasor vectors on the viewfinder overlay
  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const { w: cw, h: ch } = viewfinderSize;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);

    if (!sessionId && sourceType !== "browser_webcam") return;

    const fw = Math.max(
      1,
      sourceType === "replay"
        ? sourceDims.w
        : videoRef.current?.videoWidth || webcamDims.w || 640,
    );
    const fh = Math.max(
      1,
      sourceType === "replay"
        ? sourceDims.h
        : videoRef.current?.videoHeight || webcamDims.h || 480,
    );
    const scale = Math.min(cw / fw, ch / fh);
    const dw = fw * scale;
    const dh = fh * scale;
    const ox = (cw - dw) / 2;
    const oy = (ch - dh) / 2;

    const tMap = new Map(telemetry?.sensors?.map((ts) => [ts.sensor_id, ts]) ?? []);
    const ods = telemetry?.ods_live ?? null;
    const maxOdsAmp = ods
      ? Math.max(
          ...ods.amplitudes.filter((v, idx) => ods.valid_mask[idx] && Number.isFinite(v)),
          1e-6,
        )
      : 1;

    safeLiveSensors.forEach((s, idx) => {
      const ts = tMap.get(s.sensor_id);
      const isRejected =
        s.dof_mode === "REJECTED" ||
        ts?.dof_mode === "REJECTED" ||
        (ts != null && ts.valid_fraction === 0);
      const isAnchor = s.role === "STATIC_ANCHOR";

      const [bx, by, bw, bh] = s.bbox_xywh;
      const sx = ox + bx * scale;
      const sy = oy + by * scale;
      const sw = bw * scale;
      const sh = bh * scale;
      const cx = ox + s.ref_center_px[0] * scale;
      const cy = oy + s.ref_center_px[1] * scale;

      ctx.save();
      if (isRejected) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.72)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(sx, sy, sw, sh);
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(cx - 5, cy - 5);
        ctx.lineTo(cx + 5, cy + 5);
        ctx.moveTo(cx + 5, cy - 5);
        ctx.lineTo(cx - 5, cy + 5);
        ctx.stroke();
      } else if (isAnchor) {
        // Strict ochre amber #F59E0B for static anchors (red reserved exclusively for fault highlights)
        const anchorColor = "#F59E0B";
        ctx.strokeStyle = anchorColor;
        ctx.lineWidth = 1.8;
        const cLen = Math.max(6, Math.min(11, sw * 0.25));
        ctx.beginPath();
        ctx.moveTo(sx, sy + cLen);
        ctx.lineTo(sx, sy);
        ctx.lineTo(sx + cLen, sy);
        ctx.moveTo(sx + sw - cLen, sy);
        ctx.lineTo(sx + sw, sy);
        ctx.lineTo(sx + sw, sy + cLen);
        ctx.moveTo(sx, sy + sh - cLen);
        ctx.lineTo(sx, sy + sh);
        ctx.lineTo(sx + cLen, sy + sh);
        ctx.moveTo(sx + sw - cLen, sy + sh);
        ctx.lineTo(sx + sw, sy + sh);
        ctx.lineTo(sx + sw, sy + sh - cLen);
        ctx.stroke();
        ctx.fillStyle = anchorColor;
        ctx.fillRect(cx - 2.5, cy - 2.5, 5, 5);
      } else {
        const color = OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(sx, sy, sw, sh);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(cx, cy, 3, 0, Math.PI * 2);
        ctx.fill();

        if (ods) {
          const odsIdx = ods.sensor_ids.indexOf(s.sensor_id);
          if (odsIdx >= 0 && ods.valid_mask[odsIdx] && Number.isFinite(ods.amplitudes[odsIdx])) {
            const amp = ods.amplitudes[odsIdx];
            const phase = ods.phases_deg[odsIdx] ?? 0;
            const norm = Math.min(1, Math.max(0, amp / maxOdsAmp));
            const arrowLen = 14 + norm * 26;
            const rad = (phase * Math.PI) / 180;
            let dx = Math.cos(rad);
            let dy = Math.sin(rad);
            if ((ts?.dof_mode || s.dof_mode) === "1D_DIRECTIONAL" && s.valid_axis_unit) {
              const sign = dx >= 0 ? 1 : -1;
              dx = s.valid_axis_unit[0] * sign;
              dy = s.valid_axis_unit[1] * sign;
            }
            const ex = cx + dx * arrowLen;
            const ey = cy + dy * arrowLen;
            ctx.strokeStyle = "#38BDF8";
            ctx.lineWidth = 2.2;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(ex, ey);
            ctx.stroke();

            const ang = Math.atan2(ey - cy, ex - cx);
            ctx.fillStyle = "#38BDF8";
            ctx.beginPath();
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex - 7 * Math.cos(ang - 0.45), ey - 7 * Math.sin(ang - 0.45));
            ctx.lineTo(ex - 7 * Math.cos(ang + 0.45), ey - 7 * Math.sin(ang + 0.45));
            ctx.closePath();
            ctx.fill();
          }
        }
      }

      // Crisp dark contrast tag for sensor label
      const label = isRejected
        ? `${s.sensor_id} REJ`
        : isAnchor && ts?.contaminated_anchor
          ? `${s.sensor_id} [CONTM]`
          : s.sensor_id;
      ctx.font = "bold 12px monospace";
      const tw = ctx.measureText(label).width;
      const lx = Math.max(2, Math.min(cw - tw - 8, sx));
      const ly = sy - 16 < 2 ? sy + sh + 2 : sy - 16;
      ctx.fillStyle = "rgba(10, 11, 14, 0.85)";
      ctx.fillRect(lx, ly, tw + 8, 15);
      ctx.fillStyle = isRejected ? "#94A3B8" : isAnchor ? "#FCD34D" : "#F8FAFC";
      ctx.fillText(label, lx + 4, ly + 11.5);
      ctx.restore();
    });
  }, [viewfinderSize, safeLiveSensors, telemetry, sourceType, sourceDims, webcamDims, sessionId]);

  // Compute live signed-axis Welch PSD spectrum directly from streaming trace buffer
  const liveFftData = useMemo(() => {
    const buf = traceSamples;
    if (buf.length < 16) return null;
    const t0 = buf[0].t;
    const t1 = buf[buf.length - 1].t;
    const dtAvg = buf.length >= 2 && t1 > t0 ? (t1 - t0) / (buf.length - 1) : 0;
    const fsEff =
      dtAvg > 1e-4 && dtAvg < 1.0
        ? 1 / dtAvg
        : telemetry?.measured_fps && telemetry.measured_fps > 1
          ? telemetry.measured_fps
          : 30;

    const targets = safeLiveSensors.filter((s) => s.role === "TARGET");
    const activeList = (targets.length > 0 ? targets : safeLiveSensors).slice(0, 4);
    const nSeg = Math.min(nperseg, buf.length >= 128 ? 128 : buf.length >= 64 ? 64 : 32);

    const seriesOut: Array<{ id: string; freqs: number[]; db: number[]; color: string }> = [];
    let bestPeakFreq = telemetry?.active_ods_freq_hz ?? telemetry?.ods_live?.frequency_hz ?? null;
    let bestPeakDb = -Infinity;

    activeList.forEach((s, idx) => {
      const dxVals: number[] = [];
      const dyVals: number[] = [];
      for (const sample of buf) {
        const ch = sample.channels?.[s.sensor_id];
        if (ch && ch[3]) {
          dxVals.push(ch[0]);
          dyVals.push(ch[1]);
        } else {
          dxVals.push(0);
          dyVals.push(0);
        }
      }
      const wx = computeWelchSpectralMetrics(dxVals, fsEff, nSeg);
      const wy = computeWelchSpectralMetrics(dyVals, fsEff, nSeg);
      const refW = wx || wy;
      if (!refW?.frequencies || !refW.psd || refW.frequencies.length < 3) return;
      const dbArr = refW.frequencies.map((f, k) => {
        const px = wx?.psd?.[k] ?? 0;
        const py = wy?.psd?.[k] ?? 0;
        const tot = Math.max(1e-12, px + py);
        const dbVal = 10 * Math.log10(tot);
        if (idx === 0 && f > 0.4 && dbVal > bestPeakDb) {
          bestPeakDb = dbVal;
          bestPeakFreq = f;
        }
        return dbVal;
      });
      seriesOut.push({
        id: s.sensor_id,
        freqs: refW.frequencies,
        db: dbArr,
        color: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
      });
    });

    if (seriesOut.length === 0) return null;
    return {
      fsEff,
      fMaxHud: telemetry?.validity?.frequency_envelope?.f_max_hz ?? fsEff * 0.42,
      peakFreqHz: bestPeakFreq,
      peakDb: Number.isFinite(bestPeakDb) ? bestPeakDb : null,
      series: seriesOut,
    };
  }, [traceSamples, safeLiveSensors, telemetry, nperseg]);

  // Draw 60 FPS Okabe-Ito multi-channel oscilloscope
  useEffect(() => {
    const canvas = oscCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, rect.width || 480);
    const h = Math.max(120, rect.height || 160);
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const buf = traceBufRef.current;
    const pad = { l: 44, r: 10, t: 10, b: 18 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(255,255,255,0.08)";
    for (let k = 0; k <= 4; k++) {
      const y = pad.t + (ph * k) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
    }

    const targets = safeLiveSensors.filter((s) => s.role === "TARGET");
    const activeIds =
      targets.length > 0 ? targets.map((s) => s.sensor_id) : safeLiveSensors.map((s) => s.sensor_id);

    let maxMag = 0.05;
    buf.forEach((sample) => {
      activeIds.forEach((sid) => {
        const ch = sample.channels?.[sid];
        if (ch && ch[3]) {
          const m = Math.hypot(ch[0], ch[1]);
          if (m > maxMag) maxMag = m;
        }
      });
    });

    ctx.font = "12px monospace";
    ctx.fillStyle = isLight ? "#475569" : "#94A3B8";
    ctx.fillText(maxMag.toFixed(2), 4, pad.t + 10);
    ctx.fillText("0.00", 4, pad.t + ph);

    if (buf.length > 1) {
      activeIds.forEach((sid, idx) => {
        ctx.save();
        ctx.strokeStyle =
          idx === 0 && isLight
            ? "#0284C7"
            : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
        ctx.lineWidth = 1.7;
        ctx.beginPath();
        let started = false;
        buf.forEach((sample, j) => {
          const ch = sample.channels?.[sid];
          if (!ch || !ch[3]) {
            started = false;
            return;
          }
          const mag = Math.hypot(ch[0], ch[1]);
          const x = pad.l + (j / Math.max(1, buf.length - 1)) * pw;
          const y = pad.t + (1 - Math.min(1, mag / maxMag)) * ph;
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        });
        ctx.stroke();
        ctx.restore();
      });
    } else {
      ctx.fillStyle = "#64748B";
      ctx.fillText("Start stream to plot M<=8 displacement envelopes", pad.l + 10, pad.t + ph * 0.54);
    }
  }, [traceSamples, safeLiveSensors, theme]);

  // Draw Live Updating Real-Time FFT Frequency Spectrum
  useEffect(() => {
    const canvas = fftCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, rect.width || 480);
    const h = Math.max(110, rect.height || 150);
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 42, r: 12, t: 12, b: 22 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(255,255,255,0.07)";
    ctx.lineWidth = 1;
    for (let k = 0; k <= 3; k++) {
      const y = pad.t + (ph * k) / 3;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
    }

    ctx.font = "12px monospace";
    if (!liveFftData) {
      ctx.fillStyle = isLight ? "#64748B" : "#94A3B8";
      ctx.fillText("Buffering live samples for real-time FFT...", pad.l + 10, pad.t + ph * 0.54);
      return;
    }

    const maxF = Math.max(5, liveFftData.fsEff * 0.5);
    let minDb = Infinity;
    let maxDb = -Infinity;
    liveFftData.series.forEach((s) => {
      s.db.forEach((v) => {
        if (v < minDb) minDb = v;
        if (v > maxDb) maxDb = v;
      });
    });
    if (!Number.isFinite(minDb) || !Number.isFinite(maxDb)) {
      minDb = -90;
      maxDb = 0;
    }
    const loDb = Math.floor(minDb / 10) * 10;
    const hiDb = Math.ceil(maxDb / 10) * 10 + 5;
    const spanDb = Math.max(10, hiDb - loDb);

    ctx.fillStyle = isLight ? "#475569" : "#94A3B8";
    ctx.fillText(`${hiDb}`, 4, pad.t + 10);
    ctx.fillText(`${loDb}`, 4, pad.t + ph);
    [0, 0.25, 0.5, 0.75, 1].forEach((u) => {
      const f = u * maxF;
      const x = pad.l + u * pw;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillText(`${f.toFixed(0)}`, Math.max(pad.l, Math.min(w - 28, x - 8)), h - 6);
    });

    // Draw sensor PSD traces (primary filled)
    liveFftData.series.forEach((s, idx) => {
      if (s.freqs.length < 2) return;
      ctx.save();
      ctx.strokeStyle = idx === 0 && isLight ? "#0284C7" : s.color;
      ctx.lineWidth = idx === 0 ? 2.1 : 1.15;
      ctx.globalAlpha = idx === 0 ? 1.0 : 0.65;
      ctx.beginPath();
      let fx0 = pad.l;
      let fxLast = pad.l;
      s.freqs.forEach((f, j) => {
        const x = pad.l + (Math.min(maxF, f) / maxF) * pw;
        const y = pad.t + (1 - (s.db[j] - loDb) / spanDb) * ph;
        if (j === 0) {
          fx0 = x;
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        fxLast = x;
      });
      ctx.stroke();
      ctx.globalAlpha = 1.0;
      if (idx === 0) {
        ctx.lineTo(fxLast, pad.t + ph);
        ctx.lineTo(fx0, pad.t + ph);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        grad.addColorStop(0, isLight ? "rgba(2, 132, 199, 0.22)" : "rgba(56, 189, 248, 0.28)");
        grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
        ctx.fillStyle = grad;
        ctx.fill();
      }
      ctx.restore();
    });

    // Peak highlight marker
    if (liveFftData.peakFreqHz != null && liveFftData.peakFreqHz <= maxF) {
      const px = pad.l + (liveFftData.peakFreqHz / maxF) * pw;
      ctx.save();
      ctx.strokeStyle = isLight ? "#0284C7" : "#38BDF8";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.restore();
    }
  }, [liveFftData, theme]);

  // In-place Auto-Place Sensors (strictly stays in Live, works on Webcam live frame & Replay clips)
  const handleLiveAutoPlace = async () => {
    setAutoPlacing(true);
    setErrMsg(null);
    try {
      const assetId = activeAsset?.asset_id || "webcam_asset";
      if (sourceType === "browser_webcam") {
        let fw = webcamDims.w;
        let fh = webcamDims.h;
        if (!webcamReady || !videoRef.current || videoRef.current.videoWidth <= 0) {
          const opened = await openWebcamPreview();
          if (opened) {
            fw = opened.width;
            fh = opened.height;
          }
        }
        const video = videoRef.current;
        if (!video || video.videoWidth <= 0 || video.videoHeight <= 0) {
          throw new Error("Allow browser webcam access to auto-place sensors onto live video.");
        }
        const snapCanvas = document.createElement("canvas");
        snapCanvas.width = fw;
        snapCanvas.height = fh;
        const sctx = snapCanvas.getContext("2d");
        if (!sctx) throw new Error("Canvas context unavailable for webcam snapshot.");
        sctx.drawImage(video, 0, 0, fw, fh);
        const jpegB64 = snapCanvas.toDataURL("image/jpeg", 0.9);

        let committed: VirtualSensorSpecV2[] = [];
        try {
          const prop = await api.proposeAutoMesh({
            image_base64: jpegB64,
            max_targets: 6,
            max_anchors: 2,
            preview_frames: 1,
            asset_id: assetId,
          });
          committed = [
            ...prop.targets.map((c) => c.spec),
            ...prop.anchors.map((c) => ({
              ...c.spec,
              plane_relation: "COPLANAR_VERIFIED" as const,
            })),
          ].slice(0, 8);
        } catch {
          committed = [];
        }

        // Fast client-side gradient/contrast block fallback if single-frame backend returned zero boxes
        if (committed.length === 0) {
          const imgData = sctx.getImageData(0, 0, fw, fh).data;
          const box = Math.max(28, Math.min(44, Math.round(Math.min(fw, fh) * 0.09)));
          const step = Math.max(16, Math.round(box * 0.75));
          const candidates: Array<{ x: number; y: number; score: number }> = [];
          for (let y = 12; y + box <= fh - 12; y += step) {
            for (let x = 12; x + box <= fw - 12; x += step) {
              let grad = 0;
              for (let py = y + 2; py < y + box - 2; py += 3) {
                for (let px = x + 2; px < x + box - 2; px += 3) {
                  const i = (py * fw + px) * 4;
                  const lum = imgData[i] * 0.3 + imgData[i + 1] * 0.59 + imgData[i + 2] * 0.11;
                  const iR = (py * fw + px + 1) * 4;
                  const lumR = imgData[iR] * 0.3 + imgData[iR + 1] * 0.59 + imgData[iR + 2] * 0.11;
                  const iD = ((py + 1) * fw + px) * 4;
                  const lumD = imgData[iD] * 0.3 + imgData[iD + 1] * 0.59 + imgData[iD + 2] * 0.11;
                  grad += Math.abs(lumR - lum) + Math.abs(lumD - lum);
                }
              }
              candidates.push({ x, y, score: grad });
            }
          }
          candidates.sort((a, b) => b.score - a.score);
          const pickedTargets: Array<{ x: number; y: number }> = [];
          for (const c of candidates) {
            if (pickedTargets.length >= 4) break;
            if (pickedTargets.every((p) => Math.hypot(p.x - c.x, p.y - c.y) >= box * 1.4)) {
              pickedTargets.push({ x: c.x, y: c.y });
            }
          }
          const quietest =
            [...candidates]
              .reverse()
              .find((c) => pickedTargets.every((p) => Math.hypot(p.x - c.x, p.y - c.y) >= box * 1.4)) ||
            { x: Math.round(fw * 0.1), y: Math.round(fh * 0.72) };

          committed = [
            ...pickedTargets.map((pt, idx) => ({
              sensor_id: `T${idx + 1}`,
              label: `Auto Target T${idx + 1}`,
              role: "TARGET" as const,
              asset_id: assetId,
              bbox_xywh: [pt.x, pt.y, box, box] as [number, number, number, number],
              ref_center_px: [pt.x + box / 2, pt.y + box / 2] as [number, number],
              tracker_algo: "AUTO" as const,
              dof_mode: "2D_FULL" as const,
              plane_relation: "UNKNOWN_DEPTH" as const,
            })),
            {
              sensor_id: "A1",
              label: "Auto Static Anchor A1",
              role: "STATIC_ANCHOR" as const,
              asset_id: assetId,
              bbox_xywh: [quietest.x, quietest.y, box, box] as [number, number, number, number],
              ref_center_px: [quietest.x + box / 2, quietest.y + box / 2] as [number, number],
              tracker_algo: "AUTO" as const,
              dof_mode: "2D_FULL" as const,
              plane_relation: "COPLANAR_VERIFIED" as const,
            },
          ];
        }

        setWebcamSensorsOverride(committed);
        setSnapNotice(`Auto-placed ${committed.length} sensors on live webcam feed.`);
      } else {
        const prop = await api.proposeAutoMesh({
          preset_id: uploadId ? undefined : effectivePresetId,
          upload_id: uploadId || undefined,
          max_targets: 6,
          max_anchors: 2,
          preview_frames: 24,
          asset_id: activeAsset?.asset_id || "default_asset",
        });
        const committed: VirtualSensorSpecV2[] = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({
            ...c.spec,
            plane_relation: "COPLANAR_VERIFIED" as const,
          })),
        ].slice(0, 8);
        if (committed.length === 0) {
          throw new Error("Auto-Place found no high-texture sensors on selected replay source.");
        }
        setReplaySensorsOverride({ key: liveSourceKey, sensors: committed });
        setSnapNotice(`Auto-placed ${committed.length} sensors on live replay stream.`);
      }
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed to auto-place live sensors.");
    } finally {
      setAutoPlacing(false);
    }
  };

  const handleStart = async () => {
    if (cappedSensors.length === 0) {
      setErrMsg("Place at least 1 sensor or run AutoMesh before starting live monitoring.");
      return;
    }
    setStarting(true);
    setErrMsg(null);
    setSnapNotice(null);
    setPersistedReportRun(null);
    onValidityChange?.(null);
    traceBufRef.current = [];
    setTraceSamples([]);

    try {
      let launchSensors = safeLiveSensors;
      if (sourceType === "browser_webcam") {
        const camInfo = await openWebcamPreview();
        if (camInfo) {
          const fw = camInfo.width;
          const fh = camInfo.height;
          if (
            !webcamSensorsOverride ||
            webcamSensorsOverride.some((s) => {
              const [bx, by, bw, bh] = s.bbox_xywh;
              return bx + bw > fw || by + bh > fh;
            })
          ) {
            launchSensors = buildWebcamDefaultSensors(
              activeAsset?.asset_id || "webcam_asset",
              fw,
              fh,
            );
          }
        }
        setExposureOverride({ presetId: effectivePresetId, val: exposureUs || "" });
      }

      const preset = presets.find((p) => p.preset_id === effectivePresetId);
      const started = await api.startMeshSession({
        source_type: sourceType,
        sensors: launchSensors,
        preset_id: sourceType === "replay" && !uploadId ? effectivePresetId : undefined,
        upload_id: sourceType === "replay" && uploadId ? uploadId : undefined,
        stream_url: sourceType === "rtsp" ? streamUrl : undefined,
        calibration_id: scopedCalibration?.homography_px_to_mm
          ? scopedCalibration.calibration_id
          : undefined,
        calibration: scopedCalibration || undefined,
        spatial_baseline_id: activeSpatialBaselineId || undefined,
        asset_id: activeAsset?.asset_id,
        nominal_rpm: Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined,
        expected_fps: sourceType === "browser_webcam" ? (isHostedOrigin ? 15 : 30) : undefined,
        fps_override:
          sourceType === "replay" && preset?.recommended_fps_override
            ? preset.recommended_fps_override
            : undefined,
        playback_rate:
          sourceType === "replay" && preset?.recommended_playback_rate
            ? preset.recommended_playback_rate
            : 1.0,
        shutter_mode: shutterMode,
        exposure_us: Number(exposureUs) > 0 ? Number(exposureUs) : undefined,
        nperseg_override: nperseg,
        force_replace: true,
      });

      setSessionId(started.session_id);
      setServerActiveSessionId(started.session_id);
      setLiveState(started.state);

      if (sourceType === "browser_webcam" && webcamRef.current) {
        webcamRef.current.startStreaming(
          sendBinary,
          isHostedOrigin ? { maxWidth: 480, maxFps: 15 } : undefined,
        );
      }
    } catch (err) {
      if (sourceType === "browser_webcam") {
        webcamRef.current?.stopStreaming();
        webcamRef.current?.stopCamera();
        setWebcamReady(false);
      }
      setErrMsg(err instanceof Error ? err.message : "Failed to start live mesh session.");
    } finally {
      setStarting(false);
    }
  };

  const handleStop = useCallback(async () => {
    setStopping(true);
    try {
      webcamRef.current?.stopStreaming();
      webcamRef.current?.stopCamera();
      setWebcamReady(false);
      if (sessionId) {
        const resp = await api.stopMeshSession(sessionId, true);
        disconnect();
        setSessionId(null);
        setServerActiveSessionId(null);
        setLiveState("STOPPED");
        if (resp.run_id) {
          const fetched = await api.getMeshRun(resp.run_id).catch(() => null);
          if (fetched) {
            setPersistedReportRun(fetched);
            onValidityChange?.(fetched.validity ?? null);
          }
        }
      } else {
        await api.stopActiveSession();
        setServerActiveSessionId(null);
        setLiveState("IDLE");
      }
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed to stop session cleanly.");
    } finally {
      setStopping(false);
    }
  }, [sessionId, disconnect, onValidityChange]);

  const handlePinFreq = async () => {
    if (!sessionId) return;
    const val = Number(pinFreqInput);
    try {
      await api.setMeshOdsFreq(sessionId, Number.isFinite(val) && val > 0 ? val : null);
    } catch {
      // Ignore invalid pin
    }
  };

  const handleSnapshot = async () => {
    if (!sessionId) return;
    setSnapBusy(true);
    setSnapNotice(null);
    try {
      const snap = await api.captureMeshSnapshot(sessionId);
      setSnapNotice(`Snapshot persisted (${snap.run_id || snap.session_id})`);
      if (snap.run_id) onSnapshotSaved?.(snap.run_id);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Snapshot save failed.");
    } finally {
      setSnapBusy(false);
    }
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const prev = await api.getPreview({ file });
      setUploadId(prev.upload_id || null);
    } catch (err) {
      setErrMsg(err instanceof Error ? err.message : "Failed to upload video.");
    }
  };

  const rollingGateTriggered = useMemo(() => {
    if (shutterMode === "ROLLING") return true;
    const reasons = telemetry?.validity?.reasons || [];
    const warnings = telemetry?.warnings || [];
    return (
      reasons.some((r) => r.includes("ROLLING") || r.includes("CROSS_PHASE")) ||
      warnings.some((w) => w.toUpperCase().includes("ROLLING"))
    );
  }, [shutterMode, telemetry]);

  const liveChannelRows: Array<{
    row: MeshSensorSummaryEntryV2;
    budget?: UncertaintyBudgetV2;
  }> = useMemo(() => {
    if (!telemetry?.sensors) return [];
    return telemetry.sensors.map((s) => ({
      row: {
        spec: {
          sensor_id: s.sensor_id,
          label: s.label,
          role: s.role,
          asset_id: activeAsset?.asset_id || "default",
          bbox_xywh: s.bbox_xywh,
          ref_center_px: s.ref_center_px,
          tracker_algo: "AUTO",
          dof_mode: s.dof_mode,
          plane_relation: "COPLANAR_VERIFIED",
        },
        texture_score: {
          sensor_id: s.sensor_id,
          bbox_xywh: s.bbox_xywh,
          classification: (s.classification || "ICGN_2D") as import("@/lib/types").TextureClassificationV2,
          dof_mode: s.dof_mode,
          lambda_1: 0,
          lambda_2: 0,
          kappa: 1,
          sssig: 0,
          saturation_fraction: 0,
          e1: [1, 0],
          e2: [0, 1],
          tau_1d: 0,
          tau_2d: 0,
          unobservable_axis_reason: null,
        },
        valid_frame_fraction: s.valid_fraction,
        max_invalid_gap_frames: 0,
        mean_valid_zncc: s.mean_valid_zncc,
        contaminated_anchor: s.contaminated_anchor,
        unobservable_axis_reason: null,
        spectrum_status: s.signal_quality,
        x_axis: {
          dominant_frequency_hz: s.dominant_freq_hz,
          rms_displacement_px: s.rms_px,
          rms_displacement_mm: s.rms_mm ?? undefined,
          peak_to_median_db: null,
          signal_quality: s.signal_quality,
        },
        y_axis: null,
      },
      budget:
        s.u_expanded_95_disp_mm != null
          ? {
              u_tracking_px: 0,
              u_ego_residual_px: 0,
              u_parallax_px: 0,
              u_calibration_rel: 0,
              u_combined_disp_mm: s.u_expanded_95_disp_mm / 2,
              u_expanded_95_disp_mm: s.u_expanded_95_disp_mm,
              k_factor: 2.0,
              dof_effective: Math.max(1, (telemetry.buffer_filled || 10) - 1),
            }
          : undefined,
    }));
  }, [telemetry, activeAsset]);

  return (
    <div
      data-testid="live-mesh-panel"
      className="flex-1 min-h-0 flex flex-col p-3 gap-2.5 overflow-hidden"
    >
      {/* Source & Stream Controls Bar */}
      <div className="surface-card rounded-lg px-3 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
            {(
              [
                ["replay", "Replay", Video],
                ["browser_webcam", "Webcam", Camera],
                ["rtsp", "RTSP", Radio],
              ] as const
            ).map(([id, lbl, Icon]) => {
              const rtspRemoteBlocked = id === "rtsp" && isHostedOrigin;
              return (
                <button
                  key={id}
                  type="button"
                  data-testid={`live-source-${id}`}
                  onClick={() => {
                    if (rtspRemoteBlocked) return;
                    if (id !== "browser_webcam" && webcamReady) {
                      webcamRef.current?.stopCamera();
                      setWebcamReady(false);
                    }
                    setErrMsg(null);
                    setSourceType(id);
                  }}
                  disabled={Boolean(sessionId) || starting || rtspRemoteBlocked}
                  title={
                    rtspRemoteBlocked
                      ? "Local workstation only — RTSP ingestion is disabled on remote hosted deployments"
                      : undefined
                  }
                  className={`h-8 flex items-center gap-1.5 px-2.5 rounded-md text-[13px] font-medium ${
                    rtspRemoteBlocked
                      ? "opacity-45 cursor-not-allowed text-[var(--text-muted)]"
                      : sourceType === id
                        ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold cursor-pointer"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{lbl}</span>
                  {rtspRemoteBlocked && (
                    <span className="text-xs font-mono opacity-80">Local workstation only</span>
                  )}
                </button>
              );
            })}
          </div>
          {isHostedOrigin && sourceType === "browser_webcam" && (
            <span className="font-mono text-xs text-[var(--text-secondary)] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
              Hosted cap: 480p · 15 FPS
            </span>
          )}

          {sourceType === "replay" && (
            <>
              <select
                data-testid="select-live-preset"
                value={uploadId ? "__upload__" : effectivePresetId}
                onChange={(e) => {
                  if (e.target.value !== "__upload__") {
                    setUploadId(null);
                    setPresetId(e.target.value);
                  }
                }}
                disabled={Boolean(sessionId)}
                className="h-9 font-mono text-[13px] px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] max-w-[215px]"
              >
                {presets.map((p) => (
                  <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                    {p.label}
                  </option>
                ))}
                {uploadId && <option value="__upload__">Upload ({uploadId})</option>}
              </select>
              <input ref={fileInputRef} type="file" accept="video/*" onChange={handleUpload} className="hidden" />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={Boolean(sessionId)}
                className="h-9 flex items-center gap-1.5 px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[13px] cursor-pointer"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload
              </button>
            </>
          )}

          {sourceType === "rtsp" && (
            <input
              type="text"
              value={streamUrl}
              onChange={(e) => setStreamUrl(e.target.value)}
              placeholder="rtsp://..."
              disabled={Boolean(sessionId)}
              className="h-9 font-mono text-[13px] px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] w-52"
            />
          )}

          <button
            type="button"
            data-testid="btn-live-auto-place"
            onClick={handleLiveAutoPlace}
            disabled={Boolean(sessionId) || autoPlacing || starting || sourceType === "rtsp"}
            title="Auto-detect high-texture targets & static anchor directly on the active Live source"
            className="h-9 flex items-center gap-1.5 px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[13px] font-medium cursor-pointer disabled:opacity-45"
          >
            {autoPlacing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[var(--accent-telemetry)]" />
            ) : (
              <Sparkles className="w-3.5 h-3.5 text-[var(--accent-telemetry)]" />
            )}
            <span>{autoPlacing ? "Placing..." : "Auto-Place Sensors"}</span>
          </button>

          <select
            data-testid="select-live-shutter-mode"
            value={shutterMode}
            onChange={(e) =>
              setShutterOverride({
                key: currentShutterKey,
                mode: e.target.value as ShutterModeV2,
              })
            }
            disabled={Boolean(sessionId)}
            className="h-9 font-mono text-[13px] px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
          >
            <option value="GLOBAL">GLOBAL</option>
            <option value="ROLLING">ROLLING</option>
            <option value="UNKNOWN">UNKNOWN</option>
          </select>

          <label className="flex items-center gap-1.5 font-mono text-xs text-[var(--text-secondary)]">
            <span>RPM</span>
            <input
              type="number"
              value={nominalRpm}
              onChange={(e) =>
                setRpmOverride({ presetId: effectivePresetId, val: e.target.value })
              }
              disabled={Boolean(sessionId)}
              className="h-9 w-16 px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[13px] text-[var(--text-primary)]"
            />
          </label>

          <select
            value={nperseg}
            onChange={(e) => setNperseg(Number(e.target.value))}
            disabled={Boolean(sessionId)}
            className="h-9 font-mono text-xs px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
          >
            <option value={64}>Welch N=64</option>
            <option value={128}>Welch N=128</option>
            <option value={256}>Welch N=256</option>
          </select>

          <span className="font-mono text-xs px-2.5 py-1 rounded-md bg-[var(--bg-subtle)] border border-[var(--border-hairline)]">
            M={cappedSensors.length}/8
            {wasTruncated ? " (trimmed to 8)" : ""}
          </span>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {sessionId && (
            <>
              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  placeholder="Pin Hz"
                  value={pinFreqInput}
                  onChange={(e) => setPinFreqInput(e.target.value)}
                  className="h-9 w-20 font-mono text-[13px] px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
                <button
                  type="button"
                  data-testid="btn-pin-ods-freq"
                  onClick={handlePinFreq}
                  className="h-9 px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[13px] flex items-center gap-1 cursor-pointer"
                >
                  <Pin className="w-3.5 h-3.5" />
                  Pin
                </button>
              </div>

              <button
                type="button"
                data-testid="btn-capture-mesh-snapshot"
                onClick={handleSnapshot}
                disabled={snapBusy}
                className="h-9 flex items-center gap-1.5 px-3 rounded-lg border border-emerald-500/40 bg-emerald-500/10 text-emerald-400 font-medium text-[13px] cursor-pointer"
              >
                <BookmarkCheck className="w-4 h-4" />
                {snapBusy ? "Saving..." : "Save Snapshot"}
              </button>
            </>
          )}

          {sourceType === "browser_webcam" && !webcamReady && !sessionId && (
            <button
              type="button"
              data-testid="btn-preview-webcam"
              onClick={() => {
                setErrMsg(null);
                openWebcamPreview().catch((err) =>
                  setErrMsg(err instanceof Error ? err.message : "Camera permission denied."),
                );
              }}
              className="h-9 flex items-center gap-1.5 px-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[13px] cursor-pointer"
            >
              <Camera className="w-4 h-4" />
              Preview Camera
            </button>
          )}
          {!sessionId ? (
            <>
              <button
                type="button"
                data-testid="btn-start-mesh-session"
                onClick={handleStart}
                disabled={starting}
                className="h-9 flex items-center gap-1.5 px-3.5 rounded-lg bg-[var(--accent-valid)] text-slate-950 font-semibold text-[13px] cursor-pointer"
              >
                {starting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
                <span>{starting ? "Starting..." : "Start Stream"}</span>
              </button>
              {serverActiveSessionId && (
                <button
                  type="button"
                  data-testid="btn-stop-orphaned-session"
                  onClick={handleStop}
                  disabled={stopping}
                  title={`Stop active backend session ${serverActiveSessionId}`}
                  className="h-9 flex items-center gap-1.5 px-3 rounded-lg border border-rose-500/45 bg-rose-500/15 text-rose-300 font-semibold text-[13px] cursor-pointer hover:bg-rose-500/25"
                >
                  <Square className="w-3.5 h-3.5" />
                  <span>{stopping ? "Stopping..." : "Stop Active Session"}</span>
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              data-testid="btn-stop-mesh-session"
              onClick={handleStop}
              disabled={stopping}
              className="h-9 flex items-center gap-1.5 px-3.5 rounded-lg bg-rose-500 text-white font-semibold text-[13px] cursor-pointer"
            >
              <Square className="w-3.5 h-3.5" />
              <span>{stopping ? "Stopping..." : "Stop & Save"}</span>
            </button>
          )}
        </div>
      </div>

      {/* Prominent Rolling-Shutter Cross-Row Phase Gate Warning Banner */}
      {rollingGateTriggered && (
        <div
          data-testid="rolling-shutter-gate-banner"
          className="px-3 py-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 text-amber-400 text-xs font-mono flex items-center justify-between gap-2 shrink-0"
        >
          <span className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            CROSS-ROW PHASE GATE: Rolling-shutter row skew leaves inter-sensor phase uncalibrated across rows unless timing is quantified.
          </span>
          <span className="font-semibold shrink-0">CROSS_PHASE: GATED</span>
        </div>
      )}

      {errMsg && (
        <div className="px-3 py-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-rose-400 text-xs shrink-0">
          {errMsg}
        </div>
      )}

      {snapNotice && (
        <div
          data-testid="mesh-snapshot-notice"
          className="px-3 py-1.5 rounded border border-emerald-500/40 bg-emerald-500/10 text-emerald-400 text-xs font-mono shrink-0"
        >
          {snapNotice}
        </div>
      )}

      {persistedReportRun && (
        <div
          data-testid="live-mesh-persisted-report"
          className="px-3 py-1.5 rounded border border-[var(--accent-telemetry)]/40 bg-[var(--accent-telemetry-dim)] text-xs flex items-center justify-between gap-2 shrink-0"
        >
          <span className="font-mono text-xs">
            Session persisted as run <strong>{persistedReportRun.run_id}</strong> ({persistedReportRun.validity?.validity_state})
          </span>
          {onOpenRunInInspect && (
            <button
              type="button"
              onClick={() => onOpenRunInInspect(persistedReportRun)}
              className="px-2.5 py-1 rounded bg-[var(--accent-telemetry)] text-slate-950 font-semibold text-xs cursor-pointer"
            >
              Open in Inspect
            </button>
          )}
        </div>
      )}

      {/* Main Live Split Grid */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3 overflow-hidden">
        {/* Left: Tightly Aspect-Fitted Live Viewfinder + Compact Live Integrity Footer */}
        <div className="lg:col-span-7 flex flex-col gap-2.5 min-h-0 overflow-hidden">
          <div
            ref={leftSlotRef}
            className="flex-1 min-h-0 flex items-center justify-center overflow-hidden"
          >
            <div
              ref={viewfinderWrapRef}
              style={{ width: `${fittedW}px`, height: `${fittedH}px` }}
              className="viewfinder-surface relative rounded-lg overflow-hidden flex items-center justify-center shrink-0"
            >
              {sourceType === "browser_webcam" ? (
                <>
                  <video
                    ref={videoRef}
                    autoPlay
                    playsInline
                    muted
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      if (v.videoWidth > 0 && v.videoHeight > 0) {
                        const actualW = isHostedOrigin && v.videoWidth > 480 ? 480 : v.videoWidth;
                        const actualH =
                          isHostedOrigin && v.videoWidth > 480
                            ? Math.max(180, Math.round((v.videoHeight * 480) / v.videoWidth))
                            : v.videoHeight;
                        setWebcamDims({ w: actualW, h: actualH });
                        setWebcamReady(true);
                      }
                    }}
                    className="w-full h-full object-contain"
                  />
                  {!webcamReady && !sessionId && (
                    <div
                      className={`absolute inset-0 flex items-center justify-center pointer-events-none`}
                    >
                      <div
                        className={`${theme === "light" ? "glass-pill-light text-slate-700" : "glass-pill text-zinc-200"} px-4 py-2 rounded-lg text-xs text-center`}
                      >
                        Click <strong>Preview Camera</strong> or <strong>Start Stream</strong> to attach browser webcam (drag T1–T3 / A1 boxes to aim)
                      </div>
                    </div>
                  )}
                </>
              ) : sessionId ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={`${API_BASE}/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/mjpeg`}
                  alt="Live optical video feed"
                  className="w-full h-full object-contain"
                />
              ) : (
                <div
                  className={`${theme === "light" ? "glass-pill-light text-slate-700" : "glass-pill text-zinc-300"} px-4 py-2 rounded-lg text-xs`}
                >
                  Ready to stream real-time M ≤ 8 optical tracking mesh
                </div>
              )}

              <canvas
                ref={overlayCanvasRef}
                data-testid="live-viewfinder-overlay"
                onMouseDown={(e) => {
                  if (sourceType !== "browser_webcam" || sessionId) return;
                  const canvas = overlayCanvasRef.current;
                  if (!canvas) return;
                  const rect = canvas.getBoundingClientRect();
                  const fw = Math.max(1, webcamDims.w);
                  const fh = Math.max(1, webcamDims.h);
                  const scale = Math.min(viewfinderSize.w / fw, viewfinderSize.h / fh);
                  const ox = (viewfinderSize.w - fw * scale) / 2;
                  const oy = (viewfinderSize.h - fh * scale) / 2;
                  const fx = ((e.clientX - rect.left) - ox) / scale;
                  const fy = ((e.clientY - rect.top) - oy) / scale;
                  const hit = safeLiveSensors.find((s) => {
                    const [bx, by, bw, bh] = s.bbox_xywh;
                    return fx >= bx - 8 && fx <= bx + bw + 8 && fy >= by - 14 && fy <= by + bh + 8;
                  });
                  if (hit) setDraggingSensorId(hit.sensor_id);
                }}
                onMouseMove={(e) => {
                  if (!draggingSensorId || sourceType !== "browser_webcam" || sessionId) return;
                  const canvas = overlayCanvasRef.current;
                  if (!canvas) return;
                  const rect = canvas.getBoundingClientRect();
                  const fw = Math.max(1, webcamDims.w);
                  const fh = Math.max(1, webcamDims.h);
                  const scale = Math.min(viewfinderSize.w / fw, viewfinderSize.h / fh);
                  const ox = (viewfinderSize.w - fw * scale) / 2;
                  const oy = (viewfinderSize.h - fh * scale) / 2;
                  const fx = ((e.clientX - rect.left) - ox) / scale;
                  const fy = ((e.clientY - rect.top) - oy) / scale;
                  const next = safeLiveSensors.map((s) => {
                    if (s.sensor_id !== draggingSensorId) return s;
                    const bw = s.bbox_xywh[2];
                    const bh = s.bbox_xywh[3];
                    const nx = Math.max(0, Math.min(fw - bw, Math.round(fx - bw / 2)));
                    const ny = Math.max(0, Math.min(fh - bh, Math.round(fy - bh / 2)));
                    return {
                      ...s,
                      bbox_xywh: [nx, ny, bw, bh] as [number, number, number, number],
                      ref_center_px: [nx + bw / 2, ny + bh / 2] as [number, number],
                    };
                  });
                  setWebcamSensorsOverride(next);
                }}
                onMouseUp={() => setDraggingSensorId(null)}
                onMouseLeave={() => setDraggingSensorId(null)}
                className={`absolute inset-0 w-full h-full ${
                  sourceType === "browser_webcam" && !sessionId
                    ? "cursor-move"
                    : "pointer-events-none"
                }`}
              />

              <div className="absolute top-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2 pointer-events-none">
                <div
                  data-testid="mesh-live-state"
                  className={`${theme === "light" ? "glass-pill-light text-slate-900" : "glass-pill"} px-3 py-1 rounded font-mono text-xs flex items-center gap-1.5`}
                >
                  <span
                    className={`w-2 h-2 rounded-full ${
                      liveState === "ACTIVE" ? "bg-emerald-400" : "bg-zinc-400"
                    }`}
                  />
                  <span>
                    {liveState}
                    {telemetry ? ` · ${telemetry.measured_fps.toFixed(1)} FPS · buf ${telemetry.buffer_filled}` : ""}
                  </span>
                </div>

                {telemetry?.validity && (
                  <div
                    className={`${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill"} px-2.5 py-1 rounded font-mono text-xs`}
                  >
                    {telemetry.validity.validity_state} ·{" "}
                    {telemetry.validity.uncertainty_state ===
                    "MODEL_ESTIMATED_UNVALIDATED"
                      ? "U95 Model-Est."
                      : telemetry.validity.uncertainty_state}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="surface-card rounded-lg px-3 py-2 grid grid-cols-2 sm:grid-cols-4 gap-3 shrink-0 font-mono text-xs">
            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase">Ego-Motion Tier</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {telemetry?.ego_motion_summary?.tier_used || "STANDBY"}
              </span>
              <span className="text-[var(--text-secondary)] truncate">
                {telemetry?.ego_motion_summary
                  ? `Anchor RMS ${telemetry.ego_motion_summary.anchor_rms_px.toFixed(3)} px`
                  : "No active reference"}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase">Usable Envelope</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {telemetry?.validity?.frequency_envelope
                  ? `fmax ${telemetry.validity.frequency_envelope.f_max_hz.toFixed(1)} Hz`
                  : "--"}
              </span>
              <span className="text-[var(--text-secondary)] truncate">
                {telemetry?.validity?.frequency_envelope?.phase_f_max_hz != null
                  ? `Phase <= ${telemetry.validity.frequency_envelope.phase_f_max_hz.toFixed(1)} Hz`
                  : "Cross-phase uncalibrated"}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase">Timing &amp; Sync</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {telemetry ? `${telemetry.timing_status}` : "IDLE"}
              </span>
              <span className="text-[var(--text-secondary)] truncate">
                {telemetry
                  ? `Drops ${telemetry.dropped_frames} · ${telemetry.timebase_source}`
                  : `Buffer target M=${safeLiveSensors.length}`}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase">Layer 1 Physics</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {telemetry?.layer1_status || "STANDBY"}
              </span>
              <span className="text-[var(--text-secondary)] truncate">
                {telemetry?.layer1_summary?.top_hypothesis?.label ||
                  telemetry?.layer1_summary?.caveats?.[0] ||
                  "Awaiting warmup"}
              </span>
            </div>
          </div>
        </div>

        {/* Right: Oscilloscope + Live Channels Table + Real-Time Frequency Spectrum (Live FFT) */}
        <div className="lg:col-span-5 flex flex-col gap-2.5 min-h-0 overflow-hidden">
          <div className="surface-card rounded-lg p-2.5 flex flex-col gap-1.5 h-[185px] xl:h-[200px] shrink-0">
            <div className="flex items-center justify-between gap-2 text-[13px]">
              <span className="font-semibold flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-[var(--accent-telemetry)]" />
                Live Envelope (|Δr| {unitLabel})
              </span>
              <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                {safeLiveSensors.slice(0, 6).map((s, idx) => (
                  <span key={s.sensor_id} className="inline-flex items-center gap-1">
                    <span
                      className="w-2 h-2 rounded-full"
                      style={{ backgroundColor: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length] }}
                    />
                    {s.sensor_id}
                  </span>
                ))}
              </div>
            </div>
            <div className="flex-1 min-h-0 rounded border border-[var(--border-hairline)] overflow-hidden">
              <canvas ref={oscCanvasRef} data-testid="mesh-live-oscilloscope" className="w-full h-full block" />
            </div>
          </div>

          <div className="surface-card rounded-lg p-2.5 flex-1 min-h-[125px] flex flex-col overflow-hidden">
            <div className="flex items-center justify-between text-[13px] font-semibold pb-1.5 border-b border-[var(--border-hairline)] shrink-0">
              <span>Live Virtual Sensor Channels ({liveChannelRows.length})</span>
              {telemetry?.ods_live?.frequency_hz != null && (
                <span className="font-mono text-xs text-[var(--accent-telemetry)]">
                  ODS @ {telemetry.ods_live.frequency_hz.toFixed(2)} Hz
                </span>
              )}
            </div>

            <div className="flex-1 min-h-0 overflow-auto">
              <table className="w-full text-left border-collapse font-mono text-[13px]">
                <thead>
                  <tr className="text-xs uppercase text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                    <th className="py-1 px-1.5">Sensor</th>
                    <th className="py-1 px-1.5">DOF</th>
                    <th className="py-1 px-1.5">Valid</th>
                    <th className="py-1 px-1.5">Freq</th>
                    <th className="py-1 px-1.5">RMS</th>
                    <th className="py-1 px-1.5 text-right">U95</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-hairline)]">
                  {liveChannelRows.map(({ row, budget }) => (
                    <tr key={row.spec.sensor_id}>
                      <td className="py-1 px-1.5 font-semibold">{row.spec.sensor_id}</td>
                      <td className="py-1 px-1.5">{row.spec.dof_mode}</td>
                      <td className="py-1 px-1.5 tabular-nums">
                        {(row.valid_frame_fraction * 100).toFixed(0)}%
                      </td>
                      <td className="py-1 px-1.5 tabular-nums">
                        {row.x_axis?.dominant_frequency_hz != null
                          ? `${row.x_axis.dominant_frequency_hz.toFixed(1)} Hz`
                          : "--"}
                      </td>
                      <td className="py-1 px-1.5 tabular-nums">
                        {row.x_axis?.rms_displacement_mm != null
                          ? `${row.x_axis.rms_displacement_mm.toFixed(4)} mm`
                          : `${(row.x_axis?.rms_displacement_px ?? 0).toFixed(3)} px`}
                      </td>
                      <td className="py-1 px-1.5 text-right tabular-nums text-[var(--text-secondary)]">
                        {budget?.u_expanded_95_disp_mm != null
                          ? `±${budget.u_expanded_95_disp_mm.toFixed(4)} mm`
                          : "--"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="surface-card rounded-lg p-2.5 flex flex-col gap-1.5 h-[190px] xl:h-[205px] shrink-0">
            <div className="flex items-center justify-between gap-2 text-[13px]">
              <span className="font-semibold flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-[var(--accent-telemetry)]" />
                Real-Time Frequency Spectrum (Live FFT)
              </span>
              <span className="font-mono text-xs text-[var(--accent-telemetry)] tabular-nums">
                {liveFftData?.peakFreqHz != null
                  ? `Peak ${liveFftData.peakFreqHz.toFixed(2)} Hz`
                  : "Buffering..."}
              </span>
            </div>
            <div className="flex-1 min-h-0 rounded border border-[var(--border-hairline)] overflow-hidden">
              <canvas ref={fftCanvasRef} data-testid="mesh-live-fft" className="w-full h-full block" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
