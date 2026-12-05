"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  Asset,
  CameraCalibrationV2,
  MeshLiveSourceTypeV2,
  MeshLiveTraceSampleV2,
  MeshSensorSummaryEntryV2,
  MeshTelemetryPacketV2,
  Preset,
  ShutterModeV2,
  StoredCalibrationV2,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  TexturePreviewItemV2,
  UncertaintyBudgetV2,
  VideoPreview,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { api } from "@/lib/api";
import { useMeshTelemetrySocket } from "@/lib/useTelemetrySocket";
import { MeshWebcamStreamer, WebcamInfo } from "@/lib/webcamStreamer";
import { RoiInteractiveCanvas } from "./RoiInteractiveCanvas";
import { CalibrationWizard, computeLocalJacobianFromHomography } from "./CalibrationWizard";
import { UncertaintyBadge } from "./UncertaintyBadge";
import { SpatialOdsView } from "./SpatialOdsView";
import { MeshChannelTable } from "./MeshChannelTable";
import { DiagnosticPanel } from "./DiagnosticPanel";
import {
  Activity,
  AlertTriangle,
  BookmarkCheck,
  Camera,
  CheckCircle2,
  Film,
  Globe,
  Loader2,
  Pin,
  Play,
  Radio,
  RefreshCw,
  ShieldAlert,
  Square,
  Upload,
} from "lucide-react";

const TRACE_COLORS = [
  "#38bdf8", // sky-400
  "#34d399", // emerald-400
  "#a78bfa", // violet-400
  "#f472b6", // pink-400
  "#a3e635", // lime-400
  "#fbbf24", // amber-400
  "#fb923c", // orange-400
  "#2dd4bf", // teal-400
];

function buildDefaultLiveMeshSensors(
  fw: number,
  fh: number,
  assetId: string,
): VirtualSensorSpecV2[] {
  const box = Math.max(32, Math.min(64, Math.floor(Math.min(fw, fh) / 5)));
  const yTgt = Math.max(8, Math.min(fh - box - 8, Math.floor(fh * 0.28)));
  const xT1 = Math.max(8, Math.min(fw - box - 8, Math.floor(fw * 0.25)));
  const xT2 = Math.max(xT1 + 16, Math.min(fw - box - 8, Math.floor(fw * 0.6)));
  const yAnc = Math.max(8, Math.min(fh - box - 8, Math.floor(fh * 0.68)));
  const xA1 = Math.max(8, Math.min(fw - box - 8, Math.floor(fw * 0.16)));
  const xA2 = Math.max(xA1 + 16, Math.min(fw - box - 8, Math.floor(fw * 0.68)));
  const aid = assetId || "default_asset";

  return [
    {
      sensor_id: "T1",
      label: "Drive End Target",
      role: "TARGET",
      asset_id: aid,
      bbox_xywh: [xT1, yTgt, box, box],
      ref_center_px: [xT1 + box / 2, yTgt + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
    {
      sensor_id: "T2",
      label: "Non-Drive End Target",
      role: "TARGET",
      asset_id: aid,
      bbox_xywh: [xT2, yTgt, box, box],
      ref_center_px: [xT2 + box / 2, yTgt + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
    {
      sensor_id: "A1",
      label: "Base Anchor L",
      role: "STATIC_ANCHOR",
      asset_id: aid,
      bbox_xywh: [xA1, yAnc, box, box],
      ref_center_px: [xA1 + box / 2, yAnc + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
    {
      sensor_id: "A2",
      label: "Base Anchor R",
      role: "STATIC_ANCHOR",
      asset_id: aid,
      bbox_xywh: [xA2, yAnc, box, box],
      ref_center_px: [xA2 + box / 2, yAnc + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
  ];
}

function packetToMeshSummaryEntries(
  packet: MeshTelemetryPacketV2 | null,
  specs: VirtualSensorSpecV2[],
  textureScores: Record<string, TexturePreviewItemV2>,
  assetId: string,
): {
  entries: MeshSensorSummaryEntryV2[];
  budgets: Record<string, UncertaintyBudgetV2>;
} {
  const budgets: Record<string, UncertaintyBudgetV2> = {};
  const specMap = new Map(specs.map((s) => [s.sensor_id, s]));

  if (!packet || !packet.sensors || packet.sensors.length === 0) {
    return {
      entries: specs.map((sp) => {
        const tex = textureScores[sp.sensor_id] || {
          sensor_id: sp.sensor_id,
          bbox_xywh: sp.bbox_xywh,
          classification: "ICGN_2D",
          dof_mode: sp.dof_mode,
          lambda_1: 0,
          lambda_2: 0,
          kappa: 1,
          sssig: 0,
          saturation_fraction: 0,
          e1: [1, 0],
          e2: [0, 1],
          unobservable_axis_reason: null,
          tau_1d: 0,
          tau_2d: 0,
        };
        return {
          spec: sp,
          texture_score: tex,
          unobservable_axis_reason: tex.unobservable_axis_reason,
          valid_frame_fraction: 0,
          max_invalid_gap_frames: 0,
          mean_valid_zncc: 0,
          contaminated_anchor: false,
          spectrum_status: "BUFFERING",
          x_axis: null,
          y_axis: null,
        };
      }),
      budgets,
    };
  }

  const entries: MeshSensorSummaryEntryV2[] = packet.sensors.map((row) => {
    const baseSpec = specMap.get(row.sensor_id);
    const mergedSpec: VirtualSensorSpecV2 = {
      sensor_id: row.sensor_id,
      label: row.label,
      role: row.role,
      asset_id: baseSpec?.asset_id || assetId || "default_asset",
      bbox_xywh: row.bbox_xywh,
      ref_center_px: row.ref_center_px,
      tracker_algo: baseSpec?.tracker_algo || "AUTO",
      dof_mode: row.dof_mode,
      valid_axis_unit: baseSpec?.valid_axis_unit ?? null,
      plane_relation: baseSpec?.plane_relation || "COPLANAR_VERIFIED",
      depth_ratio_za_over_zt: baseSpec?.depth_ratio_za_over_zt ?? null,
      physical_pos_mm: baseSpec?.physical_pos_mm ?? null,
      local_jacobian_mm_per_px: baseSpec?.local_jacobian_mm_per_px ?? null,
    };

    const tex: TexturePreviewItemV2 = textureScores[row.sensor_id] || {
      sensor_id: row.sensor_id,
      bbox_xywh: row.bbox_xywh,
      classification: row.classification || "ICGN_2D",
      dof_mode: row.dof_mode,
      lambda_1: 0,
      lambda_2: 0,
      kappa: 1,
      sssig: 0,
      saturation_fraction: 0,
      e1: [1, 0],
      e2: [0, 1],
      unobservable_axis_reason: null,
      tau_1d: 0,
      tau_2d: 0,
    };

    if (row.u_expanded_95_disp_mm != null) {
      budgets[row.sensor_id] = {
        u_tracking_px: 0,
        u_ego_residual_px: packet.ego_motion_summary?.anchor_rms_px ?? 0,
        u_parallax_px: packet.ego_motion_summary?.parallax_assessment?.u_parallax_px ?? 0,
        u_calibration_rel: 0,
        u_combined_disp_mm: row.u_expanded_95_disp_mm / 2,
        u_expanded_95_disp_mm: row.u_expanded_95_disp_mm,
        k_factor: 2.0,
        dof_effective: Math.max(1, packet.buffer_filled - 1),
      };
    }

    return {
      spec: mergedSpec,
      texture_score: tex,
      unobservable_axis_reason: tex.unobservable_axis_reason,
      valid_frame_fraction: row.valid_fraction,
      max_invalid_gap_frames: 0,
      mean_valid_zncc: row.mean_valid_zncc,
      contaminated_anchor: row.contaminated_anchor,
      spectrum_status: row.signal_quality,
      x_axis: {
        dominant_frequency_hz: row.dominant_freq_hz,
        rms_displacement_px: row.rms_px,
        peak_to_median_db: null,
        signal_quality: row.signal_quality,
        rms_displacement_mm: row.rms_mm ?? undefined,
      },
      y_axis: null,
    };
  });

  return { entries, budgets };
}

interface MultiChannelLiveCanvasProps {
  traces: MeshLiveTraceSampleV2[];
  specs: VirtualSensorSpecV2[];
  sensorOrder: string[];
  focusedSensorId: string | null;
  calibration?: CameraCalibrationV2 | null;
  resetKey: string | null;
}

const MultiChannelLiveCanvas: React.FC<MultiChannelLiveCanvasProps> = ({
  traces,
  specs,
  sensorOrder,
  focusedSensorId,
  calibration,
  resetKey,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const bufferRef = useRef<MeshLiveTraceSampleV2[]>([]);

  const isMm = Boolean(
    calibration &&
      (calibration.level === "PLANAR_CALIBRATED" ||
        (calibration.level === "SCALAR_LEGACY" && calibration.scalar_mm_per_px != null)),
  );
  const unitLabel = isMm ? "mm" : "px";

  const jacobianBySensor = useMemo(() => {
    const map = new Map<string, [[number, number], [number, number]]>();
    if (!calibration || !isMm) return map;
    for (const sp of specs) {
      if (calibration.level === "PLANAR_CALIBRATED") {
        const storedJ = sp.local_jacobian_mm_per_px;
        if (
          storedJ &&
          storedJ.length === 2 &&
          storedJ[0].length === 2 &&
          storedJ[1].length === 2
        ) {
          map.set(sp.sensor_id, [
            [storedJ[0][0], storedJ[0][1]],
            [storedJ[1][0], storedJ[1][1]],
          ]);
        } else if (calibration.homography_px_to_mm) {
          const fitted = computeLocalJacobianFromHomography(
            sp.ref_center_px[0],
            sp.ref_center_px[1],
            calibration.homography_px_to_mm,
          );
          if (fitted) map.set(sp.sensor_id, fitted.matrix);
        }
      } else if (
        calibration.level === "SCALAR_LEGACY" &&
        calibration.scalar_mm_per_px != null
      ) {
        const s = calibration.scalar_mm_per_px;
        map.set(sp.sensor_id, [
          [s, 0],
          [0, s],
        ]);
      }
    }
    return map;
  }, [calibration, isMm, specs]);

  const channelMag = useCallback(
    (sid: string, ch: [number, number, number, boolean] | undefined): number | null => {
      if (!ch || !ch[3] || !Number.isFinite(ch[0]) || !Number.isFinite(ch[1])) {
        return null;
      }
      const J = jacobianBySensor.get(sid);
      if (J) {
        const dxMm = J[0][0] * ch[0] + J[0][1] * ch[1];
        const dyMm = J[1][0] * ch[0] + J[1][1] * ch[1];
        return Math.hypot(dxMm, dyMm);
      }
      return Math.hypot(ch[0], ch[1]);
    },
    [jacobianBySensor],
  );

  useEffect(() => {
    bufferRef.current = [];
  }, [resetKey]);

  useEffect(() => {
    if (!traces || traces.length === 0) return;
    const buf = bufferRef.current;
    for (const s of traces) {
      buf.push(s);
      if (buf.length > 240) buf.shift();
    }

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = typeof window !== "undefined" ? window.devicePixelRatio || 1 : 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(300, rect.width);
    const h = Math.max(150, rect.height);
    const tw = Math.round(w * dpr);
    const th = Math.round(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#080B10";
    ctx.fillRect(0, 0, w, h);

    // Grid lines
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gy = (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    // Identify replay loop-wrap / timestamp jumps and exclude 2-sample startup/wrap transients from Y scaling
    const nPts = buf.length;
    const isBreak = new Array<boolean>(nPts).fill(false);
    const isTransient = new Array<boolean>(nPts).fill(false);
    for (let i = 0; i < nPts; i++) {
      if (i < 2 && nPts >= 20) {
        isTransient[i] = true;
      }
      if (i > 0) {
        const dt = buf[i].t - buf[i - 1].t;
        if (dt <= 0 || dt > 0.25) {
          isBreak[i] = true;
          isTransient[i] = true;
          if (i + 1 < nPts) isTransient[i + 1] = true;
        }
      }
    }

    const steadyMags: number[] = [];
    let fallbackMax = 0;
    for (let i = 0; i < nPts; i++) {
      const pt = buf[i];
      for (const sid of sensorOrder) {
        const mag = channelMag(sid, pt.channels?.[sid]);
        if (mag === null) continue;
        if (mag > fallbackMax) fallbackMax = mag;
        if (!isTransient[i]) steadyMags.push(mag);
      }
    }

    const minFloor = isMm ? 0.02 : 0.25;
    let peakRef = fallbackMax;
    if (steadyMags.length >= 20) {
      steadyMags.sort((a, b) => a - b);
      const p98Idx = Math.min(steadyMags.length - 1, Math.floor(steadyMags.length * 0.98));
      peakRef = steadyMags[p98Idx];
    } else if (steadyMags.length > 0) {
      peakRef = Math.max(...steadyMags);
    }
    const maxMag = Math.max(minFloor, peakRef * 1.15);

    const padX = 8;
    const padY = 14;
    const plotW = Math.max(10, w - padX * 2);
    const plotH = Math.max(10, h - padY * 2);

    sensorOrder.forEach((sid, sIdx) => {
      const color = TRACE_COLORS[sIdx % TRACE_COLORS.length];
      const isFocused = !focusedSensorId || focusedSensorId === sid;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = isFocused ? 0.95 : 0.35;
      ctx.lineWidth = isFocused ? 1.8 : 1.1;
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < nPts; i++) {
        if (isBreak[i]) {
          started = false;
        }
        const mag = channelMag(sid, buf[i].channels?.[sid]);
        if (mag === null) {
          started = false;
          continue;
        }
        const x = padX + (nPts > 1 ? (i / (nPts - 1)) * plotW : plotW);
        const y = padY + plotH - Math.min(1, Math.max(0, mag / maxMag)) * plotH;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      ctx.restore();
    });

    ctx.fillStyle = "rgba(148,163,184,0.85)";
    ctx.font = "10px monospace";
    ctx.fillText(`Scale ${maxMag.toFixed(isMm ? 3 : 2)} ${unitLabel} |Δr|`, 8, 11);
  }, [traces, sensorOrder, focusedSensorId, channelMag, isMm, unitLabel]);

  const latest = traces.length > 0 ? traces[traces.length - 1] : null;

  return (
    <div className="bg-[#111317] border border-white/[0.08] rounded-xl p-3 flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="font-semibold text-zinc-200 flex items-center gap-1.5">
          <Activity className="w-3.5 h-3.5 text-sky-400" />
          Multi-Channel Live Displacement Envelope (|Δr| {unitLabel})
        </span>
        <div className="flex flex-wrap items-center gap-2 font-mono text-[10px]">
          {sensorOrder.map((sid, idx) => {
            const mag = channelMag(sid, latest?.channels?.[sid]);
            const val =
              mag !== null ? `${mag.toFixed(isMm ? 3 : 2)}${unitLabel}` : "--";
            return (
              <span
                key={sid}
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-white/[0.03] border border-white/[0.07] text-zinc-300"
              >
                <span
                  className="w-2 h-2 rounded-full"
                  style={{ backgroundColor: TRACE_COLORS[idx % TRACE_COLORS.length] }}
                />
                {sid}: {val}
              </span>
            );
          })}
        </div>
      </div>

      <canvas
        ref={canvasRef}
        data-testid="mesh-live-oscilloscope"
        className="w-full h-[180px] rounded border border-white/[0.06] block"
      />
    </div>
  );
};

interface LiveMeshPanelProps {
  activeAsset: Asset | null;
  onStreamingChange?: (streaming: boolean) => void;
}

export const LiveMeshPanel: React.FC<LiveMeshPanelProps> = ({
  activeAsset,
  onStreamingChange,
}) => {
  const assetId = activeAsset?.asset_id || "";

  // Source type & inputs
  const [sourceType, setSourceType] = useState<MeshLiveSourceTypeV2>("replay");
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("portable_baseline");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [previewData, setPreviewData] = useState<VideoPreview | null>(null);
  const [fpsOverride, setFpsOverride] = useState<number | null>(null);
  const [playbackRateOverride, setPlaybackRateOverride] = useState<number | null>(null);
  const [loopReplay, setLoopReplay] = useState<boolean>(true);

  const [streamUrl, setStreamUrl] = useState<string>("");
  const [streamPreviewData, setStreamPreviewData] = useState<VideoPreview | null>(null);
  const [isGrabbingSnapshot, setIsGrabbingSnapshot] = useState(false);

  // Browser Webcam state
  const videoRef = useRef<HTMLVideoElement>(null);
  const webcamRef = useRef<MeshWebcamStreamer | null>(null);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [availableCameras, setAvailableCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [cameraInfo, setCameraInfo] = useState<WebcamInfo | null>(null);
  const [webcamSnapshotUrl, setWebcamSnapshotUrl] = useState<string | null>(null);
  const [webcamStats, setWebcamStats] = useState({
    fps: 0,
    droppedFrames: 0,
    bufferedAmount: 0,
  });

  // Sensors (M <= 8) & texture scoring
  const nativeWidth =
    sourceType === "browser_webcam"
      ? cameraInfo?.width || 1280
      : sourceType === "rtsp"
        ? streamPreviewData?.frame_width || streamPreviewData?.width || 1280
        : previewData?.frame_width || previewData?.width || 1280;
  const nativeHeight =
    sourceType === "browser_webcam"
      ? cameraInfo?.height || 720
      : sourceType === "rtsp"
        ? streamPreviewData?.frame_height || streamPreviewData?.height || 720
        : previewData?.frame_height || previewData?.height || 720;

  const previewImageBase64 =
    sourceType === "replay"
      ? previewData?.preview_image_base64 ||
        (previewData as (VideoPreview & { preview_png_base64?: string }) | null)?.preview_png_base64 ||
        null
      : sourceType === "rtsp"
        ? streamPreviewData?.preview_image_base64 ||
          (streamPreviewData as (VideoPreview & { preview_png_base64?: string }) | null)
            ?.preview_png_base64 ||
          null
        : webcamSnapshotUrl;

  const [meshSensors, setMeshSensors] = useState<VirtualSensorSpecV2[]>(() =>
    buildDefaultLiveMeshSensors(1280, 720, assetId),
  );
  const [activeMeshSensorId, setActiveMeshSensorId] = useState<string | null>("T1");
  const [textureScores, setTextureScores] = useState<Record<string, TexturePreviewItemV2>>({});
  const [texturePreviewLoading, setTexturePreviewLoading] = useState(false);

  // Calibrations, Baselines, Shutter
  const [calibrations, setCalibrations] = useState<StoredCalibrationV2[]>([]);
  const [selectedCalibrationId, setSelectedCalibrationId] = useState<string>("");
  const [customCalibration, setCustomCalibration] = useState<CameraCalibrationV2 | null>(null);
  const [isWizardOpen, setIsWizardOpen] = useState(false);

  const [spatialBaselines, setSpatialBaselines] = useState<StoredSpatialBaselineV2[]>([]);
  const [selectedBaselineId, setSelectedBaselineId] = useState<string>("");

  const [shutterMode, setShutterMode] = useState<ShutterModeV2>("UNKNOWN");
  const [exposureUs, setExposureUs] = useState<string>("");
  const [rowReadoutUs, setRowReadoutUs] = useState<string>("");
  const [nominalRpmOverride, setNominalRpmOverride] = useState<string | null>(null);
  const nominalRpm =
    nominalRpmOverride !== null
      ? nominalRpmOverride
      : activeAsset?.nominal_speed_rpm != null
        ? String(activeAsset.nominal_speed_rpm)
        : "";
  const playbackRate =
    playbackRateOverride !== null
      ? playbackRateOverride
      : presets.find((p) => p.preset_id === selectedPresetId)?.recommended_playback_rate ?? 1.0;
  const [nperseg, setNperseg] = useState<number>(128);
  const [pinnedOdsInput, setPinnedOdsInput] = useState<string>("");

  // Active Live Session
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [isStarting, setIsStarting] = useState(false);
  const [isStopping, setIsStopping] = useState(false);
  const [isCapturingSnapshot, setIsCapturingSnapshot] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [snapshotNotice, setSnapshotNotice] = useState<string | null>(null);
  const [liveTelemetry, setLiveTelemetry] = useState<MeshTelemetryPacketV2 | null>(null);
  const [liveTraces, setLiveTraces] = useState<MeshLiveTraceSampleV2[]>([]);
  const [persistedRun, setPersistedRun] = useState<StoredMeshRunV2 | null>(null);

  const isStreaming = activeSessionId !== null;

  useEffect(() => {
    onStreamingChange?.(isStreaming);
  }, [isStreaming, onStreamingChange]);

  const effectiveSensors = useMemo(() => {
    const outOfBounds = meshSensors.some((s) => {
      const [x, y, w, h] = s.bbox_xywh;
      return x < 0 || y < 0 || x + w > nativeWidth || y + h > nativeHeight;
    });
    if (outOfBounds || meshSensors.length === 0) {
      return buildDefaultLiveMeshSensors(nativeWidth, nativeHeight, assetId);
    }
    return meshSensors.slice(0, 8);
  }, [meshSensors, nativeWidth, nativeHeight, assetId]);

  const activeCalibrationObj = useMemo<CameraCalibrationV2 | null>(() => {
    if (customCalibration && (!selectedCalibrationId || customCalibration.calibration_id === selectedCalibrationId)) {
      return customCalibration;
    }
    const found = calibrations.find((c) => c.calibration_id === selectedCalibrationId);
    return found?.calibration ?? null;
  }, [customCalibration, calibrations, selectedCalibrationId]);

  // Instantiate MeshWebcamStreamer once
  useEffect(() => {
    const streamer = new MeshWebcamStreamer();
    streamer.onStatsUpdate = (st) => setWebcamStats(st);
    streamer.onStreamError = (msg) => setErrorMessage(msg);
    webcamRef.current = streamer;
    return () => {
      streamer.stopCamera();
    };
  }, []);

  // Load presets, calibrations, spatial baselines
  useEffect(() => {
    api.getPresets().then(setPresets).catch(() => {});
  }, []);

  useEffect(() => {
    api
      .listCalibrations()
      .then((allCals) => {
        const sorted = [...allCals].sort((a, b) => {
          const aMatch = a.asset_id && assetId && a.asset_id === assetId ? 0 : 1;
          const bMatch = b.asset_id && assetId && b.asset_id === assetId ? 0 : 1;
          return aMatch - bMatch;
        });
        setCalibrations(sorted);
      })
      .catch(() => setCalibrations([]));
    api
      .listSpatialBaselines(assetId || undefined)
      .then(setSpatialBaselines)
      .catch(() => setSpatialBaselines([]));
  }, [assetId]);

  // Load replay preset preview via async promise callback
  useEffect(() => {
    if (sourceType !== "replay" || !selectedPresetId || uploadedFile) return;
    let cancelled = false;
    api
      .getPreview({ preset_id: selectedPresetId })
      .then((res) => {
        if (cancelled) return;
        setPreviewData(res);
        setFpsOverride(res.recommended_fps_override ?? null);
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setErrorMessage(
            err instanceof Error ? err.message : "Failed to load video preview",
          );
        }
      });
    return () => {
      cancelled = true;
    };
  }, [sourceType, selectedPresetId, uploadedFile]);

  // Debounced live texture scoring via POST /api/mesh/preview-texture
  const runTexturePreview = useCallback(async () => {
    if (isStreaming || effectiveSensors.length === 0) return;
    if (sourceType === "replay" && !previewData) return;
    if (sourceType === "rtsp" && !streamPreviewData) return;
    if (sourceType === "browser_webcam" && !webcamSnapshotUrl) return;

    try {
      setTexturePreviewLoading(true);
      const payloadSensors = effectiveSensors.map((s) => {
        const [x, y, w, h] = s.bbox_xywh;
        const cx = Math.max(0, Math.min(nativeWidth - 6, Math.round(x)));
        const cy = Math.max(0, Math.min(nativeHeight - 6, Math.round(y)));
        const cw = Math.max(5, Math.min(nativeWidth - cx, Math.round(w)));
        const ch = Math.max(5, Math.min(nativeHeight - cy, Math.round(h)));
        return {
          sensor_id: s.sensor_id,
          bbox_xywh: [cx, cy, cw, ch] as [number, number, number, number],
        };
      });

      const res = await api.previewMeshTexture({
        preset_id: sourceType === "replay" && !uploadedFile ? selectedPresetId || null : null,
        upload_id: sourceType === "replay" && uploadedFile ? previewData?.upload_id || null : null,
        image_base64: sourceType !== "replay" ? previewImageBase64 : null,
        sensors: payloadSensors,
      });
      const map: Record<string, TexturePreviewItemV2> = {};
      for (const item of res.sensors) {
        map[item.sensor_id] = item;
      }
      setTextureScores(map);
    } catch {
      // Non-fatal while dragging boxes
    } finally {
      setTexturePreviewLoading(false);
    }
  }, [
    isStreaming,
    effectiveSensors,
    sourceType,
    previewData,
    streamPreviewData,
    webcamSnapshotUrl,
    nativeWidth,
    nativeHeight,
    uploadedFile,
    selectedPresetId,
    previewImageBase64,
  ]);

  useEffect(() => {
    const t = setTimeout(() => {
      runTexturePreview();
    }, 200);
    return () => clearTimeout(t);
  }, [runTexturePreview]);

  // WebSocket live mesh telemetry + trace streaming
  const { isConnected: isTelemetryConnected, sendCommand, sendBinary } = useMeshTelemetrySocket({
    sessionId: activeSessionId,
    onSnapshot: (pkt) => setLiveTelemetry(pkt),
    onTelemetry: (pkt) => setLiveTelemetry(pkt),
    onTraceBatch: (samples) => setLiveTraces(samples),
    onIngestError: (detail) => setErrorMessage(detail),
    onSessionEnded: (info) => {
      webcamRef.current?.stopStreaming();
      setActiveSessionId(null);
      if (info.error) setErrorMessage(info.error);
    },
    onError: (err) => console.error("Mesh WS error:", err),
  });

  // Automatically pump JPEG frames when browser_webcam + WebSocket opens
  useEffect(() => {
    if (
      activeSessionId &&
      sourceType === "browser_webcam" &&
      isTelemetryConnected &&
      webcamRef.current
    ) {
      webcamRef.current.startStreaming(sendBinary);
      return () => {
        webcamRef.current?.stopStreaming();
      };
    }
  }, [activeSessionId, sourceType, isTelemetryConnected, sendBinary]);

  // Source switch handler
  const handleSelectSource = (next: MeshLiveSourceTypeV2) => {
    if (isStreaming) return;
    setSourceType(next);
    setErrorMessage(null);
    if (next === "browser_webcam") {
      // Enforce scientific honesty default for standard browser webcams
      setShutterMode("ROLLING");
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadedFile(file);
    try {
      setIsUploading(true);
      setErrorMessage(null);
      const res = await api.getPreview({ file });
      setPreviewData(res);
      setFpsOverride(null);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to upload video");
      setUploadedFile(null);
    } finally {
      setIsUploading(false);
    }
  };

  const handleGrabRtspSnapshot = async () => {
    if (!streamUrl.trim()) {
      setErrorMessage("Enter an RTSP or HTTP stream URL first.");
      return;
    }
    try {
      setIsGrabbingSnapshot(true);
      setErrorMessage(null);
      const snap = await api.grabStreamSnapshot({ stream_url: streamUrl.trim(), timeout_s: 5 });
      setStreamPreviewData(snap);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to grab stream snapshot");
    } finally {
      setIsGrabbingSnapshot(false);
    }
  };

  const handleToggleCamera = async () => {
    const streamer = webcamRef.current;
    if (!streamer) return;
    if (isCameraActive) {
      streamer.stopCamera();
      setIsCameraActive(false);
      setCameraInfo(null);
      setWebcamSnapshotUrl(null);
    } else {
      try {
        setErrorMessage(null);
        await streamer.openCamera(selectedCameraId || undefined);
        if (videoRef.current) {
          streamer.attachVideoElement(videoRef.current);
        }
        setIsCameraActive(true);
        const info = streamer.getTrackSettings();
        if (info) setCameraInfo(info);

        if (typeof navigator !== "undefined" && navigator.mediaDevices?.enumerateDevices) {
          const devices = await navigator.mediaDevices.enumerateDevices();
          setAvailableCameras(devices.filter((d) => d.kind === "videoinput"));
        }

        // Capture a reference preview snapshot once video frames decode
        setTimeout(() => {
          const snap = streamer.captureSnapshotDataUrl();
          if (snap) setWebcamSnapshotUrl(snap.dataUrl);
        }, 450);
      } catch (err: unknown) {
        setErrorMessage(err instanceof Error ? err.message : "Failed to open camera");
      }
    }
  };

  const handleStartMeshSession = async () => {
    try {
      setIsStarting(true);
      setErrorMessage(null);
      setSnapshotNotice(null);
      setPersistedRun(null);
      setLiveTelemetry(null);
      setLiveTraces([]);

      if (sourceType === "browser_webcam" && webcamRef.current) {
        const snap = webcamRef.current.captureSnapshotDataUrl();
        if (snap) setWebcamSnapshotUrl(snap.dataUrl);
      }

      const pinnedHz = pinnedOdsInput.trim() ? Number(pinnedOdsInput) : null;
      const resp = await api.startMeshSession({
        source_type: sourceType,
        sensors: effectiveSensors,
        preset_id: sourceType === "replay" && !uploadedFile ? selectedPresetId || null : null,
        upload_id: sourceType === "replay" && uploadedFile ? previewData?.upload_id || null : null,
        stream_url: sourceType === "rtsp" ? streamUrl.trim() : null,
        calibration_id: selectedCalibrationId || activeCalibrationObj?.calibration_id || null,
        calibration: !selectedCalibrationId && customCalibration ? customCalibration : null,
        spatial_baseline_id: selectedBaselineId || null,
        asset_id: assetId || null,
        nominal_rpm: nominalRpm ? Number(nominalRpm) : null,
        expected_fps: cameraInfo?.frameRate || previewData?.fps || 30.0,
        fps_override: sourceType === "replay" ? fpsOverride : null,
        playback_rate: playbackRate,
        loop: loopReplay,
        nperseg_override: nperseg,
        shutter_mode: shutterMode,
        exposure_us: exposureUs ? Number(exposureUs) : null,
        row_readout_us: rowReadoutUs ? Number(rowReadoutUs) : null,
        pinned_ods_freq_hz:
          pinnedHz && Number.isFinite(pinnedHz) && pinnedHz > 0 ? pinnedHz : null,
      });

      setActiveSessionId(resp.session_id);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to start V2 mesh session");
    } finally {
      setIsStarting(false);
    }
  };

  const handleCaptureSnapshot = async () => {
    if (!activeSessionId) return;
    try {
      setIsCapturingSnapshot(true);
      setErrorMessage(null);
      const res = await api.captureMeshSnapshot(activeSessionId);
      if (res.run_id) {
        setSnapshotNotice(`Saved live mesh snapshot to history: ${res.run_id}`);
        api.getMeshRun(res.run_id).then(setPersistedRun).catch(() => {});
      } else {
        setSnapshotNotice(res.status || "Snapshot captured");
      }
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to capture live mesh snapshot");
    } finally {
      setIsCapturingSnapshot(false);
    }
  };

  const handleStopMeshSession = async () => {
    if (!activeSessionId) return;
    try {
      setIsStopping(true);
      setErrorMessage(null);
      webcamRef.current?.stopStreaming();
      const stopped = await api.stopMeshSession(activeSessionId, true);
      setActiveSessionId(null);
      if (stopped.run_id) {
        setSnapshotNotice(`Persisted live V2 run: ${stopped.run_id}`);
        const full = await api.getMeshRun(stopped.run_id).catch(() => null);
        if (full) setPersistedRun(full);
      }
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to stop mesh session");
    } finally {
      setIsStopping(false);
    }
  };

  const handleRecalibrate = async () => {
    if (!activeSessionId) return;
    try {
      if (sourceType === "browser_webcam") {
        webcamRef.current?.requestRecalibration();
      }
      await api.recalibrateMeshSession(activeSessionId);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Recalibration request failed");
    }
  };

  const handleApplyOdsFreq = async (freqHz: number | null) => {
    setPinnedOdsInput(freqHz != null ? String(freqHz) : "");
    if (!activeSessionId) return;
    try {
      sendCommand({ type: "set_ods_freq", freq_hz: freqHz });
      const res = await api.setMeshOdsFreq(activeSessionId, freqHz);
      if (res.telemetry) setLiveTelemetry(res.telemetry);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to update live ODS frequency");
    }
  };

  const { entries: tableEntries, budgets: tableBudgets } = useMemo(
    () =>
      packetToMeshSummaryEntries(
        liveTelemetry,
        effectiveSensors,
        textureScores,
        assetId,
      ),
    [liveTelemetry, effectiveSensors, textureScores, assetId],
  );

  const selectedBaselineOds = useMemo(() => {
    if (!selectedBaselineId || !liveTelemetry?.ods_live) return null;
    const found = spatialBaselines.find((b) => b.baseline_id === selectedBaselineId);
    if (!found) return null;
    const refMap = found.spatial_baseline.reference_ods_by_freq || {};
    const targetHz = liveTelemetry.ods_live.frequency_hz;
    let best: typeof liveTelemetry.ods_live | null = null;
    let bestDiff = Infinity;
    for (const [k, ods] of Object.entries(refMap)) {
      const f = Number(k);
      if (Number.isFinite(f) && Math.abs(f - targetHz) < bestDiff) {
        bestDiff = Math.abs(f - targetHz);
        best = ods;
      }
    }
    return best;
  }, [selectedBaselineId, spatialBaselines, liveTelemetry]);

  const warmupPct = liveTelemetry
    ? Math.min(
        100,
        Math.round(
          (liveTelemetry.buffer_filled /
            Math.max(1, liveTelemetry.required_warmup_samples)) *
            100,
        ),
      )
    : 0;

  return (
    <div className="flex flex-col gap-4" data-testid="live-mesh-panel">
      {/* Error / Snapshot Notices */}
      {errorMessage && (
        <div className="flex items-center justify-between p-3 bg-rose-950/40 border border-rose-800 rounded-lg text-rose-300 text-xs font-mono">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorMessage(null)}
            className="text-zinc-400 hover:text-white cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {snapshotNotice && (
        <div
          data-testid="mesh-snapshot-notice"
          className="flex items-center justify-between p-3 bg-emerald-950/40 border border-emerald-700/60 rounded-lg text-emerald-300 text-xs font-mono"
        >
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>{snapshotNotice}</span>
          </div>
          <button
            type="button"
            onClick={() => setSnapshotNotice(null)}
            className="text-zinc-400 hover:text-white cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        {/* LEFT COLUMN (7 Cols): Source Config + Calibration + Interactive Mesh Stage */}
        <div className="lg:col-span-7 flex flex-col gap-4">
          <div className="p-3.5 bg-[#0D121A] border border-white/[0.08] rounded-xl flex flex-col gap-3">
            {/* Source Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
              <span className="text-xs font-semibold text-zinc-200 flex items-center gap-2">
                <Radio className="w-4 h-4 text-sky-400" />
                V2 REAL-TIME MESH SOURCE (M &le; 8 SENSORS)
              </span>

              <div className="flex items-center bg-[#131B26] border border-white/10 rounded-lg p-0.5 text-xs font-mono">
                <button
                  type="button"
                  data-testid="mesh-mode-replay"
                  disabled={isStreaming}
                  onClick={() => handleSelectSource("replay")}
                  className={`flex items-center gap-1.5 px-3 py-1 rounded cursor-pointer transition ${
                    sourceType === "replay"
                      ? "bg-sky-500 text-slate-950 font-semibold"
                      : "text-zinc-400 hover:text-white"
                  } disabled:opacity-40`}
                >
                  <Film className="w-3.5 h-3.5" />
                  Video Replay
                </button>
                <button
                  type="button"
                  data-testid="mesh-mode-webcam"
                  disabled={isStreaming}
                  onClick={() => handleSelectSource("browser_webcam")}
                  className={`flex items-center gap-1.5 px-3 py-1 rounded cursor-pointer transition ${
                    sourceType === "browser_webcam"
                      ? "bg-sky-500 text-slate-950 font-semibold"
                      : "text-zinc-400 hover:text-white"
                  } disabled:opacity-40`}
                >
                  <Camera className="w-3.5 h-3.5" />
                  Browser Camera
                </button>
                <button
                  type="button"
                  data-testid="mesh-mode-rtsp"
                  disabled={isStreaming}
                  onClick={() => handleSelectSource("rtsp")}
                  className={`flex items-center gap-1.5 px-3 py-1 rounded cursor-pointer transition ${
                    sourceType === "rtsp"
                      ? "bg-sky-500 text-slate-950 font-semibold"
                      : "text-zinc-400 hover:text-white"
                  } disabled:opacity-40`}
                >
                  <Globe className="w-3.5 h-3.5" />
                  RTSP Stream
                </button>
              </div>
            </div>

            {/* Source Specific Controls */}
            {sourceType === "replay" && (
              <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5 text-xs items-end">
                <div className="md:col-span-5">
                  <label className="text-[11px] text-zinc-400 block mb-1">Preset Clip</label>
                  <select
                    data-testid="select-live-mesh-preset"
                    disabled={isStreaming || uploadedFile !== null}
                    value={selectedPresetId}
                    onChange={(e) => {
                      setSelectedPresetId(e.target.value);
                      setPlaybackRateOverride(null);
                    }}
                    className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 text-zinc-100"
                  >
                    {presets.map((p) => (
                      <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                        {p.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="md:col-span-3 flex items-center gap-1.5">
                  <label className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 bg-[#161920] hover:bg-[#1e232d] border border-white/[0.1] rounded-lg text-zinc-200 cursor-pointer">
                    <Upload className="w-3.5 h-3.5 text-sky-400" />
                    <span className="truncate">{uploadedFile ? uploadedFile.name : "Upload MP4"}</span>
                    <input
                      type="file"
                      accept="video/*"
                      disabled={isStreaming || isUploading}
                      onChange={handleFileUpload}
                      className="hidden"
                    />
                  </label>
                  {uploadedFile && (
                    <button
                      type="button"
                      disabled={isStreaming}
                      onClick={() => setUploadedFile(null)}
                      className="px-2 py-1.5 bg-white/[0.05] border border-white/[0.1] rounded text-zinc-300 cursor-pointer"
                    >
                      Clear
                    </button>
                  )}
                </div>

                <div className="md:col-span-2">
                  <label className="text-[11px] text-zinc-400 block mb-1">Speed</label>
                  <select
                    disabled={isStreaming}
                    value={playbackRate}
                    onChange={(e) => setPlaybackRateOverride(Number(e.target.value))}
                    className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                  >
                    <option value={0.5}>0.5×</option>
                    <option value={1}>1.0×</option>
                    <option value={2}>2.0×</option>
                  </select>
                </div>

                <div className="md:col-span-2 flex items-center gap-2 pb-1.5">
                  <input
                    id="live-mesh-loop"
                    type="checkbox"
                    disabled={isStreaming}
                    checked={loopReplay}
                    onChange={(e) => setLoopReplay(e.target.checked)}
                    className="rounded border-white/20"
                  />
                  <label htmlFor="live-mesh-loop" className="text-zinc-300 text-xs">
                    Loop
                  </label>
                </div>
              </div>
            )}

            {sourceType === "browser_webcam" && (
              <div className="flex flex-col gap-2 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      data-testid="btn-toggle-mesh-camera"
                      disabled={isStreaming}
                      onClick={handleToggleCamera}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg font-medium cursor-pointer border ${
                        isCameraActive
                          ? "bg-rose-500/20 text-rose-300 border-rose-500/40"
                          : "bg-sky-500/15 text-sky-300 border-sky-500/30"
                      }`}
                    >
                      <Camera className="w-3.5 h-3.5" />
                      {isCameraActive ? "Stop Camera" : "Enable Camera"}
                    </button>

                    {availableCameras.length > 0 && (
                      <select
                        disabled={isStreaming || isCameraActive}
                        value={selectedCameraId}
                        onChange={(e) => setSelectedCameraId(e.target.value)}
                        className="bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 text-zinc-200"
                      >
                        {availableCameras.map((d, i) => (
                          <option key={d.deviceId || i} value={d.deviceId}>
                            {d.label || `Camera ${i + 1}`}
                          </option>
                        ))}
                      </select>
                    )}
                  </div>

                  {isCameraActive && (
                    <span className="font-mono text-[11px] text-zinc-400">
                      {cameraInfo?.width}×{cameraInfo?.height} · Push {webcamStats.fps} FPS · Drop {webcamStats.droppedFrames}
                    </span>
                  )}
                </div>

                <div className="p-2 rounded bg-amber-950/30 border border-amber-500/30 text-amber-300 text-[11px] flex items-center gap-2">
                  <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
                  <span>
                    Browser webcams typically use Rolling Shutter (defaulted to <strong className="font-mono">ROLLING</strong>). Inter-sensor phase above the rolling-shutter cap is masked unless Row Readout or Global Shutter is verified.
                  </span>
                </div>
              </div>
            )}

            {sourceType === "rtsp" && (
              <div className="flex flex-wrap items-end gap-2 text-xs">
                <div className="flex-1 min-w-[220px]">
                  <label className="text-[11px] text-zinc-400 block mb-1">RTSP / HTTP Stream URL</label>
                  <input
                    type="text"
                    disabled={isStreaming}
                    placeholder="rtsp://192.168.1.50:554/stream1"
                    value={streamUrl}
                    onChange={(e) => setStreamUrl(e.target.value)}
                    className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
                  />
                </div>
                <button
                  type="button"
                  disabled={isStreaming || isGrabbingSnapshot || !streamUrl.trim()}
                  onClick={handleGrabRtspSnapshot}
                  className="px-3 py-1.5 rounded-lg bg-[#161920] hover:bg-[#1d222c] border border-white/[0.1] text-zinc-200 cursor-pointer disabled:opacity-40"
                >
                  {isGrabbingSnapshot ? "Grabbing..." : "Grab Frame 0"}
                </button>
              </div>
            )}

            {/* Calibration, Baseline & Acquisition Parameters */}
            <div className="grid grid-cols-2 md:grid-cols-6 gap-2.5 text-xs pt-2 border-t border-white/[0.06]">
              <div className="col-span-2">
                <label className="text-[11px] text-zinc-400 block mb-1">Planar Calibration</label>
                <select
                  data-testid="select-live-calibration"
                  disabled={isStreaming}
                  value={selectedCalibrationId}
                  onChange={(e) => {
                    setSelectedCalibrationId(e.target.value);
                    setCustomCalibration(null);
                  }}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                >
                  <option value="">None (Pixel-only)</option>
                  {customCalibration && (
                    <option value={customCalibration.calibration_id}>
                      {customCalibration.calibration_id} ({customCalibration.level})
                    </option>
                  )}
                  {calibrations.map((c) => (
                    <option key={c.calibration_id} value={c.calibration_id}>
                      {c.calibration_id} ({c.level})
                    </option>
                  ))}
                </select>
              </div>

              <div className="col-span-2">
                <label className="text-[11px] text-zinc-400 block mb-1">Spatial Baseline (MAC)</label>
                <select
                  data-testid="select-live-spatial-baseline"
                  disabled={isStreaming}
                  value={selectedBaselineId}
                  onChange={(e) => setSelectedBaselineId(e.target.value)}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                >
                  <option value="">None (standalone)</option>
                  {spatialBaselines.map((b) => (
                    <option key={b.baseline_id} value={b.baseline_id}>
                      {b.baseline_id} ({b.spatial_baseline.sensor_ids.length} ch)
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Shutter</label>
                <select
                  data-testid="select-live-shutter-mode"
                  disabled={isStreaming}
                  value={shutterMode}
                  onChange={(e) => setShutterMode(e.target.value as ShutterModeV2)}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                >
                  <option value="UNKNOWN">UNKNOWN</option>
                  <option value="GLOBAL">GLOBAL</option>
                  <option value="ROLLING">ROLLING</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Welch N</label>
                <select
                  disabled={isStreaming}
                  value={nperseg}
                  onChange={(e) => setNperseg(Number(e.target.value))}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                >
                  <option value={64}>64</option>
                  <option value={128}>128</option>
                  <option value={256}>256</option>
                  <option value={512}>512</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2.5 text-xs">
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Exposure (µs)</label>
                <input
                  type="number"
                  min="1"
                  disabled={isStreaming}
                  placeholder="Optional"
                  value={exposureUs}
                  onChange={(e) => setExposureUs(e.target.value)}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Row Readout (µs)</label>
                <input
                  type="number"
                  min="0.1"
                  disabled={isStreaming}
                  placeholder="Optional"
                  value={rowReadoutUs}
                  onChange={(e) => setRowReadoutUs(e.target.value)}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">Nominal RPM</label>
                <input
                  type="number"
                  min="1"
                  disabled={isStreaming}
                  placeholder="Optional"
                  value={nominalRpm}
                  onChange={(e) => setNominalRpmOverride(e.target.value)}
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-400 block mb-1">FPS Override</label>
                <input
                  type="number"
                  min="1"
                  disabled={isStreaming || sourceType !== "replay"}
                  placeholder="Auto"
                  value={fpsOverride ?? ""}
                  onChange={(e) =>
                    setFpsOverride(e.target.value ? Number(e.target.value) : null)
                  }
                  className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2 py-1.5 font-mono text-zinc-100"
                />
              </div>
            </div>
          </div>

          {/* Interactive Virtual Sensor Mesh Editor + Live Video Canvas */}
          <RoiInteractiveCanvas
            meshMode={true}
            maxMeshSensors={8}
            videoRef={videoRef}
            isCameraActive={sourceType === "browser_webcam" && isCameraActive}
            previewImageBase64={previewImageBase64}
            mjpegSessionId={
              sourceType === "replay" || sourceType === "rtsp" ? activeSessionId : null
            }
            nativeWidth={nativeWidth}
            nativeHeight={nativeHeight}
            targetRoi={{ x: 0, y: 0, width: 64, height: 64 }}
            anchorRoi={{ x: 0, y: 0, width: 64, height: 64 }}
            onTargetRoiChange={() => {}}
            onAnchorRoiChange={() => {}}
            meshSensors={effectiveSensors}
            activeMeshSensorId={activeMeshSensorId}
            onMeshSensorsChange={(next) => setMeshSensors(next.slice(0, 8))}
            onSelectMeshSensor={setActiveMeshSensorId}
            textureScores={textureScores}
            texturePreviewLoading={texturePreviewLoading}
            onOpenCalibrationWizard={() => setIsWizardOpen(true)}
            calibrationV2={activeCalibrationObj}
            isStreaming={isStreaming}
            assetId={assetId || null}
          />

          {/* Transport Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2.5 p-3 bg-[#0D121A] border border-white/[0.08] rounded-xl">
            <div className="flex flex-wrap items-center gap-2">
              {!isStreaming ? (
                <>
                  <button
                    type="button"
                    data-testid="btn-live-mesh-texture"
                    disabled={texturePreviewLoading}
                    onClick={runTexturePreview}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#161920] hover:bg-[#1e232d] border border-white/[0.1] text-zinc-200 text-xs cursor-pointer"
                  >
                    <RefreshCw
                      className={`w-3.5 h-3.5 ${texturePreviewLoading ? "animate-spin" : ""}`}
                    />
                    Check Texture
                  </button>

                  <button
                    type="button"
                    data-testid="btn-start-mesh-session"
                    disabled={
                      isStarting ||
                      isUploading ||
                      effectiveSensors.length === 0 ||
                      (sourceType === "browser_webcam" && !isCameraActive) ||
                      (sourceType === "rtsp" && !streamUrl.trim())
                    }
                    onClick={handleStartMeshSession}
                    className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs cursor-pointer transition disabled:opacity-40"
                  >
                    {isStarting ? (
                      <Loader2 className="w-4 h-4 animate-spin" />
                    ) : (
                      <Play className="w-4 h-4 fill-slate-950" />
                    )}
                    {isStarting ? "Starting Mesh..." : "Start Mesh Monitoring (V2)"}
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    data-testid="btn-stop-mesh-session"
                    disabled={isStopping}
                    onClick={handleStopMeshSession}
                    className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-white font-semibold text-xs cursor-pointer disabled:opacity-40"
                  >
                    <Square className="w-3.5 h-3.5 fill-white" />
                    {isStopping ? "Stopping..." : "Stop & Save Run"}
                  </button>

                  <button
                    type="button"
                    data-testid="btn-capture-mesh-snapshot"
                    disabled={isCapturingSnapshot}
                    onClick={handleCaptureSnapshot}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 font-medium text-xs cursor-pointer disabled:opacity-40"
                  >
                    {isCapturingSnapshot ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <BookmarkCheck className="w-3.5 h-3.5" />
                    )}
                    Save Live Snapshot to History
                  </button>

                  <button
                    type="button"
                    data-testid="btn-recalibrate-mesh-session"
                    onClick={handleRecalibrate}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#161920] hover:bg-[#1e232d] border border-white/[0.1] text-zinc-200 text-xs cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5 text-sky-400" />
                    Re-lock Reference
                  </button>
                </>
              )}
            </div>

            <span className="font-mono text-[11px] text-zinc-400">
              Sensors: {effectiveSensors.length}/8 (
              {effectiveSensors.filter((s) => s.role === "TARGET").length} Tgt /{" "}
              {effectiveSensors.filter((s) => s.role === "STATIC_ANCHOR").length} Anc)
            </span>
          </div>
        </div>

        {/* RIGHT COLUMN (5 Cols): Live State, UncertaintyBadge, Sparklines, Layer 1 Summary */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          {/* Engine State & Buffer Progress Card */}
          <div
            data-testid="mesh-live-status-card"
            className="p-3.5 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-2.5 text-xs"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 font-mono">
                <span
                  className={`w-2.5 h-2.5 rounded-full ${
                    liveTelemetry?.state === "ACTIVE"
                      ? "bg-emerald-400"
                      : liveTelemetry?.state === "DEGRADED"
                        ? "bg-rose-500"
                        : isStreaming
                          ? "bg-amber-400 animate-pulse"
                          : "bg-zinc-600"
                  }`}
                />
                <span className="font-semibold text-white">
                  STATE:{" "}
                  <span data-testid="mesh-live-state">
                    {liveTelemetry?.state || (isStreaming ? "BUFFERING" : "IDLE")}
                  </span>
                </span>
              </div>

              <span className="font-mono text-[11px] text-zinc-400">
                WS {isTelemetryConnected ? "Connected" : isStreaming ? "Connecting..." : "Off"}
              </span>
            </div>

            {/* Warmup bar */}
            <div className="flex flex-col gap-1">
              <div className="flex justify-between font-mono text-[10px] text-zinc-400">
                <span>
                  Ring Buffer: {liveTelemetry?.buffer_filled ?? 0} /{" "}
                  {liveTelemetry?.buffer_capacity ?? 512} (warmup{" "}
                  {liveTelemetry?.required_warmup_samples ?? 64})
                </span>
                <span>{warmupPct}%</span>
              </div>
              <div className="w-full h-1.5 bg-white/[0.06] rounded-full overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all duration-300"
                  style={{ width: `${warmupPct}%` }}
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 font-mono text-[11px]">
              <div className="p-2 rounded bg-[#161920] border border-white/[0.06]">
                <span className="text-[10px] text-zinc-500 block">Measured FPS</span>
                <span className="text-sky-300 font-semibold tabular-nums">
                  {liveTelemetry ? `${liveTelemetry.measured_fps.toFixed(1)} Hz` : "--"}
                </span>
              </div>
              <div className="p-2 rounded bg-[#161920] border border-white/[0.06]">
                <span className="text-[10px] text-zinc-500 block">Ego-Motion Tier</span>
                <span className="text-zinc-200 font-semibold truncate block">
                  {liveTelemetry?.ego_motion_summary?.tier_used || "NONE"}
                </span>
              </div>
              <div className="p-2 rounded bg-[#161920] border border-white/[0.06]">
                <span className="text-[10px] text-zinc-500 block">Valid Ratio</span>
                <span className="text-zinc-200 font-semibold tabular-nums">
                  {liveTelemetry ? `${(liveTelemetry.valid_ratio * 100).toFixed(0)}%` : "--"}
                </span>
              </div>
            </div>

            {/* ODS Target Frequency Pin Control */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-white/[0.06]">
              <div className="flex items-center gap-1.5 font-mono text-[11px] text-zinc-300">
                <Pin className="w-3.5 h-3.5 text-sky-400" />
                <span>ODS Track:</span>
                <strong className="text-sky-300">
                  {liveTelemetry?.active_ods_freq_hz != null
                    ? `${liveTelemetry.active_ods_freq_hz.toFixed(2)} Hz`
                    : "Auto Peak"}
                </strong>
              </div>

              <div className="flex items-center gap-1.5">
                <input
                  type="number"
                  step="0.1"
                  min="0.1"
                  placeholder="Pin Hz"
                  value={pinnedOdsInput}
                  onChange={(e) => setPinnedOdsInput(e.target.value)}
                  className="w-20 bg-[#161920] border border-white/[0.1] rounded px-2 py-1 font-mono text-[11px] text-zinc-100"
                />
                <button
                  type="button"
                  data-testid="btn-pin-ods-freq"
                  onClick={() => {
                    const f = Number(pinnedOdsInput);
                    if (Number.isFinite(f) && f > 0) handleApplyOdsFreq(f);
                  }}
                  className="px-2 py-1 rounded bg-sky-500/20 border border-sky-500/40 text-sky-300 font-mono text-[11px] cursor-pointer"
                >
                  Pin
                </button>
                <button
                  type="button"
                  onClick={() => handleApplyOdsFreq(null)}
                  className="px-2 py-1 rounded bg-white/[0.05] border border-white/[0.1] text-zinc-300 font-mono text-[11px] cursor-pointer"
                >
                  Auto
                </button>
              </div>
            </div>
          </div>

          {/* Live Uncertainty & Metrology Honesty Badge */}
          {liveTelemetry?.validity && (
            <UncertaintyBadge
              validity={liveTelemetry.validity}
              calibration={activeCalibrationObj}
            />
          )}

          {/* Real-time Multi-Channel Trace Canvas */}
          <MultiChannelLiveCanvas
            traces={liveTraces}
            specs={effectiveSensors}
            sensorOrder={effectiveSensors.map((s) => s.sensor_id)}
            focusedSensorId={activeMeshSensorId}
            calibration={activeCalibrationObj}
            resetKey={activeSessionId}
          />

          {/* Live Layer 1 Physics + Baseline MAC Card */}
          <div className="p-3.5 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-zinc-200">
                Layer 1 Spatial Physics (Real-Time)
              </span>
              <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-sky-500/15 border border-sky-500/30 text-sky-300">
                {liveTelemetry?.layer1_status || "IDLE"}
              </span>
            </div>

            {liveTelemetry?.baseline_mac != null && (
              <div className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#161920] border border-white/[0.06] font-mono text-[11px]">
                <span className="text-zinc-400">Live Baseline MAC Similarity</span>
                <span
                  className={
                    liveTelemetry.baseline_mac >= 0.85
                      ? "text-emerald-300 font-semibold"
                      : "text-amber-300 font-semibold"
                  }
                >
                  {liveTelemetry.baseline_mac.toFixed(3)}
                </span>
              </div>
            )}

            {liveTelemetry?.layer1_summary?.top_hypothesis && (
              <div className="p-2.5 rounded bg-[#161920] border border-white/[0.06] text-[11px]">
                <div className="flex items-center justify-between text-zinc-200 font-semibold">
                  <span>{liveTelemetry.layer1_summary.top_hypothesis.label}</span>
                  <span className="font-mono text-[10px] text-amber-300">
                    {liveTelemetry.layer1_summary.top_hypothesis.confidence_tier}
                  </span>
                </div>
                <p className="text-zinc-400 mt-1">
                  {liveTelemetry.layer1_summary.top_hypothesis.required_verification}
                </p>
              </div>
            )}

            {liveTelemetry?.warnings && liveTelemetry.warnings.length > 0 && (
              <div className="flex flex-wrap gap-1 pt-1">
                {liveTelemetry.warnings.slice(0, 4).map((w, idx) => (
                  <span
                    key={`${w}_${idx}`}
                    className="px-2 py-0.5 rounded bg-amber-950/30 border border-amber-600/30 text-amber-300 font-mono text-[10px]"
                  >
                    {w}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Live Discrete-Point Spatial ODS & Full-Width Per-Channel Table */}
      {liveTelemetry && (
        <div className="flex flex-col gap-5">
          <SpatialOdsView
            previewImageBase64={previewImageBase64}
            nativeWidth={nativeWidth}
            nativeHeight={nativeHeight}
            sensors={tableEntries}
            odsResults={liveTelemetry.ods_live ? [liveTelemetry.ods_live] : []}
            odsUnits={liveTelemetry.ods_units}
            validity={liveTelemetry.validity}
            baselineOds={selectedBaselineOds}
            onQueryOds={(freqHz) => handleApplyOdsFreq(freqHz)}
          />

          <MeshChannelTable
            sensors={tableEntries}
            uncertaintyBudgets={tableBudgets}
            calibrationLevel={activeCalibrationObj?.level ?? "PIXEL_ONLY"}
            selectedSensorId={activeMeshSensorId}
            onSelectSensor={setActiveMeshSensorId}
          />
        </div>
      )}

      {/* Post-Stop / Post-Snapshot Full V2 Two-Layer Report */}
      {persistedRun && (
        <div className="flex flex-col gap-4 pt-2 border-t border-white/[0.08]" data-testid="live-mesh-persisted-report">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-white">
              Persisted V2 Mesh Inspection Report:{" "}
              <span className="font-mono text-sky-300">{persistedRun.run_id}</span>
            </span>
            <span className="font-mono text-zinc-400">
              {persistedRun.summary.frames_analysed} frames · {persistedRun.summary.fps_used.toFixed(1)} Hz
            </span>
          </div>
          <DiagnosticPanel
            result={null}
            diagnosticsV2={persistedRun.diagnostics_v2}
            validityV2={persistedRun.validity}
          />
        </div>
      )}

      {/* Calibration Wizard Modal */}
      <CalibrationWizard
        isOpen={isWizardOpen}
        onClose={() => setIsWizardOpen(false)}
        previewImageBase64={previewImageBase64}
        nativeWidth={nativeWidth}
        nativeHeight={nativeHeight}
        assetId={assetId || null}
        presetId={sourceType === "replay" && !uploadedFile ? selectedPresetId || null : null}
        uploadId={sourceType === "replay" && uploadedFile ? previewData?.upload_id || null : null}
        activeCalibration={activeCalibrationObj}
        onCalibrationSelected={(cal) => {
          setCustomCalibration(cal);
          setSelectedCalibrationId(cal.calibration_id);
          api.listCalibrations(assetId || undefined).then(setCalibrations).catch(() => {});
        }}
      />
    </div>
  );
};
