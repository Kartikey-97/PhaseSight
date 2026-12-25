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
import { api, getVideoStreamUrl } from "@/lib/api";
import { clientAuthHeaders, getPhaseSightClientId } from "@/lib/clientSession";
import { API_BASE } from "@/lib/config";
import { computeWelchSpectralMetrics } from "@/lib/meshBundle";
import { useMeshTelemetrySocket } from "@/lib/useTelemetrySocket";
import { MeshWebcamStreamer } from "@/lib/webcamStreamer";
import { OKABE_ITO_PALETTE } from "@/lib/colormaps";
import {
  Activity,
  BookmarkCheck,
  Camera,
  ChevronDown,
  Crosshair,
  LayoutGrid,
  Loader2,
  Pin,
  Play,
  Radio,
  RotateCcw,
  SlidersHorizontal,
  Square,
  SwitchCamera,
  Upload,
  Video,
} from "lucide-react";
import {
  formatCompactPresetLabel,
  humanizeDofMode,
  humanizeLiveState,
  humanizePhysicsStatus,
  humanizeTimebaseSource,
  humanizeValidityState,
  shortSensorCode,
} from "@/lib/labels";

interface LiveWorkspaceProps {
  presets: Preset[];
  activeAsset: Asset | null;
  sensors: VirtualSensorSpecV2[];
  activeCalibration: CameraCalibrationV2 | null;
  calibrationSourceKey?: string | null;
  inspectPresetId?: string;
  inspectUploadId?: string | null;
  activeSpatialBaselineId: string | null;
  trustSlot?: React.ReactNode;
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

interface WebcamRegionBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

function getDefaultWebcamRegion(fw: number, fh: number): WebcamRegionBox {
  const w = Math.max(240, fw);
  const h = Math.max(180, fh);
  return {
    x: Math.round(w * 0.25),
    y: Math.round(h * 0.20),
    w: Math.round(w * 0.50),
    h: Math.round(h * 0.56),
  };
}

function clampWebcamRegion(box: WebcamRegionBox, fw: number, fh: number): WebcamRegionBox {
  const minW = Math.min(fw - 16, 80);
  const minH = Math.min(fh - 16, 60);
  const rw = Math.max(minW, Math.min(fw - 8, Math.round(box.w)));
  const rh = Math.max(minH, Math.min(fh - 8, Math.round(box.h)));
  const rx = Math.max(4, Math.min(fw - rw - 4, Math.round(box.x)));
  const ry = Math.max(4, Math.min(fh - rh - 4, Math.round(box.y)));
  return { x: rx, y: ry, w: rw, h: rh };
}

function boxesOverlapPad(
  ax: number,
  ay: number,
  aw: number,
  ah: number,
  b: WebcamRegionBox,
  pad = 8,
): boolean {
  return !(
    ax + aw + pad <= b.x ||
    b.x + b.w + pad <= ax ||
    ay + ah + pad <= b.y ||
    b.y + b.h + pad <= ay
  );
}

/**
 * Deterministically place 4 high-gradient target sensors strictly inside `region`
 * (smoothed 3x3 luminance gradient per quadrant so repeated clicks never jump)
 * and 1-2 stationary anchors strictly outside `region` on quiet frame corners.
 */
function placeWebcamSensorsDeterministically(
  imgData: Uint8ClampedArray,
  fw: number,
  fh: number,
  rawRegion: WebcamRegionBox,
  assetId: string,
): VirtualSensorSpecV2[] {
  const region = clampWebcamRegion(rawRegion, fw, fh);
  const total = fw * fh;
  const lum = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const p = i * 4;
    lum[i] = imgData[p] * 0.299 + imgData[p + 1] * 0.587 + imgData[p + 2] * 0.114;
  }

  // Smooth 3x3 Gaussian kernel so sensor shot noise never swaps quadrant winners
  const smooth = new Float32Array(total);
  for (let y = 0; y < fh; y++) {
    const ym = Math.max(0, y - 1);
    const yp = Math.min(fh - 1, y + 1);
    for (let x = 0; x < fw; x++) {
      const xm = Math.max(0, x - 1);
      const xp = Math.min(fw - 1, x + 1);
      smooth[y * fw + x] =
        (lum[ym * fw + xm] +
          2 * lum[ym * fw + x] +
          lum[ym * fw + xp] +
          2 * lum[y * fw + xm] +
          4 * lum[y * fw + x] +
          2 * lum[y * fw + xp] +
          lum[yp * fw + xm] +
          2 * lum[yp * fw + x] +
          lum[yp * fw + xp]) /
        16;
    }
  }

  const gx = new Float32Array(total);
  const gy = new Float32Array(total);
  for (let y = 1; y < fh - 1; y++) {
    for (let x = 1; x < fw - 1; x++) {
      const idx = y * fw + x;
      gx[idx] = Math.abs(smooth[idx + 1] - smooth[idx - 1]);
      gy[idx] = Math.abs(smooth[idx + fw] - smooth[idx - fw]);
    }
  }

  const patchStats = (bx: number, by: number, size: number) => {
    let gxSum = 0;
    let gySum = 0;
    let lSum = 0;
    let lMin = 255;
    let lMax = 0;
    let clippedCnt = 0;
    let cnt = 0;
    const yEnd = Math.min(fh, by + size);
    const xEnd = Math.min(fw, bx + size);
    for (let py = by; py < yEnd; py += 2) {
      for (let px = bx; px < xEnd; px += 2) {
        const idx = py * fw + px;
        const lv = smooth[idx];
        gxSum += gx[idx];
        gySum += gy[idx];
        lSum += lv;
        if (lv < lMin) lMin = lv;
        if (lv > lMax) lMax = lv;
        if (lv >= 240 || lv <= 6) clippedCnt++;
        cnt++;
      }
    }
    const n = Math.max(1, cnt);
    const gxMean = gxSum / n;
    const gyMean = gySum / n;
    const clippedFrac = clippedCnt / n;
    // 2D cornerness prefers true isotropic 2D speckle over 1D panel borders or clipped status-bar icons
    const cornerScore = Math.min(gxMean, gyMean) * Math.max(0.05, 1 - clippedFrac * 4);
    return {
      gradMean: gxMean + gyMean,
      cornerScore,
      meanLum: lSum / n,
      dynRange: lMax - lMin,
      clippedFrac,
    };
  };

  // 4 targets strictly inside region across 4 deterministic quadrants (TL, TR, BL, BR)
  const tBox = Math.max(22, Math.min(36, Math.floor(Math.min(region.w, region.h) * 0.34)));
  const inset = Math.min(8, Math.floor(tBox * 0.2));
  const midX = region.x + Math.floor(region.w / 2);
  const midY = region.y + Math.floor(region.h / 2);
  const quadDefs: Array<[number, number, number, number]> = [
    [region.x + inset, region.y + inset, midX, midY],
    [midX, region.y + inset, region.x + region.w - inset, midY],
    [region.x + inset, midY, midX, region.y + region.h - inset],
    [midX, midY, region.x + region.w - inset, region.y + region.h - inset],
  ];

  const out: VirtualSensorSpecV2[] = [];
  const stride = Math.max(2, Math.floor(tBox * 0.18));

  quadDefs.forEach(([qx0, qy0, qx1, qy1], idx) => {
    const minX = Math.max(region.x, Math.min(qx0, region.x + region.w - tBox));
    const maxX = Math.min(region.x + region.w - tBox, Math.max(minX, qx1 - tBox));
    const minY = Math.max(region.y, Math.min(qy0, region.y + region.h - tBox));
    const maxY = Math.min(region.y + region.h - tBox, Math.max(minY, qy1 - tBox));

    let bestX = Math.round((minX + maxX) * 0.5);
    let bestY = Math.round((minY + maxY) * 0.5);
    let bestScore = -1;

    for (let y = minY; y <= maxY; y += stride) {
      for (let x = minX; x <= maxX; x += stride) {
        const st = patchStats(x, y, tBox);
        const satOk = st.meanLum >= 12 && st.meanLum <= 238 ? 1 : 0.05;
        const score = st.cornerScore * satOk;
        if (score > bestScore + 1e-6) {
          bestScore = score;
          bestX = x;
          bestY = y;
        }
      }
    }

    const bx = Math.max(region.x, Math.min(region.x + region.w - tBox, bestX));
    const by = Math.max(region.y, Math.min(region.y + region.h - tBox, bestY));
    out.push({
      sensor_id: `T${idx + 1}`,
      label: `Machine Target T${idx + 1}`,
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: [bx, by, tBox, tBox],
      ref_center_px: [bx + tBox / 2, by + tBox / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    });
  });

  // 1-2 stationary anchors strictly OUTSIDE region — pick HIGHEST 2D texture (never blank black corners!)
  const aBox = Math.max(24, Math.min(36, Math.round(Math.min(fw, fh) * 0.09)));
  const aStride = Math.max(10, Math.floor(aBox * 0.5));
  const anchorCands: Array<{
    x: number;
    y: number;
    cornerScore: number;
    gradMean: number;
    dynRange: number;
    satOk: boolean;
  }> = [];
  for (let cy = 8; cy <= fh - aBox - 8; cy += aStride) {
    for (let cx = 8; cx <= fw - aBox - 8; cx += aStride) {
      if (boxesOverlapPad(cx, cy, aBox, aBox, region, 12)) continue;
      const st = patchStats(cx, cy, aBox);
      anchorCands.push({
        x: cx,
        y: cy,
        cornerScore: st.cornerScore,
        gradMean: st.gradMean,
        dynRange: st.dynRange,
        satOk: st.meanLum >= 16 && st.meanLum <= 238 && st.clippedFrac < 0.2,
      });
    }
  }

  anchorCands.sort((a, b) => {
    if (a.satOk !== b.satOk) return a.satOk ? -1 : 1;
    const aTextured = a.dynRange >= 15;
    const bTextured = b.dynRange >= 15;
    if (aTextured !== bTextured) return aTextured ? -1 : 1;
    return b.cornerScore - a.cornerScore || b.gradMean - a.gradMean || a.y - b.y || a.x - b.x;
  });

  const pickedAnchors: Array<{ x: number; y: number }> = [];
  for (const c of anchorCands) {
    if (pickedAnchors.length >= 2) break;
    if (pickedAnchors.every((p) => Math.hypot(p.x - c.x, p.y - c.y) >= aBox * 2.5)) {
      pickedAnchors.push({ x: c.x, y: c.y });
    }
  }
  pickedAnchors.forEach((pt, idx) => {
    out.push({
      sensor_id: `A${idx + 1}`,
      label: `Corner Reference A${idx + 1}`,
      role: "STATIC_ANCHOR",
      asset_id: assetId,
      bbox_xywh: [pt.x, pt.y, aBox, aBox],
      ref_center_px: [pt.x + aBox / 2, pt.y + aBox / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    });
  });

  return out;
}

function buildWebcamDefaultSensors(assetId: string, fw: number, fh: number): VirtualSensorSpecV2[] {
  const w = Math.max(240, fw);
  const h = Math.max(180, fh);
  const region = getDefaultWebcamRegion(w, h);
  const tBox = Math.max(24, Math.min(38, Math.round(Math.min(region.w, region.h) * 0.32)));
  const aBox = Math.max(24, Math.min(34, Math.round(Math.min(w, h) * 0.08)));
  const mkInRegion = (sensor_id: string, label: string, qx: number, qy: number): VirtualSensorSpecV2 => {
    const bx = Math.max(
      region.x + 2,
      Math.min(region.x + region.w - tBox - 2, Math.round(region.x + region.w * qx - tBox / 2)),
    );
    const by = Math.max(
      region.y + 2,
      Math.min(region.y + region.h - tBox - 2, Math.round(region.y + region.h * qy - tBox / 2)),
    );
    return {
      sensor_id,
      label,
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: [bx, by, tBox, tBox],
      ref_center_px: [bx + tBox / 2, by + tBox / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    };
  };
  const mkAnchor = (sensor_id: string, label: string, ax: number, ay: number): VirtualSensorSpecV2 => {
    const bx = Math.max(6, Math.min(w - aBox - 6, Math.round(ax)));
    const by = Math.max(6, Math.min(h - aBox - 6, Math.round(ay)));
    return {
      sensor_id,
      label,
      role: "STATIC_ANCHOR",
      asset_id: assetId,
      bbox_xywh: [bx, by, aBox, aBox],
      ref_center_px: [bx + aBox / 2, by + aBox / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    };
  };
  return [
    mkInRegion("T1", "Machine Target T1", 0.25, 0.28),
    mkInRegion("T2", "Machine Target T2", 0.75, 0.28),
    mkInRegion("T3", "Machine Target T3", 0.25, 0.72),
    mkInRegion("T4", "Machine Target T4", 0.75, 0.72),
    mkAnchor("A1", "Corner Anchor A1", 12, h - aBox - 12),
    mkAnchor("A2", "Corner Anchor A2", w - aBox - 12, 12),
  ];
}

const HOSTED_WEBCAM_MAX_WIDTH = 480;
const LOCAL_WEBCAM_MAX_WIDTH = 640;

function computeWebcamEncodedDims(
  rawW: number,
  rawH: number,
  isHosted: boolean,
): { w: number; h: number } {
  const safeW = Math.max(240, Math.round(rawW || 640));
  const safeH = Math.max(180, Math.round(rawH || 480));
  const maxW = isHosted ? HOSTED_WEBCAM_MAX_WIDTH : LOCAL_WEBCAM_MAX_WIDTH;
  if (safeW > maxW) {
    return {
      w: maxW,
      h: Math.max(180, Math.round((safeH * maxW) / safeW)),
    };
  }
  return { w: safeW, h: safeH };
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
  trustSlot,
  theme = "dark",
  onValidityChange,
  onSnapshotSaved,
  onOpenRunInInspect,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const replayVideoRef = useRef<HTMLVideoElement | null>(null);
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

  const rpmKey =
    sourceType === "browser_webcam"
      ? "__webcam__"
      : sourceType === "rtsp"
        ? "__rtsp__"
        : effectivePresetId;

  const nominalRpm =
    rpmOverride?.presetId === rpmKey
      ? rpmOverride.val
      : sourceType === "browser_webcam" || sourceType === "rtsp"
        ? ""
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
  const [webcamDevices, setWebcamDevices] = useState<Array<{ deviceId: string; label: string }>>([]);
  const [selectedCameraId, setSelectedCameraId] = useState<string>("");
  const [facingMode, setFacingMode] = useState<"environment" | "user">(() => {
    if (typeof navigator !== "undefined" && /Mobi|Android|iPhone|iPad/i.test(navigator.userAgent)) {
      return "environment";
    }
    return "user";
  });
  const [webcamTxStats, setWebcamTxStats] = useState<{ fps: number; dropped: number } | null>(null);
  const [webcamSensorsOverride, setWebcamSensorsOverride] = useState<VirtualSensorSpecV2[] | null>(
    null,
  );
  const [replaySensorsOverride, setReplaySensorsOverride] = useState<{
    key: string;
    sensors: VirtualSensorSpecV2[];
  } | null>(null);
  const [autoPlacing, setAutoPlacing] = useState<boolean>(false);
  const [draggingSensorId, setDraggingSensorId] = useState<string | null>(null);
  const [selectedWebcamSensorId, setSelectedWebcamSensorId] = useState<string>("T1");
  const [targetRegion, setTargetRegion] = useState<WebcamRegionBox | null>(null);
  const [drawBoxMode, setDrawBoxMode] = useState<boolean>(false);
  const [drawingRect, setDrawingRect] = useState<{
    startX: number;
    startY: number;
    curX: number;
    curY: number;
  } | null>(null);
  const [streamSettingsOpen, setStreamSettingsOpen] = useState<boolean>(false);
  const streamSettingsWrapRef = useRef<HTMLDivElement | null>(null);
  const activeSessionIdRef = useRef<string | null>(null);
  useEffect(() => {
    activeSessionIdRef.current = sessionId;
  }, [sessionId]);

  useEffect(() => {
    if (!streamSettingsOpen) return;
    const onDocMouseDown = (e: MouseEvent) => {
      if (streamSettingsWrapRef.current && !streamSettingsWrapRef.current.contains(e.target as Node)) {
        setStreamSettingsOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setStreamSettingsOpen(false);
    };
    document.addEventListener("mousedown", onDocMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [streamSettingsOpen]);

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

  const onValidityChangeRef = useRef(onValidityChange);
  useEffect(() => {
    onValidityChangeRef.current = onValidityChange;
  }, [onValidityChange]);

  // Clean unmount + page unload stop so closing Live never leaves orphaned backend sessions
  useEffect(() => {
    const beaconStop = () => {
      const activeId = activeSessionIdRef.current;
      if (!activeId) return;
      const url = `${API_BASE}/api/v1/sessions/mesh/${encodeURIComponent(activeId)}/stop`;
      const body = JSON.stringify({ persist_run: false });
      try {
        fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json", ...clientAuthHeaders() },
          body,
          keepalive: true,
        }).catch(() => {});
      } catch {
        // Ignore unload keepalive failure
      }
    };
    window.addEventListener("beforeunload", beaconStop);
    return () => {
      window.removeEventListener("beforeunload", beaconStop);
      webcamRef.current?.stopStreaming();
      webcamRef.current?.stopCamera();
      onValidityChangeRef.current?.(null);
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
  const [replayVideoFailedUrl, setReplayVideoFailedUrl] = useState<string | null>(null);
  const replayStreamUrl = useMemo(() => {
    if (sourceType !== "replay") return null;
    return getVideoStreamUrl({
      presetId: uploadId ? null : effectivePresetId,
      uploadId,
    });
  }, [sourceType, effectivePresetId, uploadId]);
  const replayVideoFailed = Boolean(replayStreamUrl && replayVideoFailedUrl === replayStreamUrl);

  // Sync browser-native H.264 Replay <video> playback with Live stream ACTIVE state
  useEffect(() => {
    if (sourceType !== "replay") return;
    const vid = replayVideoRef.current;
    if (!vid) return;
    if (liveState === "ACTIVE" && sessionId) {
      if (vid.paused) vid.play().catch(() => {});
    } else {
      if (!vid.paused) vid.pause();
      if (liveState === "IDLE" && Number.isFinite(vid.currentTime) && vid.currentTime > 0.05) {
        try {
          vid.currentTime = 0;
        } catch {
          // Ignore seek before metadata
        }
      }
    }
  }, [sourceType, liveState, sessionId, replayStreamUrl]);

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

  const { isConnected: wsConnected, sendBinary, disconnect } = useMeshTelemetrySocket({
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
      webcamRef.current?.stopStreaming();
      setSessionId(null);
      setServerActiveSessionId(null);
      setLiveState("STOPPED");
    },
    onIngestError: (detail) => {
      setErrMsg(detail);
    },
  });

  useEffect(() => {
    const streamer = new MeshWebcamStreamer();
    streamer.onStreamError = (msg) => setErrMsg(msg);
    streamer.onStatsUpdate = (st) =>
      setWebcamTxStats({ fps: st.fps, dropped: st.droppedFrames });
    webcamRef.current = streamer;
    return () => {
      streamer.stopCamera();
    };
  }, []);

  // Wait until the WebSocket is actually OPEN before pumping webcam JPEGs so zero startup frames drop
  useEffect(() => {
    const streamer = webcamRef.current;
    if (!streamer) return;
    if (sourceType === "browser_webcam" && sessionId && wsConnected) {
      streamer.startStreaming(sendBinary, {
        maxWidth: webcamDims.w,
        maxFps: isHostedOrigin ? 15 : undefined,
      });
      return () => {
        streamer.stopStreaming();
      };
    }
    streamer.stopStreaming();
    return undefined;
  }, [sourceType, sessionId, wsConnected, sendBinary, webcamDims.w, isHostedOrigin]);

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

  const openWebcamPreview = useCallback(
    async (opts?: { deviceId?: string; facing?: "environment" | "user" }) => {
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
      const useDevice = opts?.deviceId !== undefined ? opts.deviceId : selectedCameraId;
      const useFacing = opts?.facing ?? facingMode;
      const stream = await webcamRef.current.openCamera(useDevice || undefined, {
        maxWidth: isHostedOrigin ? HOSTED_WEBCAM_MAX_WIDTH : LOCAL_WEBCAM_MAX_WIDTH,
        maxHeight: isHostedOrigin ? 360 : 480,
        maxFps: isHostedOrigin ? 15 : 30,
        facingMode: useDevice ? undefined : useFacing,
      });
      if (videoRef.current) {
        webcamRef.current.attachVideoElement(videoRef.current);
      }
      // Enumerate available cameras once permission is granted
      const cams = await MeshWebcamStreamer.enumerateCameras();
      setWebcamDevices(cams);
      const settings = webcamRef.current.getTrackSettings();
      if (settings?.deviceId && !useDevice) {
        setSelectedCameraId(settings.deviceId);
      }
      const dims = computeWebcamEncodedDims(
        videoRef.current?.videoWidth || settings?.width || 640,
        videoRef.current?.videoHeight || settings?.height || 480,
        isHostedOrigin,
      );
      setWebcamDims(dims);
      setWebcamReady(true);
      return { stream, width: dims.w, height: dims.h };
    },
    [isHostedOrigin, selectedCameraId, facingMode],
  );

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

    if (!sessionId && sourceType !== "browser_webcam" && sourceType !== "replay") return;

    // Always use canonical encoded webcamDims so overlay boxes match transmitted JPEG coordinates 1:1
    const fw = Math.max(1, sourceType === "replay" ? sourceDims.w : webcamDims.w || 640);
    const fh = Math.max(1, sourceType === "replay" ? sourceDims.h : webcamDims.h || 480);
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

    // Draw deterministic Machine Box target region in browser_webcam mode
    if (sourceType === "browser_webcam") {
      const boxToDraw = drawingRect
        ? {
            x: Math.min(drawingRect.startX, drawingRect.curX),
            y: Math.min(drawingRect.startY, drawingRect.curY),
            w: Math.abs(drawingRect.curX - drawingRect.startX),
            h: Math.abs(drawingRect.curY - drawingRect.startY),
          }
        : targetRegion ?? getDefaultWebcamRegion(fw, fh);
      if (boxToDraw.w > 4 && boxToDraw.h > 4) {
        ctx.save();
        ctx.strokeStyle = drawingRect ? "#22D3EE" : "rgba(56, 189, 248, 0.78)";
        ctx.lineWidth = drawingRect ? 2 : 1.5;
        ctx.setLineDash([6, 4]);
        const rx = ox + boxToDraw.x * scale;
        const ry = oy + boxToDraw.y * scale;
        const rw = boxToDraw.w * scale;
        const rh = boxToDraw.h * scale;
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.setLineDash([]);
        ctx.font = "bold 10px monospace";
        const tag = "MACHINE BOX";
        const tw = ctx.measureText(tag).width + 8;
        ctx.fillStyle = "rgba(8, 12, 20, 0.82)";
        ctx.fillRect(rx, Math.max(2, ry - 15), tw, 14);
        ctx.fillStyle = "#38BDF8";
        ctx.fillText(tag, rx + 4, Math.max(12, ry - 4.5));
        ctx.restore();
      }
    }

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

      // Crisp dark contrast tag for sensor label (strips internal auto_ prefix)
      const cleanId = shortSensorCode(s.sensor_id);
      const label = isRejected
        ? `${cleanId} REJ`
        : isAnchor && ts?.contaminated_anchor
          ? `${cleanId} [CONTM]`
          : cleanId;
      ctx.font = "bold 12px monospace";
      const tw = ctx.measureText(label).width;
      const lx = Math.max(2, Math.min(cw - tw - 8, sx));
      const ly = sy - 16 < 2 ? sy + sh + 2 : sy - 16;
      ctx.fillStyle = "rgba(10, 11, 14, 0.85)";
      ctx.fillRect(lx, ly, tw + 8, 15);
      ctx.fillStyle = isRejected ? "#94A3B8" : isAnchor ? "#FCD34D" : "#F8FAFC";
      ctx.fillText(label, lx + 4, ly + 11.5);
      if (sourceType === "browser_webcam" && !sessionId && s.sensor_id === selectedWebcamSensorId) {
        ctx.strokeStyle = "#FFFFFF";
        ctx.lineWidth = 1.5;
        ctx.strokeRect(sx - 2, sy - 2, sw + 4, sh + 4);
      }
      ctx.restore();
    });
  }, [
    viewfinderSize,
    safeLiveSensors,
    telemetry,
    sourceType,
    sourceDims,
    webcamDims,
    sessionId,
    targetRegion,
    drawingRect,
    selectedWebcamSensorId,
  ]);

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
    const compositeFreqs: number[] = [];
    const compositeLinear: number[] = [];
    let compositeCount = 0;

    // Helper: linearly interpolate invalid gaps and demean so dropout gaps never inject fake 2X/3X harmonics
    const cleanInterpolateAndDemean = (raw: Array<number | null>): number[] | null => {
      const validIndices: number[] = [];
      for (let i = 0; i < raw.length; i++) {
        if (raw[i] !== null && Number.isFinite(raw[i] as number)) validIndices.push(i);
      }
      if (validIndices.length < 16) return null;
      const filled = new Array<number>(raw.length);
      const firstIdx = validIndices[0];
      const lastIdx = validIndices[validIndices.length - 1];
      for (let i = 0; i <= firstIdx; i++) filled[i] = raw[firstIdx] as number;
      for (let i = lastIdx; i < raw.length; i++) filled[i] = raw[lastIdx] as number;
      for (let vi = 0; vi < validIndices.length - 1; vi++) {
        const i0 = validIndices[vi];
        const i1 = validIndices[vi + 1];
        const v0 = raw[i0] as number;
        const v1 = raw[i1] as number;
        filled[i0] = v0;
        const span = i1 - i0;
        for (let k = 1; k < span; k++) {
          filled[i0 + k] = v0 + ((v1 - v0) * k) / span;
        }
      }
      let mean = 0;
      for (let i = 0; i < filled.length; i++) mean += filled[i];
      mean /= filled.length;
      for (let i = 0; i < filled.length; i++) filled[i] -= mean;
      return filled;
    };

    const prepared = activeList.map((s, idx) => {
      const rawDx: Array<number | null> = [];
      const rawDy: Array<number | null> = [];
      let validCnt = 0;
      for (const sample of buf) {
        const ch = sample.channels?.[s.sensor_id];
        if (ch && ch[3] && Number.isFinite(ch[0]) && Number.isFinite(ch[1])) {
          rawDx.push(ch[0]);
          rawDy.push(ch[1]);
          validCnt++;
        } else {
          rawDx.push(null);
          rawDy.push(null);
        }
      }
      return {
        s,
        idx,
        validFrac: buf.length > 0 ? validCnt / buf.length : 0,
        dxVals: cleanInterpolateAndDemean(rawDx),
        dyVals: cleanInterpolateAndDemean(rawDy),
      };
    });
    const hasHighQualityTarget = prepared.some((p) => p.validFrac >= 0.75 && p.dxVals !== null);

    prepared.forEach(({ s, idx, validFrac, dxVals, dyVals }) => {
      if (!dxVals || !dyVals) return;
      const wx = computeWelchSpectralMetrics(dxVals, fsEff, nSeg);
      const wy = computeWelchSpectralMetrics(dyVals, fsEff, nSeg);
      const refW = wx || wy;
      if (!refW?.frequencies || !refW.psd || refW.frequencies.length < 3) return;
      if (compositeFreqs.length === 0) {
        for (let k = 0; k < refW.frequencies.length; k++) {
          compositeFreqs.push(refW.frequencies[k]);
          compositeLinear.push(0);
        }
      }
      const includeInComposite = !hasHighQualityTarget || validFrac >= 0.75;
      if (includeInComposite) compositeCount++;
      const dbArr = refW.frequencies.map((_f, k) => {
        const px = wx?.psd?.[k] ?? 0;
        const py = wy?.psd?.[k] ?? 0;
        const tot = Math.max(1e-12, px + py);
        if (includeInComposite && k < compositeLinear.length) {
          compositeLinear[k] += tot;
        }
        return 10 * Math.log10(tot);
      });
      seriesOut.push({
        id: s.sensor_id,
        freqs: refW.frequencies,
        db: dbArr,
        color: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
      });
    });

    if (seriesOut.length === 0) return null;
    const normDiv = Math.max(1, compositeCount);

    let bestPeakFreq: number | null =
      telemetry?.active_ods_freq_hz ?? telemetry?.ods_live?.frequency_hz ?? null;
    let bestPeakDb = -Infinity;
    let bestK = -1;
    const bandDbVals: number[] = [];
    for (let k = 0; k < compositeFreqs.length; k++) {
      const f = compositeFreqs[k];
      if (f > 0.4) {
        const avgLin = compositeLinear[k] / normDiv;
        if (avgLin > 0) {
          const dbVal = 10 * Math.log10(avgLin);
          bandDbVals.push(dbVal);
          if (dbVal > bestPeakDb) {
            bestPeakDb = dbVal;
            bestPeakFreq = f;
            bestK = k;
          }
        }
      }
    }
    // Prominence gate: reject flat camera noise floor (e.g. target OFF) instead of hallucinating a Peak Hz
    let isTonalPeak = false;
    if (bestK >= 0 && bandDbVals.length >= 4 && Number.isFinite(bestPeakDb)) {
      const sortedDb = [...bandDbVals].sort((a, b) => a - b);
      const medianDb = sortedDb[Math.floor(sortedDb.length / 2)];
      const prominenceDb = bestPeakDb - medianDb;
      isTonalPeak = prominenceDb >= 8.0 && bestPeakDb > -38;
    }
    if (!isTonalPeak) {
      bestPeakFreq = null;
    } else if (bestK > 0 && bestK < compositeFreqs.length - 1) {
      // 3-point parabolic interpolation on dB bins to avoid coarse FFT grid bias (e.g. 15.63 -> ~16.7 Hz)
      const y0 = 10 * Math.log10(Math.max(1e-12, compositeLinear[bestK - 1] / normDiv));
      const y1 = bestPeakDb;
      const y2 = 10 * Math.log10(Math.max(1e-12, compositeLinear[bestK + 1] / normDiv));
      const denom = y0 - 2 * y1 + y2;
      if (denom < -1e-9) {
        const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
        const dfBin = compositeFreqs[bestK] - compositeFreqs[bestK - 1];
        bestPeakFreq = Math.max(0.4, compositeFreqs[bestK] + delta * dfBin);
      }
    }
    return {
      fsEff,
      fMaxHud: telemetry?.validity?.frequency_envelope?.f_max_hz ?? fsEff * 0.42,
      peakFreqHz: bestPeakFreq,
      peakDb: Number.isFinite(bestPeakDb) ? bestPeakDb : null,
      noiseFloorQuiet: !isTonalPeak,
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
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0B0B0E";
    ctx.fillRect(0, 0, w, h);

    const buf = traceBufRef.current;
    const pad = { l: 44, r: 10, t: 10, b: 18 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.08)" : "rgba(255,255,255,0.075)";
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
          idx === 0
            ? isLight
              ? "#0F766E"
              : "#2DD4BF"
            : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
        ctx.lineWidth = idx === 0 ? 1.9 : 1.45;
        ctx.beginPath();
        let started = false;
        let firstX = pad.l;
        let lastX = pad.l;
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
            firstX = x;
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
          lastX = x;
        });
        ctx.stroke();
        if (idx === 0 && started) {
          ctx.lineTo(lastX, pad.t + ph);
          ctx.lineTo(firstX, pad.t + ph);
          ctx.closePath();
          const oscGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
          oscGrad.addColorStop(
            0,
            isLight ? "rgba(15, 118, 110, 0.18)" : "rgba(45, 212, 191, 0.22)",
          );
          oscGrad.addColorStop(1, "rgba(45, 212, 191, 0.0)");
          ctx.fillStyle = oscGrad;
          ctx.fill();
        }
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
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0B0B0E";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 42, r: 12, t: 12, b: 22 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.08)" : "rgba(255,255,255,0.075)";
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

    // Draw sensor PSD traces (primary optical teal with phosphor bloom + area gradient)
    liveFftData.series.forEach((s, idx) => {
      if (s.freqs.length < 2) return;
      ctx.save();
      ctx.strokeStyle = idx === 0 ? (isLight ? "#0F766E" : "#2DD4BF") : s.color;
      ctx.lineWidth = idx === 0 ? 2.1 : 1.15;
      ctx.globalAlpha = idx === 0 ? 1.0 : 0.65;
      if (idx === 0 && !isLight) {
        ctx.shadowColor = "rgba(45, 212, 191, 0.36)";
        ctx.shadowBlur = 6;
      }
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
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 1.0;
      if (idx === 0) {
        ctx.lineTo(fxLast, pad.t + ph);
        ctx.lineTo(fx0, pad.t + ph);
        ctx.closePath();
        const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        grad.addColorStop(0, isLight ? "rgba(15, 118, 110, 0.18)" : "rgba(45, 212, 191, 0.24)");
        grad.addColorStop(1, "rgba(45, 212, 191, 0.0)");
        ctx.fillStyle = grad;
        ctx.fill();
      }
      ctx.restore();
    });

    // Optional 1X harmonic reference line when nominal RPM is configured
    const rpmNum = Number(nominalRpm);
    if (Number.isFinite(rpmNum) && rpmNum > 0) {
      const f1 = rpmNum / 60;
      if (f1 > 0.5 && f1 < maxF * 0.98) {
        const x1 = pad.l + (f1 / maxF) * pw;
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(217, 119, 6, 0.65)" : "rgba(251, 191, 36, 0.55)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(x1, pad.t);
        ctx.lineTo(x1, pad.t + ph);
        ctx.stroke();
        ctx.font = "600 10.5px monospace";
        ctx.fillStyle = isLight ? "#B45309" : "#FCD34D";
        ctx.fillText("1X", Math.min(w - 22, x1 + 4), pad.t + 11);
        ctx.restore();
      }
    }

    // Peak highlight marker
    if (liveFftData.peakFreqHz != null && liveFftData.peakFreqHz <= maxF) {
      const px = pad.l + (liveFftData.peakFreqHz / maxF) * pw;
      ctx.save();
      ctx.strokeStyle = isLight ? "#0F766E" : "#2DD4BF";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(px, pad.t);
      ctx.lineTo(px, pad.t + ph);
      ctx.stroke();
      ctx.restore();
    }
  }, [liveFftData, nominalRpm, theme]);

  const runDeterministicWebcamPlacement = useCallback(
    (regionOverride?: WebcamRegionBox) => {
      const video = videoRef.current;
      if (!video || video.videoWidth <= 0 || video.videoHeight <= 0) {
        throw new Error("Allow browser webcam access to auto-place sensors onto live video.");
      }
      const dims = computeWebcamEncodedDims(video.videoWidth, video.videoHeight, isHostedOrigin);
      const fw = dims.w;
      const fh = dims.h;
      setWebcamDims(dims);
      const region = clampWebcamRegion(
        regionOverride ?? targetRegion ?? getDefaultWebcamRegion(fw, fh),
        fw,
        fh,
      );
      setTargetRegion(region);

      const snapCanvas = document.createElement("canvas");
      snapCanvas.width = fw;
      snapCanvas.height = fh;
      const sctx = snapCanvas.getContext("2d");
      if (!sctx) throw new Error("Canvas context unavailable for webcam snapshot.");
      sctx.drawImage(video, 0, 0, fw, fh);
      const imgData = sctx.getImageData(0, 0, fw, fh).data;
      const assetId = activeAsset?.asset_id || "webcam_asset";
      const committed = placeWebcamSensorsDeterministically(imgData, fw, fh, region, assetId);
      setWebcamSensorsOverride(committed);
      const nTargets = committed.filter((s) => s.role === "TARGET").length;
      const nAnchors = committed.filter((s) => s.role === "STATIC_ANCHOR").length;
      setSnapNotice(
        `Placed ${nTargets} target sensors inside Machine Box & ${nAnchors} quiet corner anchor(s) outside.`,
      );
    },
    [isHostedOrigin, targetRegion, activeAsset],
  );

  // In-place Auto-Place Sensors (strictly stays in Live, deterministic region-bounded on Webcam)
  const handleLiveAutoPlace = async () => {
    setAutoPlacing(true);
    setErrMsg(null);
    try {
      if (sourceType === "browser_webcam") {
        if (!webcamReady || !videoRef.current || videoRef.current.videoWidth <= 0) {
          await openWebcamPreview();
        }
        runDeterministicWebcamPlacement();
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
    if (safeLiveSensors.length === 0) {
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
        // Reuse already-warm preview stream to avoid Frame-0 auto-exposure flash
        let fw = webcamDims.w;
        let fh = webcamDims.h;
        if (!webcamRef.current?.hasActiveStream()) {
          const camInfo = await openWebcamPreview();
          if (camInfo) {
            fw = camInfo.width;
            fh = camInfo.height;
          }
        } else if (videoRef.current && videoRef.current.videoWidth > 0) {
          const dims = computeWebcamEncodedDims(
            videoRef.current.videoWidth,
            videoRef.current.videoHeight,
            isHostedOrigin,
          );
          fw = dims.w;
          fh = dims.h;
          setWebcamDims(dims);
        }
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
        setExposureOverride({ presetId: effectivePresetId, val: exposureUs || "" });
      }

      const preset = presets.find((p) => p.preset_id === effectivePresetId);
      // Scope Inspect's asset_id & spatial_baseline_id strictly to matching Replay clip
      // so Webcam/RTSP streams never inherit an unrelated 1,000 RPM steel-rotor asset or baseline.
      const shareInspectAsset =
        sourceType === "replay" && inspectSourceKey != null && liveSourceKey === inspectSourceKey;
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
        spatial_baseline_id: shareInspectAsset ? activeSpatialBaselineId || undefined : undefined,
        asset_id: shareInspectAsset ? activeAsset?.asset_id : undefined,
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
        exposure_us:
          sourceType === "browser_webcam"
            ? undefined
            : Number(exposureUs) > 0
              ? Number(exposureUs)
              : undefined,
        nperseg_override: nperseg,
        force_replace: true,
      });

      setSessionId(started.session_id);
      setServerActiveSessionId(started.session_id);
      setLiveState(started.state);
      // Webcam JPEG streaming starts automatically via useEffect once WebSocket is OPEN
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
          onSnapshotSaved?.(resp.run_id);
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
  }, [sessionId, disconnect, onValidityChange, onSnapshotSaved]);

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
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
    >
      {/* Single-Row Hairline Source & Stream Controls Bar */}
      <div className="h-[46px] px-3 border-b border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] flex items-center justify-between gap-2 shrink-0 text-xs relative z-20">
        <div className="flex items-center gap-1.5 min-w-0 flex-nowrap">
          <div className="relative grid grid-cols-3 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] shrink-0">
            <span
              aria-hidden="true"
              style={{
                transform: `translateX(${
                  Math.max(0, (["replay", "browser_webcam", "rtsp"] as const).indexOf(sourceType)) * 100
                }%)`,
              }}
              className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc((100%-4px)/3)] rounded-md bg-[var(--accent-telemetry-dim)] border border-[var(--accent-telemetry)]/40 transition-transform duration-200 ease-out"
            />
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
                    if (rtspRemoteBlocked) {
                      setSnapNotice(
                        "RTSP connects to local LAN IP cameras (e.g. rtsp://192.168.x.x) and is disabled on cloud deployments. Run ./scripts/dev.sh locally to stream RTSP.",
                      );
                      return;
                    }
                    if (id !== "browser_webcam" && webcamReady) {
                      webcamRef.current?.stopCamera();
                      setWebcamReady(false);
                    }
                    setErrMsg(null);
                    setSnapNotice(null);
                    setTelemetry(null);
                    setPersistedReportRun(null);
                    traceBufRef.current = [];
                    setTraceSamples([]);
                    setLiveState("IDLE");
                    onValidityChange?.(null);
                    setSourceType(id);
                  }}
                  disabled={Boolean(sessionId) || starting}
                  aria-disabled={rtspRemoteBlocked || Boolean(sessionId) || starting}
                  title={
                    rtspRemoteBlocked
                      ? "Local workstation only — click for details"
                      : undefined
                  }
                  className={`relative z-10 h-8 flex items-center justify-center gap-1.5 px-3 rounded-md text-[13px] font-medium transition-colors ${
                    rtspRemoteBlocked
                      ? "opacity-55 text-[var(--text-muted)] hover:opacity-80 cursor-pointer"
                      : sourceType === id
                        ? "text-[var(--accent-telemetry)] font-semibold cursor-pointer"
                        : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5" />
                  <span>{lbl}</span>
                  {rtspRemoteBlocked && (
                    <span className="text-[9.5px] font-mono uppercase tracking-wide px-1 py-0 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[var(--text-muted)]">
                      Local
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {sourceType === "replay" && (
            <>
              <select
                data-testid="select-live-preset"
                value={uploadId ? "__upload__" : effectivePresetId}
                onChange={(e) => {
                  if (e.target.value !== "__upload__") {
                    setUploadId(null);
                    setPresetId(e.target.value);
                    setTelemetry(null);
                    setPersistedReportRun(null);
                    traceBufRef.current = [];
                    setTraceSamples([]);
                    setLiveState("IDLE");
                    onValidityChange?.(null);
                  }
                }}
                disabled={Boolean(sessionId)}
                className="h-8 font-sans text-[12.5px] font-medium pl-2.5 pr-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] max-w-[215px] truncate cursor-pointer transition-colors"
              >
                {presets.map((p) => (
                  <option key={p.preset_id} value={p.preset_id} disabled={!p.exists} title={p.label}>
                    {formatCompactPresetLabel(p.label)}
                  </option>
                ))}
                {uploadId && <option value="__upload__">Upload ({uploadId})</option>}
              </select>
              <input ref={fileInputRef} type="file" accept="video/*" onChange={handleUpload} className="hidden" />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                disabled={Boolean(sessionId)}
                title="Upload custom video"
                className="h-8 flex items-center gap-1.5 px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[12.5px] font-medium cursor-pointer transition-colors shrink-0"
              >
                <Upload className="w-3.5 h-3.5 shrink-0" />
                <span className="hidden min-[1360px]:inline">Upload</span>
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
            title={
              sessionId
                ? "Stop active stream to auto-place sensors"
                : sourceType === "browser_webcam"
                  ? "Deterministically place 4 targets inside Machine Box and 1–2 corner anchors outside"
                  : "Auto-detect high-texture targets & static anchor directly on the active Live source"
            }
            className="h-8 flex items-center gap-1.5 px-2.5 rounded-md text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] text-[12.5px] font-medium cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed transition-colors"
          >
            {autoPlacing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <LayoutGrid className="w-3.5 h-3.5" />
            )}
            <span>{autoPlacing ? "Placing..." : "Auto-Place Sensors"}</span>
          </button>

          {/* Compact Stream Settings Popover (matches Inspect) */}
          <div ref={streamSettingsWrapRef} className="relative">
            <button
              type="button"
              data-testid="btn-live-settings"
              onClick={() => setStreamSettingsOpen((o) => !o)}
              aria-expanded={streamSettingsOpen}
              className={`h-8 flex items-center gap-1.5 px-2.5 rounded-md border text-[12.5px] font-medium cursor-pointer transition-colors ${
                streamSettingsOpen
                  ? "border-[var(--accent-telemetry)]/55 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              <span>Settings</span>
              <span className="hidden min-[1360px]:inline font-mono text-xs text-[var(--text-muted)]">
                M={cappedSensors.length}/8
              </span>
              <ChevronDown className={`w-3.5 h-3.5 opacity-70 transition-transform duration-150 ${streamSettingsOpen ? "rotate-180" : ""}`} />
            </button>

            {streamSettingsOpen && (
              <div
                data-testid="live-settings-popover"
                className="solid-popover absolute left-0 top-full mt-1.5 w-[270px] rounded-xl p-3 z-40 flex flex-col gap-2.5 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    Shutter Mode
                  </span>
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
                    className="h-8 font-sans text-xs px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                  >
                    <option value="GLOBAL">Global Shutter</option>
                    <option value="ROLLING">Rolling Shutter</option>
                    <option value="UNKNOWN">Unknown</option>
                  </select>
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    Nominal RPM
                  </span>
                  <input
                    type="number"
                    value={nominalRpm}
                    placeholder={sourceType === "browser_webcam" || sourceType === "rtsp" ? "Optional" : ""}
                    onChange={(e) =>
                      setRpmOverride({ presetId: rpmKey, val: e.target.value })
                    }
                    disabled={Boolean(sessionId)}
                    className="h-8 w-24 px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-mono text-xs text-[var(--text-primary)]"
                  />
                </div>

                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-[var(--text-secondary)]">
                    Welch FFT Size
                  </span>
                  <select
                    value={nperseg}
                    onChange={(e) => setNperseg(Number(e.target.value))}
                    disabled={Boolean(sessionId)}
                    className="h-8 font-mono text-xs px-2 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                  >
                    <option value={64}>Welch N=64</option>
                    <option value={128}>Welch N=128</option>
                    <option value={256}>Welch N=256</option>
                  </select>
                </div>

                <div className="flex items-center justify-between pt-1 border-t border-[var(--border-hairline)] font-mono text-[11px] text-[var(--text-muted)]">
                  <span>Active Sensors</span>
                  <span>
                    M={cappedSensors.length}/8{wasTruncated ? " (trimmed)" : ""}
                  </span>
                </div>
              </div>
            )}
          </div>

          {rollingGateTriggered && sourceType !== "browser_webcam" && (
            <span
              data-testid="rolling-shutter-gate-banner"
              title="Rolling-shutter row skew leaves inter-sensor cross-phase uncalibrated unless scanline timing is quantified"
              className="px-2.5 py-1 rounded-full border border-amber-500/35 bg-amber-500/10 text-amber-400 font-mono text-[11px] whitespace-nowrap"
            >
              Rolling Shutter · Phase Gated
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {sessionId && (
            <button
              type="button"
              data-testid="btn-capture-mesh-snapshot"
              onClick={handleSnapshot}
              disabled={snapBusy}
              title="Save Snapshot"
              className="h-8 flex items-center gap-1.5 px-2.5 rounded-md border border-emerald-500/40 bg-emerald-500/10 hover:bg-emerald-500/18 text-emerald-400 font-medium text-[12.5px] whitespace-nowrap cursor-pointer transition-colors"
            >
              <BookmarkCheck className="w-3.5 h-3.5 shrink-0" />
              <span>{snapBusy ? "Saving..." : "Snapshot"}</span>
            </button>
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
              className="h-8 flex items-center gap-1.5 px-2.5 rounded-md text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] text-[12.5px] cursor-pointer transition-colors"
            >
              <Camera className="w-3.5 h-3.5" />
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
                className="btn-primary-cta h-8 flex items-center gap-1.5 px-3 rounded-md font-semibold text-[12.5px] cursor-pointer disabled:opacity-50 whitespace-nowrap"
              >
                {starting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                <span>{starting ? "Starting..." : "Start Stream"}</span>
              </button>
              {serverActiveSessionId && (
                <button
                  type="button"
                  data-testid="btn-stop-orphaned-session"
                  onClick={handleStop}
                  disabled={stopping}
                  title={`Stop active backend session ${serverActiveSessionId}`}
                  className="h-8 flex items-center gap-1.5 px-2.5 rounded-md border border-red-500/45 bg-red-500/15 text-red-300 font-semibold text-[12.5px] cursor-pointer hover:bg-red-500/25 transition-colors"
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
              className="h-8 flex items-center gap-1.5 px-3 rounded-md bg-red-600 hover:bg-red-500 text-white font-semibold text-[12.5px] cursor-pointer shadow-sm transition-colors"
            >
              <Square className="w-3.5 h-3.5" />
              <span>{stopping ? "Stopping..." : "Stop & Save"}</span>
            </button>
          )}
        </div>
      </div>

      <div className="flex-1 min-h-0 flex flex-col p-3 gap-2.5 overflow-hidden">
      {errMsg && (
        <div className="px-3 py-1.5 rounded border border-red-500/40 bg-red-500/10 text-red-400 text-xs shrink-0">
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
          <span className="font-sans text-xs">
            Saved inspection run ·{" "}
            <strong className="text-[var(--text-primary)]">
              Signal {humanizeValidityState(persistedReportRun.validity?.validity_state)}
            </strong>
          </span>
          {onOpenRunInInspect && (
            <button
              type="button"
              onClick={() => onOpenRunInInspect(persistedReportRun)}
              className="btn-primary-cta px-2.5 py-1 rounded font-semibold text-xs cursor-pointer"
            >
              Open in Inspect
            </button>
          )}
        </div>
      )}

      {/* Main Live Split Grid */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-3 overflow-hidden">
        {/* Left: Tightly Aspect-Fitted Live Viewfinder + Compact Live Integrity Footer */}
        <div className="lg:col-span-7 flex flex-col gap-2 min-h-0 overflow-hidden">
          {sourceType === "browser_webcam" && (
            <div
              data-testid="webcam-setup-strip"
              className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface)] text-xs"
            >
              <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                {!sessionId && (
                  <>
                    {webcamDevices.length > 1 ? (
                      <select
                        data-testid="select-webcam-device"
                        value={selectedCameraId}
                        onChange={(e) => {
                          const nextId = e.target.value;
                          setSelectedCameraId(nextId);
                          setErrMsg(null);
                          openWebcamPreview({ deviceId: nextId }).catch((err) =>
                            setErrMsg(err instanceof Error ? err.message : "Failed to switch camera."),
                          );
                        }}
                        className="h-7 max-w-[165px] truncate px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[11.5px] font-sans text-[var(--text-primary)] cursor-pointer"
                        title="Select video camera"
                      >
                        {webcamDevices.map((d) => (
                          <option key={d.deviceId} value={d.deviceId}>
                            {d.label}
                          </option>
                        ))}
                      </select>
                    ) : (
                      <button
                        type="button"
                        data-testid="btn-flip-webcam"
                        onClick={() => {
                          const nextFacing = facingMode === "environment" ? "user" : "environment";
                          setFacingMode(nextFacing);
                          setSelectedCameraId("");
                          setErrMsg(null);
                          openWebcamPreview({ deviceId: "", facing: nextFacing }).catch((err) =>
                            setErrMsg(err instanceof Error ? err.message : "Failed to switch camera."),
                          );
                        }}
                        title="Switch between rear and front camera"
                        className="h-7 flex items-center gap-1 px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-primary)] text-[11.5px] font-medium cursor-pointer transition-colors"
                      >
                        <SwitchCamera className="w-3 h-3 shrink-0" />
                        <span>{facingMode === "environment" ? "Rear Cam" : "Front Cam"}</span>
                      </button>
                    )}

                    <button
                      type="button"
                      data-testid="btn-live-draw-box"
                      onClick={() => setDrawBoxMode((v) => !v)}
                      title="Drag a bounding rectangle over the vibrating machine/fan before auto-placing"
                      className={`h-7 flex items-center gap-1 px-2 rounded-md border text-[11.5px] font-medium cursor-pointer transition-colors ${
                        drawBoxMode
                          ? "border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                          : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-primary)]"
                      }`}
                    >
                      <Crosshair className="w-3 h-3 shrink-0" />
                      <span>{drawBoxMode ? "Drag Box..." : "Draw Machine Box"}</span>
                    </button>

                    <button
                      type="button"
                      data-testid="btn-live-reset-box"
                      onClick={() => {
                        setDrawBoxMode(false);
                        setDrawingRect(null);
                        setTargetRegion(null);
                        setWebcamSensorsOverride(null);
                        setSnapNotice("Reset webcam Machine Box and sensors to default layout.");
                      }}
                      title="Reset Machine Box and webcam sensor placements"
                      className="h-7 flex items-center gap-1 px-2 rounded-md text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)] text-[11.5px] cursor-pointer transition-colors"
                    >
                      <RotateCcw className="w-3 h-3 shrink-0" />
                      <span>Reset Box</span>
                    </button>

                    <div className="flex items-center gap-0.5 p-0.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-mono text-[10.5px]">
                      {safeLiveSensors.slice(0, 8).map((s) => (
                        <button
                          key={s.sensor_id}
                          type="button"
                          onClick={() => setSelectedWebcamSensorId(s.sensor_id)}
                          title={`Click feed to nudge ${s.sensor_id}`}
                          className={`px-1.5 py-0.5 rounded cursor-pointer ${
                            selectedWebcamSensorId === s.sensor_id
                              ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {s.sensor_id}
                        </button>
                      ))}
                      {safeLiveSensors.length < 8 && (
                        <>
                          <button
                            type="button"
                            data-testid="btn-live-add-target"
                            onClick={() => {
                              const fw = Math.max(240, webcamDims.w);
                              const fh = Math.max(180, webcamDims.h);
                              const nums = safeLiveSensors
                                .map((s) => shortSensorCode(s.sensor_id))
                                .filter((c) => c.startsWith("T"))
                                .map((c) => Number(c.slice(1)))
                                .filter(Number.isFinite);
                              const nid = `T${nums.length ? Math.max(...nums) + 1 : 1}`;
                              const box = 32;
                              const bx = Math.round(fw * 0.5 - box / 2);
                              const by = Math.round(fh * 0.5 - box / 2);
                              const next: VirtualSensorSpecV2[] = [
                                ...safeLiveSensors,
                                {
                                  sensor_id: nid,
                                  label: `Machine Target ${nid}`,
                                  role: "TARGET",
                                  asset_id: activeAsset?.asset_id || "webcam_asset",
                                  bbox_xywh: [bx, by, box, box],
                                  ref_center_px: [bx + box / 2, by + box / 2],
                                  tracker_algo: "AUTO",
                                  dof_mode: "2D_FULL",
                                  plane_relation: "UNKNOWN_DEPTH",
                                },
                              ];
                              setWebcamSensorsOverride(next);
                              setSelectedWebcamSensorId(nid);
                            }}
                            title="Add Target sensor (drag or tap feed to position)"
                            className="px-1.5 py-0.5 rounded text-[var(--accent-telemetry)] hover:bg-[var(--accent-telemetry-dim)] cursor-pointer font-semibold"
                          >
                            +T
                          </button>
                          <button
                            type="button"
                            data-testid="btn-live-add-anchor"
                            onClick={() => {
                              const nums = safeLiveSensors
                                .map((s) => shortSensorCode(s.sensor_id))
                                .filter((c) => c.startsWith("A"))
                                .map((c) => Number(c.slice(1)))
                                .filter(Number.isFinite);
                              const nid = `A${nums.length ? Math.max(...nums) + 1 : 1}`;
                              const box = 30;
                              const bx = 14;
                              const by = 14;
                              const next: VirtualSensorSpecV2[] = [
                                ...safeLiveSensors,
                                {
                                  sensor_id: nid,
                                  label: `Corner Anchor ${nid}`,
                                  role: "STATIC_ANCHOR",
                                  asset_id: activeAsset?.asset_id || "webcam_asset",
                                  bbox_xywh: [bx, by, box, box],
                                  ref_center_px: [bx + box / 2, by + box / 2],
                                  tracker_algo: "AUTO",
                                  dof_mode: "2D_FULL",
                                  plane_relation: "COPLANAR_VERIFIED",
                                },
                              ];
                              setWebcamSensorsOverride(next);
                              setSelectedWebcamSensorId(nid);
                            }}
                            title="Add Static Anchor (drag or tap stationary background)"
                            className="px-1.5 py-0.5 rounded text-amber-400 hover:bg-amber-500/15 cursor-pointer font-semibold"
                          >
                            +A
                          </button>
                        </>
                      )}
                    </div>
                  </>
                )}
                <span className="text-[11px] text-[var(--text-muted)] whitespace-nowrap">
                  Tip: on{" "}
                  <a
                    href="/target"
                    target="_blank"
                    rel="noreferrer"
                    className="font-mono text-[var(--accent-telemetry)] hover:underline"
                  >
                    /target
                  </a>
                  , draw Machine Box on the Vibrating panel only, then Auto-Place
                </span>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {sessionId && wsConnected && webcamTxStats && (
                  <span
                    data-testid="webcam-tx-stats"
                    className="font-mono text-[10.5px] text-emerald-400 px-1.5 py-0.5 rounded border border-emerald-500/35 bg-emerald-500/10 whitespace-nowrap tabular-nums"
                  >
                    TX {webcamTxStats.fps.toFixed(1)} FPS
                    {webcamTxStats.dropped > 0 ? ` · ${webcamTxStats.dropped} drop` : ""}
                  </span>
                )}
                {isHostedOrigin && (
                  <span className="font-mono text-[10.5px] text-[var(--text-secondary)] px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] whitespace-nowrap">
                    Hosted cap: 480p · 15 FPS
                  </span>
                )}
                {rollingGateTriggered && (
                  <span
                    data-testid="rolling-shutter-gate-banner"
                    title="Rolling-shutter row skew leaves inter-sensor cross-phase uncalibrated unless scanline timing is quantified"
                    className="px-2 py-0.5 rounded-full border border-amber-500/35 bg-amber-500/10 text-amber-400 font-mono text-[10.5px] whitespace-nowrap"
                  >
                    Rolling Shutter · Phase Gated
                  </span>
                )}
              </div>
            </div>
          )}
          <div
            ref={leftSlotRef}
            className="optical-bench-well flex-1 min-h-0 rounded-lg border border-[var(--border-hairline)] flex items-center justify-center overflow-hidden p-1.5"
          >
            <div
              ref={viewfinderWrapRef}
              style={{ width: `${fittedW}px`, height: `${fittedH}px` }}
              className="optical-media-frame relative overflow-hidden bg-black flex items-center justify-center shrink-0"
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
                        const dims = computeWebcamEncodedDims(
                          v.videoWidth,
                          v.videoHeight,
                          isHostedOrigin,
                        );
                        setWebcamDims(dims);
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
              ) : sourceType === "replay" && replayStreamUrl && !replayVideoFailed ? (
                <video
                  ref={replayVideoRef}
                  data-testid="live-replay-video"
                  key={replayStreamUrl}
                  src={replayStreamUrl}
                  muted
                  loop
                  playsInline
                  preload="auto"
                  crossOrigin="anonymous"
                  onLoadedMetadata={(e) => {
                    const v = e.currentTarget;
                    if (v.videoWidth > 0 && v.videoHeight > 0) {
                      setSourceDims({ w: v.videoWidth, h: v.videoHeight });
                    }
                    if (liveState === "ACTIVE" && sessionId) {
                      v.play().catch(() => {});
                    }
                  }}
                  onError={() => setReplayVideoFailedUrl(replayStreamUrl)}
                  className="w-full h-full object-contain"
                />
              ) : sessionId ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={`${API_BASE}/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/mjpeg?client_id=${encodeURIComponent(getPhaseSightClientId())}`}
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
                onPointerDown={(e) => {
                  if (sourceType !== "browser_webcam" || sessionId) return;
                  const canvas = overlayCanvasRef.current;
                  if (!canvas) return;
                  try {
                    canvas.setPointerCapture(e.pointerId);
                  } catch {
                    // Ignore capture errors on synthetic events
                  }
                  const rect = canvas.getBoundingClientRect();
                  const fw = Math.max(1, webcamDims.w);
                  const fh = Math.max(1, webcamDims.h);
                  const scale = Math.min(viewfinderSize.w / fw, viewfinderSize.h / fh);
                  const ox = (viewfinderSize.w - fw * scale) / 2;
                  const oy = (viewfinderSize.h - fh * scale) / 2;
                  const fx = ((e.clientX - rect.left) - ox) / scale;
                  const fy = ((e.clientY - rect.top) - oy) / scale;

                  if (drawBoxMode) {
                    const cx = Math.max(0, Math.min(fw, fx));
                    const cy = Math.max(0, Math.min(fh, fy));
                    setDrawingRect({ startX: cx, startY: cy, curX: cx, curY: cy });
                    return;
                  }

                  const hit = safeLiveSensors.find((s) => {
                    const [bx, by, bw, bh] = s.bbox_xywh;
                    return fx >= bx - 8 && fx <= bx + bw + 8 && fy >= by - 14 && fy <= by + bh + 8;
                  });
                  if (hit) {
                    setSelectedWebcamSensorId(hit.sensor_id);
                    setDraggingSensorId(hit.sensor_id);
                  } else if (fx >= 0 && fx <= fw && fy >= 0 && fy <= fh) {
                    // Click/tap-to-place/nudge the selected sensor cleanly to tapped frame position
                    const targetSid = selectedWebcamSensorId || safeLiveSensors[0]?.sensor_id;
                    if (targetSid) {
                      const next = safeLiveSensors.map((s) => {
                        if (s.sensor_id !== targetSid) return s;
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
                    }
                  }
                }}
                onPointerMove={(e) => {
                  if (sourceType !== "browser_webcam" || sessionId) return;
                  if (!drawingRect && !draggingSensorId) return;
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

                  if (drawingRect) {
                    setDrawingRect((prev) =>
                      prev
                        ? {
                            ...prev,
                            curX: Math.max(0, Math.min(fw, fx)),
                            curY: Math.max(0, Math.min(fh, fy)),
                          }
                        : null,
                    );
                    return;
                  }

                  if (draggingSensorId) {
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
                  }
                }}
                onPointerUp={(e) => {
                  try {
                    overlayCanvasRef.current?.releasePointerCapture(e.pointerId);
                  } catch {
                    // Ignore
                  }
                  if (drawingRect) {
                    const fw = Math.max(240, webcamDims.w);
                    const fh = Math.max(180, webcamDims.h);
                    const rx = Math.min(drawingRect.startX, drawingRect.curX);
                    const ry = Math.min(drawingRect.startY, drawingRect.curY);
                    const rw = Math.abs(drawingRect.curX - drawingRect.startX);
                    const rh = Math.abs(drawingRect.curY - drawingRect.startY);
                    setDrawingRect(null);
                    setDrawBoxMode(false);
                    if (rw >= 48 && rh >= 48) {
                      const nextBox = clampWebcamRegion({ x: rx, y: ry, w: rw, h: rh }, fw, fh);
                      setTargetRegion(nextBox);
                      if (webcamReady && videoRef.current && videoRef.current.videoWidth > 0) {
                        try {
                          runDeterministicWebcamPlacement(nextBox);
                        } catch {
                          // Region saved cleanly even if frame grab unavailable
                        }
                      } else {
                        setSnapNotice(
                          `Machine Box set (${nextBox.w}×${nextBox.h} px). Click Auto-Place Sensors when camera is active.`,
                        );
                      }
                    }
                  }
                  setDraggingSensorId(null);
                }}
                onPointerCancel={() => {
                  if (drawingRect) setDrawingRect(null);
                  setDraggingSensorId(null);
                }}
                className={`absolute inset-0 w-full h-full touch-none ${
                  sourceType === "browser_webcam" && !sessionId
                    ? drawBoxMode
                      ? "cursor-crosshair"
                      : "cursor-move"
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
                    {humanizeLiveState(liveState)}
                    {telemetry ? ` · ${telemetry.measured_fps.toFixed(1)} FPS · buf ${telemetry.buffer_filled}` : ""}
                  </span>
                </div>

                {telemetry?.validity && (
                  <div
                    className={`${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill"} px-2.5 py-1 rounded font-mono text-xs`}
                  >
                    {humanizeValidityState(telemetry.validity.validity_state)} ·{" "}
                    {telemetry.validity.uncertainty_state ===
                    "MODEL_ESTIMATED_UNVALIDATED"
                      ? "Est. Bounds"
                      : telemetry.validity.uncertainty_state}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className="surface-card rounded-lg px-3 py-2 grid grid-cols-2 sm:grid-cols-4 gap-3 shrink-0 text-xs">
            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase text-[11px] font-semibold">Camera Motion</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {(() => {
                  const tier = telemetry?.ego_motion_summary?.tier_used;
                  if (tier === "TIER2_SIMILARITY") return "Auto-Stabilized";
                  if (tier === "TIER1_TRANSLATION") return "Translation Anchor";
                  if (tier === "TIER3_HOMOGRAPHY") return "Homography Lock";
                  if (tier === "NO_EGO_CORRECTION" || tier === "UNANCHORED") return "No Anchor Lock";
                  return tier || "Standby";
                })()}
              </span>
              <span className="text-[var(--text-secondary)] truncate font-mono">
                {telemetry?.ego_motion_summary
                  ? `Anchor RMS ${telemetry.ego_motion_summary.anchor_rms_px.toFixed(3)} px`
                  : "No active reference"}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase text-[11px] font-semibold">Frequency Limit</span>
              <span className="font-semibold truncate text-[var(--text-primary)] font-mono">
                {telemetry?.validity?.frequency_envelope
                  ? `fmax ${telemetry.validity.frequency_envelope.f_max_hz.toFixed(1)} Hz`
                  : "--"}
              </span>
              <span className="text-[var(--text-secondary)] truncate font-mono">
                {telemetry?.validity?.frequency_envelope?.phase_f_max_hz != null
                  ? `Phase <= ${telemetry.validity.frequency_envelope.phase_f_max_hz.toFixed(1)} Hz`
                  : "Cross-phase uncalibrated"}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase text-[11px] font-semibold">Timing &amp; Sync</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {(() => {
                  const ts = telemetry?.timing_status;
                  if (!ts) return "Idle";
                  if (ts === "ASSUMED_UNIFORM" || ts === "UNIFORM_NOMINAL") return "Uniform Frame Rate";
                  if (ts === "SYNCED" || ts === "LOCKED") return "Timestamps Synced";
                  if (ts === "DROPS_DETECTED" || ts === "JITTER") return "Frame Drops Detected";
                  return ts;
                })()}
              </span>
              <span className="text-[var(--text-secondary)] truncate font-mono">
                {telemetry
                  ? `Drops ${telemetry.dropped_frames} · ${humanizeTimebaseSource(telemetry.timebase_source)}`
                  : `Buffer target M=${safeLiveSensors.length}`}
              </span>
            </div>

            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[var(--text-muted)] uppercase text-[11px] font-semibold">Physics Screening</span>
              <span className="font-semibold truncate text-[var(--text-primary)]">
                {humanizePhysicsStatus(telemetry?.layer1_status)}
              </span>
              <span
                className="text-[var(--text-secondary)] truncate"
                title={
                  telemetry?.layer1_summary?.top_hypothesis?.label ||
                  telemetry?.layer1_summary?.caveats?.[0] ||
                  "Awaiting warmup"
                }
              >
                {(() => {
                  const raw =
                    telemetry?.layer1_summary?.top_hypothesis?.label ||
                    telemetry?.layer1_summary?.caveats?.[0] ||
                    "Awaiting warmup";
                  return raw
                    .replace(/Synchronous 1X Unbalance \/ Rotor Bow/i, "1X Unbalance / Bow")
                    .replace(/Synchronous 1X Unbalance \/ Runout(?: Signature)?/i, "1X Unbalance / Runout");
                })()}
              </span>
            </div>
          </div>
        </div>

        {/* Right: Trust Strip + Oscilloscope + Live Channels Table + Real-Time Frequency Spectrum (Live FFT) */}
        <div className="lg:col-span-5 flex flex-col gap-2 min-h-0 overflow-hidden">
          {trustSlot && (
            <div className="flex items-center justify-between gap-2 px-0.5 shrink-0">
              <span className="text-[11.5px] font-sans font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Live Telemetry
              </span>
              {trustSlot}
            </div>
          )}
          <div className="surface-card rounded-lg p-2.5 flex flex-col gap-1.5 h-[175px] xl:h-[190px] shrink-0">
            <div className="flex items-center justify-between gap-2 text-[13px]">
              <span className="font-semibold flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-[var(--accent-telemetry)]" />
                Live Envelope (|Δr| px)
              </span>
              <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
                {(() => {
                  const targets = safeLiveSensors.filter((s) => s.role === "TARGET");
                  const legendSensors = targets.length > 0 ? targets : safeLiveSensors;
                  return legendSensors.slice(0, 6).map((s, idx) => (
                    <span key={s.sensor_id} className="inline-flex items-center gap-1">
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{
                          backgroundColor:
                            idx === 0
                              ? theme === "light"
                                ? "#0F766E"
                                : "#2DD4BF"
                              : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
                        }}
                      />
                      {shortSensorCode(s.sensor_id)}
                    </span>
                  ));
                })()}
              </div>
            </div>
            <div className="recessed-well flex-1 min-h-0 rounded-md overflow-hidden">
              <canvas ref={oscCanvasRef} data-testid="mesh-live-oscilloscope" className="w-full h-full block" />
            </div>
          </div>

          <div className="surface-card rounded-lg p-2.5 shrink-0 max-h-[252px] min-h-[125px] flex flex-col overflow-hidden">
            <div className="flex items-center justify-between text-[13px] font-semibold pb-1.5 border-b border-[var(--border-hairline)] shrink-0">
              <span>Live Virtual Sensor Channels ({liveChannelRows.length})</span>
              {telemetry?.ods_live?.frequency_hz != null && (
                <span className="font-mono text-xs text-[var(--accent-telemetry)]">
                  ODS @ {telemetry.ods_live.frequency_hz.toFixed(2)} Hz
                </span>
              )}
            </div>

            {(() => {
              const showLiveU95 = liveChannelRows.some(
                ({ budget }) => budget?.u_expanded_95_disp_mm != null,
              );
              const odsFreq = telemetry?.ods_live?.frequency_hz ?? null;
              return (
                <div className="flex-1 min-h-0 overflow-auto">
                  <table className="w-full text-left border-collapse font-mono text-[13px]">
                    <thead>
                      <tr className="text-xs uppercase text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                        <th className="py-1 px-1.5">Sensor</th>
                        <th className="py-1 px-1.5">DOF</th>
                        <th className="py-1 px-1.5">Valid</th>
                        <th className="py-1 px-1.5">Freq</th>
                        <th className="py-1 px-1.5 text-right">RMS</th>
                        {showLiveU95 && <th className="py-1 px-1.5 text-right">U95</th>}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-hairline)]">
                      {liveChannelRows.map(({ row, budget }) => {
                        const isAnchor = row.spec.role === "STATIC_ANCHOR";
                        const domFreq = row.x_axis?.dominant_frequency_hz ?? null;
                        const harmonicTag =
                          !isAnchor && domFreq != null && odsFreq != null && odsFreq > 0.25
                            ? Math.abs(domFreq / odsFreq - 2) <= 0.1
                              ? "2×"
                              : Math.abs(domFreq / odsFreq - 3) <= 0.12
                                ? "3×"
                                : null
                            : null;
                        return (
                          <tr
                            key={row.spec.sensor_id}
                            className={isAnchor ? "text-[var(--text-muted)]" : undefined}
                          >
                            <td className="py-[3px] px-1.5 font-semibold whitespace-nowrap">
                              {shortSensorCode(row.spec.sensor_id)}
                              {isAnchor && (
                                <span className="ml-1 font-sans text-[10px] font-medium px-1 py-px rounded border border-[var(--border-hairline)] text-[var(--text-muted)]">
                                  Anchor
                                </span>
                              )}
                            </td>
                            <td className="py-[3px] px-1.5 font-sans text-[12px] whitespace-nowrap">
                              {humanizeDofMode(row.spec.dof_mode)}
                            </td>
                            <td className="py-[3px] px-1.5 tabular-nums">
                              {(row.valid_frame_fraction * 100).toFixed(0)}%
                            </td>
                            <td className="py-[3px] px-1.5 tabular-nums whitespace-nowrap">
                              {domFreq != null ? `${domFreq.toFixed(1)} Hz` : "--"}
                              {harmonicTag && (
                                <span
                                  title={`Dominant peak is near ${harmonicTag} of ODS frequency`}
                                  className="ml-1 font-mono text-[10px] font-semibold px-1 py-px rounded bg-[var(--accent-degraded-dim)] text-[var(--accent-degraded)]"
                                >
                                  {harmonicTag}
                                </span>
                              )}
                            </td>
                            <td className="py-[3px] px-1.5 text-right tabular-nums whitespace-nowrap">
                              {row.x_axis?.rms_displacement_mm != null
                                ? `${row.x_axis.rms_displacement_mm.toFixed(4)} mm`
                                : `${(row.x_axis?.rms_displacement_px ?? 0).toFixed(3)} px`}
                            </td>
                            {showLiveU95 && (
                              <td className="py-[3px] px-1.5 text-right tabular-nums text-[var(--text-secondary)] whitespace-nowrap">
                                {budget?.u_expanded_95_disp_mm != null
                                  ? `±${budget.u_expanded_95_disp_mm.toFixed(4)} mm`
                                  : "--"}
                              </td>
                            )}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              );
            })()}
          </div>

          <div className="surface-card rounded-lg p-2.5 flex flex-col gap-1.5 flex-1 min-h-[195px]">
            <div className="flex items-center justify-between gap-2 text-[13px]">
              <span className="font-semibold flex items-center gap-1.5 whitespace-nowrap">
                <Activity className="w-4 h-4 text-[var(--accent-telemetry)] shrink-0" />
                Live Frequency Spectrum (FFT)
              </span>
              <div className="flex items-center gap-2 shrink-0">
                {sessionId && (
                  <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] overflow-hidden">
                    <input
                      type="number"
                      step="0.1"
                      placeholder="Hz"
                      aria-label="Pin ODS frequency (Hz)"
                      value={pinFreqInput}
                      onChange={(e) => setPinFreqInput(e.target.value)}
                      className="w-16 px-2 py-0.5 text-xs font-mono text-[var(--text-primary)] bg-transparent focus:outline-none tabular-nums"
                    />
                    <button
                      type="button"
                      data-testid="btn-pin-ods-freq"
                      onClick={handlePinFreq}
                      title="Pin ODS frequency in Hz"
                      className="border-l border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] px-2 py-0.5 text-[11.5px] font-medium text-[var(--text-primary)] inline-flex items-center gap-1 cursor-pointer transition-colors"
                    >
                      <Pin className="w-3 h-3 text-[var(--accent-telemetry)]" />
                      Pin
                    </button>
                  </div>
                )}
                <span
                  className={`font-mono text-xs tabular-nums whitespace-nowrap ${
                    liveFftData?.peakFreqHz != null
                      ? "text-[var(--accent-telemetry)]"
                      : "text-[var(--text-muted)]"
                  }`}
                >
                  {liveFftData?.peakFreqHz != null
                    ? `Peak ${liveFftData.peakFreqHz.toFixed(2)} Hz`
                    : liveFftData?.noiseFloorQuiet
                      ? "Quiet (Noise Floor)"
                      : "Buffering..."}
                </span>
              </div>
            </div>
            <div className="recessed-well flex-1 min-h-0 rounded-md overflow-hidden">
              <canvas ref={fftCanvasRef} data-testid="mesh-live-fft" className="w-full h-full block" />
            </div>
          </div>
        </div>
      </div>
      </div>
    </div>
  );
};
