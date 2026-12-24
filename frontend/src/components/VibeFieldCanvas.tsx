"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  AutoMeshProposalV3,
  CameraCalibrationV2,
  MagnifyResult,
  MeasurementValidityV2,
  MeshSensorSummaryEntryV2,
  OdsResultV2,
  ShaftSpineNodeV3,
  TexturePreviewItemV2,
  VibeFieldResultV3,
  VirtualSensorSpecV2,
} from "@/lib/types";
import type { ParsedMeshDisplacements } from "@/lib/api";
import {
  AMPLITUDE_OPTICAL_LUT_256,
  OKABE_ITO_PALETTE,
  SEMANTIC_COLORS,
  VIK_OPTICAL_GLOW_LUT_256,
  sampleColormapLut,
} from "@/lib/colormaps";
import { Activity, ArrowLeft, Check, Film, Pause, Play, ShieldAlert, X } from "lucide-react";
import { InfoTip } from "./InfoTip";
import { estimateCalibrationMmPerPx } from "@/lib/calibration";
import { humanizeDofMode, pluralize, shortSensorCode } from "@/lib/labels";

export type ViewfinderOverlayMode = "playback" | "amplitude" | "phase" | "delta" | "nodes";

interface VibeFieldCanvasProps {
  previewImageBase64?: string | null;
  videoStreamUrl?: string | null;
  playbackTrajectories?: ParsedMeshDisplacements | null;
  analysisFps?: number | null;
  frameCount?: number | null;
  onPlaybackFrameChange?: (frameIdx: number, progress01: number) => void;
  seekRequest?: { seq: number; fraction: number } | null;
  magnifyOverride?: MagnifyResult | null;
  onExitMagnifyOverride?: () => void;
  nativeWidth: number;
  nativeHeight: number;
  sensors: VirtualSensorSpecV2[];
  sensorSummaries?: MeshSensorSummaryEntryV2[];
  textureScores?: Record<string, TexturePreviewItemV2>;
  vibefield?: VibeFieldResultV3 | null;
  ods?: OdsResultV2 | null;
  validity?: MeasurementValidityV2 | null;
  calibration?: CameraCalibrationV2 | null;
  autoMeshProposal?: AutoMeshProposalV3 | null;
  selectedSensorId?: string | null;
  spotlightSensorId?: string | null;
  overlayMode: ViewfinderOverlayMode;
  onOverlayModeChange: (mode: ViewfinderOverlayMode) => void;
  phaseDeg: number;
  onPhaseDegChange: (deg: number) => void;
  isPlaying: boolean;
  onTogglePlaying: () => void;
  magGain: number;
  onMagGainChange: (gain: number) => void;
  onSelectSensor?: (sensorId: string) => void;
  onAcceptAutoMesh?: () => void;
  onDiscardAutoMesh?: () => void;
  onCanvasClickAdd?: (xPx: number, yPx: number) => void;
  onMoveSensor?: (sensorId: string, nextBbox: [number, number, number, number]) => void;
  placeMode?: "TARGET" | "STATIC_ANCHOR" | null;
  onPhaseFrame?: (deg: number) => void;
  showTransport?: boolean;
  emptyPrompt?: string;
  theme?: "dark" | "light";
  odsUnits?: "mm" | "px" | null;
  playbackSubpixelHint?: string | null;
  externalHoverSensorId?: string | null;
}

/**
 * Trace iso-value contours across a nullable 2D grid using Marching Squares
 * cleanly batched into a single path stroke (clipped to convex hull on canvas).
 */
function traceMarchingSquaresContour(
  ctx: CanvasRenderingContext2D,
  grid: (number | null)[][],
  level: number,
  ox: number,
  oy: number,
  drawW: number,
  drawH: number,
): void {
  const gh = grid.length;
  const gw = gh > 0 ? grid[0].length : 0;
  if (gw < 2 || gh < 2) return;

  const interpEdge = (
    edge: number,
    x: number,
    y: number,
    v00: number,
    v10: number,
    v11: number,
    v01: number,
  ): [number, number] => {
    const frac = (a: number, b: number) => {
      const den = b - a;
      if (Math.abs(den) < 1e-12) return 0.5;
      return Math.max(0, Math.min(1, (level - a) / den));
    };
    let gx = x;
    let gy = y;
    if (edge === 0) {
      gx = x + frac(v00, v10);
      gy = y;
    } else if (edge === 1) {
      gx = x + 1;
      gy = y + frac(v10, v11);
    } else if (edge === 2) {
      gx = x + frac(v01, v11);
      gy = y + 1;
    } else {
      gx = x;
      gy = y + frac(v00, v01);
    }
    return [ox + (gx / (gw - 1)) * drawW, oy + (gy / (gh - 1)) * drawH];
  };

  ctx.beginPath();
  for (let y = 0; y < gh - 1; y++) {
    for (let x = 0; x < gw - 1; x++) {
      const v00 = grid[y][x];
      const v10 = grid[y][x + 1];
      const v11 = grid[y + 1][x + 1];
      const v01 = grid[y + 1][x];
      if (
        typeof v00 !== "number" ||
        typeof v10 !== "number" ||
        typeof v11 !== "number" ||
        typeof v01 !== "number" ||
        !Number.isFinite(v00) ||
        !Number.isFinite(v10) ||
        !Number.isFinite(v11) ||
        !Number.isFinite(v01)
      ) {
        continue;
      }

      const mask =
        (v00 >= level ? 8 : 0) |
        (v10 >= level ? 4 : 0) |
        (v11 >= level ? 2 : 0) |
        (v01 >= level ? 1 : 0);
      if (mask === 0 || mask === 15) continue;

      let pairs: ReadonlyArray<readonly [number, number]>;
      if (mask === 5) {
        const vc = 0.25 * (v00 + v10 + v11 + v01);
        pairs = vc >= level ? [[0, 3], [1, 2]] : [[0, 1], [2, 3]];
      } else if (mask === 10) {
        const vc = 0.25 * (v00 + v10 + v11 + v01);
        pairs = vc >= level ? [[0, 1], [2, 3]] : [[0, 3], [1, 2]];
      } else {
        switch (mask) {
          case 1:
          case 14:
            pairs = [[2, 3]];
            break;
          case 2:
          case 13:
            pairs = [[1, 2]];
            break;
          case 3:
          case 12:
            pairs = [[1, 3]];
            break;
          case 4:
          case 11:
            pairs = [[0, 1]];
            break;
          case 6:
          case 9:
            pairs = [[0, 2]];
            break;
          case 7:
          case 8:
            pairs = [[0, 3]];
            break;
          default:
            pairs = [];
        }
      }

      for (const [e0, e1] of pairs) {
        const [ax, ay] = interpEdge(e0, x, y, v00, v10, v11, v01);
        const [bx, by] = interpEdge(e1, x, y, v00, v10, v11, v01);
        ctx.moveTo(ax, ay);
        ctx.lineTo(bx, by);
      }
    }
  }
  ctx.stroke();
}

function formatPhysicalMag(val: number, unit: "mm" | "px", signedPrefix = ""): string {
  if (!Number.isFinite(val)) return `0 ${unit}`;
  const abs = Math.abs(val);
  if (unit === "mm" && abs > 0 && abs < 0.01) {
    return `${signedPrefix}${(abs * 1000).toFixed(1)} µm`;
  }
  return `${signedPrefix}${abs.toFixed(3)} ${unit}`;
}

/**
 * Pad immediate `null` cells outside Delaunay triangles using 8-neighbor finite average
 * so hardware vector `ctx.clip()` slices a razor-smooth boundary without coarse stair-stepping.
 */
function dilateFiniteGrid(
  grid: (number | null)[][] | null | undefined,
  passes = 3,
): (number | null)[][] | null {
  if (!grid || grid.length === 0 || grid[0].length === 0) return null;
  const gh = grid.length;
  const gw = grid[0].length;
  let cur: (number | null)[][] = grid.map((r) => [...r]);

  for (let p = 0; p < passes; p++) {
    const next: (number | null)[][] = cur.map((r) => [...r]);
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        if (typeof cur[y][x] === "number" && Number.isFinite(cur[y][x] as number)) {
          continue;
        }
        let sum = 0;
        let cnt = 0;
        for (let dy = -1; dy <= 1; dy++) {
          const yy = y + dy;
          if (yy < 0 || yy >= gh) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            if (xx < 0 || xx >= gw || (dx === 0 && dy === 0)) continue;
            const v = cur[yy][xx];
            if (typeof v === "number" && Number.isFinite(v)) {
              sum += v;
              cnt++;
            }
          }
        }
        if (cnt > 0) next[y][x] = sum / cnt;
      }
    }
    cur = next;
  }
  return cur;
}

function bilinearSampleGrid(
  grid: (number | null)[][] | null | undefined,
  nx: number,
  ny: number,
): number | null {
  if (!grid || grid.length === 0 || grid[0].length === 0) return null;
  const gh = grid.length;
  const gw = grid[0].length;
  const gx = Math.max(0, Math.min(gw - 1, nx * (gw - 1)));
  const gy = Math.max(0, Math.min(gh - 1, ny * (gh - 1)));
  const x0 = Math.floor(gx);
  const y0 = Math.floor(gy);
  const x1 = Math.min(gw - 1, x0 + 1);
  const y1 = Math.min(gh - 1, y0 + 1);
  const tx = gx - x0;
  const ty = gy - y0;

  const v00 = grid[y0]?.[x0];
  const v10 = grid[y0]?.[x1];
  const v01 = grid[y1]?.[x0];
  const v11 = grid[y1]?.[x1];

  const vals: Array<[number, number]> = [];
  if (typeof v00 === "number" && Number.isFinite(v00)) vals.push([v00, (1 - tx) * (1 - ty)]);
  if (typeof v10 === "number" && Number.isFinite(v10)) vals.push([v10, tx * (1 - ty)]);
  if (typeof v01 === "number" && Number.isFinite(v01)) vals.push([v01, (1 - tx) * ty]);
  if (typeof v11 === "number" && Number.isFinite(v11)) vals.push([v11, tx * ty]);
  if (vals.length === 0) return null;

  let wSum = 0;
  let acc = 0;
  for (const [val, w] of vals) {
    acc += val * w;
    wSum += w;
  }
  return wSum > 1e-9 ? acc / wSum : null;
}

export const VibeFieldCanvas: React.FC<VibeFieldCanvasProps> = ({
  previewImageBase64,
  videoStreamUrl = null,
  playbackTrajectories = null,
  analysisFps = null,
  frameCount = null,
  onPlaybackFrameChange,
  seekRequest = null,
  magnifyOverride = null,
  onExitMagnifyOverride,
  nativeWidth,
  nativeHeight,
  sensors,
  sensorSummaries = [],
  textureScores = {},
  vibefield,
  ods,
  validity,
  calibration,
  autoMeshProposal,
  selectedSensorId,
  spotlightSensorId,
  overlayMode,
  onOverlayModeChange,
  phaseDeg,
  onPhaseDegChange,
  isPlaying,
  onTogglePlaying,
  magGain,
  onMagGainChange,
  onSelectSensor,
  onAcceptAutoMesh,
  onDiscardAutoMesh,
  onCanvasClickAdd,
  onMoveSensor,
  placeMode = null,
  onPhaseFrame,
  showTransport = true,
  emptyPrompt = "Select a preset or upload optical footage to begin inspection",
  theme = "dark",
  odsUnits = null,
  playbackSubpixelHint = null,
  externalHoverSensorId = null,
}) => {
  const isLight = theme === "light";
  const pillClass = isLight ? "glass-pill-light" : "glass-pill";
  const containerRef = useRef<HTMLDivElement | null>(null);
  const stageViewportRef = useRef<HTMLDivElement | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const bgImgRef = useRef<HTMLImageElement | null>(null);
  const offscreenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const animPhaseRef = useRef<number>(phaseDeg);
  const phaseRangeRef = useRef<HTMLInputElement | null>(null);
  const phaseTextRef = useRef<HTMLSpanElement | null>(null);
  const playbackProgressRef = useRef<number>(0);
  const playbackFrameRef = useRef<number>(0);
  const lastEmittedFrameRef = useRef<number>(-1);
  const lastFallbackSeekRef = useRef<number>(0);
  const timeRangeRef = useRef<HTMLInputElement | null>(null);
  const timeTextRef = useRef<HTMLSpanElement | null>(null);
  const onPhaseFrameRef = useRef(onPhaseFrame);
  const onPlaybackFrameChangeRef = useRef(onPlaybackFrameChange);
  useEffect(() => {
    onPhaseFrameRef.current = onPhaseFrame;
  }, [onPhaseFrame]);
  useEffect(() => {
    onPlaybackFrameChangeRef.current = onPlaybackFrameChange;
  }, [onPlaybackFrameChange]);
  const [bgLoadedKey, setBgLoadedKey] = useState<string>("");
  const [showMesh, setShowMesh] = useState<boolean>(true);
  const [playbackSpeed, setPlaybackSpeed] = useState<0.25 | 0.5 | 1>(0.5);
  const [lastOdsSubMode, setLastOdsSubMode] = useState<"amplitude" | "phase" | "delta">("phase");
  const [magnifyCompareMode, setMagnifyCompareMode] = useState<"wipe" | "side_by_side">("wipe");
  const [wipePct, setWipePct] = useState<number>(50);
  const isPlaybackMode = overlayMode === "playback" || overlayMode === "nodes";
  const isOdsMode = overlayMode === "amplitude" || overlayMode === "phase" || overlayMode === "delta";
  const [hoveredSensor, setHoveredSensor] = useState<{
    id: string;
    x: number;
    y: number;
  } | null>(null);
  const dragSensorRef = useRef<{
    sensorId: string;
    bw: number;
    bh: number;
    startClientX: number;
    startClientY: number;
    moved: boolean;
  } | null>(null);
  const suppressNextClickRef = useRef<boolean>(false);
  const [viewportSize, setViewportSize] = useState<{ w: number; h: number }>({ w: 800, h: 480 });
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 800, h: 480 });

  const imgSrc = useMemo(() => {
    if (!previewImageBase64) return null;
    if (
      previewImageBase64.startsWith("data:") ||
      previewImageBase64.startsWith("/") ||
      previewImageBase64.startsWith("http://") ||
      previewImageBase64.startsWith("https://")
    ) {
      return previewImageBase64;
    }
    return `data:image/png;base64,${previewImageBase64}`;
  }, [previewImageBase64]);

  useEffect(() => {
    if (!imgSrc) {
      bgImgRef.current = null;
      return;
    }
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (!cancelled) {
        bgImgRef.current = img;
        setBgLoadedKey(imgSrc.slice(0, 64) + imgSrc.length);
      }
    };
    img.src = imgSrc;
    return () => {
      cancelled = true;
    };
  }, [imgSrc]);

  useEffect(() => {
    const vp = stageViewportRef.current;
    if (!vp || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 20 && cr.height > 20) {
          setViewportSize({ w: Math.floor(cr.width), h: Math.floor(cr.height) });
        }
      }
    });
    ro.observe(vp);
    return () => ro.disconnect();
  }, [magnifyOverride]);

  useEffect(() => {
    const el = canvasWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 10 && cr.height > 10) {
          setStageSize({ w: Math.floor(cr.width), h: Math.floor(cr.height) });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [magnifyOverride]);

  // Precompute VibeField field range & rasterized offscreen canvas for smooth 60 FPS phase playback
  const maxFieldAmp = useMemo(() => {
    if (!vibefield || vibefield.status !== "OK") return 0;
    let m = 0;
    for (const row of vibefield.amplitude_grid || []) {
      for (const v of row) {
        if (typeof v === "number" && Number.isFinite(v) && v > m) m = v;
      }
    }
    return m;
  }, [vibefield]);

  const maxDeltaAbs = useMemo(() => {
    if (!vibefield || vibefield.status !== "OK") return 0;
    const srcGrid = vibefield.baseline_amp_delta_grid || vibefield.baseline_diff_mag_grid;
    if (!srcGrid) return 0;
    let m = 0;
    for (const row of srcGrid) {
      for (const v of row) {
        if (typeof v === "number" && Number.isFinite(v)) {
          const av = Math.abs(v);
          if (av > m) m = av;
        }
      }
    }
    return m;
  }, [vibefield]);

  const paddedGrids = useMemo(() => {
    if (
      !vibefield ||
      vibefield.status !== "OK" ||
      vibefield.frame_width !== nativeWidth ||
      vibefield.frame_height !== nativeHeight
    ) {
      return null;
    }
    return {
      amp: dilateFiniteGrid(vibefield.amplitude_grid, 4),
      real: dilateFiniteGrid(vibefield.real_grid, 4),
      imag: dilateFiniteGrid(vibefield.imag_grid, 4),
      signedDelta: dilateFiniteGrid(vibefield.baseline_amp_delta_grid, 4),
      magDelta: dilateFiniteGrid(vibefield.baseline_diff_mag_grid, 4),
    };
  }, [vibefield, nativeWidth, nativeHeight]);

  // Precompute 1D shaft spine nodes for collinear/sliver supports
  const spineNodes: ShaftSpineNodeV3[] = useMemo(() => {
    if (!vibefield || vibefield.status !== "COLLINEAR_1D_SUPPORT") return [];
    if (vibefield.shaft_spine_nodes && vibefield.shaft_spine_nodes.length >= 2) {
      return vibefield.shaft_spine_nodes;
    }
    const entries: ShaftSpineNodeV3[] = [];
    for (const sid of vibefield.valid_sensor_ids || []) {
      const pos = vibefield.sensor_positions_px?.[sid];
      if (!pos) continue;
      const idx = ods?.sensor_ids.indexOf(sid) ?? -1;
      const amp = idx >= 0 ? ods?.amplitudes[idx] ?? 0 : 0;
      const phaseDegVal = idx >= 0 ? ods?.phases_deg[idx] ?? 0 : 0;
      const rad = (phaseDegVal * Math.PI) / 180;
      entries.push({
        sensor_id: sid,
        x: pos[0],
        y: pos[1],
        real: amp * Math.cos(rad),
        imag: amp * Math.sin(rad),
        amp,
        phase_deg: phaseDegVal,
      });
    }
    if (entries.length < 2) return [];
    const mx = entries.reduce((acc, e) => acc + e.x, 0) / entries.length;
    const my = entries.reduce((acc, e) => acc + e.y, 0) / entries.length;
    const dx = entries[entries.length - 1].x - entries[0].x;
    const dy = entries[entries.length - 1].y - entries[0].y;
    const useX = Math.abs(dx) >= Math.abs(dy);
    return [...entries].sort((a, b) => (useX ? (a.x - mx) - (b.x - mx) : (a.y - my) - (b.y - my)));
  }, [vibefield, ods]);

  const maxSpineAmp = useMemo(() => {
    if (spineNodes.length === 0) return 0;
    return Math.max(...spineNodes.map((n) => Math.abs(n.amp)), 0);
  }, [spineNodes]);

  const totalTrackedFrames = useMemo(() => {
    if (playbackTrajectories && playbackTrajectories.timestamps_s.length >= 2) {
      return playbackTrajectories.timestamps_s.length;
    }
    if (frameCount && frameCount >= 2) return frameCount;
    return 120;
  }, [playbackTrajectories, frameCount]);

  const effectiveFps = useMemo(() => {
    if (analysisFps && Number.isFinite(analysisFps) && analysisFps > 0) return analysisFps;
    if (playbackTrajectories && playbackTrajectories.timestamps_s.length >= 2) {
      const dur =
        playbackTrajectories.timestamps_s[playbackTrajectories.timestamps_s.length - 1] -
        playbackTrajectories.timestamps_s[0];
      if (dur > 0) return (playbackTrajectories.timestamps_s.length - 1) / dur;
    }
    return 30;
  }, [analysisFps, playbackTrajectories]);

  const totalDurationS = useMemo(() => {
    return Math.max(0.01, (totalTrackedFrames - 1) / Math.max(1, effectiveFps));
  }, [totalTrackedFrames, effectiveFps]);

  const peakTrajectoryMagPx = useMemo(() => {
    if (!playbackTrajectories) return 0.1;
    let peak = 0;
    for (const sid of Object.keys(playbackTrajectories.channels)) {
      const ch = playbackTrajectories.channels[sid];
      const dxA = ch.egoDxPx.length > 0 ? ch.egoDxPx : ch.rawDxPx;
      const dyA = ch.egoDyPx.length > 0 ? ch.egoDyPx : ch.rawDyPx;
      const n = Math.min(dxA.length, dyA.length);
      for (let i = 0; i < n; i++) {
        const mag = Math.hypot(dxA[i] || 0, dyA[i] || 0);
        if (Number.isFinite(mag) && mag > peak) peak = mag;
      }
    }
    return Math.max(peak, 1e-4);
  }, [playbackTrajectories]);

  const summaryById = useMemo(() => {
    const map = new Map<string, MeshSensorSummaryEntryV2>();
    for (const s of sensorSummaries) map.set(s.spec.sensor_id, s);
    return map;
  }, [sensorSummaries]);

  const odsMap = useMemo(() => {
    const m = new Map<string, { amp: number; phaseDeg: number; valid: boolean; coh: number }>();
    if (!ods) return m;
    ods.sensor_ids.forEach((sid, i) => {
      m.set(sid, {
        amp: ods.amplitudes[i] ?? 0,
        phaseDeg: ods.phases_deg[i] ?? 0,
        valid: Boolean(ods.valid_mask[i]),
        coh: ods.coherences[i] ?? 0,
      });
    });
    return m;
  }, [ods]);

  const showColorbar = Boolean(
    isOdsMode &&
      (vibefield?.status === "OK" ||
        (vibefield?.status === "COLLINEAR_1D_SUPPORT" && spineNodes.length >= 2)),
  );

  const fittedMediaBox = useMemo(() => {
    const availW = Math.max(120, viewportSize.w - 14);
    const availH = Math.max(100, viewportSize.h - 14);
    const widthDrivenScale = availW / Math.max(1, nativeWidth);
    const heightDrivenScale = availH / Math.max(1, nativeHeight);
    const fitScale = Math.min(widthDrivenScale, heightDrivenScale);
    return {
      w: Math.max(120, Math.floor(nativeWidth * fitScale)),
      h: Math.max(100, Math.floor(nativeHeight * fitScale)),
    };
  }, [viewportSize, nativeWidth, nativeHeight]);

  const effectiveUnit: "mm" | "px" =
    odsUnits === "mm" || odsUnits === "px"
      ? odsUnits
      : calibration?.homography_px_to_mm != null || calibration?.scalar_mm_per_px != null
        ? "mm"
        : "px";

  const sideMarginPx = Math.floor((viewportSize.w - fittedMediaBox.w) * 0.5);
  const useVerticalBenchColorbar = Boolean(showColorbar && vibefield && sideMarginPx >= 92);

  const colorbarStats = useMemo(() => {
    if (!showColorbar || !vibefield) return null;
    const rawPeakVal =
      overlayMode === "delta"
        ? maxDeltaAbs
        : vibefield.status === "COLLINEAR_1D_SUPPORT"
          ? maxSpineAmp
          : maxFieldAmp;
    const runAlreadyMm = odsUnits === "mm";
    const mmScale =
      effectiveUnit === "mm" && !runAlreadyMm
        ? estimateCalibrationMmPerPx(calibration, nativeWidth, nativeHeight)
        : null;
    const peakVal = mmScale ? rawPeakVal * mmScale : rawPeakVal;
    const isDiverging = overlayMode === "phase" || overlayMode === "delta";
    const footerLabel =
      overlayMode === "amplitude"
        ? "Peak"
        : overlayMode === "delta"
          ? "Δ Base"
          : "Deflection";
    return { peakVal, isDiverging, footerLabel };
  }, [showColorbar, vibefield, overlayMode, maxDeltaAbs, maxSpineAmp, maxFieldAmp, odsUnits, effectiveUnit, calibration, nativeWidth, nativeHeight]);

  const SCALE_STEPS = [1, 5, 15, 30, 50] as const;
  const scaleIdx = SCALE_STEPS.findIndex((g) => g >= magGain);
  const currentScaleIdx = scaleIdx === -1 ? SCALE_STEPS.length - 1 : scaleIdx;

  // Fit frame geometry cleanly to aspect-matched media box (zero black pillarboxing)
  const fitRect = useMemo(() => {
    const padX = 2;
    const padY = 2;
    const availW = Math.max(40, stageSize.w - padX * 2);
    const availH = Math.max(40, stageSize.h - padY * 2);
    const scale = Math.min(availW / Math.max(1, nativeWidth), availH / Math.max(1, nativeHeight));
    const drawW = nativeWidth * scale;
    const drawH = nativeHeight * scale;
    const ox = (stageSize.w - drawW) * 0.5;
    const oy = (stageSize.h - drawH) * 0.5;
    return { ox, oy, drawW, drawH, scale };
  }, [stageSize, nativeWidth, nativeHeight]);

  // Imperative full-canvas renderer (parameterized by phase so 60 FPS playback causes zero React re-renders)
  const drawViewfinderFrame = useCallback(
    (renderPhaseDeg: number) => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2.5) : 1;
      const cw = stageSize.w;
      const ch = stageSize.h;
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr);
        canvas.height = Math.round(ch * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const phi = (renderPhaseDeg * Math.PI) / 180;
      const cosPhi = Math.cos(phi);
      const sinPhi = Math.sin(phi);
      const gainScale = Math.min(2.6, Math.max(0.6, Math.sqrt(magGain / 15)));

      // Render translucent optical VibeField pixels ONLY when Mode Shape (ODS) is active
      let fieldOffscreen: HTMLCanvasElement | null = null;
      if (
        !isPlaybackMode &&
        typeof document !== "undefined" &&
        vibefield &&
        paddedGrids &&
        vibefield.status === "OK" &&
        vibefield.hull_vertices_px.length >= 3
      ) {
        const gw = vibefield.grid_width;
        const gh = vibefield.grid_height;
        const rw = Math.min(280, Math.max(gw * 3, 224));
        const rh = Math.min(210, Math.max(gh * 3, 168));
        let off = offscreenCanvasRef.current;
        if (!off) {
          off = document.createElement("canvas");
          offscreenCanvasRef.current = off;
        }
        if (off.width !== rw || off.height !== rh) {
          off.width = rw;
          off.height = rh;
        }
        const offCtx = off.getContext("2d");
        if (offCtx) {
          const imgData = offCtx.createImageData(rw, rh);
          const buf = imgData.data;
          const ampDenom = maxFieldAmp > 1e-9 ? maxFieldAmp : 1;
          const deltaDenom = maxDeltaAbs > 1e-9 ? maxDeltaAbs : 1;

          for (let py = 0; py < rh; py++) {
            const ny = py / Math.max(1, rh - 1);
            for (let px = 0; px < rw; px++) {
              const nx = px / Math.max(1, rw - 1);
              const idx = (py * rw + px) * 4;

              if (overlayMode === "amplitude") {
                const a = bilinearSampleGrid(paddedGrids.amp, nx, ny);
                if (a === null) {
                  buf[idx + 3] = 0;
                  continue;
                }
                // Color physics are strictly invariant to visual Motion Scale (gainScale)
                const magNorm = Math.max(0, Math.min(1, Math.abs(a) / ampDenom));
                const alpha = Math.pow(magNorm, 0.85) * 0.52;
                const [r, g, b] = sampleColormapLut(AMPLITUDE_OPTICAL_LUT_256, magNorm);
                buf[idx] = r;
                buf[idx + 1] = g;
                buf[idx + 2] = b;
                buf[idx + 3] = Math.round(alpha * 255);
              } else if (overlayMode === "phase") {
                const re = bilinearSampleGrid(paddedGrids.real, nx, ny);
                const im = bilinearSampleGrid(paddedGrids.imag, nx, ny);
                if (re === null || im === null) {
                  buf[idx + 3] = 0;
                  continue;
                }
                // Color hue & intensity stay locked to unscaled complex modal deflection
                const unscaledInst = re * cosPhi - im * sinPhi;
                const magNorm = Math.max(0, Math.min(1, Math.abs(unscaledInst) / ampDenom));
                const alpha = Math.pow(magNorm, 0.85) * 0.52;
                const signedNorm = Math.max(-1, Math.min(1, unscaledInst / ampDenom));
                const [r, g, b] = sampleColormapLut(VIK_OPTICAL_GLOW_LUT_256, 0.5 + 0.5 * signedNorm);
                buf[idx] = r;
                buf[idx + 1] = g;
                buf[idx + 2] = b;
                buf[idx + 3] = Math.round(alpha * 255);
              } else if (overlayMode === "delta") {
                const signedDelta = paddedGrids.signedDelta
                  ? bilinearSampleGrid(paddedGrids.signedDelta, nx, ny)
                  : null;
                const magDelta = paddedGrids.magDelta
                  ? bilinearSampleGrid(paddedGrids.magDelta, nx, ny)
                  : null;
                if (signedDelta !== null) {
                  const magNorm = Math.max(0, Math.min(1, Math.abs(signedDelta) / deltaDenom));
                  const alpha = Math.pow(magNorm, 0.85) * 0.52;
                  const norm = Math.max(-1, Math.min(1, signedDelta / deltaDenom));
                  const [r, g, b] = sampleColormapLut(VIK_OPTICAL_GLOW_LUT_256, 0.5 + 0.5 * norm);
                  buf[idx] = r;
                  buf[idx + 1] = g;
                  buf[idx + 2] = b;
                  buf[idx + 3] = Math.round(alpha * 255);
                } else if (magDelta !== null) {
                  const magNorm = Math.max(0, Math.min(1, Math.abs(magDelta) / deltaDenom));
                  const alpha = Math.pow(magNorm, 0.85) * 0.52;
                  const [r, g, b] = sampleColormapLut(AMPLITUDE_OPTICAL_LUT_256, magNorm);
                  buf[idx] = r;
                  buf[idx + 1] = g;
                  buf[idx + 2] = b;
                  buf[idx + 3] = Math.round(alpha * 255);
                } else {
                  buf[idx + 3] = 0;
                }
              }
            }
          }
          offCtx.putImageData(imgData, 0, 0);
          fieldOffscreen = off;
        }
      }

      // Outer viewfinder surround adapts between Obsidian Dark (#0A0D12) and Ceramic Light (#F1F5F9)
      ctx.fillStyle = isLight ? "#F1F5F9" : "#0A0D12";
      ctx.fillRect(0, 0, cw, ch);

      const { ox, oy, drawW, drawH, scale } = fitRect;

      // 1. Live <video> frames in Playback mode (when ready), otherwise Frame 0 crisp plate
      const vid = videoRef.current;
      if (isPlaybackMode && vid && vid.readyState >= 2 && vid.videoWidth > 0) {
        ctx.save();
        ctx.globalAlpha = 1.0;
        ctx.drawImage(vid, ox, oy, drawW, drawH);
        ctx.restore();
      } else if (bgImgRef.current) {
        ctx.save();
        ctx.globalAlpha = 1.0;
        ctx.drawImage(bgImgRef.current, ox, oy, drawW, drawH);
        ctx.restore();
      } else {
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.06)" : "rgba(255, 255, 255, 0.05)";
        ctx.lineWidth = 1;
        for (let gx = ox; gx <= ox + drawW; gx += 48) {
          ctx.beginPath();
          ctx.moveTo(gx, oy);
          ctx.lineTo(gx, oy + drawH);
          ctx.stroke();
        }
        for (let gy = oy; gy <= oy + drawH; gy += 48) {
          ctx.beginPath();
          ctx.moveTo(ox, gy);
          ctx.lineTo(ox + drawW, gy);
          ctx.stroke();
        }
        ctx.restore();
      }

      // Subtle frame perimeter hairline
      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.10)" : "rgba(255, 255, 255, 0.14)";
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, drawW, drawH);

      // 2. Bounded Convex-Hull VibeField optical glow overlay + iso-contours + deformed wireframe lattice
      if (fieldOffscreen && paddedGrids && vibefield && vibefield.hull_vertices_px.length >= 3) {
        ctx.save();
        ctx.beginPath();
        vibefield.hull_vertices_px.forEach(([vx, vy], idx) => {
          const sx = ox + vx * scale;
          const sy = oy + vy * scale;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.clip();

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.globalCompositeOperation = "source-over";
        ctx.globalAlpha = 1.0;
        ctx.drawImage(fieldOffscreen, ox, oy, drawW, drawH);

        ctx.globalCompositeOperation = "multiply";
        ctx.globalAlpha = 0.28;
        ctx.drawImage(fieldOffscreen, ox, oy, drawW, drawH);
        ctx.restore();

        const contourGrid: (number | null)[][] | null = (() => {
          if (overlayMode === "amplitude") return paddedGrids.amp;
          if (overlayMode === "phase" && paddedGrids.real && paddedGrids.imag) {
            return paddedGrids.real.map((row, r) =>
              row.map((re, c) => {
                const im = paddedGrids.imag?.[r]?.[c];
                if (typeof re !== "number" || typeof im !== "number") return null;
                return (re * cosPhi - im * sinPhi) * gainScale;
              }),
            );
          }
          if (overlayMode === "delta") {
            return paddedGrids.signedDelta || paddedGrids.magDelta;
          }
          return null;
        })();

        if (contourGrid) {
          const isSigned =
            overlayMode === "phase" || (overlayMode === "delta" && paddedGrids.signedDelta != null);
          const refPeak =
            overlayMode === "delta"
              ? Math.max(1e-9, maxDeltaAbs)
              : Math.max(1e-9, maxFieldAmp);

          ctx.save();
          ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.30)" : "rgba(255, 255, 255, 0.28)";
          ctx.lineWidth = 0.85;
          ctx.setLineDash([]);
          const fracs = isSigned ? [-0.75, -0.5, -0.25, 0.25, 0.5, 0.75] : [0.25, 0.5, 0.75];
          for (const f of fracs) {
            traceMarchingSquaresContour(ctx, contourGrid, f * refPeak, ox, oy, drawW, drawH);
          }

          if (isSigned) {
            ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.72)" : "rgba(255, 255, 255, 0.65)";
            ctx.lineWidth = 1.25;
            ctx.setLineDash([5, 3]);
            traceMarchingSquaresContour(ctx, contourGrid, 0.0, ox, oy, drawW, drawH);
          }
          ctx.restore();
        }

        if (showMesh && (overlayMode === "phase" || overlayMode === "amplitude")) {
          const cols = 22;
          const rows = 16;
          const denom = maxFieldAmp > 1e-9 ? maxFieldAmp : 1;
          const warpPx = Math.min(24, 11 * Math.sqrt(magGain / 15));
          const verts: Array<Array<[number, number] | null>> = [];

          for (let r = 0; r <= rows; r++) {
            const ny = r / rows;
            const rowPts: Array<[number, number] | null> = [];
            for (let c = 0; c <= cols; c++) {
              const nx = c / cols;
              let uNorm: number | null = null;
              if (overlayMode === "amplitude") {
                const a = bilinearSampleGrid(paddedGrids.amp, nx, ny);
                if (a !== null) {
                  uNorm = Math.max(0, Math.min(1.5, (Math.abs(a) * gainScale) / denom));
                }
              } else {
                const re = bilinearSampleGrid(paddedGrids.real, nx, ny);
                const im = bilinearSampleGrid(paddedGrids.imag, nx, ny);
                if (re !== null && im !== null) {
                  const inst = (re * cosPhi - im * sinPhi) * gainScale;
                  uNorm = Math.max(-1.5, Math.min(1.5, inst / denom));
                }
              }
              if (uNorm === null) {
                rowPts.push(null);
              } else {
                const wx = ox + nx * drawW - uNorm * warpPx * 0.22;
                const wy = oy + ny * drawH - uNorm * warpPx;
                rowPts.push([wx, wy]);
              }
            }
            verts.push(rowPts);
          }

          ctx.save();
          ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.24)" : "rgba(255, 255, 255, 0.22)";
          ctx.lineWidth = 0.85;
          ctx.beginPath();
          for (let r = 0; r <= rows; r++) {
            for (let c = 0; c <= cols; c++) {
              const pt = verts[r][c];
              if (!pt) continue;
              if (c < cols && verts[r][c + 1]) {
                const nb = verts[r][c + 1]!;
                ctx.moveTo(pt[0], pt[1]);
                ctx.lineTo(nb[0], nb[1]);
              }
              if (r < rows && verts[r + 1][c]) {
                const nb = verts[r + 1][c]!;
                ctx.moveTo(pt[0], pt[1]);
                ctx.lineTo(nb[0], nb[1]);
              }
            }
          }
          ctx.stroke();
          ctx.restore();
        }

        ctx.restore();

        // Convex hull dashed boundary line
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.45)" : "rgba(255, 255, 255, 0.55)";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        vibefield.hull_vertices_px.forEach(([vx, vy], idx) => {
          const sx = ox + vx * scale;
          const sy = oy + vy * scale;
          if (idx === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      } else if (
        !isPlaybackMode &&
        vibefield?.status === "COLLINEAR_1D_SUPPORT" &&
        spineNodes.length >= 2
      ) {
        const denom = maxSpineAmp > 1e-9 ? maxSpineAmp : 1;

        const sPts = spineNodes.map((n) => {
          const unscaledInst = n.real * cosPhi - n.imag * sinPhi;
          return {
            sx: ox + n.x * scale,
            sy: oy + n.y * scale,
            unscaledInst,
            inst: unscaledInst * gainScale,
            amp: n.amp,
          };
        });
        const p0 = sPts[0];
        const pN = sPts[sPts.length - 1];
        const spineDx = pN.sx - p0.sx;
        const spineDy = pN.sy - p0.sy;
        const spineLen = Math.max(1, Math.hypot(spineDx, spineDy));
        const nxAxis = -spineDy / spineLen;
        const nyAxis = spineDx / spineLen;

        const maxCurvePx = Math.max(24, Math.min(drawW, drawH) * 0.115);

        const sampled: Array<{ sx: number; sy: number; unscaledInst: number; inst: number; amp: number }> = [];
        const stepsPerSpan = 16;
        for (let i = 0; i < sPts.length - 1; i++) {
          const a = sPts[i];
          const b = sPts[i + 1];
          for (let k = 0; k < (i === sPts.length - 2 ? stepsPerSpan + 1 : stepsPerSpan); k++) {
            const u = k / stepsPerSpan;
            const mu = (1 - Math.cos(u * Math.PI)) * 0.5;
            sampled.push({
              sx: a.sx + (b.sx - a.sx) * u,
              sy: a.sy + (b.sy - a.sy) * u,
              unscaledInst: a.unscaledInst + (b.unscaledInst - a.unscaledInst) * mu,
              inst: a.inst + (b.inst - a.inst) * mu,
              amp: a.amp + (b.amp - a.amp) * mu,
            });
          }
        }

        const curveOffsetFor = (pt: { inst: number; amp: number }) => {
          const deflNorm =
            overlayMode === "amplitude"
              ? Math.max(0, Math.min(1, (pt.amp * gainScale) / denom))
              : Math.max(-1, Math.min(1, pt.inst / denom));
          return deflNorm * maxCurvePx;
        };

        // Flush directional bending-envelope fill from the rest shaft axis directly to the white deflected curve (zero gap)
        ctx.save();
        for (let i = 0; i < sampled.length - 1; i++) {
          const a = sampled[i];
          const b = sampled[i + 1];
          const midUnscaledInst = 0.5 * (a.unscaledInst + b.unscaledInst);
          const midAmp = 0.5 * (a.amp + b.amp);
          const signedColorNorm = Math.max(-1, Math.min(1, midUnscaledInst / denom));
          const magColorNorm =
            overlayMode === "amplitude"
              ? Math.max(0, Math.min(1, midAmp / denom))
              : Math.abs(signedColorNorm);
          const [r, g, bl] =
            overlayMode === "amplitude"
              ? sampleColormapLut(AMPLITUDE_OPTICAL_LUT_256, magColorNorm)
              : sampleColormapLut(VIK_OPTICAL_GLOW_LUT_256, 0.5 + 0.5 * signedColorNorm);
          const alpha = 0.20 + Math.pow(magColorNorm, 0.78) * 0.44;
          const offA = curveOffsetFor(a);
          const offB = curveOffsetFor(b);

          ctx.beginPath();
          ctx.moveTo(a.sx, a.sy);
          ctx.lineTo(b.sx, b.sy);
          ctx.lineTo(b.sx + nxAxis * offB, b.sy + nyAxis * offB);
          ctx.lineTo(a.sx + nxAxis * offA, a.sy + nyAxis * offA);
          ctx.closePath();

          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = `rgba(${r}, ${g}, ${bl}, ${alpha.toFixed(3)})`;
          ctx.fill();
        }
        ctx.restore();

        // Rest-position ghost centerline so bending displacement is immediately legible
        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.50)" : "rgba(255, 255, 255, 0.52)";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(pN.sx, pN.sy);
        ctx.stroke();
        ctx.restore();

        // Vertical displacement drop-lines from rest axis to deflected sensor nodes
        ctx.save();
        sPts.forEach((pt) => {
          const deflNorm =
            overlayMode === "amplitude"
              ? Math.max(0, Math.min(1, (pt.amp * gainScale) / denom))
              : Math.max(-1, Math.min(1, pt.inst / denom));
          const dx = pt.sx + nxAxis * deflNorm * maxCurvePx;
          const dy = pt.sy + nyAxis * deflNorm * maxCurvePx;
          ctx.strokeStyle =
            overlayMode === "amplitude"
              ? "rgba(45, 212, 191, 0.72)"
              : pt.inst >= 0
                ? "rgba(248, 113, 113, 0.78)"
                : "rgba(56, 189, 248, 0.78)";
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(pt.sx, pt.sy);
          ctx.lineTo(dx, dy);
          ctx.stroke();
        });
        ctx.restore();

        // High-contrast dual-stroke mode-shape curve (dark/light halo + bold foreground line)
        ctx.save();
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        const traceModePath = () => {
          ctx.beginPath();
          sampled.forEach((pt, idx) => {
            const deflNorm =
              overlayMode === "amplitude"
                ? Math.max(0, Math.min(1, (pt.amp * gainScale) / denom))
                : Math.max(-1, Math.min(1, pt.inst / denom));
            const dx = pt.sx + nxAxis * deflNorm * maxCurvePx;
            const dy = pt.sy + nyAxis * deflNorm * maxCurvePx;
            if (idx === 0) ctx.moveTo(dx, dy);
            else ctx.lineTo(dx, dy);
          });
        };
        traceModePath();
        ctx.strokeStyle = isLight ? "rgba(255, 255, 255, 0.85)" : "rgba(9, 9, 11, 0.80)";
        ctx.lineWidth = 5.4;
        ctx.stroke();

        traceModePath();
        ctx.strokeStyle = isLight ? "#0F766E" : "#F8FAFC";
        ctx.lineWidth = 3.2;
        ctx.stroke();

        sPts.forEach((pt) => {
          const deflNorm =
            overlayMode === "amplitude"
              ? Math.max(0, Math.min(1, (pt.amp * gainScale) / denom))
              : Math.max(-1, Math.min(1, pt.inst / denom));
          const dx = pt.sx + nxAxis * deflNorm * maxCurvePx;
          const dy = pt.sy + nyAxis * deflNorm * maxCurvePx;
          ctx.fillStyle = pt.inst >= 0 ? "#EF4444" : "#38BDF8";
          ctx.strokeStyle = isLight ? "#FFFFFF" : "#0A0B0E";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.arc(dx, dy, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });

        {/* Subtle floating tag omitted over shaft geometry so rig stays unobstructed (scale/phase shown in Stage Bar) */}
        ctx.restore();
      }

      const maxOdsAmp = ods
        ? Math.max(...ods.amplitudes.filter((a) => Number.isFinite(a)), 1e-9)
        : 1;
      const maxArrowPx = Math.max(18, Math.min(drawW, drawH) * 0.11);
      const phiRad = phi;

      const displaySensors =
        autoMeshProposal && autoMeshProposal.sensors.length > 0
          ? autoMeshProposal.sensors
          : sensors;

      const activeFrameIdx = Math.max(
        0,
        Math.min(totalTrackedFrames - 1, Math.round(playbackFrameRef.current)),
      );

      displaySensors.forEach((spec, idx) => {
        const [bx, by, bw, bh] = spec.bbox_xywh;
        const sum = summaryById.get(spec.sensor_id);
        const tex = textureScores[spec.sensor_id] || sum?.texture_score;
        const dofMode = sum?.spec?.dof_mode || spec.dof_mode;
        const validFramesZero = sum !== undefined && sum.valid_frame_fraction <= 0;
        const isRejected =
          dofMode === "REJECTED" ||
          Boolean(tex?.classification?.startsWith("REJECTED")) ||
          validFramesZero;
        const is1D = dofMode === "1D_DIRECTIONAL";
        const isAnchor = spec.role === "STATIC_ANCHOR";
        const isSpotlight = spotlightSensorId === spec.sensor_id;
        const isSelected = selectedSensorId === spec.sensor_id;
        const odsIdx = ods ? ods.sensor_ids.indexOf(spec.sensor_id) : -1;
        const excludedFromOds =
          !isPlaybackMode &&
          ods != null &&
          !isAnchor &&
          ((odsIdx >= 0 && !ods.valid_mask[odsIdx]) ||
            (vibefield?.valid_sensor_ids != null && !vibefield.valid_sensor_ids.includes(spec.sensor_id)));
        const isExternalHover = Boolean(
          externalHoverSensorId && externalHoverSensorId === spec.sensor_id,
        );
        const isHovered = hoveredSensor?.id === spec.sensor_id || isExternalHover;
        const compactOdsMarker =
          !isPlaybackMode &&
          ods !== null &&
          !isAnchor &&
          !isRejected &&
          !isSelected &&
          !isSpotlight &&
          !isHovered;

        // Tracked real trajectory offset & live deflection tick arrow (Playback mode)
        let instDispX = 0;
        let instDispY = 0;
        let instMagRatio = 0;
        let rawXFrame = 0;
        let rawYFrame = 0;
        if (isPlaybackMode && !isAnchor && !isRejected && playbackTrajectories) {
          const ch = playbackTrajectories.channels[spec.sensor_id];
          if (ch) {
            const dxArr = ch.egoDxPx.length > 0 ? ch.egoDxPx : ch.rawDxPx;
            const dyArr = ch.egoDyPx.length > 0 ? ch.egoDyPx : ch.rawDyPx;
            rawXFrame = dxArr[Math.min(activeFrameIdx, dxArr.length - 1)] ?? 0;
            rawYFrame = dyArr[Math.min(activeFrameIdx, dyArr.length - 1)] ?? 0;
            if (Number.isFinite(rawXFrame) && Number.isFinite(rawYFrame)) {
              const mag = Math.hypot(rawXFrame, rawYFrame);
              instMagRatio = Math.max(0, Math.min(1, mag / peakTrajectoryMagPx));
              const maxBoxShift = 36;
              instDispX = Math.max(-maxBoxShift, Math.min(maxBoxShift, rawXFrame * magGain));
              instDispY = Math.max(-maxBoxShift, Math.min(maxBoxShift, rawYFrame * magGain));
            }
          }
        }

        const restCx = ox + spec.ref_center_px[0] * scale;
        const restCy = oy + spec.ref_center_px[1] * scale;
        const sx = ox + (bx + instDispX) * scale;
        const sy = oy + (by + instDispY) * scale;
        const sw = bw * scale;
        const sh = bh * scale;
        const cx = ox + (spec.ref_center_px[0] + instDispX) * scale;
        const cy = oy + (spec.ref_center_px[1] + instDispY) * scale;

        // Magnitude-tied subtle playback color (neutral silver -> calibrated teal -> amber)
        const playbackMagnitudeColor =
          instMagRatio > 0.65
            ? "#F59E0B"
            : instMagRatio > 0.28
              ? "#2DD4BF"
              : "#A1A1AA";

        ctx.save();
        if (isPlaybackMode && !isAnchor && !isRejected && Math.hypot(rawXFrame, rawYFrame) > 0.002) {
          const arrowNorm = Math.min(1, Math.hypot(rawXFrame, rawYFrame) / Math.max(peakTrajectoryMagPx, 1e-4));
          const arrowPx = Math.max(8, Math.min(26, 8 + arrowNorm * 18));
          const ux = rawXFrame / Math.hypot(rawXFrame, rawYFrame);
          const uy = rawYFrame / Math.hypot(rawXFrame, rawYFrame);
          const tipX = restCx + ux * arrowPx;
          const tipY = restCy + uy * arrowPx;
          const headAngle = Math.atan2(tipY - restCy, tipX - restCx);
          ctx.strokeStyle = "#2DD4BF";
          ctx.fillStyle = "#2DD4BF";
          ctx.globalAlpha = 0.94;
          ctx.lineWidth = 2.0;
          ctx.beginPath();
          ctx.moveTo(restCx, restCy);
          ctx.lineTo(tipX, tipY);
          ctx.stroke();
          ctx.beginPath();
          ctx.moveTo(tipX, tipY);
          ctx.lineTo(tipX - 6.5 * Math.cos(headAngle - 0.5), tipY - 6.5 * Math.sin(headAngle - 0.5));
          ctx.lineTo(tipX - 6.5 * Math.cos(headAngle + 0.5), tipY - 6.5 * Math.sin(headAngle + 0.5));
          ctx.closePath();
          ctx.fill();
          ctx.globalAlpha = 1.0;
        }
        if (compactOdsMarker && excludedFromOds) {
          ctx.save();
          ctx.globalAlpha = 0.52;
          ctx.strokeStyle = isLight ? "#64748B" : "#94A3B8";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([2.5, 2.5]);
          ctx.beginPath();
          ctx.arc(cx, cy, 5, 0, Math.PI * 2);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        } else if (compactOdsMarker) {
          const dotColor = OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
          ctx.save();
          ctx.beginPath();
          ctx.arc(cx, cy, 7.2, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(9, 9, 11, 0.55)";
          ctx.fill();
          ctx.fillStyle = dotColor;
          ctx.strokeStyle = isLight ? "#09090B" : "#FFFFFF";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.restore();
        } else if (isRejected) {
          ctx.strokeStyle = SEMANTIC_COLORS.rejected;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 3]);
          ctx.strokeRect(sx, sy, sw, sh);
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(cx - 7, cy - 7);
          ctx.lineTo(cx + 7, cy + 7);
          ctx.moveTo(cx + 7, cy - 7);
          ctx.lineTo(cx - 7, cy + 7);
          ctx.stroke();
        } else if (isAnchor) {
          const bracket = Math.max(6, Math.min(sw, sh) * 0.28);
          ctx.strokeStyle = isSpotlight ? SEMANTIC_COLORS.faultDark : SEMANTIC_COLORS.anchor;
          ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.75;
          ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
          ctx.fillRect(sx, sy, sw, sh);

          ctx.beginPath();
          ctx.moveTo(sx, sy + bracket);
          ctx.lineTo(sx, sy);
          ctx.lineTo(sx + bracket, sy);
          ctx.moveTo(sx + sw - bracket, sy);
          ctx.lineTo(sx + sw, sy);
          ctx.lineTo(sx + sw, sy + bracket);
          ctx.moveTo(sx + sw, sy + sh - bracket);
          ctx.lineTo(sx + sw, sy + sh);
          ctx.lineTo(sx + sw - bracket, sy + sh);
          ctx.moveTo(sx + bracket, sy + sh);
          ctx.lineTo(sx, sy + sh);
          ctx.lineTo(sx, sy + sh - bracket);
          ctx.stroke();
        } else if (is1D) {
          const color = isSpotlight
            ? SEMANTIC_COLORS.faultDark
            : isPlaybackMode
              ? isSelected
                ? "#2DD4BF"
                : playbackMagnitudeColor
              : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
          if (isPlaybackMode && instMagRatio > 0.05) {
            ctx.fillStyle =
              instMagRatio > 0.65
                ? "rgba(245, 158, 11, 0.14)"
                : instMagRatio > 0.28
                  ? "rgba(45, 212, 191, 0.12)"
                  : "rgba(161, 161, 170, 0.08)";
            ctx.fillRect(sx, sy, sw, sh);
          }
          const tBracket = Math.max(5, Math.min(sw, sh) * 0.26);
          ctx.strokeStyle = isSelected || isSpotlight ? color : "rgba(255, 255, 255, 0.24)";
          ctx.lineWidth = 1;
          ctx.strokeRect(sx, sy, sw, sh);
          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.75;
          ctx.beginPath();
          ctx.moveTo(sx, sy + tBracket);
          ctx.lineTo(sx, sy);
          ctx.lineTo(sx + tBracket, sy);
          ctx.moveTo(sx + sw - tBracket, sy);
          ctx.lineTo(sx + sw, sy);
          ctx.lineTo(sx + sw, sy + tBracket);
          ctx.moveTo(sx + sw, sy + sh - tBracket);
          ctx.lineTo(sx + sw, sy + sh);
          ctx.lineTo(sx + sw - tBracket, sy + sh);
          ctx.moveTo(sx + tBracket, sy + sh);
          ctx.lineTo(sx, sy + sh);
          ctx.lineTo(sx, sy + sh - tBracket);
          ctx.stroke();

          const ax = spec.valid_axis_unit?.[0] ?? 1;
          const ay = spec.valid_axis_unit?.[1] ?? 0;
          const angle = Math.atan2(ay, ax);
          const r = Math.max(7, Math.min(sw, sh) * 0.34);
          ctx.translate(cx, cy);
          ctx.rotate(angle);
          ctx.beginPath();
          ctx.moveTo(r * 1.4, 0);
          ctx.lineTo(0, r * 0.7);
          ctx.lineTo(-r * 1.4, 0);
          ctx.lineTo(0, -r * 0.7);
          ctx.closePath();
          ctx.stroke();
        } else {
          const color = isSpotlight
            ? SEMANTIC_COLORS.faultDark
            : isSelected
              ? "#2DD4BF"
              : isPlaybackMode
                ? playbackMagnitudeColor
                : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
          if (isPlaybackMode && instMagRatio > 0.05) {
            ctx.fillStyle =
              instMagRatio > 0.65
                ? "rgba(245, 158, 11, 0.14)"
                : instMagRatio > 0.28
                  ? "rgba(45, 212, 191, 0.12)"
                  : "rgba(161, 161, 170, 0.08)";
            ctx.fillRect(sx, sy, sw, sh);
          }
          const tBracket = Math.max(5, Math.min(sw, sh) * 0.26);
          ctx.strokeStyle = isSelected || isSpotlight ? color : "rgba(255, 255, 255, 0.22)";
          ctx.lineWidth = 1;
          ctx.strokeRect(sx, sy, sw, sh);

          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.75;
          ctx.beginPath();
          ctx.moveTo(sx, sy + tBracket);
          ctx.lineTo(sx, sy);
          ctx.lineTo(sx + tBracket, sy);
          ctx.moveTo(sx + sw - tBracket, sy);
          ctx.lineTo(sx + sw, sy);
          ctx.lineTo(sx + sw, sy + tBracket);
          ctx.moveTo(sx + sw, sy + sh - tBracket);
          ctx.lineTo(sx + sw, sy + sh);
          ctx.lineTo(sx + sw - tBracket, sy + sh);
          ctx.moveTo(sx + tBracket, sy + sh);
          ctx.lineTo(sx, sy + sh);
          ctx.lineTo(sx, sy + sh - tBracket);
          ctx.stroke();

          if (isSpotlight) {
            ctx.beginPath();
            ctx.arc(cx, cy, Math.max(sw, sh) * 0.65, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          const cross = 5;
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(cx - cross, cy);
          ctx.lineTo(cx + cross, cy);
          ctx.moveTo(cx, cy - cross);
          ctx.lineTo(cx, cy + cross);
          ctx.stroke();
        }
        ctx.restore();

        if (!isPlaybackMode && !isAnchor && !isRejected && !compactOdsMarker) {
          const odsEntry = odsMap.get(spec.sensor_id);
          if (odsEntry && odsEntry.valid && odsEntry.amp > 0) {
            const instVal =
              odsEntry.amp * Math.cos(phiRad + (odsEntry.phaseDeg * Math.PI) / 180);
            const vecLen =
              (instVal / maxOdsAmp) *
              maxArrowPx *
              Math.min(2.2, Math.max(0.55, Math.sqrt(magGain / 15)));
            const ex = cx + (spec.valid_axis_unit?.[0] ?? 1) * vecLen;
            const ey = cy + (spec.valid_axis_unit?.[1] ?? 0) * vecLen;

            ctx.save();
            ctx.strokeStyle = instVal >= 0 ? "#EF4444" : "#2DD4BF";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(ex, ey);
            ctx.stroke();
            ctx.fillStyle = instVal >= 0 ? "#EF4444" : "#2DD4BF";
            ctx.beginPath();
            ctx.arc(ex, ey, 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }

        if (isExternalHover && !isRejected) {
          ctx.save();
          ctx.strokeStyle = isLight ? "#0F766E" : "#2DD4BF";
          ctx.fillStyle = isLight ? "rgba(15, 118, 110, 0.14)" : "rgba(45, 212, 191, 0.16)";
          ctx.lineWidth = 2.2;
          const haloPad = 4;
          ctx.fillRect(sx - haloPad, sy - haloPad, sw + haloPad * 2, sh + haloPad * 2);
          ctx.strokeRect(sx - haloPad, sy - haloPad, sw + haloPad * 2, sh + haloPad * 2);
          ctx.restore();
        }

        ctx.save();
        ctx.font = "700 11px var(--font-mono), monospace";
        const displayId = shortSensorCode(spec.sensor_id);
        const labelTxt = isAnchor && autoMeshProposal ? `${displayId} [CONFIRM]` : displayId;
        const tw = ctx.measureText(labelTxt).width;
        const pillW = tw + 11;
        const pillH = 16;
        const lx = Math.max(ox + 2, Math.min(ox + drawW - pillW - 2, sx));
        const ly = Math.max(oy + 2, sy - 18);
        ctx.fillStyle = isRejected
          ? "rgba(82, 82, 91, 0.92)"
          : isExternalHover
            ? isLight
              ? "rgba(15, 118, 110, 0.98)"
              : "rgba(20, 184, 166, 0.96)"
            : isSpotlight
              ? "rgba(220, 38, 38, 0.94)"
              : isAnchor
                ? "rgba(180, 83, 9, 0.94)"
                : "rgba(9, 9, 11, 0.92)";
        ctx.strokeStyle = isExternalHover
          ? "rgba(255, 255, 255, 0.85)"
          : isAnchor
            ? "rgba(245, 158, 11, 0.72)"
            : "rgba(255, 255, 255, 0.58)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(lx, ly, pillW, pillH, 3.5);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(labelTxt, lx + 5.5, ly + 11.5);
        ctx.restore();
      });
    },
    [
      stageSize,
      fitRect,
      overlayMode,
      isPlaybackMode,
      totalTrackedFrames,
      playbackTrajectories,
      peakTrajectoryMagPx,
      vibefield,
      sensors,
      autoMeshProposal,
      summaryById,
      textureScores,
      selectedSensorId,
      spotlightSensorId,
      externalHoverSensorId,
      hoveredSensor,
      ods,
      odsMap,
      magGain,
      isLight,
      showMesh,
      paddedGrids,
      maxFieldAmp,
      maxDeltaAbs,
      spineNodes,
      maxSpineAmp,
    ],
  );

  const drawViewfinderFrameRef = useRef(drawViewfinderFrame);
  useEffect(() => {
    drawViewfinderFrameRef.current = drawViewfinderFrame;
  }, [drawViewfinderFrame]);
  const lastAppliedSeekRef = useRef<{ seq: number; fraction: number } | null>(null);

  // Sync <video> play/pause/speed when in Video Playback mode
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    vid.playbackRate = playbackSpeed;
    if (isPlaybackMode && isPlaying) {
      if (vid.paused) {
        vid.play().catch(() => {});
      }
    } else if (!vid.paused) {
      vid.pause();
    }
  }, [isPlaybackMode, isPlaying, playbackSpeed, videoStreamUrl]);

  // Handle external seek requests (e.g., clicking on the synced waveform chart)
  useEffect(() => {
    if (!seekRequest || lastAppliedSeekRef.current === seekRequest) return;
    lastAppliedSeekRef.current = seekRequest;
    const frac = Math.max(0, Math.min(1, seekRequest.fraction));
    playbackProgressRef.current = frac;
    const fIdx = Math.max(0, Math.min(totalTrackedFrames - 1, Math.round(frac * (totalTrackedFrames - 1))));
    playbackFrameRef.current = fIdx;
    lastEmittedFrameRef.current = fIdx;
    const vid = videoRef.current;
    if (vid && Number.isFinite(vid.duration) && vid.duration > 0) {
      try {
        vid.currentTime = frac * vid.duration;
      } catch {
        // Ignore seek errors while metadata loads
      }
    }
    if (timeRangeRef.current) timeRangeRef.current.value = String(fIdx);
    if (timeTextRef.current) {
      timeTextRef.current.textContent = `${(fIdx / effectiveFps).toFixed(2)}s / ${totalDurationS.toFixed(2)}s`;
    }
    onPlaybackFrameChangeRef.current?.(fIdx, frac);
    drawViewfinderFrameRef.current(animPhaseRef.current);
  }, [seekRequest, totalTrackedFrames, effectiveFps, totalDurationS]);

  const totalDurationSRef = useRef<number>(totalDurationS);
  useEffect(() => {
    totalDurationSRef.current = totalDurationS;
    if (!isPlaying && playbackFrameRef.current === 0 && timeTextRef.current) {
      timeTextRef.current.textContent = `0.00s / ${totalDurationS.toFixed(2)}s`;
    }
  }, [totalDurationS, isPlaying]);

  // Reset playback frame cleanly when clip changes or playback trajectories clear to standby
  const hasTrajectories = Boolean(
    playbackTrajectories && playbackTrajectories.timestamps_s.length >= 2,
  );
  useEffect(() => {
    if (!hasTrajectories) {
      playbackProgressRef.current = 0;
      playbackFrameRef.current = 0;
      lastEmittedFrameRef.current = 0;
      const vid = videoRef.current;
      if (vid && !vid.paused) vid.pause();
      if (vid) {
        try {
          vid.currentTime = 0;
        } catch {
          // Ignore seek before metadata
        }
      }
      if (timeRangeRef.current) timeRangeRef.current.value = "0";
      if (timeTextRef.current) {
        timeTextRef.current.textContent = `0.00s / ${totalDurationSRef.current.toFixed(2)}s`;
      }
      onPlaybackFrameChangeRef.current?.(0, 0);
    }
  }, [hasTrajectories]);

  useEffect(() => {
    playbackProgressRef.current = 0;
    playbackFrameRef.current = 0;
    lastEmittedFrameRef.current = 0;
    const vid = videoRef.current;
    if (vid) {
      try {
        vid.currentTime = 0;
      } catch {
        // Ignore seek before metadata
      }
    }
    if (timeRangeRef.current) timeRangeRef.current.value = "0";
    if (timeTextRef.current) {
      timeTextRef.current.textContent = `0.00s / ${totalDurationSRef.current.toFixed(2)}s`;
    }
    onPlaybackFrameChangeRef.current?.(0, 0);
  }, [videoStreamUrl]);

  // Sync static frame draws cleanly when paused, image loads, or steady Amplitude / Δ modes are active
  useEffect(() => {
    void bgLoadedKey;
    if (!isPlaying || overlayMode === "amplitude" || overlayMode === "delta") {
      animPhaseRef.current = phaseDeg;
    }
    const targetP = isPlaying && overlayMode === "phase" ? animPhaseRef.current : phaseDeg;
    onPhaseFrameRef.current?.(targetP);
    drawViewfinderFrame(targetP);
  }, [drawViewfinderFrame, bgLoadedKey, phaseDeg, isPlaying, overlayMode]);

  // Animate either Video Playback frames OR calm 0.5 Hz Signed Deflection sweep (zero flashing in Amplitude/Delta)
  useEffect(() => {
    if (!isPlaying) return;
    if (!isPlaybackMode && overlayMode !== "phase") return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const elapsedMs = now - last;
      if (elapsedMs >= 30) {
        const dt = Math.min(0.1, elapsedMs / 1000);
        last = now;
        if (isPlaybackMode) {
          const vid = videoRef.current;
          let progress01 = playbackProgressRef.current;
          if (vid && !vid.paused && vid.readyState >= 2 && Number.isFinite(vid.duration) && vid.duration > 0) {
            progress01 = Math.max(0, Math.min(1, vid.currentTime / vid.duration));
          } else {
            const stepFrac = (dt * 30 * playbackSpeed) / Math.max(2, totalTrackedFrames);
            progress01 = (progress01 + stepFrac) % 1.0;
            if (
              vid &&
              vid.readyState >= 2 &&
              Number.isFinite(vid.duration) &&
              vid.duration > 0 &&
              now - lastFallbackSeekRef.current >= 70 &&
              !vid.seeking
            ) {
              try {
                vid.currentTime = progress01 * vid.duration;
                lastFallbackSeekRef.current = now;
              } catch {
                // Ignore seek errors while browser finishes buffering
              }
            }
          }
          playbackProgressRef.current = progress01;
          const fIdx = Math.max(
            0,
            Math.min(totalTrackedFrames - 1, Math.round(progress01 * (totalTrackedFrames - 1))),
          );
          playbackFrameRef.current = fIdx;
          if (timeRangeRef.current) timeRangeRef.current.value = String(fIdx);
          if (timeTextRef.current) {
            timeTextRef.current.textContent = `${(fIdx / effectiveFps).toFixed(2)}s / ${totalDurationS.toFixed(2)}s`;
          }
          if (Math.abs(fIdx - lastEmittedFrameRef.current) >= 2 || fIdx === 0) {
            lastEmittedFrameRef.current = fIdx;
            onPlaybackFrameChangeRef.current?.(fIdx, progress01);
          }
          drawViewfinderFrame(animPhaseRef.current);
        } else {
          // Calm 0.5 Hz harmonic deflection cycle (180 deg/s)
          const next = (animPhaseRef.current + dt * 180) % 360;
          animPhaseRef.current = next;
          const rounded = Math.round(next);
          if (phaseRangeRef.current) phaseRangeRef.current.value = String(rounded);
          if (phaseTextRef.current) phaseTextRef.current.textContent = `${rounded}°`;
          onPhaseFrameRef.current?.(next);
          drawViewfinderFrame(next);
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [
    isPlaying,
    isPlaybackMode,
    overlayMode,
    playbackSpeed,
    totalTrackedFrames,
    effectiveFps,
    totalDurationS,
    drawViewfinderFrame,
  ]);

  const hitTestSensor = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const { ox, oy, scale } = fitRect;
    const frameX = (x - ox) / scale;
    const frameY = (y - oy) / scale;

    const list =
      autoMeshProposal && autoMeshProposal.sensors.length > 0
        ? autoMeshProposal.sensors
        : sensors;

    for (const s of list) {
      const [bx, by, bw, bh] = s.bbox_xywh;
      if (frameX >= bx - 6 && frameX <= bx + bw + 6 && frameY >= by - 14 && frameY <= by + bh + 6) {
        return { sensor: s, canvasX: x, canvasY: y, frameX, frameY };
      }
    }
    return { sensor: null, canvasX: x, canvasY: y, frameX, frameY };
  };

  // Compute honest calibrated scale bar length
  const scaleBar = useMemo(() => {
    const { scale } = fitRect;
    if (calibration?.level === "PLANAR_CALIBRATED" && calibration.homography_px_to_mm) {
      // Sample center Jacobian in mm/px
      const cx = nativeWidth * 0.5;
      const cy = nativeHeight * 0.5;
      const h = calibration.homography_px_to_mm;
      const w = h[2][0] * cx + h[2][1] * cy + h[2][2];
      const nx = h[0][0] * cx + h[0][1] * cy + h[0][2];
      const ny = h[1][0] * cx + h[1][1] * cy + h[1][2];
      if (Math.abs(w) > 1e-6) {
        const iw2 = 1 / (w * w);
        const j00 = (h[0][0] * w - h[2][0] * nx) * iw2;
        const j01 = (h[0][1] * w - h[2][1] * nx) * iw2;
        const j10 = (h[1][0] * w - h[2][0] * ny) * iw2;
        const j11 = (h[1][1] * w - h[2][1] * ny) * iw2;
        const mmPerPx = Math.sqrt(0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11));
        if (mmPerPx > 1e-6) {
          const pxFor50mm = 50 / mmPerPx;
          const targetMm = pxFor50mm * scale > 150 ? 20 : pxFor50mm * scale < 35 ? 100 : 50;
          return {
            widthPx: Math.max(28, Math.min(180, (targetMm / mmPerPx) * scale)),
            label: `${targetMm} mm`,
          };
        }
      }
    }
    if (calibration?.scalar_mm_per_px && calibration.scalar_mm_per_px > 0) {
      const mmPerPx = calibration.scalar_mm_per_px;
      const pxFor50mm = 50 / mmPerPx;
      const targetMm = pxFor50mm * scale > 150 ? 20 : pxFor50mm * scale < 35 ? 100 : 50;
      return {
        widthPx: Math.max(28, Math.min(180, (targetMm / mmPerPx) * scale)),
        label: `${targetMm} mm`,
      };
    }
    return {
      widthPx: Math.max(32, Math.min(140, 100 * scale)),
      label: "100 px (Uncalibrated)",
    };
  }, [calibration, fitRect, nativeWidth, nativeHeight]);

  const hoveredEntry = hoveredSensor ? summaryById.get(hoveredSensor.id) : undefined;
  const hoveredSpec = hoveredSensor
    ? (autoMeshProposal?.sensors || sensors).find((s) => s.sensor_id === hoveredSensor.id)
    : undefined;
  const hoveredTex = hoveredSensor
    ? textureScores[hoveredSensor.id] || hoveredEntry?.texture_score
    : undefined;

  const isCollinear1D = vibefield?.status === "COLLINEAR_1D_SUPPORT";
  const isBlockedGate = vibefield?.status === "BLOCKED_BY_METROLOGY_GATE";
  const hasDeltaBaseline = Boolean(
    vibefield?.status === "OK" &&
      (paddedGrids?.signedDelta || paddedGrids?.magDelta),
  );

  const activeTargets = useMemo(() => {
    const list =
      autoMeshProposal && autoMeshProposal.sensors.length > 0
        ? autoMeshProposal.sensors
        : sensors;
    return list.filter((s) => s.role === "TARGET");
  }, [autoMeshProposal, sensors]);

  const trackingRangeLabel = useMemo(() => {
    if (activeTargets.length === 0) return "No targets";
    const first = shortSensorCode(activeTargets[0].sensor_id);
    if (activeTargets.length === 1) return `Tracking ${first}`;
    const last = shortSensorCode(activeTargets[activeTargets.length - 1].sensor_id);
    return `Tracking ${first}–${last}`;
  }, [activeTargets]);

  if (magnifyOverride) {
    return (
      <div
        ref={containerRef}
        data-testid="magnifier-main-stage"
        className="viewfinder-surface relative w-full h-full overflow-hidden rounded-lg flex flex-col p-3 gap-2 select-none"
      >
        <div className="flex items-center justify-between gap-2 shrink-0">
          <div className={`${pillClass} px-3 py-1 rounded-full flex items-center gap-2 text-xs font-sans`}>
            <Activity className="w-3.5 h-3.5 text-[var(--accent-telemetry)]" />
            <span>
              Motion Magnification ·{" "}
              <span className="font-mono tabular-nums">
                {magnifyOverride.gain.toFixed(0)}× @ {magnifyOverride.target_freq_hz.toFixed(2)} Hz
                {magnifyOverride.harmonic_order > 0 ? ` (${magnifyOverride.harmonic_order}X)` : ""}
              </span>
            </span>
          </div>
          <div className="flex items-center gap-2">
            <div className="segmented-track relative grid grid-cols-2 p-0.5 rounded-full text-xs">
              <button
                type="button"
                data-testid="btn-magnify-wipe"
                onClick={() => setMagnifyCompareMode("wipe")}
                className={`px-2.5 py-0.5 rounded-full font-medium cursor-pointer transition-colors ${
                  magnifyCompareMode === "wipe"
                    ? "segmented-pill-active font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Wipe Compare
              </button>
              <button
                type="button"
                data-testid="btn-magnify-side"
                onClick={() => setMagnifyCompareMode("side_by_side")}
                className={`px-2.5 py-0.5 rounded-full font-medium cursor-pointer transition-colors ${
                  magnifyCompareMode === "side_by_side"
                    ? "segmented-pill-active font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Side-by-Side
              </button>
            </div>
            {onExitMagnifyOverride && (
              <button
                type="button"
                data-testid="btn-exit-magnify-stage"
                onClick={onExitMagnifyOverride}
                className={`${pillClass} px-3 py-1 rounded-full text-xs font-medium flex items-center gap-1.5 cursor-pointer hover:opacity-90`}
              >
                <ArrowLeft className="w-3.5 h-3.5" />
                <span>Back to Viewfinder</span>
              </button>
            )}
          </div>
        </div>

        {magnifyCompareMode === "wipe" ? (
          <div className="flex-1 min-h-0 flex flex-col gap-2">
            <div
              data-testid="magnifier-wipe-stage"
              className="relative flex-1 min-h-0 rounded-lg overflow-hidden border border-[var(--border-strong)] bg-black flex items-center justify-center"
            >
              {/* Base layer: Original footage (left of wipe divider) */}
              {videoStreamUrl ? (
                <video
                  src={videoStreamUrl}
                  autoPlay
                  loop
                  muted
                  playsInline
                  className="absolute inset-0 w-full h-full object-contain"
                />
              ) : imgSrc ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={imgSrc}
                  alt="Original reference footage frame"
                  className="absolute inset-0 w-full h-full object-contain"
                />
              ) : null}

              {/* Top layer: Band-pass magnified clip revealed right of wipePct */}
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={magnifyOverride.media_data_url}
                alt="Expanded motion magnified clip"
                style={{ clipPath: `inset(0 0 0 ${wipePct}%)` }}
                className="absolute inset-0 w-full h-full object-contain"
              />

              {/* Wipe divider hairline & pill labels */}
              <div
                aria-hidden="true"
                style={{ left: `${wipePct}%` }}
                className="pointer-events-none absolute inset-y-0 w-0.5 bg-[var(--accent-telemetry)] shadow-[0_0_12px_rgba(45,212,191,0.75)]"
              >
                <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-10 rounded-full bg-[var(--bg-surface-solid)] border border-[var(--accent-telemetry)] flex items-center justify-center shadow-md">
                  <span className="text-[10px] font-mono text-[var(--accent-telemetry)] select-none">
                    ⇄
                  </span>
                </div>
              </div>
              <span className="pointer-events-none absolute top-2.5 left-3 px-2 py-0.5 rounded bg-black/70 border border-white/15 text-[11px] font-mono text-zinc-200">
                Raw Footage
              </span>
              <span className="pointer-events-none absolute top-2.5 right-3 px-2 py-0.5 rounded bg-black/70 border border-[var(--accent-telemetry)]/50 text-[11px] font-mono text-[var(--accent-telemetry)]">
                Magnified {magnifyOverride.gain.toFixed(0)}× · {magnifyOverride.target_freq_hz.toFixed(1)} Hz
              </span>

              {/* Accessible full-surface range input for smooth drag/keyboard wipe */}
              <input
                type="range"
                aria-label="Compare raw footage against magnified vibration"
                min={0}
                max={100}
                value={wipePct}
                onChange={(e) => setWipePct(Number(e.target.value))}
                className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize z-20"
              />
            </div>
            <div className="shrink-0 flex items-center justify-between text-xs text-[var(--text-secondary)] px-1">
              <span>Drag across frame to compare raw camera footage against amplified micro-motion</span>
              <span className="font-mono tabular-nums text-[var(--text-muted)]">Split {wipePct}%</span>
            </div>
          </div>
        ) : (
        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="surface-card rounded-lg overflow-hidden flex flex-col border border-[var(--border-hairline)]">
            <div className="px-3 py-1.5 border-b border-[var(--border-hairline)] text-xs font-mono text-[var(--text-secondary)]">
              Original Optical Footage
            </div>
            <div className="flex-1 min-h-0 flex items-center justify-center bg-black/25 p-2">
              {videoStreamUrl ? (
                <video
                  src={videoStreamUrl}
                  autoPlay
                  loop
                  muted
                  playsInline
                  controls
                  className="max-w-full max-h-full object-contain rounded"
                />
              ) : imgSrc ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={imgSrc}
                  alt="Original reference footage frame"
                  className="max-w-full max-h-full object-contain rounded"
                />
              ) : null}
            </div>
          </div>

          <div className="surface-card rounded-lg overflow-hidden flex flex-col border border-[var(--border-strong)]">
            <div className="px-3 py-1.5 border-b border-[var(--border-hairline)] text-xs font-mono text-[var(--accent-telemetry)]">
              Band-Pass Magnified ({magnifyOverride.target_freq_hz.toFixed(2)} Hz · {magnifyOverride.gain.toFixed(0)}×)
            </div>
            <div className="flex-1 min-h-0 flex items-center justify-center bg-black/25 p-2">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={magnifyOverride.media_data_url}
                alt="Expanded motion magnified clip"
                className="max-w-full max-h-full object-contain rounded"
              />
            </div>
          </div>
        </div>
        )}
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      data-testid="vibefield-viewfinder"
      className="viewfinder-surface relative w-full h-full overflow-hidden flex flex-col select-none"
    >
      {videoStreamUrl && (
        <video
          ref={videoRef}
          src={videoStreamUrl}
          muted
          loop
          playsInline
          preload="auto"
          crossOrigin="anonymous"
          onLoadedMetadata={() => {
            const vid = videoRef.current;
            if (vid) {
              vid.playbackRate = playbackSpeed;
              if (isPlaybackMode && isPlaying && vid.paused) {
                vid.play().catch(() => {});
              }
            }
            drawViewfinderFrame(animPhaseRef.current);
          }}
          onLoadedData={(e) => {
            const vid = e.currentTarget;
            vid.playbackRate = playbackSpeed;
            if (isPlaybackMode && isPlaying && vid.paused) {
              vid.play().catch(() => {});
            }
          }}
          onCanPlay={(e) => {
            const vid = e.currentTarget;
            vid.playbackRate = playbackSpeed;
            if (isPlaybackMode && isPlaying && vid.paused) {
              vid.play().catch(() => {});
            }
          }}
          className="pointer-events-none absolute -left-[9999px] top-0 w-px h-px opacity-0"
        />
      )}

      {/* Optional AutoMesh Confirmation Callout Strip (docked above video — never occludes sensors) */}
      {autoMeshProposal && (
        <div
          data-testid="automesh-confirm-banner"
          className="shrink-0 border-b border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] px-3 py-1.5 text-xs flex flex-wrap items-center justify-between gap-2"
        >
          <div className="flex flex-col gap-0.5 min-w-0">
            <span className="font-sans text-xs text-[var(--text-primary)]">
              Proposed mesh:{" "}
              <span className="font-mono tabular-nums font-medium">
                {pluralize(autoMeshProposal.targets.length, "target")} · {pluralize(autoMeshProposal.anchors.length, "anchor")}
              </span>{" "}
              <span className="text-[var(--text-secondary)]">
                ({autoMeshProposal.rejected_count} flat regions filtered)
              </span>
            </span>
            {autoMeshProposal.anchors.length === 0 && (
              <span
                data-testid="automesh-zero-anchors-note"
                className="font-sans text-[11px] text-[var(--accent-warn)]"
              >
                No stationary anchors found (bench vibrating) — camera shake cannot be cancelled.
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {onAcceptAutoMesh && (
              <button
                type="button"
                data-testid="btn-confirm-automesh-anchors"
                onClick={onAcceptAutoMesh}
                className="flex items-center gap-1 px-2.5 py-1 rounded-md bg-[var(--accent-valid)] text-slate-950 font-semibold text-xs cursor-pointer hover:opacity-90"
              >
                <Check className="w-3.5 h-3.5" />
                {autoMeshProposal.anchors.length === 0 ? "Apply Mesh" : "Confirm Anchors & Commit"}
              </button>
            )}
            {onDiscardAutoMesh && (
              <button
                type="button"
                data-testid="btn-discard-automesh"
                onClick={onDiscardAutoMesh}
                className="p-1 rounded hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                title="Discard AutoMesh proposal"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Aspect-Matched Optical Hero Canvas mounted in Recessed Bench Well */}
      <div
        ref={stageViewportRef}
        className="optical-bench-well relative flex-1 min-h-0 flex items-center justify-center overflow-hidden p-1.5"
      >
        <div
          ref={canvasWrapRef}
          style={{ width: `${fittedMediaBox.w}px`, height: `${fittedMediaBox.h}px` }}
          className="optical-media-frame relative shrink-0 overflow-hidden bg-black"
        >
          <canvas
            ref={canvasRef}
            data-testid="vibefield-stage-canvas"
            className={`w-full h-full block touch-none ${
              placeMode
                ? "cursor-crosshair"
                : hoveredSensor && isPlaybackMode && onMoveSensor && !autoMeshProposal
                  ? "cursor-grab"
                  : "cursor-crosshair"
            }`}
            onPointerDown={(e) => {
              if (placeMode || !isPlaybackMode || !onMoveSensor || autoMeshProposal) return;
              const hit = hitTestSensor(e.clientX, e.clientY);
              if (!hit?.sensor) return;
              const [, , bw, bh] = hit.sensor.bbox_xywh;
              dragSensorRef.current = {
                sensorId: hit.sensor.sensor_id,
                bw,
                bh,
                startClientX: e.clientX,
                startClientY: e.clientY,
                moved: false,
              };
              try {
                canvasRef.current?.setPointerCapture(e.pointerId);
              } catch {
                // Ignore synthetic capture error
              }
            }}
            onPointerMove={(e) => {
              const drag = dragSensorRef.current;
              if (drag && onMoveSensor) {
                const dist = Math.hypot(
                  e.clientX - drag.startClientX,
                  e.clientY - drag.startClientY,
                );
                if (dist >= 4) drag.moved = true;
                if (drag.moved) {
                  const hit = hitTestSensor(e.clientX, e.clientY);
                  if (hit) {
                    const nx = Math.max(
                      0,
                      Math.min(nativeWidth - drag.bw, Math.round(hit.frameX - drag.bw / 2)),
                    );
                    const ny = Math.max(
                      0,
                      Math.min(nativeHeight - drag.bh, Math.round(hit.frameY - drag.bh / 2)),
                    );
                    onMoveSensor(drag.sensorId, [nx, ny, drag.bw, drag.bh]);
                  }
                }
                return;
              }
              const hit = hitTestSensor(e.clientX, e.clientY);
              if (hit?.sensor) {
                setHoveredSensor({
                  id: hit.sensor.sensor_id,
                  x: hit.canvasX,
                  y: hit.canvasY,
                });
              } else {
                setHoveredSensor(null);
              }
            }}
            onPointerUp={(e) => {
              const drag = dragSensorRef.current;
              if (drag) {
                if (drag.moved) suppressNextClickRef.current = true;
                dragSensorRef.current = null;
                try {
                  canvasRef.current?.releasePointerCapture(e.pointerId);
                } catch {
                  // Ignore
                }
              }
            }}
            onPointerCancel={() => {
              dragSensorRef.current = null;
            }}
            onMouseLeave={() => setHoveredSensor(null)}
            onClick={(e) => {
              if (suppressNextClickRef.current) {
                suppressNextClickRef.current = false;
                return;
              }
              if (isPlaybackMode && isPlaying && videoRef.current?.paused) {
                videoRef.current.play().catch(() => {});
              }
              const hit = hitTestSensor(e.clientX, e.clientY);
              if (!hit) return;
              if (placeMode && onCanvasClickAdd) {
                if (
                  hit.frameX >= 0 &&
                  hit.frameX <= nativeWidth &&
                  hit.frameY >= 0 &&
                  hit.frameY <= nativeHeight
                ) {
                  onCanvasClickAdd(Math.round(hit.frameX), Math.round(hit.frameY));
                }
                return;
              }
              if (hit.sensor) {
                onSelectSensor?.(hit.sensor.sensor_id);
              } else if (
                onCanvasClickAdd &&
                hit.frameX >= 0 &&
                hit.frameX <= nativeWidth &&
                hit.frameY >= 0 &&
                hit.frameY <= nativeHeight
              ) {
                onCanvasClickAdd(Math.round(hit.frameX), Math.round(hit.frameY));
              }
            }}
          />

          {placeMode && (
            <div
              data-testid="vibefield-place-mode-pill"
              className={`pointer-events-none absolute top-2.5 left-1/2 -translate-x-1/2 ${pillClass} px-3 py-1 rounded-full border text-xs font-sans font-medium flex items-center gap-1.5 z-20 ${
                placeMode === "STATIC_ANCHOR"
                  ? "border-amber-400/60 text-amber-300"
                  : "border-cyan-400/60 text-cyan-300"
              }`}
            >
              <span>
                Click video to place {placeMode === "STATIC_ANCHOR" ? "Static Anchor (A)" : "Target Sensor (T)"} · Esc to cancel
              </span>
            </div>
          )}

          {/* Empty prompt overlay if no frame loaded */}
          {!imgSrc && (
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center px-6">
              <div className={`${pillClass} px-4 py-2.5 rounded-xl text-xs`}>
                {emptyPrompt}
              </div>
            </div>
          )}

          {/* Gate-Blocked Alert Overlay only if measurement is gated */}
          {isBlockedGate && (
            <div
              data-testid="vibefield-gate-blocked-notice"
              className={`pointer-events-none absolute top-2.5 left-2.5 ${pillClass} px-2.5 py-1 rounded-md border-red-400/45 text-red-400 text-xs font-sans font-medium flex items-center gap-1.5`}
            >
              <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
              <span>Field Masked ({validity?.validity_state || "GATED"})</span>
            </div>
          )}

          {/* Hover Tooltip */}
          {hoveredSensor && hoveredSpec && (
            <div
              className={`pointer-events-none absolute ${pillClass} px-2.5 py-1.5 rounded-lg text-xs z-20 min-w-[165px]`}
              style={{
                left: `${Math.min(stageSize.w - 185, Math.max(8, hoveredSensor.x + 12))}px`,
                top: `${Math.min(stageSize.h - 140, Math.max(8, hoveredSensor.y + 12))}px`,
              }}
            >
              <div className="font-sans font-semibold">
                Sensor {shortSensorCode(hoveredSpec.sensor_id)} · {hoveredSpec.label}
              </div>
              <div className="text-[var(--text-secondary)]">
                Role: {hoveredSpec.role === "TARGET" ? "Target" : "Anchor"} · {humanizeDofMode(hoveredEntry?.spec.dof_mode || hoveredSpec.dof_mode)}
              </div>
              {hoveredTex && (
                <div className="font-mono text-[11px] text-[var(--accent-telemetry)]">
                  {hoveredTex.classification} · λ₂={hoveredTex.lambda_2.toFixed(1)}
                </div>
              )}
              {hoveredEntry && (
                <div className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)]">
                  Valid {(hoveredEntry.valid_frame_fraction * 100).toFixed(0)}% · ZNCC{" "}
                  {(hoveredEntry.mean_valid_zncc ?? 0).toFixed(3)}
                </div>
              )}
              {!isPlaybackMode && ods && hoveredSpec.role === "TARGET" && (() => {
                const idx = ods.sensor_ids.indexOf(hoveredSpec.sensor_id);
                const coh = idx >= 0 ? ods.coherences[idx] : null;
                const maskExcluded = idx >= 0 && !ods.valid_mask[idx];
                const hullExcluded =
                  vibefield?.valid_sensor_ids != null &&
                  !vibefield.valid_sensor_ids.includes(hoveredSpec.sensor_id);
                if (!maskExcluded && !hullExcluded) return null;
                return (
                  <div className="font-sans text-[10.5px] text-amber-400 mt-0.5">
                    Excluded from ODS hull{coh != null ? ` (coherence ${coh.toFixed(2)} < 0.70)` : ""}
                  </div>
                );
              })()}
            </div>
          )}

        </div>

        {/* Vertical Optical-Bench Colorbar Rail (for 1:1 square clips with generous side bench margin — strictly OUTSIDE video frame) */}
        {useVerticalBenchColorbar && colorbarStats && (
          <div
            data-testid="vibefield-colorbar"
            className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 flex flex-col items-end gap-1.5 text-[11.5px] font-mono tabular-nums text-[var(--text-primary)]"
          >
            <span className="font-sans text-[10.5px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
              {colorbarStats.footerLabel}
            </span>
            <span className="font-semibold text-[var(--text-primary)] whitespace-nowrap">
              {formatPhysicalMag(
                colorbarStats.peakVal,
                effectiveUnit,
                colorbarStats.isDiverging ? "+" : "",
              )}
            </span>
            <div className="flex items-center gap-1.5">
              {colorbarStats.isDiverging && (
                <span className="text-[11px] font-medium text-[var(--text-secondary)]">0</span>
              )}
              <div
                className="w-2.5 h-32 rounded-sm border border-current/25 shadow-xs"
                style={{
                  background:
                    overlayMode === "amplitude"
                      ? "linear-gradient(to top, rgba(15, 23, 42, 0.16), #0891B2, #22D3EE, #E0F2FE)"
                      : "linear-gradient(to top, #1D4ED8, #38BDF8, rgba(248,250,252,0.18), #FB923C, #DC2626)",
                }}
              />
            </div>
            <span className="font-semibold text-[var(--text-primary)] whitespace-nowrap">
              {colorbarStats.isDiverging
                ? formatPhysicalMag(colorbarStats.peakVal, effectiveUnit, "-")
                : `0 ${effectiveUnit}`}
            </span>
            <div className="mt-2 pt-2 border-t border-[var(--border-hairline)] flex flex-col items-end gap-0.5 text-[11.5px] font-medium text-[var(--text-primary)]">
              <div
                className="h-1.5 border-x border-b border-current"
                style={{ width: `${Math.min(54, scaleBar.widthPx)}px` }}
              />
              <span className="whitespace-nowrap">{scaleBar.label}</span>
            </div>
          </div>
        )}
      </div>

      {/* Slim Single-Line Borderless Telemetry Strip (zero pill clutter) */}
      <div className="shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] px-2.5 py-0.5 flex items-center justify-between gap-1.5 text-[11.5px] min-h-[24px] overflow-hidden">
        <div className="flex items-center gap-1.5 min-w-0 overflow-hidden whitespace-nowrap">
          {isPlaybackMode ? (
            <span
              data-testid="badge-video-playback"
              className="inline-flex items-center gap-1 font-sans font-semibold text-[var(--text-primary)] shrink-0"
            >
              <Film className="w-3 h-3 text-[var(--accent-telemetry)] shrink-0" />
              <span>Playback</span>
            </span>
          ) : (
            <span
              data-testid="badge-modal-reconstruction"
              className="inline-flex items-center gap-1 font-sans font-semibold text-[var(--accent-telemetry)] shrink-0"
            >
              <Activity className="w-3 h-3 shrink-0" />
              <span>Mode ODS</span>
            </span>
          )}

          <InfoTip
            title="Mode Shape (ODS)"
            body="Operating Deflection Shape freezes or animates how tracked points move relative to each other at a selected frequency. Visual exaggeration (5×–50×) aids inspection without altering measured amplitudes."
          />

          <span className="text-[var(--text-muted)]">·</span>
          <span
            data-testid={isPlaybackMode && playbackSubpixelHint ? "badge-subpixel-hint" : undefined}
            className={`text-[var(--text-secondary)] ${
              isPlaybackMode ? "truncate" : "shrink-0 font-mono tabular-nums"
            }`}
          >
            {isPlaybackMode
              ? playbackSubpixelHint
                ? "~0.03 mm (sub-pixel) · Use Mode ODS / Magnifier"
                : `${playbackSpeed}× Slow-Mo · ${pluralize(activeTargets.length, "sensor")}`
              : `${ods ? `${ods.frequency_hz.toFixed(2)} Hz` : "Selected mode"}`}
          </span>

          {!isPlaybackMode && vibefield && vibefield.status === "OK" && (() => {
            const targetSensors = sensors.filter((s) => s.role === "TARGET");
            const validIds = vibefield.valid_sensor_ids || [];
            const excludedSensors =
              validIds.length > 0
                ? targetSensors
                    .filter((s) => !validIds.includes(s.sensor_id))
                    .map((s) => shortSensorCode(s.sensor_id))
                : [];
            const partialHull = excludedSensors.length > 0 && targetSensors.length > 0;
            return (
              <>
                <span className="text-[var(--text-muted)] hidden sm:inline">·</span>
                <span
                  data-testid="vibefield-integrity-badge"
                  title={
                    partialHull
                      ? `Low-coherence nodal sensors excluded from ODS hull: ${excludedSensors.join(", ")}`
                      : "Mode ODS bounded strictly inside active target sensor hull"
                  }
                  className="hidden sm:inline-flex items-center gap-1 text-[var(--text-secondary)] whitespace-nowrap shrink-0"
                >
                  <span>
                    {partialHull
                      ? `${validIds.length}/${targetSensors.length} coherent in hull`
                      : "Convex Hull Only"}
                  </span>
                  {vibefield.lono_rel_error != null && (
                    <>
                      <span className="text-[var(--text-muted)]">·</span>
                      <span>Hull Fit</span>
                      <InfoTip
                        title="Convex-Hull Interpolation Fit"
                        body={`Mode ODS is strictly bounded inside the measured sensor hull (no extrapolation). Leave-one-node-out cross-validation relative error is ±${(vibefield.lono_rel_error * 100).toFixed(1)}% across the sparse mesh; measured sensor node values themselves are exact.`}
                      />
                    </>
                  )}
                </span>
              </>
            );
          })()}

          {!isPlaybackMode && isCollinear1D && !(!useVerticalBenchColorbar && colorbarStats && viewportSize.w < 640) && (() => {
            const targetSensors = sensors.filter((s) => s.role === "TARGET");
            const validIds = vibefield?.valid_sensor_ids ?? [];
            const excludedSensors =
              validIds.length > 0
                ? targetSensors
                    .filter((s) => !validIds.includes(s.sensor_id))
                    .map((s) => shortSensorCode(s.sensor_id))
                : [];
            const partialSpine = excludedSensors.length > 0 && targetSensors.length > 0;
            return (
              <>
                <span className="text-[var(--text-muted)] hidden sm:inline shrink-0">·</span>
                <span
                  data-testid="vibefield-collinear-notice"
                  title={
                    partialSpine
                      ? `1D Shaft Spine — low-coherence nodal sensors excluded: ${excludedSensors.join(", ")}`
                      : "1D Shaft Spine — collinear sensor support"
                  }
                  className="hidden sm:inline text-[var(--text-secondary)] truncate min-w-0"
                >
                  {partialSpine
                    ? `1D Spine · ${validIds.length}/${targetSensors.length} coherent`
                    : "1D Spine"}
                </span>
              </>
            );
          })()}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {/* Compact Inline Colorbar when side bench margin is narrow (e.g. 16:10 Rotor / Run-up) */}
          {!useVerticalBenchColorbar && colorbarStats && (
            <div
              data-testid="vibefield-colorbar"
              className="inline-flex items-center gap-1.5 text-[11.5px] font-mono font-semibold tabular-nums text-[var(--text-primary)] shrink-0"
            >
              <span className="whitespace-nowrap">
                {colorbarStats.isDiverging
                  ? formatPhysicalMag(colorbarStats.peakVal, effectiveUnit, "-")
                  : `0 ${effectiveUnit}`}
              </span>
              <div
                className="w-10 h-2 rounded-sm border border-current/20 shrink-0"
                style={{
                  background:
                    overlayMode === "amplitude"
                      ? "linear-gradient(to right, rgba(15, 23, 42, 0.14), #0891B2, #22D3EE, #E0F2FE)"
                      : "linear-gradient(to right, #1D4ED8, #38BDF8, rgba(248,250,252,0.18), #FB923C, #DC2626)",
                }}
              />
              <span className="whitespace-nowrap">
                {formatPhysicalMag(
                  colorbarStats.peakVal,
                  effectiveUnit,
                  colorbarStats.isDiverging ? "+" : "",
                )}
              </span>
            </div>
          )}

          {activeTargets.length > 0 && !(!useVerticalBenchColorbar && colorbarStats && viewportSize.w < 640) && (
            <div className="hidden sm:flex items-center gap-1 text-[11.5px] text-[var(--text-secondary)]">
              <span className="flex items-center gap-0.5">
                {activeTargets.slice(0, 4).map((t, idx) => (
                  <span
                    key={t.sensor_id}
                    className="w-1.5 h-1.5 rounded-full"
                    style={{ backgroundColor: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length] }}
                    title={`Sensor ${shortSensorCode(t.sensor_id)}`}
                  />
                ))}
              </span>
              <span className="font-sans whitespace-nowrap">{trackingRangeLabel}</span>
            </div>
          )}

          {!useVerticalBenchColorbar && (
            <div className="hidden md:flex items-center gap-1.5 text-[11.5px] font-mono tabular-nums text-[var(--text-secondary)]">
              <div
                className="h-1.5 border-x border-b border-current"
                style={{ width: `${Math.min(52, scaleBar.widthPx)}px` }}
              />
              <span className="whitespace-nowrap">{scaleBar.label}</span>
            </div>
          )}
        </div>
      </div>

      {/* Unified Single-Row 40px Stage Control Bar (zero 2-line wrap in Inspect at 1280x800; wraps cleanly in narrow Run-up pane) */}
      {showTransport && (
        <div
          data-testid="vibefield-transport-pill"
          className={`shrink-0 border-t border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] flex items-center justify-between text-xs ${
            viewportSize.w < 560
              ? "px-2 py-1 flex-wrap gap-1.5"
              : viewportSize.w < 640
                ? "h-10 px-1.5 flex-nowrap gap-1"
                : "h-10 px-2.5 flex-nowrap gap-1.5"
          }`}
        >
          {/* Group 1: Animated Sliding View Mode + ODS Sub-Modes */}
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="segmented-track relative grid grid-cols-2 p-0.5 rounded-md">
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-[5px] segmented-pill-active transition-transform duration-200 ease-out"
                style={{ transform: `translateX(${isOdsMode ? 100 : 0}%)` }}
              />
              <button
                type="button"
                data-testid="btn-overlay-playback"
                onClick={() => onOverlayModeChange("playback")}
                className={`relative z-10 px-1.5 min-[1360px]:px-2 py-1 rounded-[5px] text-[12px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                  isPlaybackMode
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Playback
              </button>
              <button
                type="button"
                data-testid="btn-overlay-ods"
                onClick={() => onOverlayModeChange(lastOdsSubMode)}
                className={`relative z-10 px-1.5 min-[1360px]:px-2 py-1 rounded-[5px] text-[12px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                  isOdsMode
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Mode ODS
              </button>
            </div>

            {isOdsMode && (() => {
              const hideDisabledDelta = viewportSize.w < 640 && !hasDeltaBaseline;
              const subModes = hideDisabledDelta
                ? ([
                    ["amplitude", "Peak Map"],
                    ["phase", "Signed Cycle"],
                  ] as const)
                : ([
                    ["amplitude", "Peak Map"],
                    ["phase", "Signed Cycle"],
                    ["delta", "Δ Base"],
                  ] as const);
              const subIdx = Math.max(0, subModes.findIndex(([id]) => id === overlayMode));
              return (
                <div
                  className={`relative grid rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 ${
                    hideDisabledDelta ? "grid-cols-2" : "grid-cols-3"
                  }`}
                >
                  <span
                    aria-hidden="true"
                    className={`pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 rounded-[4px] bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] shadow-2xs transition-transform duration-200 ease-out ${
                      hideDisabledDelta ? "w-[calc((100%-4px)/2)]" : "w-[calc((100%-4px)/3)]"
                    }`}
                    style={{ transform: `translateX(${subIdx * 100}%)` }}
                  />
                  {subModes.map(([modeId, modeLabel]) => {
                    const deltaDisabled = modeId === "delta" && !hasDeltaBaseline;
                    return (
                      <button
                        key={modeId}
                        type="button"
                        data-testid={`btn-overlay-${modeId}`}
                        disabled={deltaDisabled}
                        title={
                          deltaDisabled
                            ? "Save a Baseline first to view Δ Baseline"
                            : undefined
                        }
                        onClick={() => {
                          if (!deltaDisabled) {
                            setLastOdsSubMode(modeId);
                            onOverlayModeChange(modeId);
                          }
                        }}
                        className={`relative z-10 px-1 min-[1360px]:px-1.5 py-0.5 rounded-[4px] text-[11.5px] font-medium whitespace-nowrap transition-colors ${
                          deltaDisabled
                            ? "opacity-40 cursor-not-allowed text-[var(--text-muted)]"
                            : overlayMode === modeId
                              ? "text-[var(--accent-telemetry)] font-semibold cursor-pointer"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                        }`}
                      >
                        {modeLabel}
                      </button>
                    );
                  })}
                </div>
              );
            })()}
          </div>

          {/* Group 2: Playback / Cycle Transport */}
          <div className="flex items-center gap-1.5 min-w-0">
            {(isPlaybackMode || overlayMode === "phase") && (
              <button
                type="button"
                data-testid="btn-transport-play"
                onClick={() => {
                  if (isPlaying && !isPlaybackMode) {
                    onPhaseDegChange(Math.round(animPhaseRef.current));
                  }
                  onTogglePlaying();
                }}
                className="w-7 h-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-primary)] flex items-center justify-center cursor-pointer shrink-0 transition-colors"
                title={
                  isPlaybackMode
                    ? isPlaying
                      ? "Pause video playback"
                      : "Play real tracked footage"
                    : isPlaying
                      ? "Pause deflection cycle"
                      : "Play calm 0.5 Hz mode-shape cycle"
                }
              >
                {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              </button>
            )}

            {isPlaybackMode ? (
              <div className="flex items-center gap-1.5 shrink-0">
                <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
                  {([0.25, 0.5, 1] as const).map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      data-testid={`btn-speed-${spd}`}
                      onClick={() => setPlaybackSpeed(spd)}
                      className={`px-1.5 py-0.5 rounded-[4px] font-mono text-[11px] tabular-nums cursor-pointer transition-colors ${
                        playbackSpeed === spd
                          ? "bg-[var(--bg-surface-solid)] text-[var(--accent-telemetry)] font-semibold shadow-2xs"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {spd}×
                    </button>
                  ))}
                </div>

                <input
                  ref={timeRangeRef}
                  type="range"
                  aria-label="Playback timeline frame"
                  data-testid="slider-playback-time"
                  min={0}
                  max={Math.max(1, totalTrackedFrames - 1)}
                  step={1}
                  defaultValue={0}
                  onChange={(e) => {
                    const fIdx = Math.max(
                      0,
                      Math.min(totalTrackedFrames - 1, Math.round(Number(e.target.value))),
                    );
                    const frac = fIdx / Math.max(1, totalTrackedFrames - 1);
                    playbackProgressRef.current = frac;
                    playbackFrameRef.current = fIdx;
                    lastEmittedFrameRef.current = fIdx;
                    const vid = videoRef.current;
                    if (vid && Number.isFinite(vid.duration) && vid.duration > 0) {
                      try {
                        vid.currentTime = frac * vid.duration;
                      } catch {
                        // Ignore scrub error before metadata
                      }
                    }
                    if (timeTextRef.current) {
                      timeTextRef.current.textContent = `${(fIdx / effectiveFps).toFixed(2)}s / ${totalDurationS.toFixed(2)}s`;
                    }
                    onPlaybackFrameChangeRef.current?.(fIdx, frac);
                    drawViewfinderFrame(animPhaseRef.current);
                  }}
                  className={viewportSize.w < 700 ? "w-14 cursor-pointer" : "w-24 cursor-pointer"}
                />
                <span
                  ref={timeTextRef}
                  className="font-mono text-[11px] whitespace-nowrap tabular-nums text-[var(--text-secondary)]"
                >
                  0.00s / {totalDurationS.toFixed(2)}s
                </span>
              </div>
            ) : overlayMode === "phase" ? (
              <div className="flex items-center gap-1 min-w-0 shrink-0">
                <input
                  ref={phaseRangeRef}
                  type="range"
                  aria-label="Harmonic phase degrees"
                  min={0}
                  max={360}
                  step={1}
                  value={Math.round(phaseDeg)}
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    animPhaseRef.current = v;
                    if (phaseTextRef.current) phaseTextRef.current.textContent = `${Math.round(v)}°`;
                    onPhaseFrameRef.current?.(v);
                    onPhaseDegChange(v);
                  }}
                  className={
                    viewportSize.w < 640
                      ? "w-11 min-w-0 cursor-pointer"
                      : viewportSize.w < 740
                        ? "w-14 min-w-0 cursor-pointer"
                        : "w-20 min-w-0 cursor-pointer"
                  }
                  style={viewportSize.w < 640 ? { width: 44, minWidth: 0 } : undefined}
                />
                <span
                  ref={phaseTextRef}
                  className={`font-mono text-[11px] text-right tabular-nums shrink-0 text-[var(--text-secondary)] ${
                    viewportSize.w < 640 ? "w-6" : "w-7"
                  }`}
                >
                  {Math.round(phaseDeg)}°
                </span>
              </div>
            ) : null}
          </div>

          {/* Group 3: Compact Visual Scale Stepper & Wireframe Mesh (Mode ODS only) */}
          {isOdsMode && (
            <div className="flex items-center gap-1 shrink-0">
              <div
                className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] divide-x divide-[var(--border-hairline)] overflow-hidden"
                title="Visual exaggeration of structural deflection — does not alter measured numbers or heatmap colors"
              >
                <button
                  type="button"
                  data-testid="btn-scale-down"
                  aria-label="Decrease visual motion scale"
                  disabled={currentScaleIdx <= 0}
                  onClick={() => onMagGainChange(SCALE_STEPS[Math.max(0, currentScaleIdx - 1)])}
                  className={`h-7 text-xs font-mono font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-35 cursor-pointer transition-colors ${
                    viewportSize.w < 640 ? "px-1" : "px-1.5"
                  }`}
                >
                  −
                </button>
                <select
                  aria-label="Motion Scale exaggeration"
                  value={magGain}
                  onChange={(e) => onMagGainChange(Number(e.target.value))}
                  className={`select-compact h-7 bg-transparent hover:bg-[var(--bg-subtle-hover)] font-mono text-[11.5px] font-semibold text-[var(--text-primary)] cursor-pointer transition-colors ${
                    viewportSize.w < 640 ? "pl-1" : "pl-1.5"
                  }`}
                >
                  {SCALE_STEPS.map((g) => (
                    <option key={g} value={g} className="bg-[var(--bg-surface-solid)] text-[var(--text-primary)]">
                      {g}×
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  data-testid="btn-scale-up"
                  aria-label="Increase visual motion scale"
                  disabled={currentScaleIdx >= SCALE_STEPS.length - 1}
                  onClick={() =>
                    onMagGainChange(SCALE_STEPS[Math.min(SCALE_STEPS.length - 1, currentScaleIdx + 1)])
                  }
                  className={`h-7 text-xs font-mono font-semibold text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-35 cursor-pointer transition-colors ${
                    viewportSize.w < 640 ? "px-1" : "px-1.5"
                  }`}
                >
                  +
                </button>
              </div>

              <button
                type="button"
                data-testid="btn-toggle-wireframe-mesh"
                onClick={() => setShowMesh((m) => !m)}
                title="Toggle deformed wireframe lattice"
                className={`h-7 px-2 rounded-md border text-[11.5px] font-medium cursor-pointer transition-colors shrink-0 ${
                  showMesh
                    ? "border-[var(--accent-telemetry)]/45 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Mesh
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
