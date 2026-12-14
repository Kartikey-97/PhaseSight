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
import { ArrowLeft, Check, Film, Pause, Play, ShieldAlert, Sparkles, X } from "lucide-react";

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
  onPhaseFrame?: (deg: number) => void;
  showTransport?: boolean;
  emptyPrompt?: string;
  theme?: "dark" | "light";
  odsUnits?: "mm" | "px" | null;
  playbackSubpixelHint?: string | null;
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
  onPhaseFrame,
  showTransport = true,
  emptyPrompt = "Select a preset or upload optical footage to begin inspection",
  theme = "dark",
  odsUnits = null,
  playbackSubpixelHint = null,
}) => {
  const isLight = theme === "light";
  const pillClass = isLight ? "glass-pill-light" : "glass-pill";
  const containerRef = useRef<HTMLDivElement | null>(null);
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
  const [lastOdsSubMode, setLastOdsSubMode] = useState<"amplitude" | "phase" | "delta">("amplitude");
  const isPlaybackMode = overlayMode === "playback" || overlayMode === "nodes";
  const isOdsMode = overlayMode === "amplitude" || overlayMode === "phase" || overlayMode === "delta";
  const [hoveredSensor, setHoveredSensor] = useState<{
    id: string;
    x: number;
    y: number;
  } | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 800, h: 480 });

  const imgSrc = useMemo(() => {
    if (!previewImageBase64) return null;
    return previewImageBase64.startsWith("data:")
      ? previewImageBase64
      : `data:image/png;base64,${previewImageBase64}`;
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
    const el = containerRef.current;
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
  }, []);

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

  // Fit frame geometry inside viewfinder canvas cleanly
  const fitRect = useMemo(() => {
    const padX = 16;
    const padY = 16;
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
                const magNorm = Math.max(0, Math.min(1, (Math.abs(a) / ampDenom) * gainScale));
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
                const inst = (re * cosPhi - im * sinPhi) * gainScale;
                const magNorm = Math.max(0, Math.min(1, Math.abs(inst) / ampDenom));
                const alpha = Math.pow(magNorm, 0.85) * 0.52;
                const signedNorm = Math.max(-1, Math.min(1, inst / ampDenom));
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

      // Outer viewfinder surround adapts between Spatial Obsidian (#0A0B0E) and Light Matte (#F1F5F9)
      ctx.fillStyle = isLight ? "#F1F5F9" : "#0A0B0E";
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

        const sPts = spineNodes.map((n) => ({
          sx: ox + n.x * scale,
          sy: oy + n.y * scale,
          inst: (n.real * cosPhi - n.imag * sinPhi) * gainScale,
          amp: n.amp,
        }));
        const p0 = sPts[0];
        const pN = sPts[sPts.length - 1];
        const spineDx = pN.sx - p0.sx;
        const spineDy = pN.sy - p0.sy;
        const spineLen = Math.max(1, Math.hypot(spineDx, spineDy));
        const nxAxis = -spineDy / spineLen;
        const nyAxis = spineDx / spineLen;

        const maxHalfPx = Math.max(12, Math.min(drawW, drawH) * 0.055);
        const maxCurvePx = Math.max(16, Math.min(drawW, drawH) * 0.075);

        const sampled: Array<{ sx: number; sy: number; inst: number; amp: number }> = [];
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
              inst: a.inst + (b.inst - a.inst) * mu,
              amp: a.amp + (b.amp - a.amp) * mu,
            });
          }
        }

        ctx.save();
        for (let i = 0; i < sampled.length - 1; i++) {
          const a = sampled[i];
          const b = sampled[i + 1];
          const midInst = 0.5 * (a.inst + b.inst);
          const midAmp = 0.5 * (a.amp + b.amp);
          const signedNorm = Math.max(-1, Math.min(1, midInst / denom));
          const magNorm =
            overlayMode === "amplitude"
              ? Math.max(0, Math.min(1, (midAmp * gainScale) / denom))
              : Math.abs(signedNorm);
          const [r, g, bl] =
            overlayMode === "amplitude"
              ? sampleColormapLut(AMPLITUDE_OPTICAL_LUT_256, magNorm)
              : sampleColormapLut(VIK_OPTICAL_GLOW_LUT_256, 0.5 + 0.5 * signedNorm);
          const alpha = 0.14 + Math.pow(magNorm, 0.85) * 0.44;
          const hwA =
            4 +
            Math.min(
              1,
              (overlayMode === "amplitude" ? Math.abs(a.amp) * gainScale : Math.abs(a.inst)) / denom,
            ) *
              maxHalfPx;
          const hwB =
            4 +
            Math.min(
              1,
              (overlayMode === "amplitude" ? Math.abs(b.amp) * gainScale : Math.abs(b.inst)) / denom,
            ) *
              maxHalfPx;

          // Soft feathered outer halo (fast alpha quad, avoids 96x Skia Gaussian blur overhead)
          ctx.beginPath();
          ctx.moveTo(a.sx + nxAxis * (hwA + 3), a.sy + nyAxis * (hwA + 3));
          ctx.lineTo(b.sx + nxAxis * (hwB + 3), b.sy + nyAxis * (hwB + 3));
          ctx.lineTo(b.sx - nxAxis * (hwB + 3), b.sy - nyAxis * (hwB + 3));
          ctx.lineTo(a.sx - nxAxis * (hwA + 3), a.sy - nyAxis * (hwA + 3));
          ctx.closePath();
          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = `rgba(${r}, ${g}, ${bl}, ${(alpha * 0.34).toFixed(3)})`;
          ctx.fill();

          ctx.beginPath();
          ctx.moveTo(a.sx + nxAxis * hwA, a.sy + nyAxis * hwA);
          ctx.lineTo(b.sx + nxAxis * hwB, b.sy + nyAxis * hwB);
          ctx.lineTo(b.sx - nxAxis * hwB, b.sy - nyAxis * hwB);
          ctx.lineTo(a.sx - nxAxis * hwA, a.sy - nyAxis * hwA);
          ctx.closePath();

          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = `rgba(${r}, ${g}, ${bl}, ${alpha.toFixed(3)})`;
          ctx.fill();

          ctx.globalCompositeOperation = "multiply";
          ctx.fillStyle = `rgba(${r}, ${g}, ${bl}, ${(alpha * 0.45).toFixed(3)})`;
          ctx.fill();
        }
        ctx.restore();

        ctx.save();
        ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.42)" : "rgba(255, 255, 255, 0.42)";
        ctx.lineWidth = 1.1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(pN.sx, pN.sy);
        ctx.stroke();
        ctx.restore();

        ctx.save();
        ctx.strokeStyle = isLight ? "#0284C7" : "#F8FAFC";
        ctx.lineWidth = 2.1;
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
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.arc(dx, dy, 4, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        });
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

        // Tracked real trajectory offset (used in Video Playback mode)
        let instDispX = 0;
        let instDispY = 0;
        let instMagRatio = 0;
        if (isPlaybackMode && !isAnchor && !isRejected && playbackTrajectories) {
          const ch = playbackTrajectories.channels[spec.sensor_id];
          if (ch) {
            const dxArr = ch.egoDxPx.length > 0 ? ch.egoDxPx : ch.rawDxPx;
            const dyArr = ch.egoDyPx.length > 0 ? ch.egoDyPx : ch.rawDyPx;
            const rawX = dxArr[Math.min(activeFrameIdx, dxArr.length - 1)] ?? 0;
            const rawY = dyArr[Math.min(activeFrameIdx, dyArr.length - 1)] ?? 0;
            if (Number.isFinite(rawX) && Number.isFinite(rawY)) {
              const mag = Math.hypot(rawX, rawY);
              instMagRatio = Math.max(0, Math.min(1, mag / peakTrajectoryMagPx));
              const maxBoxShift = 36;
              instDispX = Math.max(-maxBoxShift, Math.min(maxBoxShift, rawX * magGain));
              instDispY = Math.max(-maxBoxShift, Math.min(maxBoxShift, rawY * magGain));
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

        // Magnitude-tied subtle playback color (slate -> cyan -> amber)
        const playbackMagnitudeColor =
          instMagRatio > 0.65
            ? "#F59E0B"
            : instMagRatio > 0.28
              ? "#22D3EE"
              : "#94A3B8";

        ctx.save();
        if (isPlaybackMode && !isAnchor && !isRejected && Math.hypot(instDispX, instDispY) > 0.15) {
          ctx.strokeStyle = playbackMagnitudeColor;
          ctx.globalAlpha = 0.45;
          ctx.lineWidth = 1.25;
          ctx.setLineDash([2, 2]);
          ctx.beginPath();
          ctx.moveTo(restCx, restCy);
          ctx.lineTo(cx, cy);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.globalAlpha = 1.0;
        }
        if (isRejected) {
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
                ? "#38BDF8"
                : playbackMagnitudeColor
              : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
          if (isPlaybackMode && instMagRatio > 0.05) {
            ctx.fillStyle =
              instMagRatio > 0.65
                ? "rgba(245, 158, 11, 0.14)"
                : instMagRatio > 0.28
                  ? "rgba(34, 211, 238, 0.12)"
                  : "rgba(148, 163, 184, 0.08)";
            ctx.fillRect(sx, sy, sw, sh);
          }
          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.6;
          ctx.strokeRect(sx, sy, sw, sh);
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
              ? "#38BDF8"
              : isPlaybackMode
                ? playbackMagnitudeColor
                : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
          if (isPlaybackMode && instMagRatio > 0.05) {
            ctx.fillStyle =
              instMagRatio > 0.65
                ? "rgba(245, 158, 11, 0.14)"
                : instMagRatio > 0.28
                  ? "rgba(34, 211, 238, 0.12)"
                  : "rgba(148, 163, 184, 0.08)";
            ctx.fillRect(sx, sy, sw, sh);
          }
          ctx.strokeStyle = color;
          ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.5;
          ctx.strokeRect(sx, sy, sw, sh);

          if (isSpotlight) {
            ctx.beginPath();
            ctx.arc(cx, cy, Math.max(sw, sh) * 0.65, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(239, 68, 68, 0.75)";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([4, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          const cross = 6;
          ctx.beginPath();
          ctx.moveTo(cx - cross, cy);
          ctx.lineTo(cx + cross, cy);
          ctx.moveTo(cx, cy - cross);
          ctx.lineTo(cx, cy + cross);
          ctx.stroke();
        }
        ctx.restore();

        if (!isPlaybackMode && !isAnchor && !isRejected) {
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
            ctx.strokeStyle = instVal >= 0 ? "#EF4444" : "#38BDF8";
            ctx.lineWidth = 2.0;
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(ex, ey);
            ctx.stroke();
            ctx.fillStyle = instVal >= 0 ? "#EF4444" : "#38BDF8";
            ctx.beginPath();
            ctx.arc(ex, ey, 3.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }

        ctx.save();
        ctx.font = "600 10px var(--font-mono), monospace";
        const labelTxt = isAnchor && autoMeshProposal ? `${spec.sensor_id} [CONFIRM]` : spec.sensor_id;
        const tw = ctx.measureText(labelTxt).width;
        const lx = Math.max(ox + 2, Math.min(ox + drawW - tw - 10, sx));
        const ly = Math.max(oy + 2, sy - 16);
        ctx.fillStyle = isRejected
          ? "rgba(71, 85, 105, 0.85)"
          : isSpotlight
            ? "rgba(220, 38, 38, 0.92)"
            : isAnchor
              ? "rgba(180, 83, 9, 0.88)"
              : "rgba(15, 23, 42, 0.85)";
        ctx.fillRect(lx, ly, tw + 8, 14);
        ctx.fillStyle = "#F8FAFC";
        ctx.fillText(labelTxt, lx + 4, ly + 10.5);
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
    if (!seekRequest) return;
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
    drawViewfinderFrame(animPhaseRef.current);
  }, [seekRequest, totalTrackedFrames, effectiveFps, totalDurationS, drawViewfinderFrame]);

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
          if (vid && vid.readyState >= 2 && Number.isFinite(vid.duration) && vid.duration > 0) {
            progress01 = Math.max(0, Math.min(1, vid.currentTime / vid.duration));
          } else {
            const stepFrac = (dt * 30 * playbackSpeed) / Math.max(2, totalTrackedFrames);
            progress01 = (progress01 + stepFrac) % 1.0;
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

  if (magnifyOverride) {
    return (
      <div
        ref={containerRef}
        data-testid="magnifier-main-stage"
        className="viewfinder-surface relative w-full h-full overflow-hidden rounded-lg flex flex-col p-3 gap-2 select-none"
      >
        <div className="flex items-center justify-between gap-2 shrink-0">
          <div className={`${pillClass} px-3 py-1 rounded-full flex items-center gap-2 text-xs font-mono`}>
            <Sparkles className="w-3.5 h-3.5 text-sky-400" />
            <span>
              Main-Stage Motion Magnification · {magnifyOverride.gain.toFixed(0)}× @{" "}
              {magnifyOverride.target_freq_hz.toFixed(2)} Hz
              {magnifyOverride.harmonic_order > 0 ? ` (${magnifyOverride.harmonic_order}X)` : ""}
            </span>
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
      </div>
    );
  }

  return (
    <div
      ref={containerRef}
      data-testid="vibefield-viewfinder"
      className="viewfinder-surface relative w-full h-full overflow-hidden rounded-lg select-none"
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
          onCanPlay={(e) => {
            const vid = e.currentTarget;
            vid.playbackRate = playbackSpeed;
            if (isPlaybackMode && isPlaying && vid.paused) {
              vid.play().catch(() => {});
            }
          }}
          className="hidden"
        />
      )}
      <canvas
        ref={canvasRef}
        className="w-full h-full block cursor-crosshair"
        onMouseMove={(e) => {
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
        onMouseLeave={() => setHoveredSensor(null)}
        onClick={(e) => {
          const hit = hitTestSensor(e.clientX, e.clientY);
          if (!hit) return;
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

      {/* Empty prompt overlay if no frame loaded */}
      {!imgSrc && (
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center px-6">
          <div className={`${pillClass} px-4 py-2.5 rounded-xl text-xs`}>
            {emptyPrompt}
          </div>
        </div>
      )}

      {/* Top-Left Mode Context / Integrity / Scale Bar / AutoMesh Confirmation Bar */}
      <div className="absolute top-2.5 left-2.5 right-2.5 flex flex-wrap items-start justify-between gap-2 pointer-events-none">
        <div className="flex flex-col items-start gap-1.5 pointer-events-auto">
          {isPlaybackMode ? (
            <>
              <div
                data-testid="badge-video-playback"
                className={`${pillClass} px-2.5 py-1 rounded-md text-xs font-mono flex items-center gap-2`}
              >
                <Film className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                <span>Real Video Playback · Tracked ROIs ({playbackSpeed}×)</span>
              </div>
              {playbackSubpixelHint && (
                <div
                  data-testid="badge-subpixel-hint"
                  className={`${pillClass} px-2.5 py-1 rounded-md text-[11px] font-mono opacity-90`}
                >
                  {playbackSubpixelHint}
                </div>
              )}
            </>
          ) : ods ? (
            <div
              data-testid="badge-modal-reconstruction"
              className={`${pillClass} px-2.5 py-1 rounded-md text-xs font-mono flex items-center gap-2 border-sky-400/35`}
            >
              <Sparkles className="w-3.5 h-3.5 text-sky-400 shrink-0" />
              <span>Modal Reconstruction @ {ods.frequency_hz.toFixed(2)} Hz</span>
            </div>
          ) : null}

          {!isPlaybackMode && vibefield && vibefield.status === "OK" && (
            <div
              data-testid="vibefield-integrity-badge"
              className={`${pillClass} px-2.5 py-1 rounded-md text-xs font-mono flex items-center gap-2`}
            >
              <span>Convex Hull Only · No Extrapolation</span>
              {vibefield.lono_rel_error != null && (
                <span className={isLight ? "text-sky-600 font-semibold" : "text-sky-400"}>
                  LONO ±{(vibefield.lono_rel_error * 100).toFixed(1)}%
                </span>
              )}
            </div>
          )}

          {!isPlaybackMode && isCollinear1D && (
            <div
              data-testid="vibefield-collinear-notice"
              className={`${pillClass} px-2.5 py-1 rounded-md text-xs font-mono flex items-center gap-1.5 border-sky-400/35`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${isLight ? "bg-sky-600" : "bg-sky-400"}`} />
              <span>1D Shaft Mode Shape · No 2D Extrapolation</span>
            </div>
          )}

          {isBlockedGate && (
            <div
              data-testid="vibefield-gate-blocked-notice"
              className="px-2.5 py-1 rounded-md bg-rose-500/20 border border-rose-400/40 text-rose-400 text-[11px] font-mono flex items-center gap-1.5"
            >
              <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
              <span>
                Field Masked ({validity?.validity_state || "GATED"})
              </span>
            </div>
          )}

          {/* Non-overlapping Scale Bar parked neatly under top-left badge outside bottom sensor tags */}
          <div className={`${pillClass} pointer-events-none px-2 py-0.5 rounded flex items-center gap-2 text-[10px] font-mono`}>
            <div
              className={`h-1.5 border-x border-b ${isLight ? "border-slate-700" : "border-white/90"}`}
              style={{ width: `${scaleBar.widthPx}px` }}
            />
            <span>{scaleBar.label}</span>
          </div>
        </div>

        {/* AutoMesh Confirmation Callout */}
        {autoMeshProposal && (
          <div
            data-testid="automesh-confirm-banner"
            className={`${pillClass} px-3 py-1.5 rounded-lg text-xs flex items-center gap-2.5 pointer-events-auto border-sky-400/40`}
          >
            <span className={`font-mono text-[11px] ${isLight ? "text-sky-700 font-medium" : "text-sky-300"}`}>
              AutoMesh: {autoMeshProposal.targets.length} Targets · {autoMeshProposal.anchors.length}{" "}
              Anchors ({autoMeshProposal.rejected_count} flat rejected)
            </span>
            {onAcceptAutoMesh && (
              <button
                type="button"
                data-testid="btn-confirm-automesh-anchors"
                onClick={onAcceptAutoMesh}
                className="flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-500 text-slate-950 font-semibold text-[11px] cursor-pointer hover:bg-emerald-400"
              >
                <Check className="w-3 h-3" />
                Confirm Anchors &amp; Commit
              </button>
            )}
            {onDiscardAutoMesh && (
              <button
                type="button"
                data-testid="btn-discard-automesh"
                onClick={onDiscardAutoMesh}
                className="p-0.5 rounded opacity-70 hover:opacity-100 cursor-pointer"
                title="Discard AutoMesh proposal"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}
      </div>

      {/* Right Edge Calibrated Physical Colormap Legend when Mode Shape (ODS) active */}
      {isOdsMode &&
        (vibefield?.status === "OK" || (vibefield?.status === "COLLINEAR_1D_SUPPORT" && spineNodes.length >= 2)) && (() => {
          const effUnit: "mm" | "px" =
            odsUnits === "mm" ||
            odsUnits === "px"
              ? odsUnits
              : calibration?.homography_px_to_mm != null || calibration?.scalar_mm_per_px != null
                ? "mm"
                : "px";
          const peakVal =
            overlayMode === "delta"
              ? maxDeltaAbs
              : vibefield.status === "COLLINEAR_1D_SUPPORT"
                ? maxSpineAmp
                : maxFieldAmp;
          const isDiverging = overlayMode === "phase" || overlayMode === "delta";
          const footerLabel =
            overlayMode === "amplitude"
              ? "AMPLITUDE"
              : overlayMode === "delta"
                ? "Δ BASELINE"
                : "DEFLECTION";
          return (
            <div className={`pointer-events-none absolute right-2.5 top-14 ${pillClass} px-2.5 py-2 rounded-lg flex flex-col items-center gap-1 text-xs font-mono`}>
              <span>
                {formatPhysicalMag(peakVal, effUnit, isDiverging ? "+" : "")}
              </span>
              <div className="relative flex items-center">
                <div
                  className="w-2.5 h-24 rounded-sm border border-current/25"
                  style={{
                    background:
                      overlayMode === "amplitude"
                        ? "linear-gradient(to top, rgba(13,148,136,0.18), #14B8A6, #22D3EE, #F59E0B)"
                        : "linear-gradient(to top, #1D4ED8, #38BDF8, rgba(248,250,252,0.18), #FB923C, #DC2626)",
                  }}
                />
                {isDiverging && (
                  <span className="ml-1.5 text-xs opacity-80 leading-none whitespace-nowrap">
                    0 Node
                  </span>
                )}
              </div>
              <span>
                {isDiverging ? formatPhysicalMag(peakVal, effUnit, "-") : `0 ${effUnit}`}
              </span>
              <span className="text-[11px] opacity-80 uppercase tracking-wider">
                {footerLabel}
              </span>
            </div>
          );
        })()}

      {/* Floating Glass Transport Pill (Bottom-Center) */}
      {showTransport && (
        <div
          data-testid="vibefield-transport-pill"
          className={`${pillClass} absolute bottom-2.5 left-1/2 -translate-x-1/2 rounded-full flex items-center text-xs max-w-[98%] overflow-x-auto ${
            stageSize.w < 920 ? "px-2 py-1 gap-1.5" : "px-3 py-1.5 gap-2"
          }`}
        >
          {/* Primary View Mode: Real Video Playback vs Mode Shape (ODS) */}
          <div
            className={`flex items-center gap-0.5 border-r pr-1.5 shrink-0 ${
              isLight ? "border-slate-900/12" : "border-white/15"
            }`}
          >
            <button
              type="button"
              data-testid="btn-overlay-playback"
              onClick={() => onOverlayModeChange("playback")}
              className={`px-2 py-0.5 rounded-full font-medium whitespace-nowrap cursor-pointer transition-all ${
                isPlaybackMode
                  ? isLight
                    ? "bg-white text-slate-950 font-semibold shadow-sm"
                    : "bg-white/22 text-white font-semibold shadow-[inset_0_1px_0_rgba(255,255,255,0.25)]"
                  : isLight
                    ? "text-slate-600 hover:text-slate-950"
                    : "text-zinc-300 hover:text-white"
              }`}
            >
              {stageSize.w < 920 ? "Playback" : "Video Playback"}
            </button>

            <button
              type="button"
              data-testid="btn-overlay-ods"
              onClick={() => onOverlayModeChange(lastOdsSubMode)}
              className={`px-2 py-0.5 rounded-full font-medium whitespace-nowrap cursor-pointer transition-all ${
                isOdsMode
                  ? isLight
                    ? "bg-white text-slate-950 font-semibold shadow-sm"
                    : "bg-white/22 text-white font-semibold shadow-[inset_0_1px_0_rgba(255,255,255,0.25)]"
                  : isLight
                    ? "text-slate-600 hover:text-slate-950"
                    : "text-zinc-300 hover:text-white"
              }`}
            >
              {stageSize.w < 920 ? "Mode ODS" : "Mode Shape (ODS)"}
            </button>
          </div>

          {/* ODS Sub-Layers when Mode Shape (ODS) active */}
          {isOdsMode && (
            <div
              className={`flex items-center gap-0.5 border-r pr-1.5 shrink-0 ${
                isLight ? "border-slate-900/12" : "border-white/15"
              }`}
            >
              {(
                [
                  ["amplitude", stageSize.w < 960 ? "Amp" : "Amplitude"],
                  ["phase", stageSize.w < 960 ? "Signed" : "Signed Deflection"],
                  ["delta", stageSize.w < 960 ? "Δ Base" : "Δ Baseline"],
                ] as const
              ).map(([modeId, modeLabel]) => {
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
                    className={`px-2 py-0.5 rounded-full font-medium whitespace-nowrap transition-all ${
                      deltaDisabled
                        ? "opacity-40 cursor-not-allowed text-[var(--text-muted)]"
                        : overlayMode === modeId
                          ? isLight
                            ? "bg-sky-500/15 text-sky-700 font-semibold cursor-pointer"
                            : "bg-sky-500/25 text-sky-300 font-semibold cursor-pointer"
                          : isLight
                            ? "text-slate-600 hover:text-slate-950 cursor-pointer"
                            : "text-zinc-300 hover:text-white cursor-pointer"
                    }`}
                  >
                    {modeLabel}
                  </button>
                );
              })}
            </div>
          )}

          {/* Play / Pause Button (only shown for Video Playback or Signed harmonic cycle) */}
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
              className={`w-6 h-6 rounded-full flex items-center justify-center cursor-pointer shrink-0 ${
                isLight
                  ? "bg-slate-900/8 hover:bg-slate-900/15 text-slate-800"
                  : "bg-white/12 hover:bg-white/22 text-white"
              }`}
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

          {/* Playback Speed + Video Time Scrubber OR Signed Deflection Phase Scrubber */}
          {isPlaybackMode ? (
            <div className="flex items-center gap-1.5 shrink-0">
              <div className="flex items-center gap-0.5">
                {([0.25, 0.5, 1] as const).map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    data-testid={`btn-speed-${spd}`}
                    onClick={() => setPlaybackSpeed(spd)}
                    className={`px-1.5 py-0.5 rounded font-mono text-xs cursor-pointer ${
                      playbackSpeed === spd
                        ? isLight
                          ? "bg-white text-slate-950 font-semibold shadow-sm"
                          : "bg-white/20 text-white font-semibold"
                        : isLight
                          ? "text-slate-500 hover:text-slate-900"
                          : "text-zinc-400 hover:text-white"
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
                className={stageSize.w < 680 ? "w-16 cursor-pointer" : "w-24 cursor-pointer"}
              />
              <span
                ref={timeTextRef}
                className="font-mono text-xs whitespace-nowrap tabular-nums opacity-85"
              >
                0.00s / {totalDurationS.toFixed(2)}s
              </span>
            </div>
          ) : overlayMode === "amplitude" ? (
            <span
              data-testid="badge-peak-map-static"
              className={`font-mono text-xs px-2 py-0.5 rounded-full whitespace-nowrap shrink-0 ${
                isLight
                  ? "bg-slate-900/8 text-slate-700"
                  : "bg-white/10 text-zinc-200"
              }`}
            >
              Peak Map (Static)
            </span>
          ) : overlayMode === "phase" ? (
            <div className="flex items-center gap-1 shrink-0">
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
                className={stageSize.w < 920 ? "w-14 cursor-pointer" : "w-20 cursor-pointer"}
              />
              <span ref={phaseTextRef} className="font-mono text-xs w-8 text-right tabular-nums opacity-80">
                {Math.round(phaseDeg)}°
              </span>
            </div>
          ) : null}

          {/* Motion Exaggeration Scale */}
          <select
            aria-label="Motion Scale exaggeration"
            title="Visual exaggeration of structural deflection — does not alter measured numbers"
            value={magGain}
            onChange={(e) => onMagGainChange(Number(e.target.value))}
            className={`border-l pl-1.5 bg-transparent font-mono text-xs cursor-pointer shrink-0 ${
              isLight ? "border-slate-900/12 text-slate-800" : "border-white/15 text-zinc-200"
            }`}
          >
            {[1, 5, 15, 30, 50].map((g) => (
              <option key={g} value={g} className={isLight ? "bg-white text-slate-900" : "bg-[#14161B] text-white"}>
                {stageSize.w < 920 ? `${g}×` : `Motion: ${g}×`}
              </option>
            ))}
          </select>

          {isOdsMode && (
            <button
              type="button"
              data-testid="btn-toggle-wireframe-mesh"
              onClick={() => setShowMesh((m) => !m)}
              title="Toggle deformed wireframe lattice"
              className={`px-2 py-0.5 rounded-full font-mono text-xs border-l pl-2 cursor-pointer transition-all shrink-0 ${
                isLight ? "border-slate-900/12" : "border-white/15"
              } ${
                showMesh
                  ? isLight
                    ? "text-sky-700 font-semibold"
                    : "text-sky-300 font-semibold"
                  : isLight
                    ? "text-slate-500 hover:text-slate-900"
                    : "text-zinc-400 hover:text-white"
              }`}
            >
              Mesh
            </button>
          )}
        </div>
      )}

      {/* Hover Tooltip */}
      {hoveredSensor && hoveredSpec && (
        <div
          className={`pointer-events-none absolute ${pillClass} px-2.5 py-1.5 rounded-lg text-[10px] font-mono z-20 min-w-[165px]`}
          style={{
            left: `${Math.min(stageSize.w - 185, Math.max(8, hoveredSensor.x + 12))}px`,
            top: `${Math.min(stageSize.h - 90, Math.max(8, hoveredSensor.y + 12))}px`,
          }}
        >
          <div className="font-semibold">
            {hoveredSpec.sensor_id} · {hoveredSpec.label}
          </div>
          <div className="opacity-80">
            Role: {hoveredSpec.role} · DOF: {hoveredEntry?.spec.dof_mode || hoveredSpec.dof_mode}
          </div>
          {hoveredTex && (
            <div className={isLight ? "text-sky-600 font-medium" : "text-sky-300"}>
              {hoveredTex.classification} · λ₂={hoveredTex.lambda_2.toFixed(1)}
            </div>
          )}
          {hoveredEntry && (
            <div className="opacity-80">
              Valid {(hoveredEntry.valid_frame_fraction * 100).toFixed(0)}% · ZNCC{" "}
              {(hoveredEntry.mean_valid_zncc ?? 0).toFixed(3)}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
