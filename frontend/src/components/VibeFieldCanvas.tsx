"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  AutoMeshProposalV3,
  CameraCalibrationV2,
  MeasurementValidityV2,
  MeshSensorSummaryEntryV2,
  OdsResultV2,
  ShaftSpineNodeV3,
  TexturePreviewItemV2,
  VibeFieldResultV3,
  VirtualSensorSpecV2,
} from "@/lib/types";
import {
  AMPLITUDE_OPTICAL_LUT_256,
  OKABE_ITO_PALETTE,
  SEMANTIC_COLORS,
  VIK_OPTICAL_GLOW_LUT_256,
  sampleColormapLut,
} from "@/lib/colormaps";
import { Check, Pause, Play, ShieldAlert, X } from "lucide-react";

export type ViewfinderOverlayMode = "nodes" | "amplitude" | "phase" | "delta";

interface VibeFieldCanvasProps {
  previewImageBase64?: string | null;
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
  showTransport?: boolean;
  emptyPrompt?: string;
  theme?: "dark" | "light";
  odsUnits?: "mm" | "px" | null;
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
  showTransport = true,
  emptyPrompt = "Select a preset or upload optical footage to begin inspection",
  theme = "dark",
  odsUnits = null,
}) => {
  const isLight = theme === "light";
  const pillClass = isLight ? "glass-pill-light" : "glass-pill";
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const bgImgRef = useRef<HTMLImageElement | null>(null);
  const [bgLoadedKey, setBgLoadedKey] = useState<string>("");
  const [showMesh, setShowMesh] = useState<boolean>(true);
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

  const fieldOffscreen = useMemo(() => {
    if (
      typeof document === "undefined" ||
      !vibefield ||
      !paddedGrids ||
      vibefield.status !== "OK" ||
      overlayMode === "nodes" ||
      vibefield.hull_vertices_px.length < 3
    ) {
      return null;
    }

    const gw = vibefield.grid_width;
    const gh = vibefield.grid_height;
    const rw = Math.min(320, Math.max(gw * 3, 256));
    const rh = Math.min(240, Math.max(gh * 3, 192));
    const off = document.createElement("canvas");
    off.width = rw;
    off.height = rh;
    const ctx = off.getContext("2d");
    if (!ctx) return null;

    const imgData = ctx.createImageData(rw, rh);
    const buf = imgData.data;
    const phi = (phaseDeg * Math.PI) / 180;
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const ampDenom = maxFieldAmp > 1e-9 ? maxFieldAmp : 1;
    const deltaDenom = maxDeltaAbs > 1e-9 ? maxDeltaAbs : 1;
    const gainScale = Math.min(2.6, Math.max(0.6, Math.sqrt(magGain / 15)));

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
    ctx.putImageData(imgData, 0, 0);
    return off;
  }, [vibefield, paddedGrids, overlayMode, phaseDeg, maxFieldAmp, maxDeltaAbs, magGain]);

  // Animate 60 FPS phase scrub while Playing
  useEffect(() => {
    if (!isPlaying) return;
    let raf = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      onPhaseDegChange((phaseDeg + dt * 240) % 360);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, phaseDeg, onPhaseDegChange]);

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

  // Draw complete optical viewfinder + Crameri VibeField + reticles
  useEffect(() => {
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

    // Outer viewfinder surround adapts between Spatial Obsidian (#0A0B0E) and Light Matte (#F1F5F9)
    ctx.fillStyle = isLight ? "#F1F5F9" : "#0A0B0E";
    ctx.fillRect(0, 0, cw, ch);

    const { ox, oy, drawW, drawH, scale } = fitRect;

    // 1. Frame 0 Video Plate at full sharpness so raw metallic surfaces shine beneath translucent overlays
    if (bgImgRef.current) {
      ctx.save();
      ctx.globalAlpha = 1.0;
      ctx.drawImage(bgImgRef.current, ox, oy, drawW, drawH);
      ctx.restore();
    } else {
      // Subtle engineering calibration reticle grid when idle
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

      // Balanced contrast-safe two-pass blend: source-over (alpha^0.85 * 0.52) + subtle multiply tint (0.28)
      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.filter = "blur(4px)";
      ctx.globalCompositeOperation = "source-over";
      ctx.globalAlpha = 1.0;
      ctx.drawImage(fieldOffscreen, ox, oy, drawW, drawH);

      ctx.globalCompositeOperation = "multiply";
      ctx.globalAlpha = 0.28;
      ctx.drawImage(fieldOffscreen, ox, oy, drawW, drawH);
      ctx.restore();

      // Crisp Polytec/ARAMIS Iso-Displacement Contours + Dashed Zero-Crossing Nodal Line
      const phi = (phaseDeg * Math.PI) / 180;
      const cosPhi = Math.cos(phi);
      const sinPhi = Math.sin(phi);
      const gainScale = Math.min(2.6, Math.max(0.6, Math.sqrt(magGain / 15)));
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

      // Animated Deformed Wireframe Lattice (Phase & Amplitude modes, strictly inside hull clip)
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
      vibefield?.status === "COLLINEAR_1D_SUPPORT" &&
      spineNodes.length >= 2 &&
      overlayMode !== "nodes"
    ) {
      // 2b. 1D Shaft Mode-Shape Ribbon along ordered spine nodes (zero 2D surface extrapolation)
      const phi = (phaseDeg * Math.PI) / 180;
      const cosPhi = Math.cos(phi);
      const sinPhi = Math.sin(phi);
      const gainScale = Math.min(2.6, Math.max(0.6, Math.sqrt(magGain / 15)));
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

      // Subdivide along spine with smooth Hermite-like cosine interpolation between consecutive measured nodes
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

      // Contrast-safe translucent ribbon segments (source-over + subtle multiply) so steel shaft remains sharp
      ctx.save();
      ctx.filter = "blur(2px)";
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
        const hwA = 4 + Math.min(1, Math.abs(a.inst) / denom) * maxHalfPx;
        const hwB = 4 + Math.min(1, Math.abs(b.inst) / denom) * maxHalfPx;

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

      // Undeflected shaft axis dashed reference
      ctx.save();
      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.42)" : "rgba(255, 255, 255, 0.42)";
      ctx.lineWidth = 1.1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(p0.sx, p0.sy);
      ctx.lineTo(pN.sx, pN.sy);
      ctx.stroke();
      ctx.restore();

      // Animated deflected centerline mode-shape curve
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

      // Measured deflected node markers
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

    // 3. Draw ODS instantaneous displacement vectors on valid target sensors (discrete points)
    const maxOdsAmp = ods
      ? Math.max(...ods.amplitudes.filter((a) => Number.isFinite(a)), 1e-9)
      : 1;
    const maxArrowPx = Math.max(18, Math.min(drawW, drawH) * 0.11);
    const phiRad = (phaseDeg * Math.PI) / 180;

    // 4. Sensor reticles (Targets + Anchors + Rejected nodes)
    const displaySensors =
      autoMeshProposal && autoMeshProposal.sensors.length > 0
        ? autoMeshProposal.sensors
        : sensors;

    displaySensors.forEach((spec, idx) => {
      const [bx, by, bw, bh] = spec.bbox_xywh;
      const sx = ox + bx * scale;
      const sy = oy + by * scale;
      const sw = bw * scale;
      const sh = bh * scale;
      const cx = ox + spec.ref_center_px[0] * scale;
      const cy = oy + spec.ref_center_px[1] * scale;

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

      ctx.save();
      if (isRejected) {
        // Hatched Slate + Cross-Out X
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
        // Static Anchor: Amber Corner Brackets
        const bracket = Math.max(6, Math.min(sw, sh) * 0.28);
        ctx.strokeStyle = isSpotlight ? SEMANTIC_COLORS.faultDark : SEMANTIC_COLORS.anchor;
        ctx.lineWidth = isSelected || isSpotlight ? 2.2 : 1.75;
        ctx.fillStyle = "rgba(245, 158, 11, 0.08)";
        ctx.fillRect(sx, sy, sw, sh);

        ctx.beginPath();
        // Top-left
        ctx.moveTo(sx, sy + bracket);
        ctx.lineTo(sx, sy);
        ctx.lineTo(sx + bracket, sy);
        // Top-right
        ctx.moveTo(sx + sw - bracket, sy);
        ctx.lineTo(sx + sw, sy);
        ctx.lineTo(sx + sw, sy + bracket);
        // Bottom-right
        ctx.moveTo(sx + sw, sy + sh - bracket);
        ctx.lineTo(sx + sw, sy + sh);
        ctx.lineTo(sx + sw - bracket, sy + sh);
        // Bottom-left
        ctx.moveTo(sx + bracket, sy + sh);
        ctx.lineTo(sx, sy + sh);
        ctx.lineTo(sx, sy + sh - bracket);
        ctx.stroke();
      } else if (is1D) {
        // 1D Edge Target: Rotated Diamond aligned to e1
        const color = isSpotlight
          ? SEMANTIC_COLORS.faultDark
          : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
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
        // 2D DIC Target: Crisp Reticle Crosshair + Box
        const color = isSpotlight
          ? SEMANTIC_COLORS.faultDark
          : isSelected
            ? "#38BDF8"
            : OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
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

      // Instantaneous ODS deflection vector for valid TARGETs
      if (!isAnchor && !isRejected) {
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

      // Crisp Sensor ID pill label above box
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
  }, [
    stageSize,
    fitRect,
    bgLoadedKey,
    overlayMode,
    fieldOffscreen,
    vibefield,
    sensors,
    autoMeshProposal,
    summaryById,
    textureScores,
    selectedSensorId,
    spotlightSensorId,
    ods,
    odsMap,
    phaseDeg,
    magGain,
    isLight,
    showMesh,
    paddedGrids,
    maxFieldAmp,
    maxDeltaAbs,
    spineNodes,
    maxSpineAmp,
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

  return (
    <div
      ref={containerRef}
      data-testid="vibefield-viewfinder"
      className="viewfinder-surface relative w-full h-full overflow-hidden rounded-lg select-none"
    >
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

      {/* Top-Left Integrity / AutoMesh Confirmation Bar */}
      <div className="absolute top-2.5 left-2.5 right-2.5 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        <div className="flex flex-wrap items-center gap-1.5 pointer-events-auto">
          {vibefield && vibefield.status === "OK" && (
            <div
              data-testid="vibefield-integrity-badge"
              className={`${pillClass} px-2.5 py-1 rounded-md text-[11px] font-mono flex items-center gap-2`}
            >
              <span>Convex Hull Only · No Extrapolation</span>
              {vibefield.lono_rel_error != null && (
                <span className={isLight ? "text-sky-600 font-semibold" : "text-sky-400"}>
                  LONO ±{(vibefield.lono_rel_error * 100).toFixed(1)}%
                </span>
              )}
            </div>
          )}

          {isCollinear1D && (
            <div
              data-testid="vibefield-collinear-notice"
              className={`${pillClass} px-2.5 py-1 rounded-md text-[11px] font-mono flex items-center gap-1.5 border-sky-400/35`}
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

      {/* Right Edge Calibrated Physical Colormap Legend when 2D Hull or 1D Ribbon active */}
      {overlayMode !== "nodes" &&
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
            <div className={`pointer-events-none absolute right-2.5 top-14 ${pillClass} px-2 py-2 rounded-lg flex flex-col items-center gap-1 text-[10px] font-mono`}>
              <span>
                {formatPhysicalMag(peakVal, effUnit, isDiverging ? "+" : "")}
              </span>
              <div className="relative flex items-center">
                <div
                  className="w-2.5 h-24 rounded-sm border border-current/25"
                  style={{
                    background:
                      overlayMode === "amplitude"
                        ? "linear-gradient(to top, #0EA5E9, #38BDF8, #FACC15, #FDE047)"
                        : "linear-gradient(to top, #1D4ED8, #38BDF8, rgba(248,250,252,0.18), #FB923C, #DC2626)",
                  }}
                />
                {isDiverging && (
                  <span className="ml-1 text-[9px] opacity-75 leading-none">
                    0
                  </span>
                )}
              </div>
              <span>
                {isDiverging ? formatPhysicalMag(peakVal, effUnit, "-") : `0 ${effUnit}`}
              </span>
              <span className="text-[8.5px] opacity-75 uppercase tracking-wider">
                {footerLabel}
              </span>
            </div>
          );
        })()}

      {/* Calibrated Scale Bar (Bottom-Left above Transport Pill — zero collision) */}
      <div className="pointer-events-none absolute bottom-12 left-3 flex flex-col gap-1">
        <div className={`${pillClass} px-2 py-0.5 rounded flex items-center gap-2 text-[10px] font-mono`}>
          <div
            className={`h-1.5 border-x border-b ${isLight ? "border-slate-700" : "border-white/90"}`}
            style={{ width: `${scaleBar.widthPx}px` }}
          />
          <span>{scaleBar.label}</span>
        </div>
      </div>

      {/* Floating Glass Transport Pill (Bottom-Center) */}
      {showTransport && (
        <div
          data-testid="vibefield-transport-pill"
          className={`${pillClass} absolute bottom-2.5 left-1/2 -translate-x-1/2 rounded-full flex items-center text-[11px] max-w-[97%] ${
            stageSize.w < 640 ? "px-2 py-0.5 gap-1.5" : "px-2.5 py-1 gap-2"
          }`}
        >
          <div
            className={`flex items-center gap-0.5 border-r pr-1.5 shrink-0 ${
              isLight ? "border-slate-900/12" : "border-white/15"
            }`}
          >
            {(
              [
                ["nodes", "Nodes"],
                ["amplitude", stageSize.w < 640 ? "Amp" : "Amplitude"],
                ["phase", "Phase"],
                ["delta", stageSize.w < 640 ? "Δ" : "Δ Baseline"],
              ] as const
            ).map(([modeId, modeLabel]) => (
              <button
                key={modeId}
                type="button"
                data-testid={`btn-overlay-${modeId}`}
                onClick={() => onOverlayModeChange(modeId)}
                className={`px-2 py-0.5 rounded-full font-medium whitespace-nowrap cursor-pointer transition-all ${
                  overlayMode === modeId
                    ? isLight
                      ? "bg-white text-slate-950 font-semibold shadow-sm"
                      : "bg-white/22 text-white font-semibold shadow-[inset_0_1px_0_rgba(255,255,255,0.25)]"
                    : isLight
                      ? "text-slate-600 hover:text-slate-950"
                      : "text-zinc-300 hover:text-white"
                }`}
              >
                {modeLabel}
              </button>
            ))}
          </div>

          <button
            type="button"
            data-testid="btn-transport-play"
            onClick={onTogglePlaying}
            className={`w-6 h-6 rounded-full flex items-center justify-center cursor-pointer shrink-0 ${
              isLight
                ? "bg-slate-900/8 hover:bg-slate-900/15 text-slate-800"
                : "bg-white/12 hover:bg-white/22 text-white"
            }`}
            title={isPlaying ? "Pause harmonic phase sweep" : "Play 60 FPS harmonic phase animation"}
          >
            {isPlaying ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
          </button>

          <div className="flex items-center gap-1 shrink-0">
            <input
              type="range"
              aria-label="Harmonic phase degrees"
              min={0}
              max={360}
              step={1}
              value={Math.round(phaseDeg)}
              onChange={(e) => onPhaseDegChange(Number(e.target.value))}
              className={stageSize.w < 640 ? "w-14 cursor-pointer" : "w-20 cursor-pointer"}
            />
            <span className="font-mono text-[10px] w-7 text-right tabular-nums opacity-80">
              {Math.round(phaseDeg)}°
            </span>
          </div>

          {stageSize.w < 640 ? (
            <select
              aria-label="Magnification gain"
              value={magGain}
              onChange={(e) => onMagGainChange(Number(e.target.value))}
              className={`border-l pl-1.5 bg-transparent font-mono text-[10px] cursor-pointer shrink-0 ${
                isLight ? "border-slate-900/12 text-slate-800" : "border-white/15 text-zinc-200"
              }`}
            >
              {[1, 5, 15, 30, 50].map((g) => (
                <option key={g} value={g} className={isLight ? "bg-white text-slate-900" : "bg-[#14161B] text-white"}>
                  {g}x
                </option>
              ))}
            </select>
          ) : (
            <div
              className={`flex items-center gap-0.5 border-l pl-2 shrink-0 ${
                isLight ? "border-slate-900/12" : "border-white/15"
              }`}
            >
              {[1, 5, 15, 30, 50].map((g) => (
                <button
                  key={g}
                  type="button"
                  onClick={() => onMagGainChange(g)}
                  className={`px-1.5 py-0.5 rounded font-mono text-[10px] cursor-pointer ${
                    magGain === g
                      ? isLight
                        ? "bg-white text-slate-950 font-semibold shadow-sm"
                        : "bg-white/20 text-white font-semibold"
                      : isLight
                        ? "text-slate-500 hover:text-slate-900"
                        : "text-zinc-400 hover:text-white"
                  }`}
                >
                  {g}x
                </button>
              ))}
            </div>
          )}

          <button
            type="button"
            data-testid="btn-toggle-wireframe-mesh"
            onClick={() => setShowMesh((m) => !m)}
            title="Toggle animated deformed wireframe lattice"
            className={`px-2 py-0.5 rounded-full font-mono text-[10px] border-l pl-2 cursor-pointer transition-all shrink-0 ${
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
