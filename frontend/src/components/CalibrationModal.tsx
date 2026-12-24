"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import type { CameraCalibrationV2, StoredCalibrationV2 } from "@/lib/types";
import { api } from "@/lib/api";
import { AlertTriangle, CheckCircle2, Loader2, Ruler, X } from "lucide-react";
import { humanizeCalibrationLevel } from "@/lib/labels";

function computeLocalJacobianFromHomography(
  u: number,
  v: number,
  hPxToMm: number[][],
): { matrix: [[number, number], [number, number]]; effScaleMmPerPx: number } | null {
  if (hPxToMm.length !== 3 || hPxToMm[0].length !== 3) return null;
  const denom = hPxToMm[2][0] * u + hPxToMm[2][1] * v + hPxToMm[2][2];
  if (!Number.isFinite(denom) || Math.abs(denom) < 1e-9) return null;
  const nx = hPxToMm[0][0] * u + hPxToMm[0][1] * v + hPxToMm[0][2];
  const ny = hPxToMm[1][0] * u + hPxToMm[1][1] * v + hPxToMm[1][2];
  const invW2 = 1 / (denom * denom);
  const j00 = (hPxToMm[0][0] * denom - hPxToMm[2][0] * nx) * invW2;
  const j01 = (hPxToMm[0][1] * denom - hPxToMm[2][1] * nx) * invW2;
  const j10 = (hPxToMm[1][0] * denom - hPxToMm[2][0] * ny) * invW2;
  const j11 = (hPxToMm[1][1] * denom - hPxToMm[2][1] * ny) * invW2;
  const effScaleMmPerPx = Math.sqrt(
    0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11),
  );
  return {
    matrix: [
      [j00, j01],
      [j10, j11],
    ],
    effScaleMmPerPx,
  };
}

interface CalibrationModalProps {
  isOpen: boolean;
  onClose: () => void;
  previewImageBase64?: string | null;
  nativeWidth: number;
  nativeHeight: number;
  assetId?: string | null;
  activeCalibration: CameraCalibrationV2 | null;
  onCalibrationSelected: (cal: CameraCalibrationV2) => void;
  onClearCalibration?: () => void;
}

interface Pt {
  u: string;
  v: string;
  x: string;
  y: string;
}

function projectMmToPx(
  xMm: number,
  yMm: number,
  hMmToPx: number[][],
): [number, number] | null {
  const denom = hMmToPx[2][0] * xMm + hMmToPx[2][1] * yMm + hMmToPx[2][2];
  if (!Number.isFinite(denom) || Math.abs(denom) < 1e-9) return null;
  const u = (hMmToPx[0][0] * xMm + hMmToPx[0][1] * yMm + hMmToPx[0][2]) / denom;
  const v = (hMmToPx[1][0] * xMm + hMmToPx[1][1] * yMm + hMmToPx[1][2]) / denom;
  if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
  return [u, v];
}

function invert3x3(m: number[][]): number[][] | null {
  if (m.length !== 3 || m[0].length !== 3) return null;
  const [a, b, c] = m[0];
  const [d, e, f] = m[1];
  const [g, h, i] = m[2];
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  return [
    [A * inv, D * inv, G * inv],
    [B * inv, E * inv, H * inv],
    [C * inv, F * inv, I * inv],
  ];
}

export const CalibrationModal: React.FC<CalibrationModalProps> = ({
  isOpen,
  onClose,
  previewImageBase64,
  nativeWidth,
  nativeHeight,
  assetId,
  activeCalibration,
  onCalibrationSelected,
  onClearCalibration,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const stageCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const loupeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameImgRef = useRef<HTMLImageElement | null>(null);

  const [savedList, setSavedList] = useState<StoredCalibrationV2[]>([]);
  const [knownWidthMm, setKnownWidthMm] = useState<string>("240");
  const [knownHeightMm, setKnownHeightMm] = useState<string>("160");
  // Empty by default -> submits physical_scale_rel_unc: null unless operator specifies tolerance
  const [tolerancePct, setTolerancePct] = useState<string>("");
  const [maxRmsePx, setMaxRmsePx] = useState<string>("1.5");
  const [calIdInput, setCalIdInput] = useState<string>("");
  const dimsKey = `${nativeWidth}x${nativeHeight}`;
  const defaultPoints = useMemo<Pt[]>(() => {
    const x1 = Math.max(4, Math.round(nativeWidth * 0.15));
    const y1 = Math.max(4, Math.round(nativeHeight * 0.15));
    const x2 = Math.max(x1 + 12, Math.min(nativeWidth - 4, Math.round(nativeWidth * 0.85)));
    const y2 = Math.max(y1 + 12, Math.min(nativeHeight - 4, Math.round(nativeHeight * 0.85)));
    return [
      { u: String(x1), v: String(y1), x: "0", y: "0" },
      { u: String(x2), v: String(y1), x: knownWidthMm || "240", y: "0" },
      { u: String(x2), v: String(y2), x: knownWidthMm || "240", y: knownHeightMm || "160" },
      { u: String(x1), v: String(y2), x: "0", y: knownHeightMm || "160" },
    ];
  }, [nativeWidth, nativeHeight, knownWidthMm, knownHeightMm]);

  const [editedPoints, setEditedPoints] = useState<{ dimsKey: string; pts: Pt[] } | null>(null);
  const points = useMemo(
    () => (editedPoints?.dimsKey === dimsKey ? editedPoints.pts : defaultPoints),
    [editedPoints, dimsKey, defaultPoints],
  );
  const setPoints = (updater: Pt[] | ((prev: Pt[]) => Pt[])) => {
    setEditedPoints((prev) => {
      const base = prev?.dimsKey === dimsKey ? prev.pts : defaultPoints;
      const next = typeof updater === "function" ? updater(base) : updater;
      return { dimsKey, pts: next };
    });
  };
  const [dragIdx, setDragIdx] = useState<number | null>(null);
  const [selectedCornerIdx, setSelectedCornerIdx] = useState<number>(0);
  const [hoverCorner, setHoverCorner] = useState<{ idx: number; u: number; v: number } | null>(
    null,
  );
  const [scalarMmPerPx, setScalarMmPerPx] = useState<string>("0.25");
  const [fitBusy, setFitBusy] = useState<boolean>(false);
  const [fitError, setFitError] = useState<string | null>(null);
  const [fitResult, setFitResult] = useState<{
    cal: CameraCalibrationV2;
    sampleScale: number;
  } | null>(null);
  const [imgReadyNonce, setImgReadyNonce] = useState<number>(0);

  // Open / close native modal top-layer dialog
  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (isOpen) {
      if (!dlg.open) dlg.showModal();
    } else {
      if (dlg.open) dlg.close();
    }
  }, [isOpen]);

  // Fetch saved calibrations on open without synchronous setState
  useEffect(() => {
    if (!isOpen) return;
    let cancelled = false;
    api
      .listCalibrations(assetId || undefined)
      .then((items) => {
        if (!cancelled) {
          setFitError(null);
          setSavedList(items);
        }
      })
      .catch(() => {
        if (!cancelled) setSavedList([]);
      });
    return () => {
      cancelled = true;
    };
  }, [isOpen, assetId]);

  const imgSrc = useMemo(() => {
    if (!previewImageBase64) return null;
    if (
      previewImageBase64.startsWith("data:") ||
      previewImageBase64.startsWith("/") ||
      previewImageBase64.startsWith("http://") ||
      previewImageBase64.startsWith("https://") ||
      previewImageBase64.startsWith("blob:")
    ) {
      return previewImageBase64;
    }
    return `data:image/png;base64,${previewImageBase64}`;
  }, [previewImageBase64]);

  useEffect(() => {
    if (!imgSrc) {
      frameImgRef.current = null;
      return;
    }
    const img = new Image();
    img.onload = () => {
      frameImgRef.current = img;
      setImgReadyNonce((n) => n + 1);
    };
    img.src = imgSrc;
  }, [imgSrc]);

  const applyKnownDimsToRectangle = (wStr: string, hStr: string) => {
    setKnownWidthMm(wStr);
    setKnownHeightMm(hStr);
    const wVal = Number(wStr);
    const hVal = Number(hStr);
    if (Number.isFinite(wVal) && wVal > 0 && Number.isFinite(hVal) && hVal > 0) {
      setPoints((prev) => {
        if (prev.length !== 4) return prev;
        return [
          { ...prev[0], x: "0", y: "0" },
          { ...prev[1], x: String(wVal), y: "0" },
          { ...prev[2], x: String(wVal), y: String(hVal) },
          { ...prev[3], x: "0", y: String(hVal) },
        ];
      });
    }
  };

  // Only show fitResult when it matches the active clip's calibration (never leak across clip switches)
  const visibleFitResult =
    fitResult && activeCalibration?.calibration_id === fitResult.cal.calibration_id
      ? fitResult
      : null;

  const activeHomography =
    visibleFitResult?.cal.homography_px_to_mm ||
    (activeCalibration?.level === "PLANAR_CALIBRATED"
      ? activeCalibration.homography_px_to_mm
      : null);

  // Render Frame 0 + Draggable P1-P4 + Cyan Perspective Grid on Stage Canvas
  const canvasW = 520;
  const canvasH = 300;
  const fitPad = 14;
  const fitScale = Math.min(
    (canvasW - fitPad * 2) / Math.max(1, nativeWidth),
    (canvasH - fitPad * 2) / Math.max(1, nativeHeight),
  );
  const drawW = nativeWidth * fitScale;
  const drawH = nativeHeight * fitScale;
  const ox = (canvasW - drawW) * 0.5;
  const oy = (canvasH - drawH) * 0.5;

  useEffect(() => {
    const canvas = stageCanvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = canvasW * dpr;
    canvas.height = canvasH * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = "#0A0B0E";
    ctx.fillRect(0, 0, canvasW, canvasH);

    if (frameImgRef.current) {
      ctx.drawImage(frameImgRef.current, ox, oy, drawW, drawH);
    } else {
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      for (let x = ox; x <= ox + drawW; x += 36) {
        ctx.beginPath();
        ctx.moveTo(x, oy);
        ctx.lineTo(x, oy + drawH);
        ctx.stroke();
      }
      for (let y = oy; y <= oy + drawH; y += 36) {
        ctx.beginPath();
        ctx.moveTo(ox, y);
        ctx.lineTo(ox + drawW, y);
        ctx.stroke();
      }
    }

    // Cyan Projected Perspective Grid when homography is available
    const invH = activeHomography ? invert3x3(activeHomography) : null;
    if (invH) {
      const xs = points.map((p) => Number(p.x)).filter(Number.isFinite);
      const ys = points.map((p) => Number(p.y)).filter(Number.isFinite);
      if (xs.length >= 4 && ys.length >= 4) {
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
        ctx.lineWidth = 1;
        for (let k = 0; k <= 5; k++) {
          const xMm = minX + ((maxX - minX) * k) / 5;
          const p0 = projectMmToPx(xMm, minY, invH);
          const p1 = projectMmToPx(xMm, maxY, invH);
          if (p0 && p1) {
            ctx.beginPath();
            ctx.moveTo(ox + p0[0] * fitScale, oy + p0[1] * fitScale);
            ctx.lineTo(ox + p1[0] * fitScale, oy + p1[1] * fitScale);
            ctx.stroke();
          }
          const yMm = minY + ((maxY - minY) * k) / 5;
          const q0 = projectMmToPx(minX, yMm, invH);
          const q1 = projectMmToPx(maxX, yMm, invH);
          if (q0 && q1) {
            ctx.beginPath();
            ctx.moveTo(ox + q0[0] * fitScale, oy + q0[1] * fitScale);
            ctx.lineTo(ox + q1[0] * fitScale, oy + q1[1] * fitScale);
            ctx.stroke();
          }
        }
        ctx.restore();
      }
    }

    // Connect P1-P4 perimeter
    const parsedPts = points.map((p) => [Number(p.u), Number(p.v)] as const);
    if (parsedPts.every(([u, v]) => Number.isFinite(u) && Number.isFinite(v))) {
      ctx.save();
      ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      parsedPts.forEach(([u, v], idx) => {
        const sx = ox + u * fitScale;
        const sy = oy + v * fitScale;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    // Draw corner handles P1..P4
    parsedPts.forEach(([u, v], idx) => {
      if (!Number.isFinite(u) || !Number.isFinite(v)) return;
      const sx = ox + u * fitScale;
      const sy = oy + v * fitScale;
      const active =
        dragIdx === idx ||
        (hoverCorner ? hoverCorner.idx === idx : selectedCornerIdx === idx);
      ctx.save();
      ctx.fillStyle = active ? "#38BDF8" : "#F59E0B";
      ctx.strokeStyle = "#0A0B0E";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, active ? 7 : 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = "600 11px monospace";
      ctx.fillStyle = "#F8FAFC";
      ctx.fillText(`P${idx + 1}`, sx + 8, sy - 6);
      ctx.restore();
    });
  }, [points, dragIdx, selectedCornerIdx, hoverCorner, activeHomography, imgReadyNonce, ox, oy, drawW, drawH, fitScale]);

  // Draw 4x 110x110px zoomed pixel loupe locked cleanly to hovered corner or selected P1-P4 handle
  const activeLoupeTarget = useMemo(() => {
    if (hoverCorner) return hoverCorner;
    const targetIdx = dragIdx ?? selectedCornerIdx;
    const pt = points[targetIdx];
    const uRaw = Number(pt?.u);
    const vRaw = Number(pt?.v);
    return {
      idx: targetIdx,
      u: Number.isFinite(uRaw) ? Math.max(0, Math.min(nativeWidth, uRaw)) : nativeWidth * 0.5,
      v: Number.isFinite(vRaw) ? Math.max(0, Math.min(nativeHeight, vRaw)) : nativeHeight * 0.5,
    };
  }, [hoverCorner, dragIdx, selectedCornerIdx, points, nativeWidth, nativeHeight]);

  useEffect(() => {
    const loupe = loupeCanvasRef.current;
    if (!loupe) return;
    const ctx = loupe.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#0A0B0E";
    ctx.fillRect(0, 0, 110, 110);
    if (frameImgRef.current) {
      const zoom = 4;
      const srcSpan = 110 / zoom;
      const sx = Math.max(0, Math.min(nativeWidth - srcSpan, activeLoupeTarget.u - srcSpan / 2));
      const sy = Math.max(0, Math.min(nativeHeight - srcSpan, activeLoupeTarget.v - srcSpan / 2));
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(frameImgRef.current, sx, sy, srcSpan, srcSpan, 0, 0, 110, 110);
    }
    // Crosshair
    ctx.strokeStyle = "rgba(56, 189, 248, 0.9)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(55, 0);
    ctx.lineTo(55, 110);
    ctx.moveTo(0, 55);
    ctx.lineTo(110, 55);
    ctx.stroke();
  }, [activeLoupeTarget, imgReadyNonce, nativeWidth, nativeHeight]);

  const toFrameCoords = (
    clientX: number,
    clientY: number,
  ): { u: number; v: number; insideImage: boolean } | null => {
    const c = stageCanvasRef.current;
    if (!c) return null;
    const r = c.getBoundingClientRect();
    const rawU = ((clientX - r.left) * (canvasW / r.width) - ox) / fitScale;
    const rawV = ((clientY - r.top) * (canvasH / r.height) - oy) / fitScale;
    const insideImage =
      rawU >= 0 && rawU <= nativeWidth && rawV >= 0 && rawV <= nativeHeight;
    return {
      u: Math.max(0, Math.min(nativeWidth, Math.round(rawU * 10) / 10)),
      v: Math.max(0, Math.min(nativeHeight, Math.round(rawV * 10) / 10)),
      insideImage,
    };
  };

  const handleFitPlanar = async () => {
    setFitBusy(true);
    setFitError(null);
    try {
      const kw = Number(knownWidthMm);
      const kh = Number(knownHeightMm);
      if (
        (knownWidthMm.trim() !== "" && (!Number.isFinite(kw) || kw <= 0)) ||
        (knownHeightMm.trim() !== "" && (!Number.isFinite(kh) || kh <= 0))
      ) {
        throw new Error("Known Width and Known Height must be positive numbers (> 0 mm).");
      }
      const imgPts: [number, number][] = points.map((p) => [Number(p.u), Number(p.v)]);
      const worldPts: [number, number][] = points.map((p) => [Number(p.x), Number(p.y)]);
      if (
        imgPts.some(([u, v]) => !Number.isFinite(u) || !Number.isFinite(v)) ||
        worldPts.some(([x, y]) => !Number.isFinite(x) || !Number.isFinite(y))
      ) {
        throw new Error("All 4 image & physical coordinate pairs must be finite numbers.");
      }
      const xsW = worldPts.map(([x]) => x);
      const ysW = worldPts.map(([, y]) => y);
      if (
        Math.max(...xsW) - Math.min(...xsW) <= 1e-6 ||
        Math.max(...ysW) - Math.min(...ysW) <= 1e-6
      ) {
        throw new Error("World calibration points must span positive width and height (> 0 mm).");
      }

      const trimmedTol = tolerancePct.trim();
      const tolFrac =
        trimmedTol !== "" && Number.isFinite(Number(trimmedTol)) && Number(trimmedTol) >= 0
          ? Number(trimmedTol) / 100
          : null;

      const calId =
        calIdInput.trim() || `planar_${Math.random().toString(36).slice(2, 8)}`;

      const resp = await api.calibratePlanar({
        calibration_id: calId,
        asset_id: assetId || undefined,
        image_points_px: imgPts,
        world_points_mm: worldPts,
        max_reprojection_rmse_px: Number(maxRmsePx) || 1.5,
        physical_scale_rel_unc: tolFrac,
        plane_label: "primary_machine_plane",
      });

      setFitResult({
        cal: resp.calibration,
        sampleScale: resp.sample_scale_mm_per_px,
      });
      onCalibrationSelected(resp.calibration);
      const list = await api.listCalibrations(assetId || undefined).catch(() => []);
      setSavedList(list);
    } catch (err) {
      setFitError(err instanceof Error ? err.message : "Calibration homography fit failed.");
    } finally {
      setFitBusy(false);
    }
  };

  const handleApplyScalar = () => {
    const val = Number(scalarMmPerPx);
    if (!Number.isFinite(val) || val <= 0) {
      setFitError("Enter a positive scalar scale in mm/px.");
      return;
    }
    const cal: CameraCalibrationV2 = {
      calibration_id: `scalar_${val.toFixed(4)}`,
      level: "SCALAR_LEGACY",
      camera_matrix_k: null,
      dist_coeffs: null,
      homography_px_to_mm: null,
      scalar_mm_per_px: val,
      reprojection_rmse_px: null,
      physical_scale_rel_unc:
        tolerancePct.trim() !== "" && Number.isFinite(Number(tolerancePct))
          ? Number(tolerancePct) / 100
          : null,
      plane_label: "scalar_reference",
    };
    onCalibrationSelected(cal);
    onClose();
  };

  const jacobianSummary = activeHomography
    ? computeLocalJacobianFromHomography(nativeWidth * 0.5, nativeHeight * 0.5, activeHomography)
    : null;

  return (
    <dialog
      ref={dialogRef}
      data-testid="calibration-wizard-dialog"
      aria-labelledby="cal-modal-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) onClose();
      }}
    >
      <div className="surface-card rounded-xl shadow-2xl w-[940px] max-w-[96vw] max-h-[90dvh] flex flex-col overflow-hidden text-[var(--text-primary)]">
        {/* Header */}
        <div className="h-12 px-4 border-b border-[var(--border-hairline)] flex items-center justify-between gap-3 shrink-0">
          <div className="flex items-center gap-2">
            <Ruler className="w-4 h-4 text-[var(--accent-degraded)]" />
            <h2 id="cal-modal-title" className="text-sm font-semibold">
              Planar Homography Calibration &amp; Scale Lock
            </h2>
            {activeCalibration && (
              <>
                <span className="px-2 py-0.5 rounded font-sans text-[11px] font-medium border border-[var(--accent-valid)]/30 bg-[var(--accent-valid-dim)] text-[var(--accent-valid)]">
                  {humanizeCalibrationLevel(activeCalibration.level)}
                </span>
                {onClearCalibration && (
                  <button
                    type="button"
                    data-testid="btn-clear-calibration"
                    onClick={() => {
                      setFitResult(null);
                      onClearCalibration();
                    }}
                    className="px-2 py-0.5 rounded font-sans text-[11px] font-medium border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-rose-400 hover:border-rose-400/40 cursor-pointer transition-colors"
                  >
                    Clear
                  </button>
                )}
              </>
            )}
          </div>
          <button
            type="button"
            data-testid="btn-close-cal-wizard"
            onClick={onClose}
            className="p-1.5 rounded-md hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="flex-1 min-h-0 overflow-y-auto p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
          {/* Left: Interactive Canvas + 4x Loupe */}
          <div className="lg:col-span-7 flex flex-col gap-2.5">
            <div className="viewfinder-surface relative rounded-lg border border-[var(--border-hairline)] overflow-hidden">
              <canvas
                ref={stageCanvasRef}
                className="w-full h-auto block cursor-crosshair"
                onMouseDown={(e) => {
                  const pt = toFrameCoords(e.clientX, e.clientY);
                  if (!pt) return;
                  let nearest = -1;
                  let bestD = Infinity;
                  points.forEach((p, idx) => {
                    const d = Math.hypot(Number(p.u) - pt.u, Number(p.v) - pt.v);
                    if (d < bestD) {
                      bestD = d;
                      nearest = idx;
                    }
                  });
                  if (nearest >= 0 && bestD < 28 / fitScale) {
                    setDragIdx(nearest);
                    setSelectedCornerIdx(nearest);
                    setHoverCorner({ idx: nearest, u: pt.u, v: pt.v });
                  }
                }}
                onMouseMove={(e) => {
                  const pt = toFrameCoords(e.clientX, e.clientY);
                  if (!pt) return;
                  if (dragIdx !== null) {
                    setPoints((prev) =>
                      prev.map((row, idx) =>
                        idx === dragIdx
                          ? { ...row, u: String(pt.u), v: String(pt.v) }
                          : row,
                      ),
                    );
                    setHoverCorner({ idx: dragIdx, u: pt.u, v: pt.v });
                  } else if (pt.insideImage) {
                    let nearIdx = 0;
                    let nearDist = Infinity;
                    points.forEach((p, idx) => {
                      const d = Math.hypot(Number(p.u) - pt.u, Number(p.v) - pt.v);
                      if (d < nearDist) {
                        nearDist = d;
                        nearIdx = idx;
                      }
                    });
                    setSelectedCornerIdx(nearIdx);
                    setHoverCorner({ idx: nearIdx, u: pt.u, v: pt.v });
                  } else {
                    // Cursor is over side matte / outside image frame -> keep 4x Loupe locked to active P1-P4 handle
                    setHoverCorner(null);
                  }
                }}
                onMouseUp={() => setDragIdx(null)}
                onMouseLeave={() => {
                  setDragIdx(null);
                  setHoverCorner(null);
                }}
              />
            </div>

            {/* Docked 4x Loupe below Stage Canvas so P1-P4 corners are NEVER obscured */}
            <div className="flex items-center justify-between gap-3 text-xs font-mono text-[var(--text-secondary)]">
              <div
                data-testid="cal-loupe"
                className="rounded-lg border border-[var(--accent-telemetry)]/45 bg-[#0A0B0E] p-1 shadow-lg flex items-center gap-2.5 shrink-0"
              >
                <canvas ref={loupeCanvasRef} width={110} height={110} className="rounded block shrink-0" />
                <div className="flex flex-col gap-0.5 pr-2 text-xs">
                  <span className="text-[var(--accent-telemetry)] font-semibold">
                    4x Loupe · P{(activeLoupeTarget.idx ?? 0) + 1}
                  </span>
                  <span className="text-slate-300 tabular-nums">
                    ({activeLoupeTarget.u.toFixed(1)}, {activeLoupeTarget.v.toFixed(1)}) px
                  </span>
                </div>
              </div>

              <div className="flex flex-col items-start justify-center gap-1 text-left flex-1 min-w-0 max-w-[270px] font-sans">
                <span className="text-xs leading-snug text-[var(--text-secondary)]">
                  Drag P1–P4 handles onto planar fiducials, or enter exact pixel coordinates.
                </span>
                {jacobianSummary && (
                  <span className="font-mono text-xs text-[var(--accent-telemetry)] font-semibold">
                    Center J ≈ {jacobianSummary.effScaleMmPerPx.toFixed(4)} mm/px
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Right: Target Rectangle Specs + Point Table + Status */}
          <div className="lg:col-span-5 flex flex-col gap-3 text-xs">
            {/* Rectangle Dimensions & Optional Target Tolerance */}
            <div className="surface-elevated rounded-lg p-3 grid grid-cols-2 gap-2.5">
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[var(--text-secondary)]">Known Width (mm)</span>
                <input
                  type="number"
                  step="any"
                  value={knownWidthMm}
                  onChange={(e) => applyKnownDimsToRectangle(e.target.value, knownHeightMm)}
                  className="font-mono px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[var(--text-secondary)]">Known Height (mm)</span>
                <input
                  type="number"
                  step="any"
                  value={knownHeightMm}
                  onChange={(e) => applyKnownDimsToRectangle(knownWidthMm, e.target.value)}
                  className="font-mono px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[var(--text-secondary)]">
                  Target Tolerance (%)
                </span>
                <input
                  type="number"
                  step="any"
                  min="0"
                  data-testid="input-cal-tolerance-pct"
                  value={tolerancePct}
                  onChange={(e) => setTolerancePct(e.target.value)}
                  placeholder="Unspecified"
                  className="font-mono px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[11px] text-[var(--text-secondary)]">
                  RMSE Gate (px)
                </span>
                <input
                  type="number"
                  step="0.1"
                  min="0.1"
                  value={maxRmsePx}
                  onChange={(e) => setMaxRmsePx(e.target.value)}
                  className="font-mono px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
              </label>

              <label className="col-span-2 flex flex-col gap-1">
                <span className="text-[11px] text-[var(--text-secondary)]">
                  Calibration ID (optional)
                </span>
                <input
                  type="text"
                  value={calIdInput}
                  onChange={(e) => setCalIdInput(e.target.value)}
                  placeholder="auto-generated planar ID"
                  className="font-mono px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                />
              </label>
            </div>

            {/* P1-P4 Explicit Inputs */}
            <div className="surface-elevated rounded-lg p-2.5">
              <div className="grid grid-cols-[26px_1fr_1fr_1fr_1fr] gap-1 text-xs font-mono text-[var(--text-muted)] pb-1">
                <span>Pt</span>
                <span>u (px)</span>
                <span>v (px)</span>
                <span>X (mm)</span>
                <span>Y (mm)</span>
              </div>
              <div className="space-y-1">
                {points.map((pt, i) => (
                  <div
                    key={i}
                    onFocus={() => {
                      setSelectedCornerIdx(i);
                      setHoverCorner(null);
                    }}
                    className="grid grid-cols-[26px_1fr_1fr_1fr_1fr] gap-1 items-center font-mono text-xs"
                  >
                    <span className="text-[var(--accent-degraded)] font-semibold">P{i + 1}</span>
                    <input
                      data-testid={`cal-row-${i}-u`}
                      value={pt.u}
                      onChange={(e) =>
                        setPoints((prev) =>
                          prev.map((r, idx) => (idx === i ? { ...r, u: e.target.value } : r)),
                        )
                      }
                      className="min-w-0 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    />
                    <input
                      data-testid={`cal-row-${i}-v`}
                      value={pt.v}
                      onChange={(e) =>
                        setPoints((prev) =>
                          prev.map((r, idx) => (idx === i ? { ...r, v: e.target.value } : r)),
                        )
                      }
                      className="min-w-0 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    />
                    <input
                      data-testid={`cal-row-${i}-x`}
                      value={pt.x}
                      onChange={(e) => {
                        const val = e.target.value;
                        setPoints((prev) => {
                          const next = prev.map((r, idx) => (idx === i ? { ...r, x: val } : r));
                          if (i === 1 || i === 2) {
                            const num = Number(val);
                            if (Number.isFinite(num) && num > 0) setKnownWidthMm(val);
                          }
                          return next;
                        });
                      }}
                      className="min-w-0 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    />
                    <input
                      data-testid={`cal-row-${i}-y`}
                      value={pt.y}
                      onChange={(e) => {
                        const val = e.target.value;
                        setPoints((prev) => {
                          const next = prev.map((r, idx) => (idx === i ? { ...r, y: val } : r));
                          if (i === 2 || i === 3) {
                            const num = Number(val);
                            if (Number.isFinite(num) && num > 0) setKnownHeightMm(val);
                          }
                          return next;
                        });
                      }}
                      className="min-w-0 px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    />
                  </div>
                ))}
              </div>
            </div>

            {fitError && (
              <div
                data-testid="cal-wizard-error"
                className="p-2.5 rounded-lg border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[11px] flex items-start gap-2"
              >
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{fitError}</span>
              </div>
            )}

            {visibleFitResult && (
              <div
                data-testid="cal-wizard-status"
                className="p-2.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 text-emerald-400 text-[11px] font-mono flex flex-wrap items-center justify-between gap-2"
              >
                <span className="flex items-center gap-1.5 whitespace-nowrap">
                  <CheckCircle2 className="w-4 h-4 shrink-0" />
                  {humanizeCalibrationLevel(visibleFitResult.cal.level)} · Scale {visibleFitResult.sampleScale.toFixed(4)} mm/px
                </span>
                <div className="flex items-center gap-2">
                  <span className="whitespace-nowrap">
                    RMSE {(visibleFitResult.cal.reprojection_rmse_px ?? 0).toFixed(3)} px
                  </span>
                  <button
                    type="button"
                    data-testid="btn-cal-done-apply"
                    onClick={onClose}
                    className="px-2 py-0.5 rounded bg-emerald-500 text-slate-950 font-sans font-semibold text-[11px] cursor-pointer hover:opacity-90 whitespace-nowrap"
                  >
                    Done &amp; Apply
                  </button>
                </div>
              </div>
            )}

            <div className="flex items-center gap-2">
              <button
                type="button"
                data-testid="btn-fit-planar-homography"
                onClick={handleFitPlanar}
                disabled={fitBusy}
                className="btn-primary-cta flex-1 py-2 px-3 rounded-lg font-semibold text-xs cursor-pointer disabled:opacity-50 flex items-center justify-center gap-1.5"
              >
                {fitBusy && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Fit Planar Homography &amp; Activate
              </button>
            </div>

            {/* Scalar / Saved Calibrations Fallback */}
            <div className="surface-elevated rounded-lg p-2.5 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] text-[var(--text-secondary)]">Scalar fallback (mm/px)</span>
                <div className="flex items-center gap-1.5">
                  <input
                    type="number"
                    step="0.01"
                    value={scalarMmPerPx}
                    onChange={(e) => setScalarMmPerPx(e.target.value)}
                    className="w-20 font-mono text-[11px] px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                  />
                  <button
                    type="button"
                    onClick={handleApplyScalar}
                    className="px-2 py-0.5 rounded border border-[var(--border-strong)] text-[11px] hover:bg-[var(--bg-subtle-hover)] cursor-pointer"
                  >
                    Use Scalar
                  </button>
                </div>
              </div>

              {savedList.length > 0 && (
                <div className="flex items-center justify-between gap-2 pt-1 border-t border-[var(--border-hairline)]">
                  <span className="text-[11px] text-[var(--text-secondary)]">Load saved:</span>
                  <select
                    onChange={(e) => {
                      const match = savedList.find((s) => s.calibration.calibration_id === e.target.value);
                      if (match) {
                        onCalibrationSelected(match.calibration);
                        onClose();
                      }
                    }}
                    defaultValue=""
                    className="flex-1 min-w-0 font-mono text-[11px] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                  >
                    <option value="">Select saved calibration...</option>
                    {savedList.map((item) => (
                      <option key={item.calibration.calibration_id} value={item.calibration.calibration_id}>
                        {item.calibration.calibration_id} ({humanizeCalibrationLevel(item.calibration.level)})
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </dialog>
  );
};
