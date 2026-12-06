"use client";

import React, { useEffect, useId, useMemo, useRef, useState } from "react";
import type { CameraCalibrationV2, StoredCalibrationV2 } from "@/lib/types";
import { api } from "@/lib/api";
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  Grid,
  Loader2,
  Plus,
  Ruler,
  Trash2,
  X,
} from "lucide-react";

interface CalibrationWizardProps {
  isOpen: boolean;
  onClose: () => void;
  previewImageBase64?: string | null;
  nativeWidth: number;
  nativeHeight: number;
  assetId?: string | null;
  presetId?: string | null;
  uploadId?: string | null;
  activeCalibration: CameraCalibrationV2 | null;
  onCalibrationSelected: (cal: CameraCalibrationV2) => void;
}

interface PointRow {
  u_px: string;
  v_px: string;
  x_mm: string;
  y_mm: string;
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
  const invDet = 1 / det;
  return [
    [A * invDet, D * invDet, G * invDet],
    [B * invDet, E * invDet, H * invDet],
    [C * invDet, F * invDet, I * invDet],
  ];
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

export function computeLocalJacobianFromHomography(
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

export const CalibrationWizard: React.FC<CalibrationWizardProps> = ({
  isOpen,
  onClose,
  previewImageBase64,
  nativeWidth,
  nativeHeight,
  assetId,
  presetId,
  uploadId,
  activeCalibration,
  onCalibrationSelected,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const frameBoxRef = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  const calIdInputId = useId();
  const planeLabelId = useId();
  const scalarInputId = useId();
  const boardColsId = useId();
  const boardRowsId = useId();
  const sqSizeId = useId();

  const [savedCalibrations, setSavedCalibrations] = useState<StoredCalibrationV2[]>([]);
  const [selectedIntrinsicsId, setSelectedIntrinsicsId] = useState<string>("");
  const [intrinsicsResult, setIntrinsicsResult] = useState<CameraCalibrationV2 | null>(null);

  // Step 1 Intrinsics parameters
  const [boardCols, setBoardCols] = useState<string>("7");
  const [boardRows, setBoardRows] = useState<string>("5");
  const [squareSizeMm, setSquareSizeMm] = useState<string>("25.0");
  const [isRunningIntrinsics, setIsRunningIntrinsics] = useState<boolean>(false);

  // Step 2 Planar homography inputs
  const [calibrationId, setCalibrationId] = useState<string>(
    () => `cal_planar_${Math.random().toString(36).slice(2, 8)}`,
  );
  const [planeLabel, setPlaneLabel] = useState<string>("primary_machine_plane");
  const [maxRmsePx, setMaxRmsePx] = useState<string>("1.5");
  const [scaleRelUnc, setScaleRelUnc] = useState<string>("");
  const [rows, setRows] = useState<PointRow[]>([
    { u_px: "", v_px: "", x_mm: "0", y_mm: "0" },
    { u_px: "", v_px: "", x_mm: "100", y_mm: "0" },
    { u_px: "", v_px: "", x_mm: "100", y_mm: "100" },
    { u_px: "", v_px: "", x_mm: "0", y_mm: "100" },
  ]);
  const [rectWidthMm, setRectWidthMm] = useState<string>("100");
  const [rectHeightMm, setRectHeightMm] = useState<string>("100");

  // Scalar legacy bypass
  const [scalarMmPerPx, setScalarMmPerPx] = useState<string>("0.25");

  // Computed planar calibration & cursor hover
  const [fitCalibration, setFitCalibration] = useState<CameraCalibrationV2 | null>(
    activeCalibration,
  );
  const [sampleJacobian, setSampleJacobian] = useState<number[][] | null>(null);
  const [sampleScale, setSampleScale] = useState<number | null>(null);
  const [isFittingPlanar, setIsFittingPlanar] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [hoverPx, setHoverPx] = useState<[number, number] | null>(null);

  const activeFitCal = fitCalibration ?? activeCalibration;

  // Manage native modal dialog + light-dismiss fallback
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (isOpen) {
      if (!dialog.open) dialog.showModal();
      let cancelled = false;
      api
        .listCalibrations(assetId || undefined)
        .then((items) => {
          if (!cancelled) setSavedCalibrations(items);
        })
        .catch(() => {});
      return () => {
        cancelled = true;
      };
    } else if (dialog.open) {
      dialog.close();
    }
  }, [isOpen, assetId]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || "closedBy" in HTMLDialogElement.prototype) return;
    let pressedOutside = false;
    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    const onDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) dialog.close();
    };
    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, []);

  const handleImageClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const box = frameBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = Math.max(
      0,
      Math.min(nativeWidth - 1, ((e.clientX - rect.left) / rect.width) * nativeWidth),
    );
    const v = Math.max(
      0,
      Math.min(nativeHeight - 1, ((e.clientY - rect.top) / rect.height) * nativeHeight),
    );
    const uStr = u.toFixed(1);
    const vStr = v.toFixed(1);

    setRows((prev) => {
      const emptyIdx = prev.findIndex((r) => !r.u_px.trim() || !r.v_px.trim());
      if (emptyIdx >= 0) {
        const next = [...prev];
        next[emptyIdx] = { ...next[emptyIdx], u_px: uStr, v_px: vStr };
        return next;
      }
      return [
        ...prev,
        { u_px: uStr, v_px: vStr, x_mm: "0", y_mm: "0" },
      ];
    });
  };

  const handleImageMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const box = frameBoxRef.current;
    if (!box) return;
    const rect = box.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = ((e.clientX - rect.left) / rect.width) * nativeWidth;
    const v = ((e.clientY - rect.top) / rect.height) * nativeHeight;
    setHoverPx([u, v]);
  };

  const handleFillRectangle = () => {
    const w = Number(rectWidthMm);
    const h = Number(rectHeightMm);
    if (!Number.isFinite(w) || w <= 0 || !Number.isFinite(h) || h <= 0) return;
    const coords: Array<[string, string]> = [
      ["0", "0"],
      [String(w), "0"],
      [String(w), String(h)],
      ["0", String(h)],
    ];
    setRows((prev) =>
      prev.map((row, idx) =>
        idx < 4 ? { ...row, x_mm: coords[idx][0], y_mm: coords[idx][1] } : row,
      ),
    );
  };

  const handleRunIntrinsics = async () => {
    try {
      setIsRunningIntrinsics(true);
      setErrorMsg(null);
      setStatusMsg(null);
      const intrId = `intr_${Date.now().toString(36)}`;
      const res = await api.calibrateIntrinsics({
        calibration_id: intrId,
        asset_id: assetId || null,
        preset_id: presetId || null,
        upload_id: uploadId || null,
        board_size: [Number(boardCols) || 7, Number(boardRows) || 5],
        square_size_mm: Number(squareSizeMm) || 25.0,
      });
      setIntrinsicsResult(res.calibration);
      setSelectedIntrinsicsId(res.calibration.calibration_id);
      setStatusMsg(
        `Intrinsics K/D calibrated (RMSE=${res.reprojection_rmse_px?.toFixed(3) ?? "--"} px).`,
      );
      api
        .listCalibrations(assetId || undefined)
        .then(setSavedCalibrations)
        .catch(() => {});
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Intrinsics calibration failed");
    } finally {
      setIsRunningIntrinsics(false);
    }
  };

  const handleFitPlanarHomography = async () => {
    try {
      setIsFittingPlanar(true);
      setErrorMsg(null);
      setStatusMsg(null);

      const imagePts: Array<[number, number]> = [];
      const worldPts: Array<[number, number]> = [];
      for (const row of rows) {
        const u = Number(row.u_px);
        const v = Number(row.v_px);
        const x = Number(row.x_mm);
        const y = Number(row.y_mm);
        if (
          row.u_px.trim() !== "" &&
          row.v_px.trim() !== "" &&
          Number.isFinite(u) &&
          Number.isFinite(v) &&
          Number.isFinite(x) &&
          Number.isFinite(y)
        ) {
          imagePts.push([u, v]);
          worldPts.push([x, y]);
        }
      }

      if (imagePts.length < 4) {
        setErrorMsg("At least 4 non-collinear (u, v) <-> (X, Y) correspondences are required.");
        return;
      }

      const trimmedScaleUnc = scaleRelUnc.trim();
      const parsedScaleUnc =
        trimmedScaleUnc !== "" && Number.isFinite(Number(trimmedScaleUnc))
          ? Number(trimmedScaleUnc)
          : null;

      const res = await api.calibratePlanar({
        calibration_id: calibrationId.trim() || `cal_planar_${Date.now().toString(36)}`,
        asset_id: assetId || null,
        image_points_px: imagePts,
        world_points_mm: worldPts,
        intrinsics_id: selectedIntrinsicsId || null,
        max_reprojection_rmse_px: Number(maxRmsePx) || 1.5,
        physical_scale_rel_unc: parsedScaleUnc,
        plane_label: planeLabel.trim() || "primary_machine_plane",
      });

      setFitCalibration(res.calibration);
      setSampleJacobian(res.sample_jacobian_mm_per_px);
      setSampleScale(res.sample_scale_mm_per_px);
      setStatusMsg(
        `Planar homography fit succeeded (RMSE=${res.calibration.reprojection_rmse_px?.toFixed(3) ?? "--"} px).`,
      );
      onCalibrationSelected(res.calibration);
      api
        .listCalibrations(assetId || undefined)
        .then(setSavedCalibrations)
        .catch(() => {});
    } catch (err: unknown) {
      // Inline HTTP 422 / CalibrationGeometryError display without closing dialog
      setErrorMsg(err instanceof Error ? err.message : "Planar homography calibration failed");
    } finally {
      setIsFittingPlanar(false);
    }
  };

  const handleUsePixelOnly = () => {
    const cal: CameraCalibrationV2 = {
      calibration_id: `cal_pixel_${Date.now().toString(36)}`,
      level: "PIXEL_ONLY",
      physical_scale_rel_unc: null,
      plane_label: "unscaled_pixel_plane",
    };
    setFitCalibration(cal);
    onCalibrationSelected(cal);
    onClose();
  };

  const handleUseScalarLegacy = () => {
    const val = Number(scalarMmPerPx);
    if (!Number.isFinite(val) || val <= 0) {
      setErrorMsg("Enter a positive scalar scale (mm/px).");
      return;
    }
    const trimmedScaleUnc = scaleRelUnc.trim();
    const parsedScaleUnc =
      trimmedScaleUnc !== "" && Number.isFinite(Number(trimmedScaleUnc))
        ? Number(trimmedScaleUnc)
        : null;
    const cal: CameraCalibrationV2 = {
      calibration_id: `cal_scalar_${Date.now().toString(36)}`,
      level: "SCALAR_LEGACY",
      scalar_mm_per_px: val,
      physical_scale_rel_unc: parsedScaleUnc,
      plane_label: planeLabel.trim() || "scalar_legacy_plane",
    };
    setFitCalibration(cal);
    onCalibrationSelected(cal);
    onClose();
  };

  // Hover local Jacobian from active planar calibration
  const hoverJacobian = useMemo(() => {
    if (!hoverPx || !activeFitCal?.homography_px_to_mm) return null;
    return computeLocalJacobianFromHomography(
      hoverPx[0],
      hoverPx[1],
      activeFitCal.homography_px_to_mm,
    );
  }, [hoverPx, activeFitCal]);

  // Projected planar millimeter grid lines over frame using H^-1
  const homographyPxToMm = activeFitCal?.homography_px_to_mm ?? null;
  const projectedGridLines = useMemo(() => {
    if (!homographyPxToMm) return [];
    const invH = invert3x3(homographyPxToMm);
    if (!invH) return [];

    const validWorld = rows
      .map((r) => [Number(r.x_mm), Number(r.y_mm)])
      .filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    const minX = validWorld.length ? Math.min(...validWorld.map((p) => p[0])) : 0;
    const maxX = validWorld.length ? Math.max(...validWorld.map((p) => p[0])) : 100;
    const minY = validWorld.length ? Math.min(...validWorld.map((p) => p[1])) : 0;
    const maxY = validWorld.length ? Math.max(...validWorld.map((p) => p[1])) : 100;
    if (maxX <= minX || maxY <= minY) return [];

    const lines: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    const steps = 4;
    for (let s = 0; s <= steps; s++) {
      const gx = minX + ((maxX - minX) * s) / steps;
      const p0 = projectMmToPx(gx, minY, invH);
      const p1 = projectMmToPx(gx, maxY, invH);
      if (p0 && p1) lines.push({ x1: p0[0], y1: p0[1], x2: p1[0], y2: p1[1] });

      const gy = minY + ((maxY - minY) * s) / steps;
      const q0 = projectMmToPx(minX, gy, invH);
      const q1 = projectMmToPx(maxX, gy, invH);
      if (q0 && q1) lines.push({ x1: q0[0], y1: q0[1], x2: q1[0], y2: q1[1] });
    }
    return lines;
  }, [homographyPxToMm, rows]);

  return (
    <dialog
      ref={dialogRef}
      data-testid="calibration-wizard-dialog"
      aria-labelledby={titleId}
      closedby="any"
      onClose={onClose}
      className="m-auto w-full max-w-5xl max-h-[92vh] overflow-y-auto rounded-xl bg-[#111317] border border-white/[0.12] p-6 pb-7 text-zinc-100 shadow-2xl"
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-4 border-b border-white/[0.08] pb-3.5 mb-4">
        <div>
          <h1 id={titleId} className="text-base font-semibold text-white flex items-center gap-2">
            <Compass className="w-4 h-4 text-sky-400" />
            V2 Geometric Calibration Wizard
          </h1>
          <p className="text-xs text-zinc-400 mt-1">
            Configure camera intrinsics (K/D) and target-plane projective homography{" "}
            <span className="font-mono text-zinc-300">H_px_to_mm</span> with local spatial Jacobian{" "}
            <span className="font-mono text-zinc-300">J_geom(u₀)</span>.
          </p>
        </div>
        <button
          type="button"
          data-testid="btn-close-cal-wizard"
          aria-label="Close calibration wizard"
          onClick={onClose}
          className="p-1.5 rounded-md text-zinc-400 hover:text-white hover:bg-white/[0.06] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Inline error / status messages */}
      {errorMsg && (
        <div
          role="alert"
          data-testid="cal-wizard-error"
          className="mb-4 p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-200 text-xs flex items-start gap-2"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}
      {statusMsg && (
        <div
          data-testid="cal-wizard-status"
          className="mb-4 p-3 rounded-lg bg-emerald-500/10 border border-emerald-500/25 text-emerald-200 text-xs flex items-center gap-2"
        >
          <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
          <span>{statusMsg}</span>
        </div>
      )}

      {/* Bypass / Saved Calibrations Row */}
      <div className="mb-4 p-3.5 rounded-xl bg-[#161920] border border-white/[0.08] flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            data-testid="btn-cal-pixel-only"
            onClick={handleUsePixelOnly}
            className="px-3 py-1.5 rounded-md bg-white/[0.05] hover:bg-white/[0.1] border border-white/[0.1] text-zinc-200 font-medium cursor-pointer"
          >
            Use Pixel-Only (Unscaled px)
          </button>

          <div className="flex items-center gap-1.5 pl-2 border-l border-white/[0.08]">
            <label htmlFor={scalarInputId} className="text-zinc-400">
              Scalar Legacy (mm/px):
            </label>
            <input
              id={scalarInputId}
              type="number"
              step="0.001"
              min="0.0001"
              value={scalarMmPerPx}
              onChange={(e) => setScalarMmPerPx(e.target.value)}
              className="w-24 bg-[#09090b] border border-amber-500/30 rounded px-2 py-1 font-mono text-amber-200"
            />
            <button
              type="button"
              data-testid="btn-cal-scalar-legacy"
              onClick={handleUseScalarLegacy}
              title="Assumes uniform frontoparallel scale; perspective distortion remains unquantified."
              className="px-2.5 py-1.5 rounded-md bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/30 text-amber-300 font-medium cursor-pointer"
            >
              Use Scalar (Unquantified Perspective)
            </button>
          </div>
        </div>

        {savedCalibrations.length > 0 && (
          <div className="flex items-center gap-2">
            <span className="text-zinc-400">Load Saved:</span>
            <select
              aria-label="Load saved calibration"
              value=""
              onChange={(e) => {
                const found = savedCalibrations.find(
                  (c) => c.calibration_id === e.target.value,
                );
                if (found) {
                  setFitCalibration(found.calibration);
                  onCalibrationSelected(found.calibration);
                  setStatusMsg(
                    `Loaded calibration '${found.calibration_id}' (${found.level}).`,
                  );
                }
              }}
              className="bg-[#09090b] border border-white/[0.1] rounded px-2.5 py-1.5 text-zinc-200 font-mono text-[11px]"
            >
              <option value="">Select persisted profile...</option>
              {savedCalibrations.map((c) => (
                <option key={c.calibration_id} value={c.calibration_id}>
                  {c.calibration_id} · {c.level}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* Main Two-Column Stepper */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Interactive Frame Picker + Projected Planar Grid */}
        <div className="lg:col-span-6 flex flex-col gap-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-white flex items-center gap-1.5">
              <Grid className="w-3.5 h-3.5 text-sky-400" />
              Frame 0 Fiducial Picker ({nativeWidth}×{nativeHeight})
            </span>
            <button
              type="button"
              onClick={() =>
                setRows((prev) => prev.map((r) => ({ ...r, u_px: "", v_px: "" })))
              }
              className="text-[11px] text-zinc-400 hover:text-white cursor-pointer"
            >
              Clear Picked Points
            </button>
          </div>

          <div
            ref={frameBoxRef}
            data-testid="cal-wizard-canvas"
            onClick={handleImageClick}
            onMouseMove={handleImageMouseMove}
            onMouseLeave={() => setHoverPx(null)}
            style={{ aspectRatio: `${nativeWidth} / ${nativeHeight}` }}
            className="relative w-full bg-[#070A0F] border border-white/[0.1] rounded-lg overflow-hidden cursor-crosshair select-none"
          >
            {previewImageBase64 ? (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={
                  previewImageBase64.startsWith("data:")
                    ? previewImageBase64
                    : `data:image/png;base64,${previewImageBase64}`
                }
                alt="Calibration frame 0"
                className="absolute inset-0 w-full h-full object-contain pointer-events-none"
              />
            ) : (
              <div className="absolute inset-0 flex items-center justify-center text-xs text-zinc-500">
                Load a video preset or upload clip first
              </div>
            )}

            <svg
              viewBox={`0 0 ${nativeWidth} ${nativeHeight}`}
              className="absolute inset-0 w-full h-full pointer-events-none"
              aria-hidden="true"
            >
              {/* Planar Grid from H^-1 */}
              {projectedGridLines.map((line, i) => (
                <line
                  key={`grid-${i}`}
                  x1={line.x1}
                  y1={line.y1}
                  x2={line.x2}
                  y2={line.y2}
                  stroke="#34D399"
                  strokeOpacity={0.55}
                  strokeWidth={Math.max(1, nativeWidth / 500)}
                  strokeDasharray="4 4"
                />
              ))}

              {/* Correspondence Markers */}
              {rows.map((r, idx) => {
                const u = Number(r.u_px);
                const v = Number(r.v_px);
                if (!r.u_px.trim() || !r.v_px.trim() || !Number.isFinite(u) || !Number.isFinite(v)) {
                  return null;
                }
                const rad = Math.max(5, nativeWidth / 120);
                return (
                  <g key={`pt-${idx}`}>
                    <circle
                      cx={u}
                      cy={v}
                      r={rad}
                      fill="rgba(56, 189, 248, 0.25)"
                      stroke="#38bdf8"
                      strokeWidth={Math.max(1.5, nativeWidth / 400)}
                    />
                    <text
                      x={u + rad + 4}
                      y={v - 4}
                      fill="#38bdf8"
                      fontSize={Math.max(12, nativeWidth / 55)}
                      fontFamily="var(--font-mono)"
                      fontWeight="bold"
                    >
                      P{idx + 1}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Hover Local Jacobian J_geom(u_0) readout */}
          <div className="p-2.5 rounded-lg bg-[#161920] border border-white/[0.08] text-[11px] font-mono flex flex-wrap items-center justify-between gap-2">
            {hoverPx && hoverJacobian ? (
              <>
                <span className="text-sky-300">
                  u₀=({hoverPx[0].toFixed(0)}, {hoverPx[1].toFixed(0)}) px
                </span>
                <span className="text-emerald-300 font-semibold">
                  J_eff = {hoverJacobian.effScaleMmPerPx.toFixed(4)} mm/px
                </span>
                <span className="text-zinc-400">
                  [{hoverJacobian.matrix[0][0].toFixed(4)}, {hoverJacobian.matrix[0][1].toFixed(4)};{" "}
                  {hoverJacobian.matrix[1][0].toFixed(4)}, {hoverJacobian.matrix[1][1].toFixed(4)}]
                </span>
              </>
            ) : activeFitCal?.homography_px_to_mm ? (
              <span className="text-zinc-400">
                Hover over Frame 0 to inspect exact local displacement Jacobian{" "}
                <strong className="text-zinc-200">J_geom(u₀)</strong> mm/px.
              </span>
            ) : (
              <span className="text-zinc-400">
                Click 4+ non-collinear landmarks on Frame 0 or enter exact pixel/mm pairs.
              </span>
            )}
          </div>
        </div>

        {/* Right: Step 1 Intrinsics + Step 2 Correspondences Table */}
        <div className="lg:col-span-6 flex flex-col gap-4 text-xs">
          {/* Step 1: Optional Checkerboard Intrinsics */}
          <div className="p-3.5 rounded-xl bg-[#161920] border border-white/[0.08] flex flex-col gap-2.5">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-white">
                Step 1 · Camera Intrinsics K &amp; Distortion D (Optional)
              </span>
              {intrinsicsResult && (
                <span className="px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 font-mono text-[10px]">
                  Active · {intrinsicsResult.calibration_id}
                </span>
              )}
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor={boardColsId} className="text-[10px] text-zinc-400 block mb-1">
                  Inner Cols
                </label>
                <input
                  id={boardColsId}
                  type="number"
                  min={2}
                  value={boardCols}
                  onChange={(e) => setBoardCols(e.target.value)}
                  className="w-full bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label htmlFor={boardRowsId} className="text-[10px] text-zinc-400 block mb-1">
                  Inner Rows
                </label>
                <input
                  id={boardRowsId}
                  type="number"
                  min={2}
                  value={boardRows}
                  onChange={(e) => setBoardRows(e.target.value)}
                  className="w-full bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label htmlFor={sqSizeId} className="text-[10px] text-zinc-400 block mb-1">
                  Square (mm)
                </label>
                <input
                  id={sqSizeId}
                  type="number"
                  step="0.5"
                  min={0.1}
                  value={squareSizeMm}
                  onChange={(e) => setSquareSizeMm(e.target.value)}
                  className="w-full bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 font-mono text-zinc-100"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <select
                aria-label="Reuse existing intrinsics calibration"
                value={selectedIntrinsicsId}
                onChange={(e) => setSelectedIntrinsicsId(e.target.value)}
                className="bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 text-[11px] font-mono text-zinc-300 max-w-[210px]"
              >
                <option value="">No lens intrinsics (direct planar)</option>
                {savedCalibrations
                  .filter((c) => Boolean(c.calibration.camera_matrix_k))
                  .map((c) => (
                    <option key={c.calibration_id} value={c.calibration_id}>
                      {c.calibration_id} (K/D)
                    </option>
                  ))}
              </select>

              <button
                type="button"
                disabled={isRunningIntrinsics}
                onClick={handleRunIntrinsics}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.12] text-zinc-200 font-medium cursor-pointer disabled:opacity-40"
              >
                {isRunningIntrinsics && <Loader2 className="w-3 h-3 animate-spin" />}
                Calibrate Checkerboard K/D
              </button>
            </div>
          </div>

          {/* Step 2: Planar Homography Correspondences */}
          <div className="p-3.5 rounded-xl bg-[#161920] border border-white/[0.08] flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-white flex items-center gap-1.5">
                <Ruler className="w-3.5 h-3.5 text-sky-400" />
                Step 2 · Planar Homography Correspondences (4+ Points)
              </span>
              <button
                type="button"
                onClick={() =>
                  setRows((prev) => [
                    ...prev,
                    { u_px: "", v_px: "", x_mm: "0", y_mm: "0" },
                  ])
                }
                className="inline-flex items-center gap-1 px-2 py-1 rounded bg-white/[0.05] hover:bg-white/[0.1] text-[11px] text-zinc-200 cursor-pointer"
              >
                <Plus className="w-3 h-3" /> Add Point
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor={calIdInputId} className="text-[10px] text-zinc-400 block mb-1">
                  Calibration ID
                </label>
                <input
                  id={calIdInputId}
                  type="text"
                  value={calibrationId}
                  onChange={(e) => setCalibrationId(e.target.value)}
                  className="w-full bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 font-mono text-zinc-100"
                />
              </div>
              <div>
                <label htmlFor={planeLabelId} className="text-[10px] text-zinc-400 block mb-1">
                  Plane Label
                </label>
                <input
                  id={planeLabelId}
                  type="text"
                  value={planeLabel}
                  onChange={(e) => setPlaneLabel(e.target.value)}
                  className="w-full bg-[#09090b] border border-white/[0.1] rounded px-2 py-1 font-mono text-zinc-100"
                />
              </div>
            </div>

            {/* Rectangle Quick Fill Helper */}
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-zinc-400 bg-[#09090b]/60 p-2 rounded border border-white/[0.06]">
              <span>Rect W×H (mm):</span>
              <input
                type="number"
                aria-label="Rectangle width mm"
                value={rectWidthMm}
                onChange={(e) => setRectWidthMm(e.target.value)}
                className="w-16 bg-[#111317] border border-white/[0.1] rounded px-1.5 py-0.5 font-mono text-zinc-100"
              />
              <span>×</span>
              <input
                type="number"
                aria-label="Rectangle height mm"
                value={rectHeightMm}
                onChange={(e) => setRectHeightMm(e.target.value)}
                className="w-16 bg-[#111317] border border-white/[0.1] rounded px-1.5 py-0.5 font-mono text-zinc-100"
              />
              <button
                type="button"
                onClick={handleFillRectangle}
                className="ml-auto px-2 py-0.5 rounded bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/30 text-sky-300 cursor-pointer"
              >
                Fill 4 Rect Corners
              </button>
            </div>

            {/* Table */}
            <div className="overflow-x-auto max-h-40 overflow-y-auto border border-white/[0.06] rounded-lg">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="bg-[#09090b] text-zinc-400 sticky top-0">
                  <tr>
                    <th className="py-1.5 px-2">#</th>
                    <th className="py-1.5 px-2">u (px)</th>
                    <th className="py-1.5 px-2">v (px)</th>
                    <th className="py-1.5 px-2">X (mm)</th>
                    <th className="py-1.5 px-2">Y (mm)</th>
                    <th className="py-1.5 px-2"></th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/[0.05]">
                  {rows.map((row, idx) => (
                    <tr key={idx}>
                      <td className="py-1 px-2 text-sky-300 font-semibold">P{idx + 1}</td>
                      <td className="py-1 px-1">
                        <input
                          type="number"
                          step="0.1"
                          data-testid={`cal-row-${idx}-u`}
                          value={row.u_px}
                          onChange={(e) =>
                            setRows((prev) =>
                              prev.map((r, i) => (i === idx ? { ...r, u_px: e.target.value } : r)),
                            )
                          }
                          className="w-16 bg-[#09090b] border border-white/[0.1] rounded px-1.5 py-0.5 text-zinc-100"
                        />
                      </td>
                      <td className="py-1 px-1">
                        <input
                          type="number"
                          step="0.1"
                          data-testid={`cal-row-${idx}-v`}
                          value={row.v_px}
                          onChange={(e) =>
                            setRows((prev) =>
                              prev.map((r, i) => (i === idx ? { ...r, v_px: e.target.value } : r)),
                            )
                          }
                          className="w-16 bg-[#09090b] border border-white/[0.1] rounded px-1.5 py-0.5 text-zinc-100"
                        />
                      </td>
                      <td className="py-1 px-1">
                        <input
                          type="number"
                          step="0.1"
                          data-testid={`cal-row-${idx}-x`}
                          value={row.x_mm}
                          onChange={(e) =>
                            setRows((prev) =>
                              prev.map((r, i) => (i === idx ? { ...r, x_mm: e.target.value } : r)),
                            )
                          }
                          className="w-16 bg-[#09090b] border border-white/[0.1] rounded px-1.5 py-0.5 text-emerald-200"
                        />
                      </td>
                      <td className="py-1 px-1">
                        <input
                          type="number"
                          step="0.1"
                          data-testid={`cal-row-${idx}-y`}
                          value={row.y_mm}
                          onChange={(e) =>
                            setRows((prev) =>
                              prev.map((r, i) => (i === idx ? { ...r, y_mm: e.target.value } : r)),
                            )
                          }
                          className="w-16 bg-[#09090b] border border-white/[0.1] rounded px-1.5 py-0.5 text-emerald-200"
                        />
                      </td>
                      <td className="py-1 px-1 text-right">
                        {rows.length > 4 && (
                          <button
                            type="button"
                            aria-label={`Remove point P${idx + 1}`}
                            onClick={() => setRows((prev) => prev.filter((_, i) => i !== idx))}
                            className="p-1 text-zinc-500 hover:text-rose-400 cursor-pointer"
                          >
                            <Trash2 className="w-3 h-3" />
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-2 gap-2 text-[11px]">
              <label className="flex items-center justify-between gap-2 bg-[#09090b]/50 px-2 py-1 rounded border border-white/[0.06]">
                <span className="text-zinc-400">RMSE Gate (px):</span>
                <input
                  type="number"
                  step="0.1"
                  min="0.1"
                  value={maxRmsePx}
                  onChange={(e) => setMaxRmsePx(e.target.value)}
                  className="w-16 bg-[#111317] border border-white/[0.1] rounded px-1.5 py-0.5 font-mono text-zinc-100"
                />
              </label>
              <label className="flex items-center justify-between gap-2 bg-[#09090b]/50 px-2 py-1 rounded border border-white/[0.06]">
                <span className="text-zinc-400">Scale Rel Unc:</span>
                <input
                  type="number"
                  step="0.005"
                  min="0"
                  placeholder="Unspecified"
                  value={scaleRelUnc}
                  onChange={(e) => setScaleRelUnc(e.target.value)}
                  className="w-24 bg-[#111317] border border-white/[0.1] rounded px-1.5 py-0.5 font-mono text-zinc-100 placeholder:text-zinc-600"
                />
              </label>
            </div>

            {sampleJacobian && sampleScale != null && (
              <div className="p-2.5 rounded-lg bg-emerald-950/25 border border-emerald-500/25 font-mono text-[11px] text-emerald-200 flex items-center justify-between">
                <span>Centroid Scale: {sampleScale.toFixed(4)} mm/px</span>
                <span className="text-zinc-300">
                  RMSE: {activeFitCal?.reprojection_rmse_px?.toFixed(3) ?? "--"} px
                </span>
              </div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={onClose}
                className="px-3 py-1.5 rounded-md border border-white/[0.1] text-zinc-300 hover:text-white cursor-pointer"
              >
                Done
              </button>
              <button
                type="button"
                data-testid="btn-fit-planar-homography"
                disabled={isFittingPlanar}
                onClick={handleFitPlanarHomography}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold cursor-pointer disabled:opacity-40"
              >
                {isFittingPlanar && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Fit Planar Homography
              </button>
            </div>
          </div>
        </div>
      </div>
    </dialog>
  );
};
