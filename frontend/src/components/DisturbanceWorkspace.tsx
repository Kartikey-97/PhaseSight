"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  CameraCalibrationV2,
  DisturbanceConfigV3,
  DisturbanceExperimentResultV3,
  DisturbanceSweepParamV3,
  OperatingBoundaryCurveV3,
  Preset,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { api } from "@/lib/api";
import { AlertTriangle, FlaskConical, Loader2, Lock, Play, ShieldCheck } from "lucide-react";
import { InfoTip } from "./InfoTip";
import { humanizeGateNotice } from "@/lib/labels";

interface DisturbanceWorkspaceProps {
  presets: Preset[];
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  sensors: VirtualSensorSpecV2[];
  activeCalibration: CameraCalibrationV2 | null;
  experimentResult: DisturbanceExperimentResultV3 | null;
  onExperimentResultChange: (res: DisturbanceExperimentResultV3 | null) => void;
  boundaryCurve: OperatingBoundaryCurveV3 | null;
  onBoundaryCurveChange: (curve: OperatingBoundaryCurveV3 | null) => void;
  config?: DisturbanceConfigV3;
  onConfigChange?: (cfg: DisturbanceConfigV3) => void;
  sweepParam?: DisturbanceSweepParamV3;
  onSweepParamChange?: (param: DisturbanceSweepParamV3) => void;
  theme?: "dark" | "light";
}

const DEFAULT_CONFIG: DisturbanceConfigV3 = {
  camera_shake_px: 0,
  camera_roll_deg: 0,
  blur_sigma_px: 0,
  lighting_flicker_amp: 0,
  frame_drop_rate: 0,
  rolling_shutter_row_us: null,
  seed: 42,
};

const DISTURBANCE_REF_CALIBRATION: CameraCalibrationV2 = {
  calibration_id: "disturbance_lab_ref_planar",
  level: "PLANAR_CALIBRATED",
  camera_matrix_k: null,
  dist_coeffs: null,
  homography_px_to_mm: [
    [0.25, 0.0, 0.0],
    [0.0, 0.25, 0.0],
    [0.0, 0.0, 1.0],
  ],
  scalar_mm_per_px: null,
  reprojection_rmse_px: 0.25,
  physical_scale_rel_unc: 0.01,
  plane_label: "disturbance_reference_plane",
};

const SWEEP_GRIDS: Record<DisturbanceSweepParamV3, number[]> = {
  camera_shake_px: [0, 2, 4, 6, 9, 12],
  camera_roll_deg: [0, 0.5, 1.0, 2.0, 3.0, 4.0],
  blur_sigma_px: [0, 1.0, 2.0, 3.0, 4.0],
  lighting_flicker_amp: [0, 0.08, 0.16, 0.25, 0.35],
  frame_drop_rate: [0, 0.1, 0.25, 0.45, 0.65],
  rolling_shutter_row_us: [10, 25, 50, 80, 110],
};

export const DisturbanceWorkspace: React.FC<DisturbanceWorkspaceProps> = ({
  presets,
  selectedPresetId,
  onSelectPresetId,
  sensors,
  activeCalibration,
  experimentResult,
  onExperimentResultChange,
  boundaryCurve,
  onBoundaryCurveChange,
  config: controlledConfig,
  onConfigChange,
  sweepParam: controlledSweepParam,
  onSweepParamChange,
  theme = "dark",
}) => {
  const curveWrapRef = useRef<HTMLDivElement | null>(null);
  const curveCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewWrapRef = useRef<HTMLDivElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const inFlightSingleRef = useRef<boolean>(false);

  const [internalConfig, setInternalConfig] = useState<DisturbanceConfigV3>(DEFAULT_CONFIG);
  const config = controlledConfig ?? internalConfig;
  const setConfig = (
    updater: DisturbanceConfigV3 | ((prev: DisturbanceConfigV3) => DisturbanceConfigV3),
  ) => {
    const next = typeof updater === "function" ? updater(config) : updater;
    if (onConfigChange) onConfigChange(next);
    else setInternalConfig(next);
  };
  const [lastVerifiedCfgKey, setLastVerifiedCfgKey] = useState<string | null>(null);
  const [internalSweepParam, setInternalSweepParam] =
    useState<DisturbanceSweepParamV3>("camera_roll_deg");
  const sweepParam = controlledSweepParam ?? internalSweepParam;
  const setSweepParam = (next: DisturbanceSweepParamV3) => {
    if (onSweepParamChange) onSweepParamChange(next);
    else setInternalSweepParam(next);
  };
  const [busySingle, setBusySingle] = useState<boolean>(false);
  const [busySweep, setBusySweep] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [curveSize, setCurveSize] = useState<{ w: number; h: number }>({ w: 460, h: 240 });
  const [previewSize, setPreviewSize] = useState<{ w: number; h: number }>({ w: 560, h: 300 });
  const [presetDims, setPresetDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });
  const [cleanPreviewImg, setCleanPreviewImg] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .getPreview({ preset_id: selectedPresetId })
      .then((res) => {
        if (cancelled) return;
        setPresetDims({
          w: res.frame_width || res.width || 640,
          h: res.frame_height || res.height || 480,
        });
        const rawB64 = res.preview_image_base64 || res.preview_png_base64;
        if (rawB64) {
          const img = new Image();
          img.onload = () => {
            if (!cancelled) setCleanPreviewImg(img);
          };
          img.src = rawB64.startsWith("data:")
            ? rawB64
            : `data:image/png;base64,${rawB64}`;
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedPresetId]);

  const selectedPresetMeta = useMemo(
    () => presets.find((p) => p.preset_id === selectedPresetId) || null,
    [presets, selectedPresetId],
  );

  // Always match the selected Disturbance preset's curated ROIs first (never leak another clip's ROIs)
  const effectiveSensors = useMemo(() => {
    if (selectedPresetMeta?.default_sensors && selectedPresetMeta.default_sensors.length > 0) {
      return selectedPresetMeta.default_sensors;
    }
    if (selectedPresetMeta?.default_target_roi || selectedPresetMeta?.default_anchor_roi) {
      const tRoi = selectedPresetMeta.default_target_roi || {
        x: Math.round(presetDims.w * 0.48),
        y: Math.round(presetDims.h * 0.3),
        width: 64,
        height: 64,
      };
      const aRoi = selectedPresetMeta.default_anchor_roi || {
        x: Math.round(presetDims.w * 0.12),
        y: Math.round(presetDims.h * 0.28),
        width: 64,
        height: 64,
      };
      return [
        {
          sensor_id: "T1",
          label: "Disturbance Target",
          role: "TARGET" as const,
          asset_id: "default_asset",
          bbox_xywh: [tRoi.x, tRoi.y, Math.min(64, tRoi.width), Math.min(64, tRoi.height)] as [
            number,
            number,
            number,
            number,
          ],
          ref_center_px: [
            tRoi.x + Math.min(64, tRoi.width) / 2,
            tRoi.y + Math.min(64, tRoi.height) / 2,
          ] as [number, number],
          tracker_algo: "AUTO" as const,
          dof_mode: "2D_FULL" as const,
          plane_relation: "UNKNOWN_DEPTH" as const,
        },
        {
          sensor_id: "A1",
          label: "Disturbance Anchor",
          role: "STATIC_ANCHOR" as const,
          asset_id: "default_asset",
          bbox_xywh: [aRoi.x, aRoi.y, Math.min(64, aRoi.width), Math.min(64, aRoi.height)] as [
            number,
            number,
            number,
            number,
          ],
          ref_center_px: [
            aRoi.x + Math.min(64, aRoi.width) / 2,
            aRoi.y + Math.min(64, aRoi.height) / 2,
          ] as [number, number],
          tracker_algo: "AUTO" as const,
          dof_mode: "2D_FULL" as const,
          plane_relation: "COPLANAR_VERIFIED" as const,
        },
      ];
    }
    const fits =
      sensors.length > 0 &&
      sensors.every((s) => {
        const [bx, by, bw, bh] = s.bbox_xywh;
        return bx >= 0 && by >= 0 && bx + bw <= presetDims.w && by + bh <= presetDims.h;
      });
    return fits ? sensors : [];
  }, [selectedPresetMeta, presetDims, sensors]);

  const effectiveDisturbanceCal = useMemo(
    () =>
      selectedPresetMeta?.default_calibration ??
      activeCalibration ??
      DISTURBANCE_REF_CALIBRATION,
    [selectedPresetMeta, activeCalibration],
  );

  useEffect(() => {
    const el = curveWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 20 && e.contentRect.height > 20) {
          setCurveSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const el = previewWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 20 && e.contentRect.height > 20) {
          setPreviewSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const currentCfgKey = useMemo(() => JSON.stringify(config), [config]);
  const resultCfgKey = useMemo(
    () => (experimentResult?.config ? JSON.stringify(experimentResult.config) : null),
    [experimentResult],
  );
  const showBackendResultImage = Boolean(
    experimentResult?.preview_corrupted_jpeg_b64 &&
      (lastVerifiedCfgKey === currentCfgKey || resultCfgKey === currentCfgKey),
  );

  // Instant 0 ms interactive client-side disturbance canvas renderer
  useEffect(() => {
    if (showBackendResultImage) return;
    const canvas = previewCanvasRef.current;
    const img = cleanPreviewImg;
    if (!canvas || !img) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const cw = Math.max(120, previewSize.w);
    const ch = Math.max(120, previewSize.h);
    canvas.width = cw * dpr;
    canvas.height = ch * dpr;

    let rafId = 0;
    const renderFrame = (timeMs: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      const scale = Math.min(cw / Math.max(1, img.width), ch / Math.max(1, img.height));
      const dw = img.width * scale;
      const dh = img.height * scale;
      const dx0 = (cw - dw) * 0.5;
      const dy0 = (ch - dh) * 0.5;

      const phase = (timeMs / 1000) * Math.PI * 2;
      const shakeOffsetX =
        config.camera_shake_px > 0
          ? Math.sin(phase * 3.1) * config.camera_shake_px * scale * 0.85
          : 0;
      const shakeOffsetY =
        config.camera_shake_px > 0
          ? Math.cos(phase * 2.4) * config.camera_shake_px * scale * 0.65
          : 0;
      const rollRad = (config.camera_roll_deg * Math.PI) / 180;
      const rsShearPx =
        config.rolling_shutter_row_us != null && config.rolling_shutter_row_us > 0
          ? Math.min(28, (config.rolling_shutter_row_us / 120) * 18) * Math.sin(phase * 1.4)
          : 0;

      ctx.save();
      const blurPx = Math.max(0, config.blur_sigma_px * 0.9);
      const brightPct =
        config.lighting_flicker_amp > 0
          ? Math.max(35, 100 - config.lighting_flicker_amp * 140 + Math.sin(phase * 5.0) * config.lighting_flicker_amp * 35)
          : 100;
      ctx.filter = `blur(${blurPx.toFixed(1)}px) brightness(${brightPct.toFixed(0)}%)`;

      const cx = cw * 0.5;
      const cy = ch * 0.5;
      ctx.translate(cx + shakeOffsetX, cy + shakeOffsetY);
      ctx.rotate(rollRad);

      if (Math.abs(rsShearPx) > 0.25) {
        const bands = 14;
        const srcBandH = img.height / bands;
        const dstBandH = dh / bands;
        for (let b = 0; b < bands; b++) {
          const normY = b / Math.max(1, bands - 1) - 0.5;
          const rowShift = normY * rsShearPx * 2;
          ctx.drawImage(
            img,
            0,
            b * srcBandH,
            img.width,
            srcBandH,
            -dw * 0.5 + rowShift,
            -dh * 0.5 + b * dstBandH,
            dw,
            dstBandH + 0.6,
          );
        }
      } else {
        ctx.drawImage(img, -dw * 0.5, -dh * 0.5, dw, dh);
      }

      if (config.camera_shake_px >= 1.0) {
        ctx.globalAlpha = 0.26;
        ctx.drawImage(
          img,
          -dw * 0.5 - shakeOffsetX * 1.35,
          -dh * 0.5 - shakeOffsetY * 1.35,
          dw,
          dh,
        );
      }
      ctx.restore();

      // Synthetic grain overlay when light flicker / gain drop is elevated
      if (config.lighting_flicker_amp >= 0.05) {
        ctx.save();
        ctx.fillStyle = theme === "light" ? "rgba(15, 23, 42, 0.14)" : "rgba(255, 255, 255, 0.10)";
        const dots = Math.min(260, Math.round(config.lighting_flicker_amp * 550));
        for (let i = 0; i < dots; i++) {
          const px = dx0 + (((i * 97 + Math.round(timeMs * 0.2)) % 997) / 997) * dw;
          const py = dy0 + (((i * 193 + Math.round(timeMs * 0.15)) % 991) / 991) * dh;
          ctx.fillRect(px, py, 1.5, 1.5);
        }
        ctx.restore();
      }

      if (
        config.camera_shake_px > 0 ||
        config.lighting_flicker_amp > 0 ||
        (config.rolling_shutter_row_us ?? 0) > 0
      ) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    renderFrame(performance.now());
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [cleanPreviewImg, config, previewSize, showBackendResultImage, theme]);

  const runSingle = async (overrideCfg?: DisturbanceConfigV3) => {
    if (inFlightSingleRef.current) return;
    if (effectiveSensors.length === 0) {
      setErrorMsg("At least one target sensor is required (click AutoMesh first).");
      return;
    }
    const cfg = overrideCfg || config;
    const cfgKey = JSON.stringify(cfg);
    inFlightSingleRef.current = true;
    setBusySingle(true);
    setErrorMsg(null);
    try {
      const resp = await api.runDisturbanceLab({
        preset_id: selectedPresetId,
        sensors: effectiveSensors,
        calibration: effectiveDisturbanceCal,
        fps_override: selectedPresetMeta?.recommended_fps_override ?? undefined,
        nominal_rpm: selectedPresetMeta?.recommended_nominal_rpm ?? undefined,
        exposure_us: selectedPresetMeta?.recommended_exposure_us ?? 500,
        max_frames: 72,
        nperseg: 64,
        config: cfg,
      });
      if (resp.result) {
        setLastVerifiedCfgKey(cfgKey);
        onExperimentResultChange(resp.result);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Disturbance injection failed.");
    } finally {
      inFlightSingleRef.current = false;
      setBusySingle(false);
    }
  };

  const runSweep = async () => {
    if (effectiveSensors.length === 0) {
      setErrorMsg("At least one target sensor is required (click AutoMesh first).");
      return;
    }
    setBusySweep(true);
    setErrorMsg(null);
    try {
      const resp = await api.runDisturbanceLab({
        preset_id: selectedPresetId,
        sensors: effectiveSensors,
        calibration: effectiveDisturbanceCal,
        fps_override: selectedPresetMeta?.recommended_fps_override ?? undefined,
        nominal_rpm: selectedPresetMeta?.recommended_nominal_rpm ?? undefined,
        exposure_us: selectedPresetMeta?.recommended_exposure_us ?? 500,
        max_frames: 72,
        nperseg: 64,
        config: DEFAULT_CONFIG,
        sweep_param: sweepParam,
        sweep_values: SWEEP_GRIDS[sweepParam],
      });
      if (resp.sweep) onBoundaryCurveChange(resp.sweep);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Operating boundary sweep failed.");
    } finally {
      setBusySweep(false);
    }
  };

  // Draw Operating Boundary Curve (Canvas 2D)
  useEffect(() => {
    const canvas = curveCanvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const { w, h } = curveSize;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const pad = { l: 44, r: 16, t: 18, b: 28 };
    const pw = Math.max(40, w - pad.l - pad.r);
    const ph = Math.max(40, h - pad.t - pad.b);

    const pts = boundaryCurve?.points || [];
    const maxX = pts.length > 0 ? Math.max(...pts.map((p) => p.param_value), 1) : 10;
    const minX = pts.length > 0 ? Math.min(...pts.map((p) => p.param_value), 0) : 0;
    const maxY =
      pts.length > 0
        ? Math.max(...pts.map((p) => p.rms_error_px ?? 0), 0.2) * 1.2
        : 1.0;

    const xOf = (v: number) => pad.l + ((v - minX) / Math.max(1e-6, maxX - minX)) * pw;
    const yOf = (e: number) => pad.t + (1 - Math.min(1, e / Math.max(1e-6, maxY))) * ph;

    // Background regime bands by swept validity state
    if (pts.length > 1) {
      for (let i = 0; i < pts.length; i++) {
        const x0 =
          i === 0 ? pad.l : 0.5 * (xOf(pts[i - 1].param_value) + xOf(pts[i].param_value));
        const x1 =
          i === pts.length - 1
            ? pad.l + pw
            : 0.5 * (xOf(pts[i].param_value) + xOf(pts[i + 1].param_value));
        const st = pts[i].perturbed_validity_state;
        ctx.fillStyle =
          st === "VALID"
            ? isLight
              ? "rgba(16, 185, 129, 0.14)"
              : "rgba(16, 185, 129, 0.12)"
            : st === "DEGRADED"
              ? isLight
                ? "rgba(245, 158, 11, 0.16)"
                : "rgba(245, 158, 11, 0.14)"
              : isLight
                ? "rgba(239, 68, 68, 0.16)"
                : "rgba(239, 68, 68, 0.16)";
        ctx.fillRect(x0, pad.t, Math.max(1, x1 - x0), ph);
      }
    }

    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.14)" : "rgba(255,255,255,0.12)";
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.font = "10px monospace";
    ctx.fillStyle = isLight ? "#475569" : "#94A3B8";
    ctx.fillText(`${maxY.toFixed(2)}`, 4, pad.t + 8);
    ctx.fillText("0.00", 8, pad.t + ph);

    if (pts.length > 0) {
      // RMSE polyline
      ctx.strokeStyle = isLight ? "#0284C7" : "#38BDF8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const x = xOf(p.param_value);
        const y = yOf(p.rms_error_px ?? 0);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      // Valid / Degraded / Rejected colored nodes
      pts.forEach((p) => {
        const x = xOf(p.param_value);
        const y = yOf(p.rms_error_px ?? 0);
        const st = p.perturbed_validity_state;
        ctx.fillStyle =
          st === "VALID" ? "#10B981" : st === "DEGRADED" ? "#F59E0B" : "#EF4444";
        ctx.strokeStyle = isLight ? "#FFFFFF" : "#0A0B0E";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = isLight ? "#334155" : "#CBD5E1";
        ctx.fillText(String(p.param_value), Math.max(pad.l, Math.min(w - 28, x - 8)), h - 10);
      });
    } else {
      ctx.fillStyle = "#64748B";
      ctx.fillText("Run Boundary Sweep to chart VALID → DEGRADED → REJECTED threshold", pad.l + 12, pad.t + ph * 0.5);
    }
  }, [boundaryCurve, curveSize, theme]);

  const isLocked =
    experimentResult != null &&
    experimentResult.perturbed_validity_state === "REJECTED";

  const corruptedSrc = useMemo(() => {
    const b64 = experimentResult?.preview_corrupted_jpeg_b64;
    if (!b64) return null;
    return b64.startsWith("data:") ? b64 : `data:image/jpeg;base64,${b64}`;
  }, [experimentResult]);

  return (
    <div
      data-testid="disturbance-workspace"
      className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden"
    >
      {/* LEFT PANE: Corrupted Frame Preview + 6 Physical Sliders */}
      <section className="lg:w-[54%] flex flex-col min-h-0 min-w-0 border-r border-[var(--border-hairline)] overflow-hidden">
        {/* Flat Unboxed Hairline Toolbar matching Inspect */}
        <div className="border-b border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-[var(--accent-telemetry)]" />
            <select
              data-testid="select-disturbance-preset"
              value={selectedPresetId}
              onChange={(e) => {
                onSelectPresetId(e.target.value);
                setLastVerifiedCfgKey(null);
                onExperimentResultChange(null);
                onBoundaryCurveChange(null);
              }}
              className="h-8 font-sans text-[12.5px] font-medium px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] text-[var(--text-primary)] max-w-[210px] truncate cursor-pointer transition-colors"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {(() => {
              const quickPresets = [
                { tid: "btn-reset-disturbance", label: "Healthy", cfg: DEFAULT_CONFIG },
                { tid: "btn-preset-shake", label: "Shake", cfg: { ...DEFAULT_CONFIG, camera_shake_px: 3.5 } },
                { tid: "btn-preset-roll", label: "Roll", cfg: { ...DEFAULT_CONFIG, camera_roll_deg: 3.5 } },
                { tid: "btn-preset-blur", label: "Blur", cfg: { ...DEFAULT_CONFIG, blur_sigma_px: 4.0 } },
                { tid: "btn-preset-lowlight", label: "Low Light", cfg: { ...DEFAULT_CONFIG, lighting_flicker_amp: 0.45 } },
              ] as const;
              const activeIdx = quickPresets.findIndex(
                (q) =>
                  Math.abs(q.cfg.camera_shake_px - config.camera_shake_px) < 0.05 &&
                  Math.abs(q.cfg.camera_roll_deg - config.camera_roll_deg) < 0.05 &&
                  Math.abs(q.cfg.blur_sigma_px - config.blur_sigma_px) < 0.05 &&
                  Math.abs(q.cfg.lighting_flicker_amp - config.lighting_flicker_amp) < 0.01 &&
                  config.frame_drop_rate === 0 &&
                  config.rolling_shutter_row_us == null,
              );
              return (
                <div className="relative grid grid-cols-5 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                  {activeIdx >= 0 && (
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(20%-1px)] rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] transition-transform duration-200 ease-out"
                      style={{ transform: `translateX(${activeIdx * 100}%)` }}
                    />
                  )}
                  {quickPresets.map((qp, idx) => (
                    <button
                      key={qp.tid}
                      type="button"
                      data-testid={qp.tid}
                      disabled={busySingle}
                      onClick={() => {
                        setConfig(qp.cfg);
                        runSingle(qp.cfg);
                      }}
                      className={`relative z-10 px-2 py-1 rounded text-[11.5px] font-sans font-medium whitespace-nowrap cursor-pointer disabled:opacity-50 transition-colors ${
                        activeIdx === idx
                          ? "text-[var(--accent-telemetry)] font-semibold"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {qp.label}
                    </button>
                  ))}
                </div>
              );
            })()}

            <button
              type="button"
              data-testid="btn-trigger-rejection"
              disabled={busySingle}
              onClick={() => {
                const heavy: DisturbanceConfigV3 = {
                  camera_shake_px: 10.0,
                  camera_roll_deg: 2.0,
                  blur_sigma_px: 2.8,
                  lighting_flicker_amp: 0.15,
                  frame_drop_rate: 0.35,
                  rolling_shutter_row_us: 85.0,
                  seed: 42,
                };
                setConfig(heavy);
                runSingle(heavy);
              }}
              className="h-8 px-2.5 rounded-md border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[12px] font-medium cursor-pointer hover:bg-rose-500/20 disabled:opacity-50"
            >
              Trigger Rejection
            </button>

            <button
              type="button"
              data-testid="btn-run-disturbance-single"
              onClick={() => runSingle()}
              disabled={busySingle}
              className={`h-8 flex items-center gap-1.5 px-3 rounded-md bg-[var(--accent-telemetry)] font-semibold text-[13px] cursor-pointer hover:opacity-90 disabled:opacity-50 ${
                theme === "light" ? "text-white" : "text-slate-950"
              }`}
            >
              {busySingle ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>Inject &amp; Test</span>
            </button>
          </div>
        </div>

        <div className="flex-1 min-h-0 flex flex-col p-3 gap-2.5 overflow-hidden">

        {errorMsg && (
          <div className="px-3 py-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[11px] shrink-0">
            {errorMsg}
          </div>
        )}

        {/* Corrupted Optical Preview mounted in Recessed Bench Well */}
        <div
          ref={previewWrapRef}
          className="viewfinder-surface optical-bench-well relative flex-1 min-h-[190px] rounded-lg overflow-hidden flex items-center justify-center p-2"
        >
          {showBackendResultImage && corruptedSrc ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={corruptedSrc}
              alt="Corrupted frame under active physical disturbances"
              className="optical-media-frame w-full h-full object-contain bg-black"
            />
          ) : (
            <canvas
              ref={previewCanvasRef}
              data-testid="disturbance-live-preview-canvas"
              className="w-full h-full block"
            />
          )}

          {!showBackendResultImage && cleanPreviewImg && (
            <div className="pointer-events-none absolute top-2.5 left-2.5">
              <div
                className={`${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill text-zinc-200"} px-2.5 py-1 rounded font-mono text-xs`}
              >
                Live Slider Preview · Click <strong>Inject &amp; Test</strong> for optical metrology check
                {config.frame_drop_rate > 0 ? ` · Drops ${(config.frame_drop_rate * 100).toFixed(0)}%` : ""}
              </div>
            </div>
          )}

          {(busySingle || busySweep) && (
            <div className="pointer-events-none absolute bottom-2.5 right-2.5">
              <div
                data-testid="disturbance-progress-badge"
                className={`${theme === "light" ? "glass-pill-light text-sky-700" : "glass-pill text-sky-300"} px-3 py-1 rounded-full font-mono text-xs flex items-center gap-1.5`}
              >
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                <span>Running optical metrology gates...</span>
              </div>
            </div>
          )}

          {experimentResult && showBackendResultImage && (
            <div className="absolute top-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2 pointer-events-none">
              <div
                className={`${theme === "light" ? "glass-pill-light text-slate-900" : "glass-pill"} px-2.5 py-1 rounded font-mono text-xs`}
              >
                {experimentResult.baseline_validity_state} →{" "}
                <strong
                  className={
                    experimentResult.perturbed_validity_state === "VALID"
                      ? theme === "light"
                        ? "text-emerald-700"
                        : "text-emerald-400"
                      : experimentResult.perturbed_validity_state === "DEGRADED"
                        ? theme === "light"
                          ? "text-amber-700"
                          : "text-amber-400"
                        : theme === "light"
                          ? "text-rose-700"
                          : "text-rose-400"
                  }
                >
                  {experimentResult.perturbed_validity_state}
                </strong>
              </div>
              <div
                className={`${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill text-zinc-300"} px-2.5 py-1 rounded font-mono text-xs`}
              >
                Valid {(experimentResult.perturbed_valid_frame_fraction * 100).toFixed(0)}% · ZNCC{" "}
                {(experimentResult.perturbed_mean_zncc ?? 0).toFixed(3)} · Kept{" "}
                {experimentResult.frames_kept}/{experimentResult.frames_total}
              </div>
            </div>
          )}
        </div>

        {/* 6 Physical Disturbance Sliders */}
        <div className="surface-card rounded-lg p-3 grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-2.5 shrink-0 text-xs">
          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Camera Shake</span>
              <span>{config.camera_shake_px.toFixed(1)} px</span>
            </div>
            <input
              type="range"
              min={0}
              max={12}
              step={0.5}
              value={config.camera_shake_px}
              onChange={(e) =>
                setConfig((c) => ({ ...c, camera_shake_px: Number(e.target.value) }))
              }
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Camera Roll</span>
              <span>{config.camera_roll_deg.toFixed(2)}°</span>
            </div>
            <input
              type="range"
              min={0}
              max={4}
              step={0.2}
              value={config.camera_roll_deg}
              onChange={(e) =>
                setConfig((c) => ({ ...c, camera_roll_deg: Number(e.target.value) }))
              }
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Motion Blur (σ)</span>
              <span>{config.blur_sigma_px.toFixed(1)} px</span>
            </div>
            <input
              type="range"
              min={0}
              max={5}
              step={0.2}
              value={config.blur_sigma_px}
              onChange={(e) =>
                setConfig((c) => ({ ...c, blur_sigma_px: Number(e.target.value) }))
              }
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Light Flicker</span>
              <span>{(config.lighting_flicker_amp * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.4}
              step={0.02}
              value={config.lighting_flicker_amp}
              onChange={(e) =>
                setConfig((c) => ({ ...c, lighting_flicker_amp: Number(e.target.value) }))
              }
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Frame Drops</span>
              <span>{(config.frame_drop_rate * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.75}
              step={0.05}
              value={config.frame_drop_rate}
              onChange={(e) =>
                setConfig((c) => ({ ...c, frame_drop_rate: Number(e.target.value) }))
              }
            />
          </label>

          <label className="flex flex-col gap-1">
            <div className="flex justify-between font-mono">
              <span>Rolling Shutter</span>
              <span>
                {config.rolling_shutter_row_us != null
                  ? `${config.rolling_shutter_row_us.toFixed(0)} µs`
                  : "Global"}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={120}
              step={5}
              value={config.rolling_shutter_row_us ?? 0}
              onChange={(e) => {
                const v = Number(e.target.value);
                setConfig((c) => ({ ...c, rolling_shutter_row_us: v > 0 ? v : null }));
              }}
            />
          </label>
        </div>
        </div>
      </section>

      {/* RIGHT PANE: Hard AI Interlock Card + Operating Boundary Curve */}
      <aside className="lg:w-[46%] flex flex-col min-h-0 min-w-0 p-3 gap-3 overflow-hidden">
        {/* Live Gate & AI Lock Verdict */}
        {isLocked ? (
          <div
            data-testid="disturbance-ai-locked-banner"
            className="hatch-lock-surface rounded-lg border border-rose-500/45 p-3.5 flex flex-col gap-2 shrink-0 text-xs"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 font-semibold text-[var(--accent-fault)] text-sm">
                <Lock className="w-4 h-4 shrink-0" />
                Hard AI Interlock Engaged — Diagnostics Locked
                <InfoTip
                  align="right"
                  title="Hard AI Interlock"
                  body="Whenever severe camera shake, rotation, motion blur, or lighting instability compromises measurement SNR, AI fault prediction locks automatically to eliminate false positives."
                />
              </span>
              <span className="px-2 py-0.5 rounded font-sans text-xs font-medium bg-[var(--accent-fault-dim)] border border-[var(--accent-fault)]/40 text-[var(--accent-fault)]">
                Gate Locked
              </span>
            </div>
            <p className="text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
              Disturbance crossed physical validity gates. Rather than emitting corrupted fault labels, AI diagnostics automatically abstained.
            </p>
            {experimentResult?.perturbed_reasons?.length ? (
              <div className="flex flex-wrap gap-1.5 font-sans text-xs">
                {experimentResult.perturbed_reasons.map((r) => (
                  <span
                    key={r}
                    title={r}
                    className="px-2 py-0.5 rounded bg-[var(--accent-fault-dim)] border border-[var(--accent-fault)]/30 text-[var(--accent-fault)]"
                  >
                    {humanizeGateNotice(r)}
                  </span>
                ))}
              </div>
            ) : null}
          </div>
        ) : experimentResult ? (
          <div
            data-testid={
              experimentResult.perturbed_validity_state === "VALID"
                ? "disturbance-gates-passed-banner"
                : "disturbance-gates-degraded-banner"
            }
            className={`rounded-lg border p-3.5 flex flex-col gap-2 shrink-0 text-xs ${
              experimentResult.perturbed_validity_state === "VALID"
                ? "border-[var(--accent-valid)]/35 bg-[var(--accent-valid-dim)]"
                : "border-[var(--advisory-border)]/45 bg-[var(--advisory-bg)]"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {experimentResult.perturbed_validity_state === "VALID" ? (
                  <ShieldCheck className="w-4 h-4 text-[var(--accent-valid)] shrink-0" />
                ) : (
                  <AlertTriangle className="w-4 h-4 text-[var(--accent-degraded)] shrink-0" />
                )}
                <span className="font-semibold text-[14px] text-[var(--text-primary)]">
                  {experimentResult.perturbed_validity_state === "VALID"
                    ? "Gates Passed — Measurement Valid"
                    : "Gates Degraded — Advisory Caution"}
                </span>
              </div>
              <span
                className={`px-2 py-0.5 rounded-full font-sans text-[11.5px] font-semibold border ${
                  experimentResult.perturbed_validity_state === "VALID"
                    ? "bg-[var(--bg-surface-solid)] border-[var(--accent-valid)]/40 text-[var(--accent-valid)]"
                    : "bg-[var(--advisory-badge-bg)] border-[var(--advisory-border)]/45 text-[var(--advisory-badge-text)]"
                }`}
              >
                Gate State: {experimentResult.perturbed_validity_state}
              </span>
            </div>
            <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
              {experimentResult.perturbed_validity_state === "VALID"
                ? "Optical acquisition, tracking correlation, and stability gates passed. Baseline-relative AI fault ranking activates when a saved healthy baseline is linked."
                : "Mild disturbance reduced signal margin without triggering hard rejection. Verify acquisition stability before trending."}
            </p>
            <div className="text-[11.5px] font-mono text-[var(--text-secondary)] tabular-nums">
              RMSE {experimentResult.rms_error_px?.toFixed(4) ?? "--"} px · Δf{" "}
              {experimentResult.freq_error_hz?.toFixed(2) ?? "--"} Hz
            </div>
            {experimentResult.perturbed_reasons?.length > 0 &&
              experimentResult.perturbed_validity_state !== "VALID" && (
                <div className="flex flex-wrap gap-1.5 font-sans text-xs">
                  {experimentResult.perturbed_reasons.map((r) => (
                    <span
                      key={r}
                      title={r}
                      className="px-2 py-0.5 rounded bg-[var(--advisory-badge-bg)] border border-[var(--advisory-border)]/35 text-[var(--advisory-badge-text)]"
                    >
                      {humanizeGateNotice(r)}
                    </span>
                  ))}
                </div>
              )}
          </div>
        ) : (
          <div className="surface-card rounded-lg p-3.5 text-xs text-[var(--text-secondary)] shrink-0">
            Inject physical noise to test whether camera shake, roll, motion blur, or rolling shutter cross the refusal threshold.
          </div>
        )}

        {/* Operating Boundary Curve Controls & Canvas */}
        <div className="surface-card rounded-lg p-3 flex-1 min-h-0 flex flex-col gap-2 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div>
              <h3 className="text-[13px] font-semibold">Operating Boundary Sweep</h3>
              <span className="text-xs font-mono text-[var(--text-muted)]">
                RMSE Displacement Error (px) vs Physical Disturbance Regime
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <select
                value={sweepParam}
                onChange={(e) => setSweepParam(e.target.value as DisturbanceSweepParamV3)}
                className="h-8 font-mono text-xs px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] cursor-pointer transition-colors"
              >
                <option value="camera_shake_px">Camera Shake (px)</option>
                <option value="camera_roll_deg">Camera Roll (deg)</option>
                <option value="blur_sigma_px">Motion Blur (px)</option>
                <option value="lighting_flicker_amp">Light Flicker</option>
                <option value="frame_drop_rate">Frame Drop Rate</option>
                <option value="rolling_shutter_row_us">Rolling Shutter (µs)</option>
              </select>

              <button
                type="button"
                data-testid="btn-run-disturbance-sweep"
                onClick={runSweep}
                disabled={busySweep}
                className="h-8 px-2.5 rounded-md bg-[var(--accent-telemetry-dim)] border border-[var(--accent-telemetry)]/40 text-[var(--accent-telemetry)] hover:brightness-110 font-semibold text-xs cursor-pointer flex items-center gap-1 transition-all"
              >
                {busySweep && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Sweep Curve
              </button>
            </div>
          </div>

          <div
            ref={curveWrapRef}
            className="recessed-well flex-1 min-h-[170px] rounded-lg overflow-hidden"
          >
            <canvas ref={curveCanvasRef} className="w-full h-full block" />
          </div>

          <div className="flex items-center gap-4 text-xs font-sans text-[var(--text-muted)] shrink-0">
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-500" /> Valid
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-amber-500" /> Degraded
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-rose-500" /> Rejected (Gate Locked)
            </span>
          </div>
        </div>
      </aside>
    </div>
  );
};
