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
  theme = "dark",
}) => {
  const curveWrapRef = useRef<HTMLDivElement | null>(null);
  const curveCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [config, setConfig] = useState<DisturbanceConfigV3>(DEFAULT_CONFIG);
  const [sweepParam, setSweepParam] = useState<DisturbanceSweepParamV3>("camera_shake_px");
  const [busySingle, setBusySingle] = useState<boolean>(false);
  const [busySweep, setBusySweep] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [curveSize, setCurveSize] = useState<{ w: number; h: number }>({ w: 460, h: 240 });
  const [presetDims, setPresetDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });

  useEffect(() => {
    let cancelled = false;
    api
      .getPreview({ preset_id: selectedPresetId })
      .then((res) => {
        if (!cancelled) {
          setPresetDims({
            w: res.frame_width || res.width || 640,
            h: res.frame_height || res.height || 480,
          });
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selectedPresetId]);

  const effectiveSensors = useMemo(() => {
    const fits =
      sensors.length > 0 &&
      sensors.every((s) => {
        const [bx, by, bw, bh] = s.bbox_xywh;
        return bx >= 0 && by >= 0 && bx + bw <= presetDims.w && by + bh <= presetDims.h;
      });
    if (fits) return sensors;
    const preset = presets.find((p) => p.preset_id === selectedPresetId);
    const tRoi = preset?.default_target_roi || { x: Math.round(presetDims.w * 0.48), y: Math.round(presetDims.h * 0.3), width: 64, height: 64 };
    const aRoi = preset?.default_anchor_roi || { x: Math.round(presetDims.w * 0.12), y: Math.round(presetDims.h * 0.28), width: 64, height: 64 };
    return [
      {
        sensor_id: "T1",
        label: "Disturbance Target",
        role: "TARGET" as const,
        asset_id: "default_asset",
        bbox_xywh: [tRoi.x, tRoi.y, Math.min(64, tRoi.width), Math.min(64, tRoi.height)] as [number, number, number, number],
        ref_center_px: [tRoi.x + Math.min(64, tRoi.width) / 2, tRoi.y + Math.min(64, tRoi.height) / 2] as [number, number],
        tracker_algo: "AUTO" as const,
        dof_mode: "2D_FULL" as const,
        plane_relation: "UNKNOWN_DEPTH" as const,
      },
      {
        sensor_id: "A1",
        label: "Disturbance Anchor",
        role: "STATIC_ANCHOR" as const,
        asset_id: "default_asset",
        bbox_xywh: [aRoi.x, aRoi.y, Math.min(64, aRoi.width), Math.min(64, aRoi.height)] as [number, number, number, number],
        ref_center_px: [aRoi.x + Math.min(64, aRoi.width) / 2, aRoi.y + Math.min(64, aRoi.height) / 2] as [number, number],
        tracker_algo: "AUTO" as const,
        dof_mode: "2D_FULL" as const,
        plane_relation: "COPLANAR_VERIFIED" as const,
      },
    ];
  }, [sensors, presetDims, presets, selectedPresetId]);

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

  const runSingle = async (overrideCfg?: DisturbanceConfigV3) => {
    if (sensors.length === 0) {
      setErrorMsg("At least one target sensor is required (click AutoMesh first).");
      return;
    }
    const cfg = overrideCfg || config;
    setBusySingle(true);
    setErrorMsg(null);
    try {
      const resp = await api.runDisturbanceLab({
        preset_id: selectedPresetId,
        sensors: effectiveSensors,
        calibration: activeCalibration || undefined,
        max_frames: 120,
        nperseg: 64,
        config: cfg,
      });
      if (resp.result) onExperimentResultChange(resp.result);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Disturbance injection failed.");
    } finally {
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
        calibration: activeCalibration || undefined,
        max_frames: 96,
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
    (experimentResult.perturbed_validity_state === "REJECTED" ||
      experimentResult.layer2_ml_status === "MEASUREMENT_REJECTED" ||
      !experimentResult.perturbed_permitted_analyses.includes("ML_DIAGNOSTICS"));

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
      <section className="lg:w-[54%] flex flex-col min-h-0 min-w-0 border-r border-[var(--border-hairline)] p-3 gap-2.5 overflow-hidden">
        <div className="surface-card rounded-lg px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
          <div className="flex items-center gap-2">
            <FlaskConical className="w-4 h-4 text-[var(--accent-telemetry)]" />
            <span className="font-semibold">Physical Disturbance Stress Lab</span>
            <select
              value={selectedPresetId}
              onChange={(e) => onSelectPresetId(e.target.value)}
              className="font-mono text-[11px] px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] max-w-[180px]"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              type="button"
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
              className="px-2 py-1 rounded border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[11px] font-medium cursor-pointer hover:bg-rose-500/20"
            >
              Trigger Rejection
            </button>

            <button
              type="button"
              data-testid="btn-run-disturbance-single"
              onClick={() => runSingle()}
              disabled={busySingle}
              className="flex items-center gap-1 px-3 py-1 rounded bg-[var(--accent-telemetry)] text-slate-950 font-semibold text-xs cursor-pointer disabled:opacity-50"
            >
              {busySingle ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              <span>Inject &amp; Test</span>
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="px-3 py-1.5 rounded border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[11px] shrink-0">
            {errorMsg}
          </div>
        )}

        {/* Corrupted Optical Preview */}
        <div className="viewfinder-surface relative flex-1 min-h-[190px] rounded-lg overflow-hidden flex items-center justify-center">
          {corruptedSrc ? (
            // eslint-disable-next-line @next/next/no-img-element
            <img
              src={corruptedSrc}
              alt="Corrupted frame under active physical disturbances"
              className="max-w-full max-h-full object-contain"
            />
          ) : (
            <div
              className={`${theme === "light" ? "glass-pill-light text-slate-700" : "glass-pill text-zinc-300"} px-4 py-2 rounded-lg text-xs`}
            >
              Adjust sliders and click <strong>Inject &amp; Test</strong> to observe real optical tracking degradation
            </div>
          )}

          {experimentResult && (
            <div className="absolute top-2.5 left-2.5 right-2.5 flex items-center justify-between gap-2 pointer-events-none">
              <div
                className={`${theme === "light" ? "glass-pill-light text-slate-900" : "glass-pill"} px-2.5 py-1 rounded font-mono text-[10px]`}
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
                className={`${theme === "light" ? "glass-pill-light text-slate-800" : "glass-pill text-zinc-300"} px-2.5 py-1 rounded font-mono text-[10px]`}
              >
                Valid {(experimentResult.perturbed_valid_frame_fraction * 100).toFixed(0)}% · ZNCC{" "}
                {(experimentResult.perturbed_mean_zncc ?? 0).toFixed(3)} · Kept{" "}
                {experimentResult.frames_kept}/{experimentResult.frames_total}
              </div>
            </div>
          )}
        </div>

        {/* 6 Physical Disturbance Sliders */}
        <div className="surface-card rounded-lg p-3 grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-2.5 shrink-0 text-[11px]">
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
      </section>

      {/* RIGHT PANE: Hard AI Interlock Card + Operating Boundary Curve */}
      <aside className="lg:w-[46%] flex flex-col min-h-0 min-w-0 p-3 gap-3 overflow-hidden">
        {/* Live Gate & AI Lock Verdict */}
        {isLocked ? (
          <div
            data-testid="disturbance-ai-locked-banner"
            className="hatch-lock-surface rounded-xl border border-rose-500/45 p-3.5 flex flex-col gap-2 shrink-0 text-xs"
          >
            <div className="flex items-center justify-between gap-2">
              <span className="flex items-center gap-2 font-semibold text-rose-400 text-sm">
                <Lock className="w-4 h-4 shrink-0" />
                Hard AI Interlock Engaged — Diagnostics Locked
              </span>
              <span className="px-2 py-0.5 rounded font-mono text-[10px] bg-rose-950/60 border border-rose-500/40 text-rose-300">
                {experimentResult?.layer2_ml_status}
              </span>
            </div>
            <p className="text-[11px] text-[var(--text-secondary)]">
              Disturbance crossed physical validity gates. Rather than emitting corrupted fault labels, ML diagnostics automatically abstained.
            </p>
            {experimentResult?.perturbed_reasons?.length ? (
              <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                {experimentResult.perturbed_reasons.map((r) => (
                  <span
                    key={r}
                    className="px-1.5 py-0.5 rounded bg-rose-950/60 border border-rose-500/30 text-rose-300"
                  >
                    {r}
                  </span>
                ))}
              </div>
            ) : null}
          </div>
        ) : experimentResult ? (
          <div className="surface-card rounded-xl p-3.5 flex items-center justify-between gap-2 shrink-0 text-xs">
            <div className="flex items-center gap-2">
              {experimentResult.perturbed_validity_state === "VALID" ? (
                <ShieldCheck className="w-4 h-4 text-emerald-400 shrink-0" />
              ) : (
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
              )}
              <div>
                <div className="font-semibold">
                  Gate State: {experimentResult.perturbed_validity_state} · ML:{" "}
                  {experimentResult.layer2_ml_status}
                </div>
                <div className="text-[11px] font-mono text-[var(--text-secondary)]">
                  RMSE {experimentResult.rms_error_px?.toFixed(4) ?? "--"} px · Δf{" "}
                  {experimentResult.freq_error_hz?.toFixed(2) ?? "--"} Hz
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="surface-card rounded-xl p-3.5 text-xs text-[var(--text-secondary)] shrink-0">
            Inject physical noise to test whether camera shake, roll, motion blur, or rolling shutter cross the refusal threshold.
          </div>
        )}

        {/* Operating Boundary Curve Controls & Canvas */}
        <div className="surface-card rounded-xl p-3 flex-1 min-h-0 flex flex-col gap-2 overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 shrink-0">
            <div>
              <h3 className="text-xs font-semibold">Operating Boundary Sweep</h3>
              <span className="text-[10px] font-mono text-[var(--text-muted)]">
                RMSE Displacement Error (px) vs Physical Disturbance Regime
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              <select
                value={sweepParam}
                onChange={(e) => setSweepParam(e.target.value as DisturbanceSweepParamV3)}
                className="font-mono text-[11px] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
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
                className="px-2.5 py-1 rounded bg-[var(--accent-telemetry-dim)] border border-[var(--accent-telemetry)]/40 text-[var(--accent-telemetry)] font-semibold text-[11px] cursor-pointer flex items-center gap-1"
              >
                {busySweep && <Loader2 className="w-3 h-3 animate-spin" />}
                Sweep Curve
              </button>
            </div>
          </div>

          <div
            ref={curveWrapRef}
            className="flex-1 min-h-[170px] rounded-lg border border-[var(--border-hairline)] overflow-hidden"
          >
            <canvas ref={curveCanvasRef} className="w-full h-full block" />
          </div>

          <div className="flex items-center gap-4 text-[10px] font-mono text-[var(--text-muted)] shrink-0">
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-emerald-500" /> VALID
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-amber-500" /> DEGRADED
            </span>
            <span className="flex items-center gap-1">
              <span className="w-2 h-2 rounded-full bg-rose-500" /> REJECTED (AI Locked)
            </span>
          </div>
        </div>
      </aside>
    </div>
  );
};
