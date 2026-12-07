"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  Asset,
  AutoMeshProposalV3,
  CameraCalibrationV2,
  MagnifyResult,
  OdsQueryResponseV2,
  Preset,
  ShutterModeV2,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  TexturePreviewItemV2,
  VibeFieldResultV3,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { computeRepairComparison } from "@/lib/repairComparison";
import { api, computeWelchSpectralMetrics, fetchMeshDisplacementsFromBundle, type ParsedMeshDisplacements } from "@/lib/api";
import { OKABE_ITO_PALETTE } from "@/lib/colormaps";
import { VibeFieldCanvas, type ViewfinderOverlayMode } from "./VibeFieldCanvas";
import { SpectrumCanvas, type SpectrumSeries } from "./SpectrumCanvas";
import { HarmonicFingerprint } from "./HarmonicFingerprint";
import {
  OperatorSummaryPanel,
  RepairVerificationCard,
  StructuredDiagnosticLedger,
} from "./StructuredDiagnosticLedger";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  Play,
  Plus,
  Sparkles,
  Upload,
  XCircle,
} from "lucide-react";

interface InspectWorkspaceProps {
  presets: Preset[];
  activeAsset: Asset | null;
  selectedPresetId: string;
  onSelectPresetId: (presetId: string) => void;
  uploadId: string | null;
  onUploadIdChange: (id: string | null) => void;
  previewImageBase64: string | null;
  nativeWidth: number;
  nativeHeight: number;
  previewFps?: number | null;
  fpsOverride: string;
  onFpsOverrideChange: (val: string) => void;
  sensors: VirtualSensorSpecV2[];
  onSensorsChange: (next: VirtualSensorSpecV2[]) => void;
  activeCalibration: CameraCalibrationV2 | null;
  activeSpatialBaselineId: string | null;
  spatialBaselines?: StoredSpatialBaselineV2[];
  meshRuns?: StoredMeshRunV2[];
  referenceRun?: StoredMeshRunV2 | null;
  onSelectReferenceRun?: (run: StoredMeshRunV2 | null) => void;
  autoMeshProposal: AutoMeshProposalV3 | null;
  onAcceptAutoMesh: () => void;
  onDiscardAutoMesh: () => void;
  activeRun: StoredMeshRunV2 | null;
  onRunCompleted: (run: StoredMeshRunV2) => void;
  activeVibeField: VibeFieldResultV3 | null;
  onVibeFieldChange: (vf: VibeFieldResultV3 | null) => void;
  activeOdsQuery: OdsQueryResponseV2 | null;
  onOdsQueryChange: (ods: OdsQueryResponseV2 | null) => void;
  textureScores: Record<string, TexturePreviewItemV2>;
  onTextureScoresChange: (scores: Record<string, TexturePreviewItemV2>) => void;
  overlayMode: ViewfinderOverlayMode;
  onOverlayModeChange: (mode: ViewfinderOverlayMode) => void;
  theme?: "dark" | "light";
}

type DockTab = "spectrum" | "channels" | "magnifier";

export const InspectWorkspace: React.FC<InspectWorkspaceProps> = ({
  presets,
  activeAsset,
  selectedPresetId,
  onSelectPresetId,
  uploadId,
  onUploadIdChange,
  previewImageBase64,
  nativeWidth,
  nativeHeight,
  previewFps = 60,
  fpsOverride,
  onFpsOverrideChange,
  sensors,
  onSensorsChange,
  activeCalibration,
  activeSpatialBaselineId,
  spatialBaselines = [],
  meshRuns = [],
  referenceRun = null,
  onSelectReferenceRun,
  autoMeshProposal,
  onAcceptAutoMesh,
  onDiscardAutoMesh,
  activeRun,
  onRunCompleted,
  activeVibeField,
  onVibeFieldChange,
  activeOdsQuery,
  onOdsQueryChange,
  textureScores,
  onTextureScoresChange,
  overlayMode,
  onOverlayModeChange,
  theme = "dark",
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [shutterMode, setShutterMode] = useState<ShutterModeV2>("GLOBAL");
  const [exposureUs, setExposureUs] = useState<string>("500");
  const [uploadedFpsState, setUploadedFpsState] = useState<{
    uploadId: string;
    fps: number;
  } | null>(null);
  const [nominalRpmOverride, setNominalRpmOverride] = useState<{
    presetId: string;
    val: string;
  } | null>(null);
  const nominalRpm =
    nominalRpmOverride?.presetId === selectedPresetId
      ? nominalRpmOverride.val
      : selectedPresetId === "rotor_1000rpm_unb1"
        ? "1000"
        : selectedPresetId === "rotor_2000rpm_unb1"
          ? "2000"
          : selectedPresetId === "rotor_3000rpm_unb1"
            ? "3000"
            : selectedPresetId.startsWith("portable_")
              ? "510"
              : activeAsset?.nominal_speed_rpm
                ? String(activeAsset.nominal_speed_rpm)
                : "510";
  const [welchN, setWelchN] = useState<number>(128);
  const [placeMode, setPlaceMode] = useState<"TARGET" | "STATIC_ANCHOR" | null>(null);

  const [selectedSensorId, setSelectedSensorId] = useState<string | null>(null);
  const [spotlightSensorId, setSpotlightSensorId] = useState<string | null>(null);
  const [inspectorView, setInspectorView] = useState<"engineer" | "operator">("engineer");
  const [dockTab, setDockTab] = useState<DockTab>("spectrum");

  const [phaseDeg, setPhaseDeg] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [magGain, setMagGain] = useState<number>(15);

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [odsQueryBusy, setOdsQueryBusy] = useState<boolean>(false);

  const [bundleState, setBundleState] = useState<{
    runId: string;
    data: ParsedMeshDisplacements;
  } | null>(null);
  const bundleData =
    activeRun?.run_id && bundleState?.runId === activeRun.run_id ? bundleState.data : null;
  const [magnifyOrder, setMagnifyOrder] = useState<1 | 2 | 3 | 4>(1);
  const [magnifyBusy, setMagnifyBusy] = useState<boolean>(false);
  const [magnifyResult, setMagnifyResult] = useState<MagnifyResult | null>(null);
  const [magnifyError, setMagnifyError] = useState<string | null>(null);

  // Load bundle displacements when run changes
  useEffect(() => {
    const rid = activeRun?.run_id;
    if (!rid) return;
    let cancelled = false;
    fetchMeshDisplacementsFromBundle(rid)
      .then((parsed) => {
        if (!cancelled && parsed) setBundleState({ runId: rid, data: parsed });
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeRun?.run_id]);

  const summary = activeRun?.summary as Record<string, unknown> | undefined;
  const sensorSummaries = useMemo(() => {
    const raw = summary?.sensors;
    return Array.isArray(raw) ? (raw as import("@/lib/types").MeshSensorSummaryEntryV2[]) : [];
  }, [summary]);

  const uncertaintyBudgets = useMemo(() => {
    const raw = summary?.uncertainty_budgets;
    return (raw && typeof raw === "object" ? raw : {}) as Record<
      string,
      import("@/lib/types").UncertaintyBudgetV2
    >;
  }, [summary]);

  const validity = activeRun?.validity ?? null;
  const diagnosticsV2 = activeRun?.diagnostics_v2 ?? null;
  const activeOds = activeOdsQuery?.ods ?? activeRun?.ods_results?.[0] ?? null;

  const isCalibrated =
    activeRun?.calibration_id != null ||
    activeCalibration?.level === "PLANAR_CALIBRATED" ||
    activeCalibration?.level === "SCALAR_LEGACY" ||
    Object.values(uncertaintyBudgets).some((b) => b.u_expanded_95_disp_mm != null);

  const linkedSpatialBaseline = useMemo(() => {
    const sbId = activeRun?.spatial_baseline_id || activeSpatialBaselineId;
    if (!sbId) return null;
    return spatialBaselines.find((b) => b.spatial_baseline.baseline_id === sbId) || null;
  }, [activeRun?.spatial_baseline_id, activeSpatialBaselineId, spatialBaselines]);

  const repairComparison = useMemo(
    () => computeRepairComparison(activeRun, activeOds, referenceRun, linkedSpatialBaseline),
    [activeRun, activeOds, referenceRun, linkedSpatialBaseline],
  );

  // Build Welch PSD series from real CSV time histories inside bundle
  const spectrumSeries: SpectrumSeries[] = useMemo(() => {
    const out: SpectrumSeries[] = [];
    if (bundleData && bundleData.timestamps_s.length >= 32) {
      const ids = Object.keys(bundleData.channels).filter((sid) => {
        const spec = sensors.find((s) => s.sensor_id === sid) || sensorSummaries.find((s) => s.spec.sensor_id === sid)?.spec;
        return !spec || spec.role === "TARGET";
      });
      const ordered = selectedSensorId && ids.includes(selectedSensorId)
        ? [selectedSensorId, ...ids.filter((id) => id !== selectedSensorId)]
        : ids;

      ordered.slice(0, 4).forEach((sid, idx) => {
        const ch = bundleData.channels[sid];
        if (!ch) return;
        const sig = isCalibrated && ch.dispDxMm ? ch.dispDxMm : ch.egoDxPx;
        const nP = Math.min(welchN, sig.length >= 64 ? 256 : 64);
        const tsArr = bundleData.timestamps_s;
        const dtAvg = tsArr.length >= 2 ? (tsArr[tsArr.length - 1] - tsArr[0]) / (tsArr.length - 1) : 1 / 60;
        const estFps = Number(summary?.fps_used || fpsOverride || (dtAvg > 0 ? 1 / dtAvg : 60));
        const w = computeWelchSpectralMetrics(sig, estFps, nP);
        if (w && w.frequencies && w.psd && w.frequencies.length > 2) {
          out.push({
            id: sid,
            label: sid,
            freqsHz: w.frequencies,
            psd: w.psd,
            color: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
          });
        }
      });
    }
    return out;
  }, [bundleData, sensors, sensorSummaries, selectedSensorId, isCalibrated, welchN, summary?.fps_used, fpsOverride]);

  // Draw waveform u(t) for selected sensor inside bottom dock when Channels tab active & bundle available
  useEffect(() => {
    if (dockTab !== "channels" || !bundleData) return;
    const canvas = waveformCanvasRef.current;
    if (!canvas) return;
    const targetId =
      selectedSensorId ||
      sensorSummaries.find((s) => s.spec.role === "TARGET")?.spec.sensor_id ||
      Object.keys(bundleData.channels)[0];
    if (!targetId || !bundleData.channels[targetId]) return;

    const ch = bundleData.channels[targetId];
    const sig = isCalibrated && ch.dispDxMm ? ch.dispDxMm : ch.egoDxPx;
    if (sig.length < 4) return;

    const w = 320;
    const h = 88;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const maxAbs = Math.max(...sig.map(Math.abs), 1e-6);
    ctx.strokeStyle = isLight ? "rgba(15,23,42,0.12)" : "rgba(255,255,255,0.1)";
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    ctx.strokeStyle = isLight ? "#0284C7" : "#38BDF8";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    const n = Math.min(sig.length, 240);
    for (let i = 0; i < n; i++) {
      const x = (i / Math.max(1, n - 1)) * w;
      const y = h * 0.5 - (sig[i] / maxAbs) * (h * 0.4);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }, [dockTab, bundleData, selectedSensorId, sensorSummaries, isCalibrated, theme]);

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setRunError(null);
    try {
      const prev = await api.getPreview({ file });
      const detectedFps = Number(prev.container_fps || prev.fps || 0);
      if (prev.upload_id && Number.isFinite(detectedFps) && detectedFps > 0) {
        setUploadedFpsState({ uploadId: prev.upload_id, fps: detectedFps });
      }
      onUploadIdChange(prev.upload_id || null);
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Failed to preview uploaded video");
    }
  };

  const handleCanvasClickAdd = (xPx: number, yPx: number) => {
    if (!placeMode) return;
    const box = 45;
    const bx = Math.max(0, Math.min(nativeWidth - box, Math.round(xPx - box / 2)));
    const by = Math.max(0, Math.min(nativeHeight - box, Math.round(yPx - box / 2)));
    const prefix = placeMode === "TARGET" ? "T" : "A";
    const existingNums = sensors
      .filter((s) => s.sensor_id.startsWith(prefix))
      .map((s) => Number(s.sensor_id.slice(1)))
      .filter(Number.isFinite);
    const nextNum = existingNums.length > 0 ? Math.max(...existingNums) + 1 : 1;
    const id = `${prefix}${nextNum}`;
    const nextSensor: VirtualSensorSpecV2 = {
      sensor_id: id,
      label: placeMode === "TARGET" ? `Target ${id}` : `Anchor ${id}`,
      role: placeMode,
      asset_id: activeAsset?.asset_id || "default_asset",
      bbox_xywh: [bx, by, box, box],
      ref_center_px: [bx + box / 2, by + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: placeMode === "STATIC_ANCHOR" ? "COPLANAR_VERIFIED" : "UNKNOWN_DEPTH",
    };
    const updated = [...sensors, nextSensor];
    onSensorsChange(updated);
    setPlaceMode(null);

    api
      .previewMeshTexture({
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        sensors: updated.map((s) => ({ sensor_id: s.sensor_id, bbox_xywh: s.bbox_xywh })),
      })
      .then((res) => {
        const nextMap: Record<string, TexturePreviewItemV2> = {};
        res.sensors.forEach((entry) => {
          nextMap[entry.sensor_id] = entry;
        });
        onTextureScoresChange(nextMap);
      })
      .catch(() => {});
  };

  const handleRunMesh = async () => {
    if (sensors.length === 0) {
      setRunError("Place sensors or click AutoMesh before running analysis.");
      return;
    }
    setIsRunning(true);
    setRunError(null);
    try {
      const fpsVal = fpsOverride.trim() !== "" && Number(fpsOverride) > 0 ? Number(fpsOverride) : undefined;
      const rpmVal = nominalRpm.trim() !== "" && Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined;
      const expVal = exposureUs.trim() !== "" && Number(exposureUs) > 0 ? Number(exposureUs) : undefined;

      const run = await api.runMeshInspection({
        asset_id: activeAsset?.asset_id,
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        sensors,
        calibration_id: activeCalibration?.homography_px_to_mm
          ? activeCalibration.calibration_id
          : undefined,
        calibration: activeCalibration || undefined,
        spatial_baseline_id: activeSpatialBaselineId || undefined,
        nominal_rpm: rpmVal,
        fps_override: fpsVal,
        nperseg: welchN,
        shutter_mode: shutterMode,
        exposure_us: expVal,
      });
      onRunCompleted(run);

      // Compute Bounded Convex-Hull VibeField (returns OK / COLLINEAR_1D_SUPPORT / INSUFFICIENT / BLOCKED)
      try {
        const vf = await api.computeRunVibeField(run.run_id, {
          freq_hz: run.ods_results?.[0]?.frequency_hz,
          baseline_run_id: undefined,
        });
        onVibeFieldChange(vf);
        if (vf.status === "OK") {
          onOverlayModeChange("phase");
        }
      } catch {
        onVibeFieldChange(null);
      }
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Mesh analysis failed.");
    } finally {
      setIsRunning(false);
    }
  };

  const handleFrequencyClick = async (freqHz: number) => {
    if (!activeRun?.run_id) return;
    setOdsQueryBusy(true);
    try {
      const [odsResp, vfResp] = await Promise.all([
        api.getMeshOds(activeRun.run_id, { freq_hz: freqHz }),
        api.computeRunVibeField(activeRun.run_id, { freq_hz: freqHz }).catch(() => null),
      ]);
      onOdsQueryChange(odsResp);
      if (vfResp) onVibeFieldChange(vfResp);
    } catch {
      // Ignore single-channel freq query errors gracefully
    } finally {
      setOdsQueryBusy(false);
    }
  };

  const handleRunMagnify = async () => {
    if (uploadId) {
      setMagnifyError("Motion Magnification preset preview operates on curated local clips.");
      return;
    }
    setMagnifyBusy(true);
    setMagnifyError(null);
    try {
      const rpmVal = nominalRpm.trim() !== "" && Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined;
      const res = await api.magnifyPreset({
        preset_id: selectedPresetId,
        harmonic_order: magnifyOrder,
        gain: magGain,
        nominal_rpm_override: rpmVal,
      });
      setMagnifyResult(res);
    } catch (err) {
      setMagnifyError(err instanceof Error ? err.message : "Magnification failed.");
    } finally {
      setMagnifyBusy(false);
    }
  };

  // Hero Tabular Readout derivation (strictly from real measured summary / ODS)
  const heroStats = useMemo(() => {
    const targets = sensorSummaries.filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED");
    let bestSensor = targets[0] || sensorSummaries[0];
    let bestAmp = -1;
    let bestFreq: number | null = null;
    for (const entry of targets) {
      const ax =
        entry.x_axis && (!entry.y_axis || entry.x_axis.rms_displacement_px >= entry.y_axis.rms_displacement_px)
          ? entry.x_axis
          : entry.y_axis;
      const val = isCalibrated && ax?.rms_displacement_mm != null ? ax.rms_displacement_mm : ax?.rms_displacement_px ?? 0;
      if (val > bestAmp) {
        bestAmp = val;
        bestSensor = entry;
        bestFreq = ax?.dominant_frequency_hz ?? null;
      }
    }

    const budget = bestSensor ? uncertaintyBudgets[bestSensor.spec.sensor_id] : undefined;
    const unit = isCalibrated && budget?.u_expanded_95_disp_mm != null ? "mm" : "px";
    const u95 =
      unit === "mm"
        ? budget?.u_expanded_95_disp_mm
        : budget
          ? Math.hypot(budget.u_tracking_px, budget.u_ego_residual_px, budget.u_parallax_px) * budget.k_factor
          : null;

    const dispFreq = activeOds?.frequency_hz ?? bestFreq;
    return {
      sensorId: bestSensor?.spec.sensor_id || "--",
      ampStr: bestAmp >= 0 ? bestAmp.toFixed(4) : "--",
      u95Str: u95 != null ? `± ${u95.toFixed(4)}` : "",
      unit,
      freqStr: dispFreq != null ? `${dispFreq.toFixed(2)} Hz` : "--",
      coverageStatus:
        validity?.uncertainty_state || "MODEL_ESTIMATED_UNVALIDATED",
      usableMaxHz: (summary?.usable_max_hz as number | undefined) ?? null,
    };
  }, [sensorSummaries, uncertaintyBudgets, isCalibrated, activeOds, validity, summary]);

  const nyquistHz = useMemo(() => {
    const fps = Number(summary?.fps_used || fpsOverride || previewFps || 60);
    return fps > 0 ? fps * 0.5 : 30;
  }, [summary, fpsOverride, previewFps]);

  const fMaxHz = useMemo(() => {
    const fps = Number(summary?.fps_used || fpsOverride || previewFps || 60);
    return heroStats.usableMaxHz || (fps > 0 ? fps * 0.42 : null);
  }, [heroStats.usableMaxHz, summary, fpsOverride, previewFps]);

  const cameraPreflight = useMemo(() => {
    const ovr = Number(fpsOverride);
    const upFps =
      uploadId && uploadedFpsState?.uploadId === uploadId ? uploadedFpsState.fps : null;
    const effFps =
      Number.isFinite(ovr) && ovr > 0
        ? ovr
        : upFps && upFps > 0
          ? upFps
          : Number(previewFps || 60);

    const fNyqGuard = 0.42 * effFps;
    const expNum = Number(exposureUs);
    const fExp =
      Number.isFinite(expNum) && expNum > 0 ? 0.443 / (expNum * 1e-6) : Infinity;
    const fMaxPreflight = Math.min(fNyqGuard, fExp);
    const max1xRpm = Math.floor(fMaxPreflight * 60);
    const max2xRpm = Math.floor((fMaxPreflight / 2) * 60);
    const rpmVal = Number(nominalRpm);
    const hasRpm = Number.isFinite(rpmVal) && rpmVal > 0;
    const exceeds1x = hasRpm && rpmVal > max1xRpm;
    const exceeds2x = hasRpm && !exceeds1x && rpmVal > max2xRpm;
    return {
      effFps,
      fMaxPreflight,
      max1xRpm,
      max2xRpm,
      exceeds1x,
      exceeds2x,
      warn: exceeds1x || exceeds2x,
    };
  }, [fpsOverride, uploadId, uploadedFpsState, previewFps, exposureUs, nominalRpm]);

  return (
    <div
      data-testid="inspect-workspace"
      className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden"
    >
      {/* LEFT STAGE (~62%) */}
      <section className="lg:w-[62%] flex flex-col min-h-0 min-w-0 border-r border-[var(--border-hairline)] p-2.5 gap-2">
        {/* Compact Acquisition & Execution Strip */}
        <div className="surface-card rounded-lg px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
          <div className="flex flex-wrap items-center gap-1.5 min-w-0">
            <select
              data-testid="select-inspect-preset"
              value={uploadId ? "__upload__" : selectedPresetId}
              onChange={(e) => {
                if (e.target.value !== "__upload__") {
                  onUploadIdChange(null);
                  onSelectPresetId(e.target.value);
                }
              }}
              className="font-mono text-[11px] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] max-w-[230px]"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                  {p.label} {!p.exists ? "(Missing)" : ""}
                </option>
              ))}
              {uploadId && <option value="__upload__">Uploaded clip ({uploadId})</option>}
            </select>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              onChange={handleUploadFile}
              className="hidden"
            />
            <button
              type="button"
              data-testid="btn-inspect-upload"
              onClick={() => fileInputRef.current?.click()}
              className="flex items-center gap-1 px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[11px] cursor-pointer"
            >
              <Upload className="w-3 h-3" />
              <span>Upload</span>
            </button>

            <select
              data-testid="select-shutter-mode"
              aria-label="Shutter mode"
              value={shutterMode}
              onChange={(e) => setShutterMode(e.target.value as ShutterModeV2)}
              className="font-mono text-[11px] px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
            >
              <option value="GLOBAL">GLOBAL</option>
              <option value="ROLLING">ROLLING</option>
              <option value="UNKNOWN">UNKNOWN</option>
            </select>

            <label className="flex items-center gap-1 text-[10px] font-mono text-[var(--text-secondary)]">
              <span>FPS</span>
              <input
                type="number"
                value={fpsOverride}
                onChange={(e) => onFpsOverrideChange(e.target.value)}
                placeholder="Auto"
                className="w-12 px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
              />
            </label>

            <label className="flex items-center gap-1 text-[10px] font-mono text-[var(--text-secondary)]">
              <span>Exp µs</span>
              <input
                type="number"
                value={exposureUs}
                onChange={(e) => setExposureUs(e.target.value)}
                className="w-14 px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
              />
            </label>

            <label className="flex items-center gap-1 text-[10px] font-mono text-[var(--text-secondary)]">
              <span>RPM</span>
              <input
                type="number"
                value={nominalRpm}
                onChange={(e) =>
                  setNominalRpmOverride({ presetId: selectedPresetId, val: e.target.value })
                }
                className="w-14 px-1.5 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
              />
            </label>

            <select
              data-testid="select-welch-n"
              aria-label="Welch N"
              value={welchN}
              onChange={(e) => setWelchN(Number(e.target.value))}
              className="font-mono text-[10px] px-1.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
            >
              {[64, 128, 256, 512].map((n) => (
                <option key={n} value={n}>
                  N={n}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setPlaceMode(placeMode === "TARGET" ? null : "TARGET")}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-mono border cursor-pointer ${
                placeMode === "TARGET"
                  ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
              }`}
            >
              <Plus className="w-3 h-3" />T
            </button>
            <button
              type="button"
              onClick={() => setPlaceMode(placeMode === "STATIC_ANCHOR" ? null : "STATIC_ANCHOR")}
              className={`flex items-center gap-1 px-2 py-1 rounded text-[11px] font-mono border cursor-pointer ${
                placeMode === "STATIC_ANCHOR"
                  ? "bg-[var(--accent-degraded-dim)] border-[var(--accent-degraded)] text-[var(--accent-degraded)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
              }`}
            >
              <Plus className="w-3 h-3" />A
            </button>

            <button
              type="button"
              data-testid="btn-run-mesh-analysis"
              onClick={handleRunMesh}
              disabled={isRunning}
              className="flex items-center gap-1.5 px-3 py-1 rounded-md bg-[var(--accent-telemetry)] text-slate-950 font-semibold text-xs cursor-pointer hover:opacity-90 disabled:opacity-50"
            >
              {isRunning ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              <span>{isRunning ? "Tracking..." : "Analyze Mesh"}</span>
            </button>
          </div>

          {/* Single-Line Camera Compatibility Preflight */}
          <div
            data-testid="camera-preflight-pill"
            className={`w-full flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-[var(--border-hairline)] text-[10px] font-mono ${
              cameraPreflight.warn
                ? "text-[var(--accent-degraded)]"
                : "text-[var(--text-secondary)]"
            }`}
          >
            <span className="truncate">
              Usable Band &lt;= {cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Max 1X:{" "}
              {cameraPreflight.max1xRpm.toLocaleString("en-US")} RPM · Max 2X:{" "}
              {cameraPreflight.max2xRpm.toLocaleString("en-US")} RPM
            </span>
            {cameraPreflight.warn && (
              <span
                data-testid="camera-preflight-warning"
                className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 text-[var(--accent-degraded)] font-semibold shrink-0"
              >
                <AlertTriangle className="w-3 h-3 shrink-0" />
                {cameraPreflight.exceeds1x
                  ? "RPM exceeds camera 1X ceiling — harmonics aliased/unobservable"
                  : "RPM exceeds camera 2X ceiling — 2X harmonic unobservable"}
              </span>
            )}
          </div>
        </div>

        {runError && (
          <div className="px-3 py-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 text-rose-400 text-[11px] shrink-0">
            {runError}
          </div>
        )}

        {/* Primary Optical Viewfinder */}
        <div className="flex-1 min-h-[220px] min-w-0">
          <VibeFieldCanvas
            previewImageBase64={previewImageBase64}
            nativeWidth={nativeWidth}
            nativeHeight={nativeHeight}
            sensors={sensors}
            sensorSummaries={sensorSummaries}
            textureScores={textureScores}
            vibefield={activeVibeField}
            ods={activeOds}
            validity={validity}
            calibration={activeCalibration}
            autoMeshProposal={autoMeshProposal}
            selectedSensorId={selectedSensorId}
            spotlightSensorId={spotlightSensorId}
            overlayMode={overlayMode}
            onOverlayModeChange={onOverlayModeChange}
            phaseDeg={phaseDeg}
            onPhaseDegChange={setPhaseDeg}
            isPlaying={isPlaying}
            onTogglePlaying={() => setIsPlaying((p) => !p)}
            magGain={magGain}
            onMagGainChange={setMagGain}
            theme={theme}
            odsUnits={
              summary?.ods_units === "mm" || summary?.ods_units === "px"
                ? summary.ods_units
                : isCalibrated
                  ? "mm"
                  : "px"
            }
            onSelectSensor={(sid) => {
              setSelectedSensorId(sid);
              setDockTab("channels");
            }}
            onAcceptAutoMesh={onAcceptAutoMesh}
            onDiscardAutoMesh={onDiscardAutoMesh}
            onCanvasClickAdd={handleCanvasClickAdd}
          />
        </div>

        {/* Bottom Dock Tabs: Spectrum | Channels | Magnifier */}
        <div className="surface-card rounded-lg h-[210px] shrink-0 flex flex-col overflow-hidden">
          <div className="h-8 px-2.5 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-1">
              {(
                [
                  ["spectrum", "Spectrum"],
                  ["channels", `Channels (${sensorSummaries.length || sensors.length})`],
                  ["magnifier", "Magnifier"],
                ] as const
              ).map(([tid, label]) => (
                <button
                  key={tid}
                  type="button"
                  data-testid={`dock-tab-${tid}`}
                  onClick={() => setDockTab(tid)}
                  className={`px-2 py-0.5 rounded text-[11px] font-medium cursor-pointer transition-colors ${
                    dockTab === tid
                      ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {odsQueryBusy && (
              <span className="font-mono text-[10px] text-[var(--accent-telemetry)]">
                Syncing ODS + VibeField...
              </span>
            )}
          </div>

          <div className="flex-1 min-h-0 p-2 overflow-hidden">
            {dockTab === "spectrum" && (
              <SpectrumCanvas
                series={spectrumSeries}
                activeFreqHz={activeOds?.frequency_hz ?? null}
                usableMaxHz={fMaxHz}
                nyquistHz={nyquistHz}
                nominalRpm={Number(nominalRpm) || null}
                unitsLabel={isCalibrated ? "mm²/Hz" : "px²/Hz"}
                theme={theme}
                onSelectFreqHz={handleFrequencyClick}
              />
            )}

            {dockTab === "channels" && (
              <div className="h-full flex gap-2.5 overflow-hidden">
                <div
                  tabIndex={0}
                  role="region"
                  aria-label="Virtual Sensor Channels"
                  className="flex-1 min-w-0 overflow-auto"
                >
                  <table
                    data-testid="mesh-channel-table"
                    className="w-full text-left border-collapse font-mono text-[11px]"
                  >
                    <thead>
                      <tr className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                        <th className="py-1 px-1.5">Sensor</th>
                        <th className="py-1 px-1.5">Role</th>
                        <th className="py-1 px-1.5">DOF</th>
                        <th className="py-1 px-1.5">Valid</th>
                        <th className="py-1 px-1.5">Freq</th>
                        <th className="py-1 px-1.5">RMS Amp</th>
                        <th className="py-1 px-1.5 text-right">95% U95</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-hairline)]">
                      {sensorSummaries.length > 0
                        ? sensorSummaries.map((entry) => {
                            const spec = entry.spec;
                            const budget = uncertaintyBudgets[spec.sensor_id];
                            const primaryAxis =
                              entry.x_axis &&
                              (!entry.y_axis ||
                                entry.x_axis.rms_displacement_px >= entry.y_axis.rms_displacement_px)
                                ? entry.x_axis
                                : entry.y_axis;
                            const isSelected = selectedSensorId === spec.sensor_id;
                            const rejected = spec.dof_mode === "REJECTED";
                            const u95Txt = budget
                              ? isCalibrated && budget.u_expanded_95_disp_mm != null
                                ? `±${budget.u_expanded_95_disp_mm.toFixed(4)} mm`
                                : `±${(
                                    Math.hypot(
                                      budget.u_tracking_px,
                                      budget.u_ego_residual_px,
                                      budget.u_parallax_px,
                                    ) * budget.k_factor
                                  ).toFixed(4)} px`
                              : "--";

                            return (
                              <tr
                                key={spec.sensor_id}
                                data-testid={`mesh-channel-row-${spec.sensor_id}`}
                                onClick={() => setSelectedSensorId(spec.sensor_id)}
                                className={`cursor-pointer ${
                                  isSelected
                                    ? "bg-[var(--accent-telemetry-dim)]"
                                    : "hover:bg-[var(--bg-subtle)]"
                                }`}
                              >
                                <td className="py-1 px-1.5 font-semibold whitespace-nowrap">
                                  {spec.sensor_id}
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap">
                                  <span
                                    className={
                                      spec.role === "TARGET"
                                        ? "text-[var(--accent-telemetry)]"
                                        : "text-[var(--accent-degraded)]"
                                    }
                                  >
                                    {spec.role === "TARGET" ? "TARGET" : "ANCHOR"}
                                  </span>
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap">
                                  <span className="inline-flex items-center gap-1">
                                    {rejected ? (
                                      <XCircle className="w-3 h-3 text-slate-400" />
                                    ) : spec.dof_mode === "1D_DIRECTIONAL" ? (
                                      <AlertTriangle className="w-3 h-3 text-amber-400" />
                                    ) : (
                                      <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                                    )}
                                    <span>{spec.dof_mode}</span>
                                  </span>
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap tabular-nums">
                                  {(entry.valid_frame_fraction * 100).toFixed(0)}%
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap tabular-nums">
                                  {primaryAxis?.dominant_frequency_hz != null
                                    ? `${primaryAxis.dominant_frequency_hz.toFixed(1)} Hz`
                                    : "--"}
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap tabular-nums">
                                  {primaryAxis
                                    ? isCalibrated && primaryAxis.rms_displacement_mm != null
                                      ? `${primaryAxis.rms_displacement_mm.toFixed(4)} mm`
                                      : `${primaryAxis.rms_displacement_px.toFixed(4)} px`
                                    : "--"}
                                </td>
                                <td className="py-1 px-1.5 whitespace-nowrap text-right tabular-nums text-[var(--text-secondary)]">
                                  {u95Txt}
                                </td>
                              </tr>
                            );
                          })
                        : sensors.map((spec) => (
                            <tr
                              key={spec.sensor_id}
                              onClick={() => setSelectedSensorId(spec.sensor_id)}
                              className="cursor-pointer hover:bg-[var(--bg-subtle)]"
                            >
                              <td className="py-1 px-1.5 font-semibold">{spec.sensor_id}</td>
                              <td className="py-1 px-1.5">{spec.role}</td>
                              <td className="py-1 px-1.5">{spec.dof_mode}</td>
                              <td className="py-1 px-1.5">--</td>
                              <td className="py-1 px-1.5">--</td>
                              <td className="py-1 px-1.5">--</td>
                              <td className="py-1 px-1.5 text-right">--</td>
                            </tr>
                          ))}
                    </tbody>
                  </table>
                </div>

                {/* Inline Time Waveform Inset when bundle CSV loaded */}
                {bundleData && (
                  <div className="hidden xl:flex flex-col w-[260px] shrink-0 border-l border-[var(--border-hairline)] pl-2.5 gap-1">
                    <span className="font-mono text-[10px] text-[var(--text-secondary)]">
                      Waveform u(t) · {selectedSensorId || Object.keys(bundleData.channels)[0]}
                    </span>
                    <canvas
                      ref={waveformCanvasRef}
                      className="w-full h-[88px] rounded border border-[var(--border-hairline)]"
                    />
                  </div>
                )}
              </div>
            )}

            {dockTab === "magnifier" && (
              <div className="h-full flex items-center gap-3 overflow-auto">
                <div className="flex flex-col gap-1.5 shrink-0">
                  <div className="text-[10px] font-mono text-amber-400 uppercase tracking-wider">
                    Visual Motion Magnification (Quarantined Aid)
                  </div>
                  <div className="flex items-center gap-1">
                    {([1, 2, 3, 4] as const).map((ord) => (
                      <button
                        key={ord}
                        type="button"
                        onClick={() => setMagnifyOrder(ord)}
                        className={`px-2 py-0.5 rounded font-mono text-[11px] border cursor-pointer ${
                          magnifyOrder === ord
                            ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)]"
                            : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                        }`}
                      >
                        {ord}X
                      </button>
                    ))}
                    <button
                      type="button"
                      data-testid="btn-render-magnifier"
                      onClick={handleRunMagnify}
                      disabled={magnifyBusy}
                      className="ml-2 px-2.5 py-0.5 rounded bg-[var(--accent-degraded)] text-slate-950 font-semibold text-[11px] cursor-pointer flex items-center gap-1"
                    >
                      {magnifyBusy ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Sparkles className="w-3 h-3" />
                      )}
                      Render {magnifyOrder}X
                    </button>
                  </div>
                  {magnifyError && (
                    <span className="text-[10px] text-rose-400">{magnifyError}</span>
                  )}
                  <span className="text-[10px] text-[var(--text-muted)] max-w-[300px]">
                    {magnifyResult?.quarantine_note ||
                      "Quarantined bandpass visualization — not used for displacement metrology or diagnostics."}
                  </span>
                </div>

                {magnifyResult && (
                  <div className="h-full flex items-center gap-2 ml-auto">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={magnifyResult.media_data_url}
                      alt={`Band-selective ${magnifyResult.harmonic_order}X magnification preview`}
                      className="h-full max-h-[152px] rounded border border-[var(--border-hairline)] object-contain"
                    />
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      {/* RIGHT INSPECTOR (~38%): View Switch + Engineer / Operator Modes */}
      <aside className="lg:w-[38%] flex flex-col min-h-0 min-w-0 p-3 gap-2.5 bg-[var(--bg-canvas)] overflow-hidden">
        <div className="flex items-center justify-between gap-2 shrink-0">
          <div
            role="tablist"
            aria-label="Inspector View Mode"
            className="grid grid-cols-2 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] w-48"
          >
            <button
              type="button"
              role="tab"
              data-testid="btn-view-engineer"
              aria-selected={inspectorView === "engineer"}
              onClick={() => setInspectorView("engineer")}
              className={`px-2 py-1 rounded-md text-[11px] font-semibold cursor-pointer transition-colors ${
                inspectorView === "engineer"
                  ? "bg-[var(--bg-surface-solid)] text-[var(--accent-telemetry)] border border-[var(--border-hairline)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
              }`}
            >
              Engineer
            </button>
            <button
              type="button"
              role="tab"
              data-testid="btn-view-operator"
              aria-selected={inspectorView === "operator"}
              onClick={() => setInspectorView("operator")}
              className={`px-2 py-1 rounded-md text-[11px] font-semibold cursor-pointer transition-colors ${
                inspectorView === "operator"
                  ? "bg-[var(--bg-surface-solid)] text-[var(--accent-telemetry)] border border-[var(--border-hairline)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
              }`}
            >
              Operator
            </button>
          </div>

          {referenceRun && (
            <span className="px-2 py-0.5 rounded border border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-mono text-[10px] truncate max-w-[180px]">
              Ref: {referenceRun.run_id}
            </span>
          )}
        </div>

        {inspectorView === "operator" ? (
          <OperatorSummaryPanel
            activeRun={activeRun}
            validity={validity}
            diagnosticsV2={diagnosticsV2}
            activeOds={activeOds}
            hotspotSensorId={heroStats.sensorId}
            ampStr={heroStats.ampStr}
            u95Str={heroStats.u95Str}
            unit={heroStats.unit}
            freqStr={heroStats.freqStr}
            sensors={sensors}
            spotlightSensorId={spotlightSensorId}
            onSpotlightSensor={(sid) => {
              setSpotlightSensorId(sid);
              if (sid) setSelectedSensorId(sid);
            }}
            meshRuns={meshRuns}
            referenceRun={referenceRun}
            onSelectReferenceRun={onSelectReferenceRun}
            repairComparison={repairComparison}
          />
        ) : (
          <>
            {/* 1. Hero Tabular Readout */}
            <div
              data-testid="hero-tabular-readout"
              className="surface-card rounded-lg p-3 flex flex-col gap-1 shrink-0"
            >
              <div className="flex items-center justify-between text-[10px] font-mono text-[var(--text-secondary)]">
                <span>PEAK STRUCTURAL RESPONSE</span>
                <span
                  data-testid="uncertainty-state-pill"
                  className={`px-1.5 py-0.5 rounded border ${
                    validity?.calibration_state === "PIXEL_ONLY"
                      ? "border-sky-500/30 bg-sky-500/10 text-sky-400"
                      : "border-amber-500/30 bg-amber-500/10 text-amber-400"
                  }`}
                >
                  {validity?.calibration_state === "PIXEL_ONLY"
                    ? "PIXEL_ONLY · Uncalibrated"
                    : "U95 Model-Est. · Lab Unvalidated"}
                </span>
              </div>

              <div className="flex items-baseline gap-2 font-mono tabular-nums pt-0.5">
                <span className="text-2xl font-bold tracking-tight">
                  {heroStats.ampStr}
                </span>
                {heroStats.u95Str && (
                  <span className="text-sm font-medium text-[var(--accent-telemetry)]">
                    {heroStats.u95Str} {heroStats.unit}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-[var(--text-secondary)]">
                <span>{heroStats.freqStr}</span>
                <span>·</span>
                <span>Sensor {heroStats.sensorId}</span>
                {activeOds?.baseline_mac != null && (
                  <>
                    <span>·</span>
                    <span
                      className={
                        activeOds.baseline_mac < 0.85
                          ? "text-amber-400 font-semibold"
                          : "text-emerald-400"
                      }
                    >
                      MAC {activeOds.baseline_mac.toFixed(3)}
                    </span>
                  </>
                )}
              </div>
            </div>

            {referenceRun && repairComparison && (
              <RepairVerificationCard
                compact
                comparison={repairComparison}
                onClearReference={
                  onSelectReferenceRun ? () => onSelectReferenceRun(null) : undefined
                }
              />
            )}

            {/* 2. Zero-Line Harmonic Phase-Reticle Fingerprint */}
            <div className="shrink-0">
              <HarmonicFingerprint
                evidence={diagnosticsV2?.layer2_ml?.physical_evidence}
                indicators={diagnosticsV2?.layer1_physics?.indicators ?? null}
                spectrum={spectrumSeries[0] ?? null}
                ods={activeOds}
                fMaxHz={fMaxHz}
                nominalRpm={Number(nominalRpm) || null}
                theme={theme}
              />
            </div>

            {/* 3. Structured Diagnostic Ledger */}
            <div className="surface-card rounded-lg p-3 flex-1 min-h-0 flex flex-col overflow-hidden">
              {diagnosticsV2 ? (
                <StructuredDiagnosticLedger
                  diagnosticsV2={diagnosticsV2}
                  validityV2={validity}
                  spotlightSensorId={spotlightSensorId}
                  onSpotlightSensor={(sid) => {
                    setSpotlightSensorId(sid);
                    if (sid) setSelectedSensorId(sid);
                  }}
                />
              ) : (
                <div className="flex-1 flex flex-col items-center justify-center text-center p-4 gap-2 text-xs text-[var(--text-secondary)]">
                  <Activity className="w-6 h-6 text-[var(--accent-telemetry)] opacity-60" />
                  <span className="font-medium">No diagnostic evidence loaded yet</span>
                  <span className="text-[11px] text-[var(--text-muted)] max-w-[260px]">
                    Click <strong>AutoMesh</strong> in the command bar or run <strong>Analyze Mesh</strong> to inspect spatial physics and gated ML triage.
                  </span>
                </div>
              )}
            </div>
          </>
        )}
      </aside>
    </div>
  );
};
