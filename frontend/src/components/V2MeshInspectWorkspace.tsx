"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import type {
  Asset,
  CameraCalibrationV2,
  MeshProgressEventV2,
  OdsQueryResponseV2,
  Preset,
  ShutterModeV2,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  TexturePreviewItemV2,
  VideoPreview,
  VirtualSensorSpecV2,
} from "@/lib/types";
import {
  api,
  buildFocusedChannelTelemetry,
  connectMeshProgressSocket,
  downloadMeshAuditBundle,
  fetchMeshDisplacementsFromBundle,
} from "@/lib/api";
import type { ParsedMeshDisplacements } from "@/lib/meshBundle";
import { RoiInteractiveCanvas } from "./RoiInteractiveCanvas";
import { CalibrationWizard } from "./CalibrationWizard";
import { UncertaintyBadge } from "./UncertaintyBadge";
import { SpatialOdsView } from "./SpatialOdsView";
import { MeshChannelTable } from "./MeshChannelTable";
import { OscilloscopeCanvas } from "./OscilloscopeCanvas";
import { SpectrumPlot } from "./SpectrumPlot";
import { DiagnosticPanel } from "./DiagnosticPanel";
import {
  AlertTriangle,
  BookmarkCheck,
  CheckCircle2,
  Compass,
  Download,
  Film,
  Loader2,
  Play,
  RefreshCw,
  Upload,
} from "lucide-react";

interface V2MeshInspectWorkspaceProps {
  assets: Asset[];
  selectedAssetId: string;
  onSelectAssetId: (assetId: string) => void;
  onRefreshAssets?: () => Promise<void> | void;
  presets: Preset[];
  selectedPresetId: string;
  onSelectPresetId: (presetId: string) => void;
  uploadedFile: File | null;
  isUploading: boolean;
  onFileUpload: (e: React.ChangeEvent<HTMLInputElement>) => void;
  onClearUpload: () => void;
  previewData: VideoPreview | null;
  fpsOverride: number | null;
  onFpsOverrideChange: (val: number | null) => void;
  nperseg: number;
  onNpersegChange: (val: number) => void;
}

function buildDefaultMeshSensors(
  fw: number,
  fh: number,
  assetId: string,
): VirtualSensorSpecV2[] {
  const box = Math.max(32, Math.min(80, Math.floor(Math.min(fw, fh) / 4)));
  const yTgt = Math.max(8, Math.min(fh - box - 8, Math.floor(fh * 0.25)));
  const xT1 = Math.max(8, Math.min(fw - box - 8, Math.floor(fw * 0.25)));
  const xT2 = Math.max(xT1 + 16, Math.min(fw - box - 8, Math.floor(fw * 0.6)));
  const yAnc = Math.max(8, Math.min(fh - box - 8, Math.floor(fh * 0.68)));
  const xA1 = Math.max(8, Math.min(fw - box - 8, Math.floor(fw * 0.15)));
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
      label: "Rigid Frame Anchor",
      role: "STATIC_ANCHOR",
      asset_id: aid,
      bbox_xywh: [xA1, yAnc, box, box],
      ref_center_px: [xA1 + box / 2, yAnc + box / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
  ];
}

export const V2MeshInspectWorkspace: React.FC<V2MeshInspectWorkspaceProps> = ({
  assets,
  selectedAssetId,
  onSelectAssetId,
  onRefreshAssets,
  presets,
  selectedPresetId,
  onSelectPresetId,
  uploadedFile,
  isUploading,
  onFileUpload,
  onClearUpload,
  previewData,
  fpsOverride,
  onFpsOverrideChange,
  nperseg,
  onNpersegChange,
}) => {
  const nativeWidth = previewData?.frame_width || previewData?.width || 1280;
  const nativeHeight = previewData?.frame_height || previewData?.height || 720;
  const previewImageBase64 =
    previewData?.preview_image_base64 ||
    (previewData as (VideoPreview & { preview_png_base64?: string }) | null)?.preview_png_base64 ||
    null;

  const [meshSensors, setMeshSensors] = useState<VirtualSensorSpecV2[]>(() =>
    buildDefaultMeshSensors(nativeWidth, nativeHeight, selectedAssetId),
  );
  const [activeMeshSensorId, setActiveMeshSensorId] = useState<string | null>("T1");
  const [textureScores, setTextureScores] = useState<Record<string, TexturePreviewItemV2>>({});
  const [texturePreviewLoading, setTexturePreviewLoading] = useState<boolean>(false);

  // Calibration + Acquisition shutter parameters
  const [calibration, setCalibration] = useState<CameraCalibrationV2 | null>(null);
  const [isWizardOpen, setIsWizardOpen] = useState<boolean>(false);
  const [shutterMode, setShutterMode] = useState<ShutterModeV2>("UNKNOWN");
  const [exposureUs, setExposureUs] = useState<string>("");
  const [rowReadoutUs, setRowReadoutUs] = useState<string>("");
  const [nominalRpmOverride, setNominalRpmOverride] = useState<string | null>(null);
  const selectedAssetRpm = useMemo(() => {
    const found = assets.find((a) => a.asset_id === selectedAssetId);
    return found?.nominal_speed_rpm ?? found?.nominal_rpm ?? null;
  }, [assets, selectedAssetId]);
  const nominalRpm =
    nominalRpmOverride !== null
      ? nominalRpmOverride
      : selectedAssetRpm != null
        ? String(selectedAssetRpm)
        : "";

  // Spatial Baselines
  const [spatialBaselines, setSpatialBaselines] = useState<StoredSpatialBaselineV2[]>([]);
  const [selectedSpatialBaselineId, setSelectedSpatialBaselineId] = useState<string>("");

  // Execution & Results
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [progress, setProgress] = useState<MeshProgressEventV2 | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const [meshRun, setMeshRun] = useState<StoredMeshRunV2 | null>(null);
  const [activeOdsQuery, setActiveOdsQuery] = useState<OdsQueryResponseV2 | null>(null);
  const [isQueryingOds, setIsQueryingOds] = useState<boolean>(false);
  const [parsedBundle, setParsedBundle] = useState<ParsedMeshDisplacements | null>(null);
  const [focusedSensorId, setFocusedSensorId] = useState<string>("T1");
  const [isSavingBaseline, setIsSavingBaseline] = useState<boolean>(false);
  const [isExportingZip, setIsExportingZip] = useState<boolean>(false);

  // Derive valid in-bounds sensors safely when frame dimensions change
  const effectiveMeshSensors = useMemo(() => {
    const anyOutside = meshSensors.some((s) => {
      const [x, y, w, h] = s.bbox_xywh;
      return x < 0 || y < 0 || x + w > nativeWidth || y + h > nativeHeight;
    });
    if (anyOutside || meshSensors.length === 0) {
      return buildDefaultMeshSensors(nativeWidth, nativeHeight, selectedAssetId);
    }
    return meshSensors;
  }, [meshSensors, nativeWidth, nativeHeight, selectedAssetId]);

  // Load persisted calibrations & spatial baselines for asset
  useEffect(() => {
    api
      .listSpatialBaselines(selectedAssetId || undefined)
      .then(setSpatialBaselines)
      .catch(() => setSpatialBaselines([]));
  }, [selectedAssetId]);

  // Debounced live texture scoring via POST /api/mesh/preview-texture
  const runTexturePreview = useCallback(async () => {
    if (!previewData || effectiveMeshSensors.length === 0) return;
    if (!uploadedFile && !selectedPresetId && !previewImageBase64) return;
    try {
      setTexturePreviewLoading(true);
      const validPayload = effectiveMeshSensors.map((s) => {
        const [x, y, w, h] = s.bbox_xywh;
        const cx = Math.max(0, Math.min(nativeWidth - 6, Math.round(x)));
        const cy = Math.max(0, Math.min(nativeHeight - 6, Math.round(y)));
        const cw = Math.max(5, Math.min(nativeWidth - cx, Math.round(w)));
        const ch = Math.max(5, Math.min(nativeHeight - cy, Math.round(h)));
        return { sensor_id: s.sensor_id, bbox_xywh: [cx, cy, cw, ch] as [number, number, number, number] };
      });
      const res = await api.previewMeshTexture({
        preset_id: uploadedFile ? null : selectedPresetId || null,
        upload_id: uploadedFile ? previewData.upload_id || null : null,
        image_base64: !uploadedFile && !selectedPresetId ? previewImageBase64 : null,
        sensors: validPayload,
      });
      const nextMap: Record<string, TexturePreviewItemV2> = {};
      for (const item of res.sensors) {
        nextMap[item.sensor_id] = item;
      }
      setTextureScores(nextMap);
    } catch {
      // Non-fatal preview error while dragging
    } finally {
      setTexturePreviewLoading(false);
    }
  }, [previewData, effectiveMeshSensors, uploadedFile, selectedPresetId, previewImageBase64, nativeWidth, nativeHeight]);

  useEffect(() => {
    const timer = setTimeout(() => {
      runTexturePreview();
    }, 180);
    return () => clearTimeout(timer);
  }, [runTexturePreview]);

  const handleQueryOds = useCallback(
    async (freqHz: number, referenceSensorId?: string | null) => {
      if (!meshRun) return;
      try {
        setIsQueryingOds(true);
        const res = await api.getMeshOds(meshRun.run_id, {
          freq_hz: freqHz,
          reference_sensor_id: referenceSensorId || undefined,
        });
        setActiveOdsQuery(res);
      } catch (err: unknown) {
        setErrorMessage(err instanceof Error ? err.message : "Failed to query ODS slice");
      } finally {
        setIsQueryingOds(false);
      }
    },
    [meshRun],
  );

  const handleRunMesh = async () => {
    if (!previewData || effectiveMeshSensors.length === 0) return;
    const clientRunId = `mesh_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;
    let closeWs: (() => void) | null = null;
    try {
      setIsRunning(true);
      setErrorMessage(null);
      setStatusMessage(null);
      setProgress(null);
      setActiveOdsQuery(null);
      setParsedBundle(null);

      closeWs = connectMeshProgressSocket(clientRunId, (ev) => {
        setProgress(ev);
      });

      const expVal = exposureUs.trim() ? Number(exposureUs) : null;
      const rowVal = rowReadoutUs.trim() ? Number(rowReadoutUs) : null;
      const rpmVal = nominalRpm.trim() ? Number(nominalRpm) : null;

      const syncedSensors = effectiveMeshSensors.map((s) => ({
        ...s,
        asset_id: selectedAssetId || s.asset_id || "default_asset",
      }));

      const res = await api.runMeshInspection({
        run_id: clientRunId,
        asset_id: selectedAssetId || null,
        preset_id: uploadedFile ? null : selectedPresetId || null,
        upload_id: uploadedFile ? previewData.upload_id || null : null,
        sensors: syncedSensors,
        calibration_id: calibration?.calibration_id || null,
        calibration: calibration || null,
        spatial_baseline_id: selectedSpatialBaselineId || null,
        nominal_rpm: rpmVal && rpmVal > 0 ? rpmVal : null,
        fps_override: fpsOverride,
        nperseg,
        shutter_mode: shutterMode,
        exposure_us: expVal && expVal > 0 ? expVal : null,
        row_readout_us: rowVal && rowVal > 0 ? rowVal : null,
      });

      setMeshRun(res);
      const firstTarget =
        res.summary?.target_sensor_ids?.[0] ||
        res.summary?.sensors?.[0]?.spec?.sensor_id ||
        "T1";
      setFocusedSensorId(firstTarget);

      // Query initial ODS slice for coherence matrix if valid/available
      if (res.ods_results && res.ods_results.length > 0 && res.validity?.validity_state !== "REJECTED") {
        api
          .getMeshOds(res.run_id, { freq_hz: res.ods_results[0].frequency_hz })
          .then(setActiveOdsQuery)
          .catch(() => {});
      }

      // Populate real waveform + Welch PSD curves asynchronously from audit bundle CSV
      fetchMeshDisplacementsFromBundle(res.run_id)
        .then((parsed) => {
          if (parsed) setParsedBundle(parsed);
        })
        .catch(() => {});
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Mesh inspection failed");
    } finally {
      closeWs?.();
      setIsRunning(false);
    }
  };

  const handleSaveSpatialBaseline = async () => {
    if (!meshRun) return;
    try {
      setIsSavingBaseline(true);
      setErrorMessage(null);
      setStatusMessage(null);

      let assetIdToUse = selectedAssetId;
      if (!assetIdToUse) {
        const createdAsset = await api.createAsset({
          name: `Mesh Asset ${new Date().toISOString().slice(0, 16)}`,
          nominal_rpm: nominalRpm ? Number(nominalRpm) : null,
          expected_fps: meshRun.summary.fps_used || 60,
          default_target_roi: { x: 360, y: 110, width: 120, height: 120 },
          default_anchor_roi: { x: 60, y: 100, width: 120, height: 120 },
        });
        assetIdToUse = createdAsset.asset_id;
        onSelectAssetId(assetIdToUse);
        await onRefreshAssets?.();
      }

      const saved = await api.createSpatialBaseline({
        asset_id: assetIdToUse,
        run_id: meshRun.run_id,
        notes: `Captured from mesh run ${meshRun.run_id}`,
      });
      setSpatialBaselines((prev) => [saved, ...prev]);
      setSelectedSpatialBaselineId(saved.baseline_id);
      setStatusMessage(
        `Saved SpatialBaseline '${saved.baseline_id}' (${saved.spatial_baseline.sensor_ids.length} channels).`,
      );
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to save spatial baseline");
    } finally {
      setIsSavingBaseline(false);
    }
  };

  const handleDownloadBundle = async () => {
    if (!meshRun) return;
    try {
      setIsExportingZip(true);
      await downloadMeshAuditBundle(meshRun.run_id);
    } catch (err: unknown) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to download audit bundle");
    } finally {
      setIsExportingZip(false);
    }
  };

  // Build Oscilloscope & Welch PSD data for focusedSensorId
  const focusedSummary = useMemo(
    () =>
      meshRun?.summary?.sensors?.find((s) => s.spec.sensor_id === focusedSensorId) ??
      meshRun?.summary?.sensors?.[0] ??
      null,
    [meshRun, focusedSensorId],
  );

  const {
    samples: focusedSamples,
    xMetrics: focusedSpectrumX,
    yMetrics: focusedSpectrumY,
  } = useMemo(
    () =>
      buildFocusedChannelTelemetry(
        parsedBundle,
        focusedSummary,
        meshRun?.summary?.fps_used || 0,
        nperseg,
      ),
    [parsedBundle, focusedSummary, meshRun, nperseg],
  );

  const clickablePeaks = useMemo(() => {
    if (!meshRun) return [];
    const out: Array<{ freqHz: number; label: string }> = [];
    for (const o of meshRun.ods_results || []) {
      out.push({
        freqHz: o.frequency_hz,
        label: o.order_multiple != null ? `${o.order_multiple.toFixed(1)}X` : "ODS Peak",
      });
    }
    const fallbackAx = focusedSummary?.x_axis ?? focusedSummary?.y_axis;
    if (out.length === 0 && fallbackAx?.dominant_frequency_hz) {
      out.push({
        freqHz: fallbackAx.dominant_frequency_hz,
        label: focusedSummary?.x_axis ? "X Peak" : "Y Peak",
      });
    }
    return out;
  }, [meshRun, focusedSummary]);

  const selectedOdsFreq =
    activeOdsQuery?.ods?.frequency_hz ??
    meshRun?.ods_results?.[0]?.frequency_hz ??
    null;

  return (
    <div data-testid="v2-mesh-workspace" className="flex flex-col gap-5">
      {errorMessage && (
        <div
          role="alert"
          data-testid="v2-error-banner"
          className="flex items-center justify-between p-3.5 bg-rose-500/10 border border-rose-500/25 rounded-xl text-rose-200 text-xs"
        >
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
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

      {statusMessage && (
        <div className="flex items-center justify-between p-3.5 bg-emerald-500/10 border border-emerald-500/25 rounded-xl text-emerald-200 text-xs">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 shrink-0 text-emerald-400" />
            <span>{statusMessage}</span>
          </div>
          <button
            type="button"
            onClick={() => setStatusMessage(null)}
            className="text-zinc-400 hover:text-white cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Acquisition, Calibration & Mesh Source Configuration Card */}
      <div className="p-5 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-3">
          <div className="flex items-center gap-2">
            <Compass className="w-4 h-4 text-sky-400 shrink-0" />
            <h2 className="text-sm font-semibold text-white">
              Virtual Sensor Mesh &amp; Planar Metrology Workstation (V2)
            </h2>
          </div>
          <div className="flex items-center gap-2 text-xs">
            <span
              data-testid="v2-active-cal-pill"
              className={`px-2.5 py-0.5 rounded-full font-mono text-[11px] border ${
                calibration?.level === "PLANAR_CALIBRATED"
                  ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-300"
                  : calibration?.level === "SCALAR_LEGACY"
                    ? "bg-amber-500/10 border-amber-500/25 text-amber-300"
                    : "bg-zinc-800 border-white/[0.1] text-zinc-300"
              }`}
            >
              {calibration
                ? `${calibration.level} · ${calibration.plane_label}`
                : "PIXEL_ONLY (Uncalibrated)"}
            </span>
            <button
              type="button"
              data-testid="btn-launch-calibration-wizard"
              onClick={() => setIsWizardOpen(true)}
              className="px-3 py-1 rounded-md bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/30 text-sky-300 font-medium cursor-pointer"
            >
              Calibration Wizard
            </button>
          </div>
        </div>

        {/* Row 1: Video Source, Upload, Asset, Spatial Baseline */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3.5 text-xs">
          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Benchmark preset
            </label>
            <select
              disabled={isRunning || uploadedFile !== null}
              value={selectedPresetId}
              onChange={(e) => onSelectPresetId(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-3 py-2 text-zinc-100"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Upload video (.mp4, .avi)
            </label>
            <div className="flex items-center gap-2">
              <label className="flex-1 flex items-center justify-center gap-2 px-3 py-2 bg-[#161920] hover:bg-[#1c202a] border border-white/[0.1] rounded-lg cursor-pointer text-zinc-200 transition">
                <Upload className="w-3.5 h-3.5 text-sky-400" />
                <span className="truncate">
                  {uploadedFile ? uploadedFile.name : "Choose file"}
                </span>
                <input
                  type="file"
                  accept="video/*"
                  onChange={onFileUpload}
                  className="hidden"
                />
              </label>
              {uploadedFile && (
                <button
                  type="button"
                  onClick={onClearUpload}
                  className="px-2.5 py-2 bg-white/[0.04] border border-white/[0.1] rounded-lg text-zinc-300 cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Machine asset
            </label>
            <select
              value={selectedAssetId}
              onChange={(e) => onSelectAssetId(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-3 py-2 text-zinc-100"
            >
              <option value="">None (unassigned)</option>
              {assets.map((a) => (
                <option key={a.asset_id} value={a.asset_id}>
                  {a.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Spatial baseline comparison
            </label>
            <select
              data-testid="select-spatial-baseline"
              value={selectedSpatialBaselineId}
              onChange={(e) => setSelectedSpatialBaselineId(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-3 py-2 text-zinc-100 font-mono"
            >
              <option value="">None (standalone run)</option>
              {spatialBaselines.map((sb) => (
                <option key={sb.baseline_id} value={sb.baseline_id}>
                  {sb.baseline_id} ({sb.spatial_baseline.sensor_ids.length} ch)
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Row 2: Shutter Timing, Exposure, FPS, Welch N, RPM */}
        <div className="grid grid-cols-2 md:grid-cols-6 gap-3 text-xs">
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Shutter Mode</label>
            <select
              data-testid="select-shutter-mode"
              value={shutterMode}
              onChange={(e) => setShutterMode(e.target.value as ShutterModeV2)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            >
              <option value="UNKNOWN">UNKNOWN</option>
              <option value="GLOBAL">GLOBAL</option>
              <option value="ROLLING">ROLLING</option>
            </select>
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Exposure (µs)</label>
            <input
              type="number"
              min="1"
              placeholder="Optional"
              value={exposureUs}
              onChange={(e) => setExposureUs(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Row Readout (µs)</label>
            <input
              type="number"
              min="0.1"
              placeholder={shutterMode === "ROLLING" ? "Required if 2D" : "Optional"}
              value={rowReadoutUs}
              onChange={(e) => setRowReadoutUs(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Nominal RPM</label>
            <input
              type="number"
              min="1"
              placeholder="Optional"
              value={nominalRpm}
              onChange={(e) => setNominalRpmOverride(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">FPS Override</label>
            <input
              type="number"
              min="1"
              placeholder="Auto"
              value={fpsOverride ?? ""}
              onChange={(e) =>
                onFpsOverrideChange(e.target.value ? Number(e.target.value) : null)
              }
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Welch N</label>
            <select
              value={nperseg}
              onChange={(e) => onNpersegChange(Number(e.target.value))}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-1.5 font-mono text-zinc-100"
            >
              <option value={64}>64</option>
              <option value={128}>128</option>
              <option value={256}>256</option>
              <option value={512}>512</option>
            </select>
          </div>
        </div>
      </div>

      {/* Sensor Mesh Interactive Editor + Execution */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-7 flex flex-col gap-3">
          <RoiInteractiveCanvas
            meshMode={true}
            previewImageBase64={previewImageBase64}
            nativeWidth={nativeWidth}
            nativeHeight={nativeHeight}
            targetRoi={{ x: 0, y: 0, width: 64, height: 64 }}
            anchorRoi={{ x: 0, y: 0, width: 64, height: 64 }}
            onTargetRoiChange={() => {}}
            onAnchorRoiChange={() => {}}
            meshSensors={effectiveMeshSensors}
            activeMeshSensorId={activeMeshSensorId}
            onMeshSensorsChange={setMeshSensors}
            onSelectMeshSensor={setActiveMeshSensorId}
            textureScores={textureScores}
            texturePreviewLoading={texturePreviewLoading}
            onOpenCalibrationWizard={() => setIsWizardOpen(true)}
            calibrationV2={calibration}
            isStreaming={isRunning}
            assetId={selectedAssetId || null}
          />

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <button
              type="button"
              data-testid="btn-refresh-texture-preview"
              disabled={texturePreviewLoading || isRunning}
              onClick={runTexturePreview}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#161920] hover:bg-[#1c202a] border border-white/[0.1] text-zinc-200 text-xs cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${texturePreviewLoading ? "animate-spin" : ""}`} />
              Check Texture Gates
            </button>

            <button
              type="button"
              data-testid="btn-run-mesh-analysis"
              disabled={isRunning || isUploading || !previewData || effectiveMeshSensors.length === 0}
              onClick={handleRunMesh}
              className="inline-flex items-center gap-2 px-5 py-2.5 bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold rounded-lg text-xs transition disabled:opacity-40 cursor-pointer"
            >
              {isRunning ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  {progress
                    ? `Tracking ${progress.stage} (${progress.frame_idx}/${progress.total_frames})`
                    : "Running V2 Mesh DIC + CSD..."}
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-slate-950" />
                  Run Virtual Sensor Mesh Analysis (V2)
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Side: Live Summary Card / Empty State */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          {meshRun ? (
            <div className="p-4 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-3.5">
              <div className="flex items-center justify-between border-b border-white/[0.06] pb-2.5">
                <span className="text-xs font-semibold text-white">Mesh Run Telemetry</span>
                <span className="font-mono text-[11px] text-zinc-400">{meshRun.run_id}</span>
              </div>

              <div className="grid grid-cols-3 gap-2.5 text-xs">
                <div className="p-2.5 rounded-lg bg-[#161920] border border-white/[0.06]">
                  <span className="text-[10px] text-zinc-400 block">Frames</span>
                  <span className="font-mono font-semibold text-white tabular-nums">
                    {meshRun.summary.frames_analysed}
                  </span>
                </div>
                <div className="p-2.5 rounded-lg bg-[#161920] border border-white/[0.06]">
                  <span className="text-[10px] text-zinc-400 block">Sampling FPS</span>
                  <span className="font-mono font-semibold text-sky-300 tabular-nums">
                    {meshRun.summary.fps_used.toFixed(1)} Hz
                  </span>
                </div>
                <div className="p-2.5 rounded-lg bg-[#161920] border border-white/[0.06]">
                  <span className="text-[10px] text-zinc-400 block">Active Sensors</span>
                  <span className="font-mono font-semibold text-white tabular-nums">
                    {meshRun.sensor_count} ({meshRun.summary.target_sensor_ids.length} Tgt)
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <button
                  type="button"
                  data-testid="btn-save-spatial-baseline"
                  disabled={
                    isSavingBaseline ||
                    !meshRun.ods_results ||
                    meshRun.ods_results.length === 0 ||
                    meshRun.validity?.validity_state === "REJECTED"
                  }
                  onClick={handleSaveSpatialBaseline}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-300 font-medium text-xs cursor-pointer disabled:opacity-40"
                >
                  {isSavingBaseline ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <BookmarkCheck className="w-3.5 h-3.5" />
                  )}
                  Save Spatial Baseline
                </button>

                <button
                  type="button"
                  data-testid="btn-download-audit-bundle"
                  disabled={isExportingZip}
                  onClick={handleDownloadBundle}
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-[#161920] hover:bg-[#1c202a] border border-white/[0.12] text-zinc-200 font-medium text-xs cursor-pointer disabled:opacity-40"
                >
                  {isExportingZip ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Download className="w-3.5 h-3.5 text-sky-400" />
                  )}
                  Download Audit Bundle (.zip)
                </button>
              </div>
            </div>
          ) : (
            <div className="p-8 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col items-center justify-center text-center text-zinc-400 text-xs gap-2.5 min-h-[260px]">
              <Film className="w-8 h-8 text-zinc-600" />
              <span className="font-medium text-zinc-200 text-sm">
                No V2 Mesh Run Executed
              </span>
              <p className="text-xs text-zinc-500 max-w-xs leading-relaxed">
                Place multiple Target (Sky) &amp; Anchor (Amber) sensors on Frame 0, optionally calibrate planar <span className="font-mono text-zinc-300">H_px_to_mm</span>, then run streaming IC-GN DIC + Hermitian CSD.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Full V2 Analysis Outputs */}
      {meshRun && (
        <div className="flex flex-col gap-5" data-testid="v2-mesh-results">
          <UncertaintyBadge
            validity={meshRun.validity}
            calibration={meshRun.summary.calibration}
          />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
            <div className="xl:col-span-7">
              <SpatialOdsView
                previewImageBase64={previewImageBase64}
                nativeWidth={nativeWidth}
                nativeHeight={nativeHeight}
                sensors={meshRun.summary.sensors}
                odsResults={meshRun.ods_results}
                activeOdsQuery={activeOdsQuery}
                odsUnits={meshRun.summary.ods_units}
                validity={meshRun.validity}
                onQueryOds={handleQueryOds}
                isQueryingOds={isQueryingOds}
              />
            </div>

            <div className="xl:col-span-5 flex flex-col gap-4">
              <div className="flex items-center justify-between text-xs px-1">
                <span className="text-zinc-300 font-medium">
                  Focused Sensor Waveform &amp; PSD:{" "}
                  <strong className="font-mono text-sky-300">
                    {focusedSummary?.spec.sensor_id || "--"}
                  </strong>
                </span>
                <select
                  aria-label="Focus channel for waveform and spectrum"
                  value={focusedSensorId}
                  onChange={(e) => setFocusedSensorId(e.target.value)}
                  className="bg-[#161920] border border-white/[0.1] rounded px-2 py-1 font-mono text-[11px] text-zinc-200"
                >
                  {meshRun.summary.sensors.map((s) => (
                    <option key={s.spec.sensor_id} value={s.spec.sensor_id}>
                      {s.spec.sensor_id} ({s.spec.role})
                    </option>
                  ))}
                </select>
              </div>

              <OscilloscopeCanvas
                samples={focusedSamples}
                maxSamples={focusedSamples.length}
                isStatic={true}
                resetKey={`${meshRun.run_id}_${focusedSensorId}`}
                correlationResponse={focusedSummary?.mean_valid_zncc ?? null}
                height={185}
              />

              <SpectrumPlot
                xMetrics={focusedSpectrumX}
                yMetrics={focusedSpectrumY}
                nominalRpm={nominalRpm ? Number(nominalRpm) : null}
                selectedFreqHz={selectedOdsFreq}
                onFrequencySelect={(f) => handleQueryOds(f)}
                clickablePeaks={clickablePeaks}
                height={200}
              />
            </div>
          </div>

          <MeshChannelTable
            sensors={meshRun.summary.sensors}
            uncertaintyBudgets={meshRun.summary.uncertainty_budgets}
            calibrationLevel={meshRun.summary.calibration?.level ?? "PIXEL_ONLY"}
            selectedSensorId={focusedSensorId}
            onSelectSensor={setFocusedSensorId}
          />

          <DiagnosticPanel
            result={null}
            diagnosticsV2={meshRun.diagnostics_v2}
            validityV2={meshRun.validity}
          />
        </div>
      )}

      {/* Calibration Wizard Native Top-Layer Modal */}
      <CalibrationWizard
        isOpen={isWizardOpen}
        onClose={() => setIsWizardOpen(false)}
        previewImageBase64={previewImageBase64}
        nativeWidth={nativeWidth}
        nativeHeight={nativeHeight}
        assetId={selectedAssetId || null}
        presetId={uploadedFile ? null : selectedPresetId || null}
        uploadId={uploadedFile ? previewData?.upload_id || null : null}
        activeCalibration={calibration}
        onCalibrationSelected={(cal) => setCalibration(cal)}
      />
    </div>
  );
};
