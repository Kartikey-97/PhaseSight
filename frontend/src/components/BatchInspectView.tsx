"use client";

import React, { useState, useEffect, useCallback } from "react";
import type {
  Asset,
  DemoPresetId,
  DiagnosticResult,
  Preset,
  ROI,
  RunItem,
  ScaleCalibration,
  VideoPreview,
} from "@/lib/types";
import { api } from "@/lib/api";
import {
  CALIBRATION_DISCLOSURE,
  formatPeakVelocity,
  formatPhysicalRms,
  formatScaleBadge,
} from "@/lib/calibration";
import { RoiInteractiveCanvas } from "./RoiInteractiveCanvas";
import { OscilloscopeCanvas } from "./OscilloscopeCanvas";
import { SpectrumPlot } from "./SpectrumPlot";
import { OrbitPlot } from "./OrbitPlot";
import { MotionMagnifierCard } from "./MotionMagnifierCard";
import { DiagnosticPanel, type ReferenceRunOption } from "./DiagnosticPanel";
import { V2MeshInspectWorkspace } from "./V2MeshInspectWorkspace";
import {
  Upload,
  Play,
  Film,
  AlertTriangle,
  Clock,
  ShieldCheck,
  ShieldAlert,
  FileCheck,
  Loader2,
  Zap,
  Cpu,
} from "lucide-react";

interface BatchInspectViewProps {
  assets: Asset[];
  activeAsset: Asset | null;
  onSelectActiveAsset?: (asset: Asset | null) => void;
  onRefreshAssets?: () => Promise<void> | void;
  onModeChange?: (mode: "v1_single" | "v2_mesh") => void;
}

export const BatchInspectView: React.FC<BatchInspectViewProps> = ({
  assets,
  activeAsset,
  onSelectActiveAsset,
  onRefreshAssets,
  onModeChange,
}) => {
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("portable_baseline");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [selectedAssetId, setSelectedAssetId] = useState<string>(activeAsset?.asset_id || "");

  const [previewData, setPreviewData] = useState<VideoPreview | null>(null);
  const [targetRoi, setTargetRoi] = useState<ROI>({ x: 360, y: 110, width: 160, height: 160 });
  const [anchorRoi, setAnchorRoi] = useState<ROI>({ x: 60, y: 100, width: 160, height: 160 });
  const [fpsOverride, setFpsOverride] = useState<number | null>(null);
  const [nperseg, setNperseg] = useState<number>(256);
  const [scaleCalibration, setScaleCalibration] = useState<ScaleCalibration | null>(
    activeAsset?.scale_calibration ?? null,
  );

  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [analysisResult, setAnalysisResult] = useState<any | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [assetRuns, setAssetRuns] = useState<RunItem[]>([]);
  const [diagnosticResult, setDiagnosticResult] = useState<DiagnosticResult | null>(null);
  const [isDiagnosing, setIsDiagnosing] = useState<boolean>(false);
  const [diagError, setDiagError] = useState<string | null>(null);
  const [diagRefRunId, setDiagRefRunId] = useState<string>("");
  const [diagRpmOverride, setDiagRpmOverride] = useState<number | null>(null);
  const [diagForceEval, setDiagForceEval] = useState<boolean>(false);

  const [runningDemoId, setRunningDemoId] = useState<DemoPresetId | null>(null);
  const [activeDemoId, setActiveDemoId] = useState<DemoPresetId | null>(null);
  const [magnifierOrder, setMagnifierOrder] = useState<number>(2);
  const [magnifierAutoKey, setMagnifierAutoKey] = useState<string | null>(null);
  const [inspectionMode, setInspectionMode] = useState<"v1_single" | "v2_mesh">("v1_single");

  // Sync activeAsset and persisted scale calibration
  useEffect(() => {
    if (activeAsset?.asset_id) {
      setSelectedAssetId(activeAsset.asset_id);
      setScaleCalibration(activeAsset.scale_calibration ?? null);
    } else if (!selectedAssetId) {
      setScaleCalibration(null);
    }
  }, [activeAsset]);

  useEffect(() => {
    if (!selectedAssetId) {
      setScaleCalibration(null);
      return;
    }
    const found = assets.find((a) => a.asset_id === selectedAssetId);
    if (found) {
      setScaleCalibration(found.scale_calibration ?? null);
    }
  }, [selectedAssetId, assets]);

  useEffect(() => {
    let cancelled = false;
    api
      .getRuns(selectedAssetId ? { asset_id: selectedAssetId } : undefined)
      .then((list) => {
        if (!cancelled) setAssetRuns(list);
      })
      .catch(() => {
        if (!cancelled) setAssetRuns([]);
      });
    setDiagRefRunId("");
    return () => {
      cancelled = true;
    };
  }, [selectedAssetId]);

  const runDiagnosticsForBatch = useCallback(
    async (
      runId: string,
      opts?: { refId?: string; rpm?: number | null; force?: boolean },
    ) => {
      try {
        setIsDiagnosing(true);
        setDiagError(null);
        const refId = opts?.refId !== undefined ? opts.refId : diagRefRunId;
        const rpm = opts?.rpm !== undefined ? opts.rpm : diagRpmOverride;
        const force = opts?.force !== undefined ? opts.force : diagForceEval;
        const res = await api.evaluateDiagnostics({
          run_id: runId,
          baseline_run_id: refId || null,
          nominal_rpm_override: rpm,
          force_evaluate: force,
        });
        setDiagnosticResult(res);
      } catch (err: any) {
        setDiagError(err?.message || "Failed to evaluate local ML diagnostics");
      } finally {
        setIsDiagnosing(false);
      }
    },
    [diagRefRunId, diagRpmOverride, diagForceEval],
  );

  const handleScaleCalibrationChange = useCallback(
    async (cal: ScaleCalibration | null) => {
      setScaleCalibration(cal);
      if (selectedAssetId) {
        try {
          await api.updateAsset(selectedAssetId, { scale_calibration: cal });
        } catch (err: any) {
          setErrorMessage(err.message || "Failed to persist asset scale calibration");
        }
      }
    },
    [selectedAssetId],
  );

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const fetchPresets = () => {
      api
        .getPresets()
        .then((data) => {
          if (cancelled) return;
          setPresets(data);
          if (data.length > 0 && !selectedPresetId) {
            setSelectedPresetId(data[0].preset_id);
          }
        })
        .catch((err) => {
          if (!cancelled) {
            console.error("Waiting for backend presets:", err);
            timer = setTimeout(fetchPresets, 3000);
          }
        });
    };
    fetchPresets();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);

  const loadPreview = useCallback(
    async (presetId?: string, file?: File) => {
      try {
        setErrorMessage(null);
        const res = await api.getPreview({ preset_id: presetId, file });
        setPreviewData(res);

        if (presetId) {
          const curPreset = presets.find((p) => p.preset_id === presetId);
          if (curPreset) {
            if (curPreset.default_target_roi) setTargetRoi(curPreset.default_target_roi);
            if (curPreset.default_anchor_roi) setAnchorRoi(curPreset.default_anchor_roi);
            if (curPreset.recommended_fps_override) {
              setFpsOverride(curPreset.recommended_fps_override);
            } else {
              setFpsOverride(null);
            }
          }
        }
      } catch (err: any) {
        setErrorMessage(err.message || "Failed to load preview");
      }
    },
    [presets],
  );

  useEffect(() => {
    if (!uploadedFile && selectedPresetId) {
      loadPreview(selectedPresetId);
    }
  }, [selectedPresetId, uploadedFile, loadPreview]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      try {
        setIsUploading(true);
        setErrorMessage(null);
        setUploadedFile(file);

        const res = await api.getPreview({ file });
        setPreviewData(res);
        setSelectedPresetId("");

        const fw = res.frame_width || res.width || 1280;
        const fh = res.frame_height || res.height || 720;
        const roiSize = fw < 400 || fh < 400 ? 64 : 96;
        const cy = Math.max(10, Math.floor((fh - roiSize) / 2));
        const ancX = Math.max(10, Math.floor(fw * 0.2 - roiSize / 2));
        const tgtX = Math.min(
          fw - roiSize - 10,
          Math.max(ancX + roiSize + 20, Math.floor(fw * 0.6 - roiSize / 2)),
        );
        setAnchorRoi({ x: ancX, y: cy, width: roiSize, height: roiSize });
        setTargetRoi({ x: tgtX, y: cy, width: roiSize, height: roiSize });

        if (res.recommended_fps_override) {
          setFpsOverride(res.recommended_fps_override);
        } else {
          setFpsOverride(null);
        }
      } catch (err: any) {
        setErrorMessage(err.message || "Failed to upload and decode video preview");
      } finally {
        setIsUploading(false);
      }
    }
  };

  const handleClearUpload = useCallback(() => {
    const fallbackPreset =
      selectedPresetId || presets[0]?.preset_id || "portable_baseline";
    setUploadedFile(null);
    setSelectedPresetId(fallbackPreset);
    loadPreview(fallbackPreset);
  }, [selectedPresetId, presets, loadPreview]);

  const handleAnalyze = async () => {
    try {
      setIsAnalyzing(true);
      setErrorMessage(null);
      setAnalysisResult(null);

      const res = await api.analyzeRun({
        file: undefined,
        preset_id: uploadedFile ? undefined : selectedPresetId || undefined,
        upload_id: uploadedFile ? previewData?.upload_id || undefined : undefined,
        target_roi: targetRoi,
        anchor_roi: anchorRoi,
        asset_id: selectedAssetId || null,
        fps_override: fpsOverride,
        nperseg,
        scale_calibration: scaleCalibration,
      });

      setAnalysisResult(res);
      setActiveDemoId(null);
      setMagnifierAutoKey(null);
      if (res?.run_id) {
        api
          .getRuns(selectedAssetId ? { asset_id: selectedAssetId } : undefined)
          .then(setAssetRuns)
          .catch(() => {});
        await runDiagnosticsForBatch(res.run_id);
      }
    } catch (err: any) {
      setErrorMessage(err.message || "Analysis failed");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleRunDemoPreset = async (presetId: DemoPresetId) => {
    try {
      setRunningDemoId(presetId);
      setActiveDemoId(presetId);
      setErrorMessage(null);
      setDiagError(null);
      setUploadedFile(null);

      const res = await api.analyzeDemoPreset({ preset_id: presetId });
      setAnalysisResult(res);
      setDiagnosticResult(res.diagnostic || null);
      if (res.asset_id) {
        setSelectedAssetId(res.asset_id);
        if (res.asset) {
          onSelectActiveAsset?.(res.asset);
        }
        api
          .getRuns({ asset_id: res.asset_id })
          .then(setAssetRuns)
          .catch(() => {});
      }
      await onRefreshAssets?.();

      if (presetId === "misalignment_fault") {
        setSelectedPresetId("portable_changed");
        setDiagRpmOverride(510);
        setFpsOverride(null);
        setMagnifierOrder(res.recommended_harmonic_order || 2);
        setMagnifierAutoKey(`${res.run_id}:${presetId}`);
      } else if (presetId === "camera_shake_refusal") {
        setSelectedPresetId("portable_camera_only");
        setDiagRpmOverride(510);
        setFpsOverride(null);
        setMagnifierOrder(1);
        setMagnifierAutoKey(null);
      } else {
        setSelectedPresetId("rotor_1000rpm_unb1");
        setDiagRpmOverride(1000);
        setFpsOverride(500);
        setMagnifierOrder(1);
        setMagnifierAutoKey(`${res.run_id}:${presetId}`);
      }
    } catch (err: any) {
      setErrorMessage(err.message || `Guided demo '${presetId}' failed`);
    } finally {
      setRunningDemoId(null);
    }
  };

  const hasIndustrialRotorDataset = presets.some(
    (p) => p.preset_id === "rotor_1000rpm_unb1" && p.exists,
  );

  const curPreset = presets.find((p) => p.preset_id === selectedPresetId);

  const traceSamples = React.useMemo(() => {
    const t = analysisResult?.arrays?.times_s || analysisResult?.arrays?.timestamps_s;
    const dx = analysisResult?.arrays?.rel_dx_px || analysisResult?.arrays?.relative_dx_px;
    const dy = analysisResult?.arrays?.rel_dy_px || analysisResult?.arrays?.relative_dy_px;
    if (!t || !dx || !dy) return [];
    const samples = [];
    for (let i = 0; i < t.length; i++) {
      samples.push({
        t: t[i],
        rel_dx_px: dx[i],
        rel_dy_px: dy[i],
      });
    }
    return samples;
  }, [analysisResult]);

  const plotXMetrics = React.useMemo(() => {
    const xm = analysisResult?.x_metrics || analysisResult?.summary?.x_axis;
    if (!xm) return null;
    return {
      ...xm,
      frequencies: xm.frequencies || analysisResult?.arrays?.x_frequencies_hz,
      psd: xm.psd || analysisResult?.arrays?.x_psd_px2_per_hz,
    };
  }, [analysisResult]);

  const plotYMetrics = React.useMemo(() => {
    const ym = analysisResult?.y_metrics || analysisResult?.summary?.y_axis;
    if (!ym) return null;
    return {
      ...ym,
      frequencies: ym.frequencies || analysisResult?.arrays?.y_frequencies_hz,
      psd: ym.psd || analysisResult?.arrays?.y_psd_px2_per_hz,
    };
  }, [analysisResult]);

  const resultsSection = analysisResult ? (
    <>
      {/* Waveform, Spectrum & 2D Rotor Orbit */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <OscilloscopeCanvas
          samples={traceSamples}
          maxSamples={traceSamples.length}
          isStatic={true}
          resetKey={analysisResult.run_id}
          correlationResponse={
            analysisResult.summary?.mean_target_response ??
            analysisResult.summary?.mean_min_phase_correlation_response ??
            analysisResult.summary?.mean_min_phase_response ??
            null
          }
          anchorCorrelationResponse={
            analysisResult.summary?.mean_anchor_response ??
            analysisResult.summary?.mean_min_phase_correlation_response ??
            analysisResult.summary?.mean_min_phase_response ??
            null
          }
          height={205}
        />
        <SpectrumPlot
          xMetrics={plotXMetrics}
          yMetrics={plotYMetrics}
          nominalRpm={
            diagRpmOverride ??
            assets.find((a) => a.asset_id === selectedAssetId)?.nominal_speed_rpm ??
            assets.find((a) => a.asset_id === selectedAssetId)?.nominal_rpm ??
            activeAsset?.nominal_speed_rpm ??
            activeAsset?.nominal_rpm ??
            null
          }
          height={205}
        />
        <OrbitPlot
          samples={traceSamples}
          anisotropyRatio={diagnosticResult?.physical_evidence?.axis_anisotropy_ratio ?? null}
          height={205}
        />
      </div>

      {/* Diagnostic Verdict + Quarantined Motion Magnifier */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-7">
          <DiagnosticPanel
            result={diagnosticResult}
            isLoading={isDiagnosing}
            errorMessage={diagError}
            availableReferenceRuns={assetRuns
              .filter((r) => r.run_id !== analysisResult.run_id)
              .map((r): ReferenceRunOption => {
                const xf = r.x_dominant_frequency_hz ?? r.x_frequency_hz ?? null;
                return {
                  run_id: r.run_id,
                  label: `${r.run_id.slice(0, 14)} · ${xf != null ? `${xf.toFixed(2)} Hz` : r.status}`,
                };
              })}
            selectedReferenceRunId={diagRefRunId}
            onReferenceRunChange={(newRefId) => {
              setDiagRefRunId(newRefId);
              if (analysisResult?.run_id) {
                runDiagnosticsForBatch(analysisResult.run_id, { refId: newRefId });
              }
            }}
            nominalRpmOverride={
              diagRpmOverride ??
              assets.find((a) => a.asset_id === selectedAssetId)?.nominal_speed_rpm ??
              assets.find((a) => a.asset_id === selectedAssetId)?.nominal_rpm ??
              null
            }
            onNominalRpmOverrideChange={(rpm) => setDiagRpmOverride(rpm)}
            forceEvaluate={diagForceEval}
            onForceEvaluateChange={(force) => {
              setDiagForceEval(force);
              if (analysisResult?.run_id) {
                runDiagnosticsForBatch(analysisResult.run_id, { force });
              }
            }}
            onRunEvaluate={() => {
              if (analysisResult?.run_id) {
                runDiagnosticsForBatch(analysisResult.run_id);
              }
            }}
          />
        </div>

        <div className="xl:col-span-5">
          <MotionMagnifierCard
            runId={analysisResult.run_id}
            fpsUsed={analysisResult.measured_fps}
            nominalRpm={
              diagRpmOverride ??
              assets.find((a) => a.asset_id === selectedAssetId)?.nominal_speed_rpm ??
              assets.find((a) => a.asset_id === selectedAssetId)?.nominal_rpm ??
              null
            }
            defaultHarmonicOrder={magnifierOrder}
            autoTriggerKey={magnifierAutoKey}
            measurementRejected={diagnosticResult?.status === "MEASUREMENT_REJECTED"}
          />
        </div>
      </div>
    </>
  ) : null;

  return (
    <div className="flex flex-col gap-5">
      {/* Mode Switcher: V1 Single-ROI (Default) vs V2 Virtual Sensor Mesh */}
      <div
        data-testid="inspection-mode-switch"
        className="flex flex-wrap items-center justify-between gap-3 p-2.5 bg-[#111317] border border-white/[0.08] rounded-xl text-xs"
      >
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            data-testid="mode-btn-v1"
            onClick={() => {
              setInspectionMode("v1_single");
              onModeChange?.("v1_single");
            }}
            className={`px-3 py-1.5 rounded-lg font-semibold transition cursor-pointer ${
              inspectionMode === "v1_single"
                ? "bg-sky-500 text-slate-950"
                : "text-zinc-300 hover:bg-white/[0.06]"
            }`}
          >
            Single ROI (V1)
          </button>
          <button
            type="button"
            data-testid="mode-btn-v2"
            onClick={() => {
              setInspectionMode("v2_mesh");
              onModeChange?.("v2_mesh");
            }}
            className={`px-3 py-1.5 rounded-lg font-semibold transition cursor-pointer ${
              inspectionMode === "v2_mesh"
                ? "bg-sky-500 text-slate-950"
                : "text-zinc-300 hover:bg-white/[0.06]"
            }`}
          >
            Virtual Sensor Mesh (V2)
          </button>
        </div>
        <span className="text-[11px] text-zinc-400 px-1">
          {inspectionMode === "v2_mesh"
            ? "Multi-point IC-GN DIC · Planar Homography · Hermitian CSD / ODS · Two-Layer Physics & Gated ML"
            : "Single Target + Anchor phase correlation · Welch PSD · Baseline & Ensemble screening"}
        </span>
      </div>

      {inspectionMode === "v2_mesh" ? (
        <V2MeshInspectWorkspace
          assets={assets}
          selectedAssetId={selectedAssetId}
          onSelectAssetId={setSelectedAssetId}
          onRefreshAssets={onRefreshAssets}
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={setSelectedPresetId}
          uploadedFile={uploadedFile}
          isUploading={isUploading}
          onFileUpload={handleFileUpload}
          onClearUpload={handleClearUpload}
          previewData={previewData}
          fpsOverride={fpsOverride}
          onFpsOverrideChange={setFpsOverride}
          nperseg={nperseg}
          onNpersegChange={setNperseg}
        />
      ) : (
        <>
          {/* Error banner */}
          {errorMessage && (
        <div className="flex items-center justify-between p-3.5 bg-rose-500/10 border border-rose-500/20 rounded-xl text-rose-300 text-xs">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0" />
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

      {/* Guided Screening Demos */}
      <section
        data-testid="guided-demo-bar"
        className="p-5 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-3.5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Zap className="w-4 h-4 text-sky-400 shrink-0" />
            <h2 className="text-sm font-semibold text-white">
              Guided screening demos
            </h2>
          </div>
          <span className="text-xs text-zinc-400">
            Provisions healthy baseline, runs tracker + local{" "}
            <span className="font-mono text-zinc-300">SoftVotingEnsemble</span>, and renders mode shapes
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
          {/* Case 1 */}
          <button
            type="button"
            data-testid="btn-demo-misalignment"
            disabled={runningDemoId !== null || isAnalyzing}
            onClick={() => handleRunDemoPreset("misalignment_fault")}
            className={`text-left p-3.5 rounded-lg border transition flex flex-col gap-1.5 disabled:opacity-50 cursor-pointer ${
              activeDemoId === "misalignment_fault"
                ? "bg-sky-500/[0.08] border-sky-500/35"
                : "bg-[#161920] border-white/[0.08] hover:border-white/[0.18] hover:bg-[#1c202a]"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-sky-300 flex items-center gap-1.5">
                {runningDemoId === "misalignment_fault" ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Cpu className="w-3.5 h-3.5" />
                )}
                Case 1: Shaft Misalignment Fault
              </span>
              <span className="px-2 py-0.5 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-300 text-[10px] font-medium whitespace-nowrap">
                2X + 20x loop
              </span>
            </div>
            <p className="text-xs text-zinc-300 leading-relaxed">
              Portable 60 FPS rig · Auto-links healthy 510 RPM baseline, flags{" "}
              <span className="font-mono tabular-nums text-zinc-100">+15.7 dB</span> 2X jump &amp; renders WebP mode loop.
            </p>
          </button>

          {/* Case 2 */}
          <button
            type="button"
            data-testid="btn-demo-camera-shake"
            disabled={runningDemoId !== null || isAnalyzing}
            onClick={() => handleRunDemoPreset("camera_shake_refusal")}
            className={`text-left p-3.5 rounded-lg border transition flex flex-col gap-1.5 disabled:opacity-50 cursor-pointer ${
              activeDemoId === "camera_shake_refusal"
                ? "bg-rose-500/[0.08] border-rose-500/35"
                : "bg-[#161920] border-white/[0.08] hover:border-white/[0.18] hover:bg-[#1c202a]"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-rose-300 flex items-center gap-1.5">
                {runningDemoId === "camera_shake_refusal" ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <ShieldAlert className="w-3.5 h-3.5" />
                )}
                Case 2: Camera-Shake Refusal
              </span>
              <span className="px-2 py-0.5 rounded-full bg-rose-500/10 border border-rose-500/20 text-rose-300 text-[10px] font-medium whitespace-nowrap">
                Physics gate
              </span>
            </div>
            <p className="text-xs text-zinc-300 leading-relaxed">
              Pure camera shake clip · Demonstrates anchor-contamination refusal with zero false fault alarms.
            </p>
          </button>

          {/* Case 3 */}
          <button
            type="button"
            data-testid="btn-demo-industrial-rotor"
            disabled={runningDemoId !== null || isAnalyzing || !hasIndustrialRotorDataset}
            onClick={() => handleRunDemoPreset("industrial_rotor_1000")}
            className={`text-left p-3.5 rounded-lg border transition flex flex-col gap-1.5 disabled:opacity-45 cursor-pointer ${
              activeDemoId === "industrial_rotor_1000"
                ? "bg-amber-500/[0.08] border-amber-500/35"
                : "bg-[#161920] border-white/[0.08] hover:border-white/[0.18] hover:bg-[#1c202a]"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-amber-300 flex items-center gap-1.5">
                {runningDemoId === "industrial_rotor_1000" ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Film className="w-3.5 h-3.5" />
                )}
                Case 3: 500 FPS Industrial Rotor
              </span>
              <span className="px-2 py-0.5 rounded-full bg-amber-500/10 border border-amber-500/20 text-amber-300 font-mono text-[10px] font-medium whitespace-nowrap">
                {hasIndustrialRotorDataset ? "TIER_4X · 500 FPS" : "Dataset absent"}
              </span>
            </div>
            <p className="text-xs text-zinc-300 leading-relaxed">
              Kang 1000 RPM optical benchmark · Wide{" "}
              <span className="font-mono tabular-nums text-zinc-100">225 Hz</span> Nyquist ceiling with honest abstention.
            </p>
          </button>
        </div>
      </section>

      {activeDemoId && resultsSection}

      {/* Top Configuration Card */}
      <div className="p-5 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-3.5">
          <div className="flex items-center gap-2">
            <Film className="w-4 h-4 text-sky-400 shrink-0" />
            <h2 className="text-sm font-semibold text-white">
              Offline Video Batch &amp; Benchmark Inspector
            </h2>
          </div>
          <span className="text-xs text-zinc-400">
            High-speed optical inspection on recorded datasets
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs">
          {/* Preset Selector */}
          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Benchmark dataset preset
            </label>
            <select
              data-testid="batch-select-preset"
              disabled={isAnalyzing || uploadedFile !== null}
              value={selectedPresetId}
              onChange={(e) => setSelectedPresetId(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-3 py-2 text-zinc-100"
            >
              {presets.map((p) => (
                <option key={p.preset_id} value={p.preset_id}>
                  {p.label}
                </option>
              ))}
            </select>
          </div>

          {/* File Upload */}
          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Upload custom video (.mp4, .avi)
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
                  onChange={handleFileUpload}
                  className="hidden"
                />
              </label>
              {uploadedFile && (
                <button
                  type="button"
                  onClick={handleClearUpload}
                  className="px-2.5 py-2 bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.1] rounded-lg text-zinc-300 cursor-pointer"
                >
                  Clear
                </button>
              )}
            </div>
          </div>

          {/* Target Asset Link */}
          <div>
            <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
              Link to machine asset
            </label>
            <select
              data-testid="batch-select-asset"
              value={selectedAssetId}
              onChange={(e) => setSelectedAssetId(e.target.value)}
              className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-3 py-2 text-zinc-100"
            >
              <option value="">None (unassigned run)</option>
              {assets.map((a) => (
                <option key={a.asset_id} value={a.asset_id}>
                  {a.name}
                </option>
              ))}
            </select>
          </div>

          {/* FPS Override & nperseg */}
          <div className="flex items-center gap-2.5">
            <div className="flex-1">
              <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
                FPS override
              </label>
              <input
                type="number"
                placeholder="Auto"
                value={fpsOverride ?? ""}
                onChange={(e) =>
                  setFpsOverride(e.target.value ? Number(e.target.value) : null)
                }
                className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-2 text-zinc-100 font-mono tabular-nums"
              />
            </div>
            <div className="w-24">
              <label className="text-[11px] text-zinc-400 font-medium block mb-1.5">
                Welch N
              </label>
              <select
                value={nperseg}
                onChange={(e) => setNperseg(Number(e.target.value))}
                className="w-full bg-[#161920] border border-white/[0.1] rounded-lg px-2.5 py-2 text-zinc-100 font-mono tabular-nums"
              >
                <option value={64}>64</option>
                <option value={128}>128</option>
                <option value={256}>256</option>
                <option value={512}>512</option>
              </select>
            </div>
          </div>
        </div>

        {/* 500 FPS Mendeley explanation banner */}
        {curPreset?.recommended_fps_override === 500 && !uploadedFile && (
          <div className="p-3 bg-amber-500/10 border border-amber-500/20 rounded-lg text-amber-300 text-xs leading-relaxed flex items-start gap-2">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>
              High-Speed Rotor Dataset: 1000/2000/3000 RPM AVIs advertise 100 FPS in the container header, while physical strobe capture ran at 500 FPS. Override is locked to 500.0 for accurate spectral scaling.
            </span>
          </div>
        )}
      </div>

      {/* Viewport and Execution Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left Column: ROI setup */}
        <div className="lg:col-span-7 flex flex-col gap-3.5">
          <RoiInteractiveCanvas
            previewImageBase64={
              previewData?.preview_image_base64 ||
              (previewData as any)?.preview_png_base64 ||
              null
            }
            nativeWidth={previewData?.frame_width || previewData?.width || 1280}
            nativeHeight={previewData?.frame_height || previewData?.height || 720}
            targetRoi={targetRoi}
            anchorRoi={anchorRoi}
            onTargetRoiChange={setTargetRoi}
            onAnchorRoiChange={setAnchorRoi}
            scaleCalibration={scaleCalibration}
            onScaleCalibrationChange={handleScaleCalibrationChange}
            presetId={uploadedFile ? null : selectedPresetId || null}
            uploadId={uploadedFile ? previewData?.upload_id || null : null}
            isStreaming={isAnalyzing}
          />

          <div className="flex items-center justify-between pt-1">
            {isUploading ? (
              <div className="flex items-center gap-2 text-xs text-sky-300">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Uploading &amp; decoding frame 0...</span>
              </div>
            ) : (
              <div />
            )}
            <button
              type="button"
              disabled={isAnalyzing || isUploading || !previewData}
              onClick={handleAnalyze}
              className="flex items-center gap-2 px-5 py-2.5 bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold rounded-lg text-xs transition disabled:opacity-40 cursor-pointer"
            >
              {isAnalyzing ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Processing Frames (Welch PSD)...
                </>
              ) : isUploading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Uploading Video...
                </>
              ) : (
                <>
                  <Play className="w-4 h-4 fill-slate-950" />
                  Run Offline Inspection Analysis
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Column: Inspection Summary */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          {analysisResult ? (
            <div className="flex flex-col gap-4">
              {/* Executive Metrics Header */}
              <div className="p-4 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-3">
                <div className="flex items-center justify-between border-b border-white/[0.06] pb-2.5">
                  <div className="flex items-center gap-2 text-xs text-white">
                    <FileCheck className="w-4 h-4 text-sky-400" />
                    <span className="font-semibold">Inspection Summary</span>
                  </div>
                  <span className="text-[11px] font-mono text-zinc-400 tabular-nums">
                    {analysisResult.run_id}
                  </span>
                </div>
                {formatScaleBadge(
                  analysisResult.scale_calibration ??
                    analysisResult.summary?.scale_calibration ??
                    scaleCalibration,
                ) && (
                  <div className="px-2.5 py-0.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-[11px] font-mono w-fit">
                    {formatScaleBadge(
                      analysisResult.scale_calibration ??
                        analysisResult.summary?.scale_calibration ??
                        scaleCalibration,
                    )}
                  </div>
                )}

                <div className="grid grid-cols-3 gap-2.5 text-xs">
                  <div className="p-2.5 bg-[#161920] border border-white/[0.06] rounded-lg">
                    <span className="text-zinc-400 text-[11px] block">Frames</span>
                    <span className="font-mono font-semibold text-white tabular-nums mt-0.5 block">
                      {analysisResult.frames_analysed}
                    </span>
                  </div>
                  <div className="p-2.5 bg-[#161920] border border-white/[0.06] rounded-lg">
                    <span className="text-zinc-400 text-[11px] block">Sampling FPS</span>
                    <span className="font-mono font-semibold text-sky-300 tabular-nums mt-0.5 block">
                      {analysisResult.measured_fps != null ? `${analysisResult.measured_fps.toFixed(1)} Hz` : "--"}
                    </span>
                  </div>
                  <div className="p-2.5 bg-[#161920] border border-white/[0.06] rounded-lg">
                    <span className="text-zinc-400 text-[11px] block">Nyquist limit</span>
                    <span className="font-mono font-semibold text-white tabular-nums mt-0.5 block">
                      {analysisResult.measured_fps != null ? `${(analysisResult.measured_fps / 2).toFixed(1)} Hz` : "--"}
                    </span>
                  </div>
                </div>
              </div>

              {/* X & Y Axis Cards */}
              <div className="grid grid-cols-2 gap-3.5">
                <div className="p-4 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-sky-300 font-semibold">X-Axis</span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                        analysisResult.x_metrics?.signal_quality === "VALID"
                          ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/20"
                          : "bg-rose-500/10 text-rose-300 border-rose-500/20"
                      }`}
                    >
                      {analysisResult.x_metrics?.signal_quality || "--"}
                    </span>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Peak frequency</span>
                    <span className="font-mono text-base font-semibold text-white tabular-nums">
                      {analysisResult.x_metrics?.dominant_frequency_hz != null
                        ? `${analysisResult.x_metrics.dominant_frequency_hz.toFixed(2)} Hz`
                        : "--"}
                    </span>
                  </div>
                  <div className="flex justify-between text-[11px] pt-1.5 border-t border-white/[0.06]">
                    <span className="text-zinc-400">RMS</span>
                    <span className="font-mono tabular-nums font-medium text-zinc-200">
                      {analysisResult.x_metrics?.rms_displacement_px != null
                        ? `${analysisResult.x_metrics.rms_displacement_px.toFixed(4)} px`
                        : "--"}
                    </span>
                  </div>
                  {(() => {
                    const activeScale =
                      analysisResult.scale_calibration ??
                      analysisResult.summary?.scale_calibration ??
                      scaleCalibration;
                    const physRms = formatPhysicalRms(analysisResult.x_metrics, activeScale);
                    const peakVel = formatPeakVelocity(analysisResult.x_metrics, activeScale);
                    if (!physRms && !peakVel) return null;
                    return (
                      <div className="flex justify-between text-[10px] text-emerald-300">
                        <span className="text-emerald-400/80">Physical</span>
                        <span className="font-mono tabular-nums">
                          {physRms}
                          {peakVel ? ` · ${peakVel}` : ""}
                        </span>
                      </div>
                    );
                  })()}
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-400">Prominence</span>
                    <span className="font-mono tabular-nums text-zinc-200">
                      {analysisResult.x_metrics?.peak_to_median_db != null
                        ? `${analysisResult.x_metrics.peak_to_median_db.toFixed(1)} dB`
                        : "--"}
                    </span>
                  </div>
                </div>

                <div className="p-4 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-amber-300 font-semibold">Y-Axis</span>
                    <span
                      className={`px-2 py-0.5 rounded-full text-[10px] font-medium border ${
                        analysisResult.y_metrics?.signal_quality === "VALID"
                          ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/20"
                          : "bg-rose-500/10 text-rose-300 border-rose-500/20"
                      }`}
                    >
                      {analysisResult.y_metrics?.signal_quality || "--"}
                    </span>
                  </div>
                  <div>
                    <span className="text-[11px] text-zinc-400 block">Peak frequency</span>
                    <span className="font-mono text-base font-semibold text-white tabular-nums">
                      {analysisResult.y_metrics?.dominant_frequency_hz != null
                        ? `${analysisResult.y_metrics.dominant_frequency_hz.toFixed(2)} Hz`
                        : "--"}
                    </span>
                  </div>
                  <div className="flex justify-between text-[11px] pt-1.5 border-t border-white/[0.06]">
                    <span className="text-zinc-400">RMS</span>
                    <span className="font-mono tabular-nums font-medium text-zinc-200">
                      {analysisResult.y_metrics?.rms_displacement_px != null
                        ? `${analysisResult.y_metrics.rms_displacement_px.toFixed(4)} px`
                        : "--"}
                    </span>
                  </div>
                  {(() => {
                    const activeScale =
                      analysisResult.scale_calibration ??
                      analysisResult.summary?.scale_calibration ??
                      scaleCalibration;
                    const physRms = formatPhysicalRms(analysisResult.y_metrics, activeScale);
                    const peakVel = formatPeakVelocity(analysisResult.y_metrics, activeScale);
                    if (!physRms && !peakVel) return null;
                    return (
                      <div className="flex justify-between text-[10px] text-emerald-300">
                        <span className="text-emerald-400/80">Physical</span>
                        <span className="font-mono tabular-nums">
                          {physRms}
                          {peakVel ? ` · ${peakVel}` : ""}
                        </span>
                      </div>
                    );
                  })()}
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-400">Prominence</span>
                    <span className="font-mono tabular-nums text-zinc-200">
                      {analysisResult.y_metrics?.peak_to_median_db != null
                        ? `${analysisResult.y_metrics.peak_to_median_db.toFixed(1)} dB`
                        : "--"}
                    </span>
                  </div>
                </div>
              </div>

              {(analysisResult.scale_calibration ??
                analysisResult.summary?.scale_calibration ??
                scaleCalibration) && (
                <p className="text-[11px] text-emerald-300/80 px-1">
                  * {CALIBRATION_DISCLOSURE}.
                </p>
              )}

              {/* Baseline Assessment */}
              {analysisResult.baseline_assessment && (
                <div
                  className={`p-3.5 rounded-xl border text-xs flex items-center justify-between ${
                    analysisResult.baseline_assessment.overall_status === "NORMAL"
                      ? "bg-emerald-500/10 border-emerald-500/20 text-emerald-300"
                      : "bg-rose-500/10 border-rose-500/20 text-rose-300"
                  }`}
                >
                  <span className="font-semibold flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4" />
                    Baseline: {analysisResult.baseline_assessment.overall_status}
                  </span>
                  <span className="font-mono tabular-nums">
                    Max |Z| ={" "}
                    {analysisResult.baseline_assessment.max_z_score != null
                      ? analysisResult.baseline_assessment.max_z_score.toFixed(2)
                      : "--"}
                  </span>
                </div>
              )}

              {/* Temporal Stability Audit */}
              {analysisResult.temporal_stability && (
                <div className="p-3.5 bg-[#111317] border border-white/[0.08] rounded-xl text-xs flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Clock className="w-4 h-4 text-zinc-400" />
                    <span className="text-zinc-300">Timebase</span>
                    <span className="font-medium text-emerald-400">
                      {analysisResult.temporal_stability.status}
                    </span>
                  </div>
                  <span className="font-mono text-zinc-400 text-[11px] tabular-nums">
                    Jitter{" "}
                    {((analysisResult.temporal_stability.jitter_ratio ?? 0) * 100).toFixed(2)}%
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="p-8 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col items-center justify-center text-center text-zinc-400 text-xs gap-2.5 min-h-[300px]">
              <Film className="w-8 h-8 text-zinc-600" />
              <span className="font-medium text-zinc-200 text-sm">
                No offline run executed
              </span>
              <p className="text-xs text-zinc-500 max-w-xs leading-relaxed">
                Adjust target &amp; anchor ROIs on frame 0 and click{" "}
                <strong className="text-zinc-300">Run Offline Inspection Analysis</strong> to process the clip.
              </p>
            </div>
          )}
        </div>
      </div>

      {!activeDemoId && resultsSection}
        </>
      )}
    </div>
  );
};
