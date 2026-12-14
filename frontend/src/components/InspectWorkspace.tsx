"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
import {
  api,
  computeWelchSpectralMetrics,
  computeWindowedFftSpectrum,
  fetchMeshDisplacementsFromBundle,
  getVideoStreamUrl,
  type ParsedMeshDisplacements,
} from "@/lib/api";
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
  BookmarkCheck,
  CheckCircle2,
  ChevronDown,
  Loader2,
  Play,
  Plus,
  Ruler,
  SlidersHorizontal,
  Sparkles,
  Upload,
  X,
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
  onAutoMesh: () => void;
  isAutoMeshing?: boolean;
  onSaveBaseline: () => void;
  canSaveBaseline: boolean;
  onOpenCalibrate: () => void;
  calibrationLabel?: string | null;
  theme?: "dark" | "light";
}

type DockTab = "spectrum" | "channels" | "magnifier";

function pickDominantAxisSignal(
  ch: ParsedMeshDisplacements["channels"][string],
  entry: import("@/lib/types").MeshSensorSummaryEntryV2 | undefined,
  calibrated: boolean,
): number[] {
  const xSig = calibrated && ch.dispDxMm ? ch.dispDxMm : ch.egoDxPx;
  const ySig = calibrated && ch.dispDyMm ? ch.dispDyMm : ch.egoDyPx;
  if (entry?.x_axis && entry?.y_axis) {
    return entry.y_axis.rms_displacement_px > entry.x_axis.rms_displacement_px
      ? ySig
      : xSig;
  }
  const calcVar = (arr: number[]) => {
    if (arr.length === 0) return 0;
    let m = 0;
    for (const v of arr) m += v;
    m /= arr.length;
    let acc = 0;
    for (const v of arr) acc += (v - m) ** 2;
    return acc;
  };
  return calcVar(ySig) > calcVar(xSig) ? ySig : xSig;
}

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
  onAutoMesh,
  isAutoMeshing = false,
  onSaveBaseline,
  canSaveBaseline,
  onOpenCalibrate,
  calibrationLabel,
  theme = "dark",
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const waveformCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const settingsWrapRef = useRef<HTMLDivElement | null>(null);

  const selectedPresetMeta = useMemo(
    () => presets.find((p) => p.preset_id === selectedPresetId) || null,
    [presets, selectedPresetId],
  );
  const realPresets = useMemo(
    () =>
      presets.filter(
        (p) => p.category === "real_benchmark" || p.category === "rotor_benchmark",
      ),
    [presets],
  );
  const syntheticPresets = useMemo(
    () =>
      presets.filter(
        (p) => p.category !== "real_benchmark" && p.category !== "rotor_benchmark",
      ),
    [presets],
  );
  const activeScope = uploadId ? `upload:${uploadId}` : `preset:${selectedPresetId}`;

  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [shutterOverride, setShutterOverride] = useState<{
    scope: string;
    val: ShutterModeV2;
  } | null>(null);
  const shutterMode: ShutterModeV2 =
    shutterOverride?.scope === activeScope ? shutterOverride.val : "GLOBAL";

  const [exposureOverride, setExposureOverride] = useState<{
    scope: string;
    val: string;
  } | null>(null);
  const exposureUs: string =
    exposureOverride?.scope === activeScope
      ? exposureOverride.val
      : !uploadId && selectedPresetMeta?.recommended_exposure_us
        ? String(selectedPresetMeta.recommended_exposure_us)
        : "500";

  const [uploadedFpsState, setUploadedFpsState] = useState<{
    uploadId: string;
    fps: number;
  } | null>(null);
  const [nominalRpmOverride, setNominalRpmOverride] = useState<{
    presetId: string;
    val: string;
  } | null>(null);
  const [machineTypeOverride, setMachineTypeOverride] = useState<{
    scope: string;
    val: "ROTATING" | "STRUCTURAL";
  } | null>(null);
  const defaultMachineType: "ROTATING" | "STRUCTURAL" = !uploadId
    ? selectedPresetMeta?.machine_type === "STRUCTURAL" || selectedPresetId === "ladisk_plate_2d"
      ? "STRUCTURAL"
      : "ROTATING"
    : "ROTATING";
  const effectiveMachineType: "ROTATING" | "STRUCTURAL" =
    machineTypeOverride?.scope === activeScope
      ? machineTypeOverride.val
      : defaultMachineType;

  const nominalRpm =
    effectiveMachineType === "STRUCTURAL"
      ? ""
      : nominalRpmOverride?.presetId === activeScope
        ? nominalRpmOverride.val
        : !uploadId && selectedPresetMeta?.recommended_nominal_rpm != null
          ? String(selectedPresetMeta.recommended_nominal_rpm)
          : !uploadId && selectedPresetId === "ladisk_plate_2d"
            ? ""
            : !uploadId && selectedPresetId === "rotor_1000rpm_unb1"
              ? "1000"
              : !uploadId && selectedPresetId === "rotor_2000rpm_unb1"
                ? "2000"
                : !uploadId && selectedPresetId === "rotor_3000rpm_unb1"
                  ? "3000"
                  : !uploadId && selectedPresetId.startsWith("portable_")
                    ? "510"
                    : activeAsset?.nominal_speed_rpm
                      ? String(activeAsset.nominal_speed_rpm)
                      : "";

  const [welchOverride, setWelchOverride] = useState<{
    scope: string;
    val: number;
  } | null>(null);
  const welchN: number =
    welchOverride?.scope === activeScope
      ? welchOverride.val
      : !uploadId && selectedPresetMeta?.recommended_nperseg
        ? Number(selectedPresetMeta.recommended_nperseg)
        : 128;
  const [placeMode, setPlaceMode] = useState<"TARGET" | "STATIC_ANCHOR" | null>(null);

  const [selectedSensorState, setSelectedSensorState] = useState<{
    scope: string;
    id: string | null;
  } | null>(null);
  const selectedSensorId =
    selectedSensorState?.scope === activeScope ? selectedSensorState.id : null;
  const setSelectedSensorId = useCallback(
    (next: string | null | ((prev: string | null) => string | null)) => {
      setSelectedSensorState((prev) => {
        const cur = prev?.scope === activeScope ? prev.id : null;
        const val = typeof next === "function" ? next(cur) : next;
        return { scope: activeScope, id: val };
      });
    },
    [activeScope],
  );
  const [spotlightSensorState, setSpotlightSensorState] = useState<{
    scope: string;
    id: string | null;
  } | null>(null);
  const spotlightSensorId =
    spotlightSensorState?.scope === activeScope ? spotlightSensorState.id : null;
  const setSpotlightSensorId = useCallback(
    (next: string | null) => {
      setSpotlightSensorState({ scope: activeScope, id: next });
    },
    [activeScope],
  );
  const [inspectorView, setInspectorView] = useState<"engineer" | "operator">("engineer");
  const [dockTab, setDockTab] = useState<DockTab>("spectrum");

  const [phaseDeg, setPhaseDeg] = useState<number>(0);
  const [playOverride, setPlayOverride] = useState<{
    runId: string | null;
    playing: boolean;
  } | null>(null);
  const activeRunId = activeRun?.run_id ?? null;
  const isPlaying =
    playOverride?.runId === activeRunId ? playOverride.playing : false;
  const [magGain, setMagGain] = useState<number>(15);

  useEffect(() => {
    if (!settingsOpen) return;
    const onDocMouseDown = (e: MouseEvent) => {
      if (settingsWrapRef.current && !settingsWrapRef.current.contains(e.target as Node)) {
        setSettingsOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setSettingsOpen(false);
    };
    document.addEventListener("mousedown", onDocMouseDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocMouseDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [settingsOpen]);

  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [lockedOdsState, setLockedOdsState] = useState<{
    runId: string;
    hz: number;
  } | null>(null);

  const [bundleState, setBundleState] = useState<{
    runId: string;
    data: ParsedMeshDisplacements;
  } | null>(null);
  const bundleData =
    activeRun?.run_id && bundleState?.runId === activeRun.run_id ? bundleState.data : null;
  const [magnifyOrder, setMagnifyOrder] = useState<1 | 2 | 3 | 4>(1);
  const [magnifyFreqOverride, setMagnifyFreqOverride] = useState<{
    scope: string;
    hz: number;
  } | null>(null);
  const [magnifyBusy, setMagnifyBusy] = useState<boolean>(false);
  const [magnifyState, setMagnifyState] = useState<{
    scope: string;
    result: MagnifyResult | null;
    error: string | null;
    expanded: boolean;
  } | null>(null);
  const magnifyResult = magnifyState?.scope === activeScope ? magnifyState.result : null;
  const magnifyError = magnifyState?.scope === activeScope ? magnifyState.error : null;
  const magnifyExpanded = magnifyState?.scope === activeScope ? magnifyState.expanded : false;

  const [playbackFrameState, setPlaybackFrameState] = useState<{
    runId: string | null;
    frameIdx: number;
    progress01: number;
  }>({ runId: null, frameIdx: 0, progress01: 0 });
  const playbackFrameIdx =
    playbackFrameState.runId === activeRunId ? playbackFrameState.frameIdx : 0;
  const playbackProgress01 =
    playbackFrameState.runId === activeRunId ? playbackFrameState.progress01 : 0;
  const [seekRequest, setSeekRequest] = useState<{ seq: number; fraction: number } | null>(null);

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
  const lockedOdsFreqHz =
    (activeRunId && lockedOdsState?.runId === activeRunId ? lockedOdsState.hz : null) ??
    activeOds?.frequency_hz ??
    null;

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

  // Build Welch PSD series from real CSV time histories inside bundle (dominant X/Y variance axis per sensor)
  const spectrumSeries: SpectrumSeries[] = useMemo(() => {
    const out: SpectrumSeries[] = [];
    if (bundleData && bundleData.timestamps_s.length >= 32) {
      const ids = Object.keys(bundleData.channels).filter((sid) => {
        const spec = sensors.find((s) => s.sensor_id === sid) || sensorSummaries.find((s) => s.spec.sensor_id === sid)?.spec;
        return !spec || spec.role === "TARGET";
      });
      const rmsOf = (sid: string) => {
        const entry = sensorSummaries.find((s) => s.spec.sensor_id === sid);
        if (!entry) return 0;
        return Math.max(
          entry.x_axis?.rms_displacement_px ?? 0,
          entry.y_axis?.rms_displacement_px ?? 0,
        );
      };
      const byEnergy = [...ids].sort((a, b) => rmsOf(b) - rmsOf(a));
      const ordered = selectedSensorId && byEnergy.includes(selectedSensorId)
        ? [selectedSensorId, ...byEnergy.filter((id) => id !== selectedSensorId)]
        : byEnergy;

      ordered.slice(0, 4).forEach((sid, idx) => {
        const ch = bundleData.channels[sid];
        if (!ch) return;
        const entry = sensorSummaries.find((s) => s.spec.sensor_id === sid);
        const sig = pickDominantAxisSignal(ch, entry, isCalibrated);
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

  const liveSliceSeries = useMemo(() => {
    if (!bundleData || bundleData.timestamps_s.length < 16) return null;
    const primarySid =
      selectedSensorId ||
      spectrumSeries[0]?.id ||
      sensorSummaries.find((s) => s.spec.role === "TARGET")?.spec.sensor_id ||
      Object.keys(bundleData.channels)[0];
    if (!primarySid || !bundleData.channels[primarySid]) return null;
    const ch = bundleData.channels[primarySid];
    const entry = sensorSummaries.find((s) => s.spec.sensor_id === primarySid);
    const sig = pickDominantAxisSignal(ch, entry, isCalibrated);
    const tsArr = bundleData.timestamps_s;
    const dtAvg = tsArr.length >= 2 ? (tsArr[tsArr.length - 1] - tsArr[0]) / (tsArr.length - 1) : 1 / 60;
    const estFps = Number(summary?.fps_used || fpsOverride || previewFps || (dtAvg > 0 ? 1 / dtAvg : 60));
    const slice = computeWindowedFftSpectrum(sig, playbackFrameIdx, estFps, 64);
    return slice ? { freqsHz: slice.frequencies, psd: slice.psd, label: `${primarySid} @ t` } : null;
  }, [
    bundleData,
    selectedSensorId,
    spectrumSeries,
    sensorSummaries,
    isCalibrated,
    summary?.fps_used,
    fpsOverride,
    previewFps,
    playbackFrameIdx,
  ]);

  // Draw waveform u(t) with synced moving vertical playhead for selected sensor inside bottom dock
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
    const entry = sensorSummaries.find((s) => s.spec.sensor_id === targetId);
    const sig = pickDominantAxisSignal(ch, entry, isCalibrated);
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
    const n = Math.min(sig.length, 320);
    for (let i = 0; i < n; i++) {
      const sampleIdx = Math.round((i / Math.max(1, n - 1)) * (sig.length - 1));
      const x = (i / Math.max(1, n - 1)) * w;
      const y = h * 0.5 - (sig[sampleIdx] / maxAbs) * (h * 0.4);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Live vertical playhead synced to video playback timestamp
    const px = Math.max(1, Math.min(w - 1, playbackProgress01 * w));
    ctx.strokeStyle = isLight ? "#EA580C" : "#F59E0B";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 2);
    ctx.lineTo(px, h - 2);
    ctx.stroke();
  }, [dockTab, bundleData, selectedSensorId, sensorSummaries, isCalibrated, theme, playbackProgress01]);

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
    setIsRunning(true);
    setRunError(null);
    setSettingsOpen(false);
    try {
      let sensorsToUse = sensors;
      if (autoMeshProposal) {
        const committed: VirtualSensorSpecV2[] = [
          ...autoMeshProposal.targets.map((c) => c.spec),
          ...autoMeshProposal.anchors.map((c) => ({
            ...c.spec,
            plane_relation: "COPLANAR_VERIFIED" as const,
          })),
        ];
        if (committed.length > 0) {
          const texMap: Record<string, TexturePreviewItemV2> = {};
          [...autoMeshProposal.targets, ...autoMeshProposal.anchors].forEach((c) => {
            texMap[c.spec.sensor_id] = c.texture_score;
          });
          onSensorsChange(committed);
          onTextureScoresChange(texMap);
          onDiscardAutoMesh();
          sensorsToUse = committed;
        }
      } else if (sensorsToUse.length === 0) {
        const prop = await api.proposeAutoMesh({
          preset_id: uploadId ? undefined : selectedPresetId,
          upload_id: uploadId || undefined,
          max_targets: 6,
          max_anchors: 2,
          preview_frames: 24,
          asset_id: activeAsset?.asset_id || "default_asset",
        });
        const committed: VirtualSensorSpecV2[] = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({
            ...c.spec,
            plane_relation: "COPLANAR_VERIFIED" as const,
          })),
        ];
        if (committed.length === 0) {
          setRunError("AutoMesh found no trackable sensors on this clip. Place sensors via Settings.");
          return;
        }
        const texMap: Record<string, TexturePreviewItemV2> = {};
        [...prop.targets, ...prop.anchors].forEach((c) => {
          texMap[c.spec.sensor_id] = c.texture_score;
        });
        onSensorsChange(committed);
        onTextureScoresChange(texMap);
        sensorsToUse = committed;
      }

      const fpsVal = fpsOverride.trim() !== "" && Number(fpsOverride) > 0 ? Number(fpsOverride) : undefined;
      const rpmVal = nominalRpm.trim() !== "" && Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined;
      const expVal = exposureUs.trim() !== "" && Number(exposureUs) > 0 ? Number(exposureUs) : undefined;

      const run = await api.runMeshInspection({
        asset_id: activeAsset?.asset_id,
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        sensors: sensorsToUse,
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
        machine_type: effectiveMachineType,
      });
      onRunCompleted(run);
      // Auto-play immediately when Run Analysis completes so tracked sensors & live FFT come alive
      setPlayOverride({ runId: run.run_id, playing: true });
      setLockedOdsState(
        run.ods_results?.[0]?.frequency_hz != null
          ? { runId: run.run_id, hz: run.ods_results[0].frequency_hz }
          : null,
      );
      onOverlayModeChange("playback");

      // Compute Bounded Convex-Hull VibeField only when >= 2 targets produced ODS/CSD data
      const hasMultiTargetOds =
        (run.ods_results?.length ?? 0) > 0 &&
        sensorsToUse.filter((s) => s.role === "TARGET" && s.dof_mode !== "REJECTED").length >= 2;
      if (hasMultiTargetOds) {
        try {
          const vf = await api.computeRunVibeField(run.run_id, {
            freq_hz: run.ods_results?.[0]?.frequency_hz,
            baseline_run_id: referenceRun?.run_id || undefined,
          });
          onVibeFieldChange(vf);
        } catch {
          onVibeFieldChange(null);
        }
      } else {
        onVibeFieldChange(null);
      }
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Mesh analysis failed.");
    } finally {
      setIsRunning(false);
    }
  };

  const handleFrequencyClick = async (freqHz: number) => {
    setMagnifyFreqOverride({ scope: activeScope, hz: freqHz });
    if (!activeRun?.run_id) return;
    setLockedOdsState({ runId: activeRun.run_id, hz: freqHz });
    const hasMultiTargetOds =
      (activeRun.ods_results?.length ?? 0) > 0 &&
      sensorSummaries.filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED")
        .length >= 2;
    if (!hasMultiTargetOds) return;
    try {
      const [odsResp, vfResp] = await Promise.all([
        api.getMeshOds(activeRun.run_id, { freq_hz: freqHz }),
        api
          .computeRunVibeField(activeRun.run_id, {
            freq_hz: freqHz,
            baseline_run_id: referenceRun?.run_id || undefined,
          })
          .catch(() => null),
      ]);
      onOdsQueryChange(odsResp);
      if (vfResp) onVibeFieldChange(vfResp);
    } catch {
      // Ignore single-channel freq query errors gracefully
    }
  };

  // Hero Tabular Readout derivation (tracks clicked sensor when selected, else highest-response valid target)
  const heroStats = useMemo(() => {
    const targets = sensorSummaries.filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED");
    const explicitEntry = selectedSensorId
      ? sensorSummaries.find((s) => s.spec.sensor_id === selectedSensorId) || null
      : null;

    let bestSensor = explicitEntry || targets[0] || sensorSummaries[0];
    let bestAmp = -1;
    let bestFreq: number | null = null;

    if (explicitEntry) {
      const ax =
        explicitEntry.x_axis &&
        (!explicitEntry.y_axis ||
          explicitEntry.x_axis.rms_displacement_px >= explicitEntry.y_axis.rms_displacement_px)
          ? explicitEntry.x_axis
          : explicitEntry.y_axis;
      bestAmp =
        isCalibrated && ax?.rms_displacement_mm != null
          ? ax.rms_displacement_mm
          : ax?.rms_displacement_px ?? 0;
      bestFreq = ax?.dominant_frequency_hz ?? null;
    } else {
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
    }

    const budget = bestSensor ? uncertaintyBudgets[bestSensor.spec.sensor_id] : undefined;
    const unit = isCalibrated && budget?.u_expanded_95_disp_mm != null ? "mm" : "px";
    const u95 =
      unit === "mm"
        ? budget?.u_expanded_95_disp_mm
        : budget
          ? Math.hypot(budget.u_tracking_px, budget.u_ego_residual_px, budget.u_parallax_px) * budget.k_factor
          : null;

    const dispFreq = explicitEntry
      ? bestFreq ?? activeOds?.frequency_hz ?? null
      : activeOds?.frequency_hz ?? bestFreq;
    return {
      sensorId: bestSensor?.spec.sensor_id || "--",
      isExplicitFocus: Boolean(explicitEntry),
      ampNum: bestAmp >= 0 ? bestAmp : 0,
      ampStr: bestAmp >= 0 ? bestAmp.toFixed(4) : "--",
      u95Str: u95 != null ? `± ${u95.toFixed(4)}` : "",
      unit,
      freqNum: dispFreq,
      freqStr: dispFreq != null ? `${dispFreq.toFixed(2)} Hz` : "--",
      coverageStatus:
        validity?.uncertainty_state || "MODEL_ESTIMATED_UNVALIDATED",
      usableMaxHz: (summary?.usable_max_hz as number | undefined) ?? null,
    };
  }, [sensorSummaries, selectedSensorId, uncertaintyBudgets, isCalibrated, activeOds, validity, summary]);

  const targetMagnifyHz =
    magnifyFreqOverride?.scope === activeScope
      ? magnifyFreqOverride.hz
      : heroStats.freqNum ?? activeOds?.frequency_hz ?? null;

  const handleRunMagnify = async (explicitHz?: number) => {
    setMagnifyBusy(true);
    setMagnifyState((prev) =>
      prev?.scope === activeScope
        ? { ...prev, error: null }
        : { scope: activeScope, result: null, error: null, expanded: false },
    );
    try {
      const rpmVal = nominalRpm.trim() !== "" && Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined;
      const effFreqHz =
        explicitHz ??
        (effectiveMachineType === "STRUCTURAL"
          ? targetMagnifyHz ?? (heroStats.usableMaxHz ? Math.min(20, heroStats.usableMaxHz * 0.5) : 20)
          : undefined);
      const tSpec = sensors.find((s) => s.role === "TARGET");
      const aSpec = sensors.find((s) => s.role === "STATIC_ANCHOR");
      const toRoi = (s?: VirtualSensorSpecV2) =>
        s ? { x: s.bbox_xywh[0], y: s.bbox_xywh[1], width: s.bbox_xywh[2], height: s.bbox_xywh[3] } : undefined;

      const res =
        activeRun?.run_id && (uploadId || effFreqHz != null)
          ? await api.magnifyDiagnostics({
              run_id: activeRun.run_id,
              harmonic_order: effectiveMachineType === "STRUCTURAL" || effFreqHz != null ? 0 : magnifyOrder,
              target_freq_hz: effFreqHz,
              gain: magGain,
              nominal_rpm_override: rpmVal,
            })
          : await api.magnifyPreset({
              preset_id: uploadId ? undefined : selectedPresetId,
              upload_id: uploadId || undefined,
              harmonic_order: effectiveMachineType === "STRUCTURAL" || effFreqHz != null ? 0 : magnifyOrder,
              target_freq_hz: effFreqHz,
              gain: magGain,
              nominal_rpm_override: rpmVal,
              fps_override:
                fpsOverride.trim() !== "" && Number(fpsOverride) > 0 ? Number(fpsOverride) : undefined,
              target_roi: toRoi(tSpec),
              anchor_roi: toRoi(aSpec),
            });
      setMagnifyState({
        scope: activeScope,
        result: res,
        error: null,
        expanded: false,
      });
    } catch (err) {
      setMagnifyState({
        scope: activeScope,
        result: null,
        error: err instanceof Error ? err.message : "Magnification failed.",
        expanded: false,
      });
    } finally {
      setMagnifyBusy(false);
    }
  };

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
        {/* Unified Inspect Action Bar + Collapsible Settings Popover */}
        <div
          ref={settingsWrapRef}
          className="surface-card rounded-lg px-3 py-2 flex flex-col gap-2 shrink-0 text-xs relative z-20"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            {/* Left Group: Video Preset, Upload, Settings */}
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <select
                data-testid="select-inspect-preset"
                value={uploadId ? "__upload__" : selectedPresetId}
                onChange={(e) => {
                  if (e.target.value !== "__upload__") {
                    onUploadIdChange(null);
                    onSelectPresetId(e.target.value);
                  }
                }}
                className="h-9 font-mono text-[13px] px-2.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] max-w-[235px]"
              >
                {realPresets.length > 0 && (
                  <optgroup label="Real Hardware Benchmarks">
                    {realPresets.map((p) => (
                      <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                        {p.label} {!p.exists ? "(Missing)" : ""}
                      </option>
                    ))}
                  </optgroup>
                )}
                {syntheticPresets.length > 0 && (
                  <optgroup label="Synthetic Validation Fixtures (CI)">
                    {syntheticPresets.map((p) => (
                      <option key={p.preset_id} value={p.preset_id} disabled={!p.exists}>
                        {p.label} {!p.exists ? "(Missing)" : ""}
                      </option>
                    ))}
                  </optgroup>
                )}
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
                className="h-9 flex items-center gap-1.5 px-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[13px] font-medium cursor-pointer transition-colors"
              >
                <Upload className="w-4 h-4 shrink-0" />
                <span>Upload</span>
              </button>

              <div>
                <button
                  type="button"
                  data-testid="btn-inspect-settings"
                  aria-expanded={settingsOpen}
                  onClick={() => setSettingsOpen((o) => !o)}
                  title={`${Math.round(cameraPreflight.effFps)} FPS · ${shutterMode} · N=${welchN}`}
                  className={`h-9 flex items-center gap-1.5 px-3 rounded-lg border text-[13px] font-medium cursor-pointer transition-colors ${
                    settingsOpen
                      ? "border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-primary)]"
                  }`}
                >
                  <SlidersHorizontal className="w-4 h-4 shrink-0" />
                  <span>Settings</span>
                  <ChevronDown className="w-3.5 h-3.5 opacity-75 shrink-0" />
                </button>
              </div>

              {placeMode && (
                <button
                  type="button"
                  onClick={() => setPlaceMode(null)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full border border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] text-xs font-mono cursor-pointer"
                >
                  <span>Click video to place {placeMode === "TARGET" ? "Target" : "Anchor"}</span>
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>

            {/* Right Group: Workspace Actions (AutoMesh, Calibrate, Baseline, Run Analysis) */}
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                data-testid="btn-inspect-automesh"
                onClick={onAutoMesh}
                disabled={isAutoMeshing || isRunning}
                title="Propose adaptive 21/31/45 virtual sensor mesh via structure tensor & CRLB"
                className="h-9 flex items-center gap-1.5 px-3 rounded-lg text-[13px] font-medium whitespace-nowrap cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-50 transition-colors"
              >
                <Sparkles className="w-4 h-4 text-[var(--accent-telemetry)] shrink-0" />
                <span>{isAutoMeshing ? "Meshing..." : "AutoMesh"}</span>
              </button>

              <button
                type="button"
                data-testid="btn-inspect-calibrate"
                onClick={onOpenCalibrate}
                title={
                  calibrationLabel
                    ? `Active calibration: ${calibrationLabel}`
                    : "Open 4-point planar homography calibration modal"
                }
                className={`h-9 flex items-center gap-1.5 px-3 rounded-lg text-[13px] font-medium whitespace-nowrap cursor-pointer border transition-colors ${
                  calibrationLabel
                    ? "border-[var(--accent-degraded)]/50 bg-[var(--accent-degraded-dim)] text-[var(--text-primary)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)]"
                }`}
              >
                <Ruler className="w-4 h-4 text-[var(--accent-degraded)] shrink-0" />
                <span>Calibrate</span>
              </button>

              <button
                type="button"
                data-testid="btn-inspect-baseline"
                onClick={onSaveBaseline}
                disabled={!canSaveBaseline}
                title="Register current measured ODS mesh as healthy SpatialBaseline"
                className="h-9 flex items-center gap-1.5 px-3 rounded-lg text-[13px] font-medium whitespace-nowrap cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                <BookmarkCheck className="w-4 h-4 text-[var(--accent-valid)] shrink-0" />
                <span>Baseline</span>
              </button>

              <button
                type="button"
                data-testid="btn-run-mesh-analysis"
                onClick={handleRunMesh}
                disabled={isRunning}
                className="h-9 flex items-center gap-1.5 px-3.5 rounded-lg bg-[var(--accent-telemetry)] text-slate-950 font-semibold text-[13px] cursor-pointer hover:opacity-90 disabled:opacity-50 shadow-sm whitespace-nowrap"
              >
                {isRunning ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Play className="w-4 h-4" />
                )}
                <span>{isRunning ? "Running..." : "Run Analysis"}</span>
              </button>
            </div>
          </div>

          {/* Single-Line Camera Compatibility Preflight Status Pill */}
          <div
            data-testid="camera-preflight-pill"
            className={`w-full flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-[var(--border-hairline)] text-xs font-mono ${
              cameraPreflight.warn && effectiveMachineType === "ROTATING"
                ? "text-[var(--accent-degraded)]"
                : "text-[var(--text-secondary)]"
            }`}
          >
            <span className="truncate">
              {effectiveMachineType === "STRUCTURAL"
                ? `Structural Band <= ${cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Free Natural Modes`
                : `Usable Band <= ${cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Max 1X: ${cameraPreflight.max1xRpm.toLocaleString("en-US")} RPM · Max 2X: ${cameraPreflight.max2xRpm.toLocaleString("en-US")} RPM`}
            </span>
            {cameraPreflight.warn && effectiveMachineType === "ROTATING" && (
              <span
                data-testid="camera-preflight-warning"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 text-[var(--accent-degraded)] font-semibold shrink-0"
              >
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                {cameraPreflight.exceeds1x
                  ? "RPM exceeds camera 1X ceiling — harmonics aliased/unobservable"
                  : "RPM exceeds camera 2X ceiling — 2X harmonic unobservable"}
              </span>
            )}
          </div>

          {settingsOpen && (
            <div
              data-testid="inspect-settings-popover"
              role="dialog"
              aria-label="Inspect Acquisition Settings"
              className="solid-popover absolute left-0 top-full mt-1.5 w-[350px] sm:w-[390px] rounded-xl p-3.5 z-[999] space-y-3"
            >
              <div className="flex items-center justify-between text-[13px] font-semibold">
                <span>Acquisition &amp; Sensor Controls</span>
                <button
                  type="button"
                  onClick={() => setSettingsOpen(false)}
                  className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
                  aria-label="Close settings"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-[13px] font-mono">
                <label className="flex flex-col gap-1">
                  <span className="text-xs text-[var(--text-secondary)]">Shutter Mode</span>
                  <select
                    data-testid="select-shutter-mode"
                    aria-label="Shutter mode"
                    value={shutterMode}
                    onChange={(e) =>
                      setShutterOverride({
                        scope: activeScope,
                        val: e.target.value as ShutterModeV2,
                      })
                    }
                    className="px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                  >
                    <option value="GLOBAL">GLOBAL</option>
                    <option value="ROLLING">ROLLING</option>
                    <option value="UNKNOWN">UNKNOWN</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-xs text-[var(--text-secondary)]">Welch N</span>
                  <select
                    data-testid="select-welch-n"
                    aria-label="Welch N"
                    value={welchN}
                    onChange={(e) =>
                      setWelchOverride({
                        scope: activeScope,
                        val: Number(e.target.value),
                      })
                    }
                    className="px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                  >
                    {[64, 128, 256, 512].map((n) => (
                      <option key={n} value={n}>
                        N={n}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-xs text-[var(--text-secondary)]">FPS</span>
                  <input
                    type="number"
                    value={fpsOverride}
                    onChange={(e) => onFpsOverrideChange(e.target.value)}
                    placeholder="Auto"
                    className="px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                  />
                </label>

                <label className="flex flex-col gap-1">
                  <span className="text-xs text-[var(--text-secondary)]">Exp µs</span>
                  <input
                    type="number"
                    value={exposureUs}
                    onChange={(e) =>
                      setExposureOverride({ scope: activeScope, val: e.target.value })
                    }
                    className="px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                  />
                </label>

                <div className="flex flex-col gap-1 col-span-2">
                  <span className="text-xs text-[var(--text-secondary)]">Machine Type</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    <button
                      type="button"
                      data-testid="btn-machine-rotating"
                      onClick={() =>
                        setMachineTypeOverride({ scope: activeScope, val: "ROTATING" })
                      }
                      className={`px-2 py-1.5 rounded border text-xs font-medium cursor-pointer ${
                        effectiveMachineType === "ROTATING"
                          ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                          : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
                      }`}
                    >
                      Rotating (RPM)
                    </button>
                    <button
                      type="button"
                      data-testid="btn-machine-structural"
                      onClick={() =>
                        setMachineTypeOverride({ scope: activeScope, val: "STRUCTURAL" })
                      }
                      className={`px-2 py-1.5 rounded border text-xs font-medium cursor-pointer ${
                        effectiveMachineType === "STRUCTURAL"
                          ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                          : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
                      }`}
                    >
                      Structural (No RPM)
                    </button>
                  </div>
                </div>

                {effectiveMachineType === "ROTATING" && (
                  <label className="flex flex-col gap-1 col-span-2">
                    <span className="text-xs text-[var(--text-secondary)]">
                      Nominal Speed (RPM)
                    </span>
                    <input
                      type="number"
                      value={nominalRpm}
                      placeholder="e.g. 1000"
                      onChange={(e) =>
                        setNominalRpmOverride({ presetId: activeScope, val: e.target.value })
                      }
                      className="px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-primary)]"
                    />
                  </label>
                )}
              </div>

              <div className="pt-2 border-t border-[var(--border-hairline)] flex items-center justify-between gap-2">
                <span className="text-xs text-[var(--text-secondary)]">
                  Manual Box Placement:
                </span>
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => {
                      setPlaceMode(placeMode === "TARGET" ? null : "TARGET");
                      setSettingsOpen(false);
                    }}
                    className={`flex items-center gap-1 px-2.5 py-1 rounded text-xs font-mono border cursor-pointer ${
                      placeMode === "TARGET"
                        ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    }`}
                  >
                    <Plus className="w-3.5 h-3.5" />T
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setPlaceMode(placeMode === "STATIC_ANCHOR" ? null : "STATIC_ANCHOR");
                      setSettingsOpen(false);
                    }}
                    className={`flex items-center gap-1 px-2.5 py-1 rounded text-xs font-mono border cursor-pointer ${
                      placeMode === "STATIC_ANCHOR"
                        ? "bg-[var(--accent-degraded-dim)] border-[var(--accent-degraded)] text-[var(--accent-degraded)]"
                        : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                    }`}
                  >
                    <Plus className="w-3.5 h-3.5" />A
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {runError && (
          <div className="px-3 py-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 text-rose-400 text-xs shrink-0">
            {runError}
          </div>
        )}

        {/* Primary Optical Viewfinder */}
        <div className="flex-1 min-h-[220px] min-w-0">
          <VibeFieldCanvas
            previewImageBase64={previewImageBase64}
            videoStreamUrl={getVideoStreamUrl({
              presetId: uploadId ? null : selectedPresetId,
              uploadId,
            })}
            playbackTrajectories={bundleData}
            analysisFps={Number(summary?.fps_used || fpsOverride || previewFps || 30)}
            frameCount={Number(summary?.frames_analysed || 0) || null}
            onPlaybackFrameChange={(frameIdx, progress01) =>
              setPlaybackFrameState({ runId: activeRunId, frameIdx, progress01 })
            }
            seekRequest={seekRequest}
            magnifyOverride={magnifyExpanded && magnifyResult ? magnifyResult : null}
            onExitMagnifyOverride={() =>
              setMagnifyState((prev) => (prev ? { ...prev, expanded: false } : null))
            }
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
            onTogglePlaying={() =>
              setPlayOverride({ runId: activeRunId, playing: !isPlaying })
            }
            playbackSubpixelHint={
              selectedPresetId === "ladisk_plate_2d" && !uploadId
                ? "Real motion ~0.03 mm (sub-pixel) — use Magnifier or Mode ODS to visualize deflection"
                : null
            }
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
              setSelectedSensorId((prev) => (prev === sid ? null : sid));
            }}
            onAcceptAutoMesh={onAcceptAutoMesh}
            onDiscardAutoMesh={onDiscardAutoMesh}
            onCanvasClickAdd={handleCanvasClickAdd}
          />
        </div>

        {/* Bottom Dock Tabs: Spectrum | Channels | Magnifier */}
        <div className="surface-card rounded-lg h-[215px] shrink-0 flex flex-col overflow-hidden">
          <div className="h-9 px-3 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-1.5">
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
                  className={`px-2.5 py-1 rounded text-[13px] font-medium cursor-pointer transition-colors ${
                    dockTab === tid
                      ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            {dockTab === "spectrum" && (
              <div className="flex items-center gap-2 min-w-0 shrink-0">
                <span className="text-xs font-mono text-[var(--text-muted)] whitespace-nowrap">
                  {liveSliceSeries
                    ? "Cyan: live window FFT · Faint: full Welch avg · Click peak for ODS"
                    : activeRun
                      ? "Click any peak to inspect Mode Shape (ODS)"
                      : "Standby — run analysis to compute Welch PSD"}
                </span>
                {lockedOdsFreqHz != null && (
                  <span
                    data-testid="badge-ods-locked-freq"
                    className="px-2 py-0.5 rounded border border-[var(--border-strong)] bg-[var(--bg-subtle)] text-[11px] font-mono text-[var(--accent-telemetry)] whitespace-nowrap tabular-nums"
                  >
                    ODS Locked: {lockedOdsFreqHz.toFixed(2)} Hz
                  </span>
                )}
              </div>
            )}
          </div>

          <div className="flex-1 min-h-0 p-2.5 overflow-hidden">
            {dockTab === "spectrum" && (
              <div className="h-full min-h-0 flex overflow-hidden">
                <div className="flex-1 min-w-0 h-full min-h-0">
                  <SpectrumCanvas
                    series={spectrumSeries}
                    liveSliceSeries={liveSliceSeries}
                    activeFreqHz={activeOds?.frequency_hz ?? null}
                    usableMaxHz={fMaxHz}
                    nyquistHz={nyquistHz}
                    nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
                    unitsLabel={isCalibrated ? "mm²/Hz" : "px²/Hz"}
                    theme={theme}
                    onSelectFreqHz={handleFrequencyClick}
                  />
                </div>
              </div>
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
                    className="w-full text-left border-collapse font-mono text-[13px]"
                  >
                    <thead>
                      <tr className="text-xs uppercase tracking-wider text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                        <th className="py-1.5 px-2">Sensor</th>
                        <th className="py-1.5 px-2">Role</th>
                        <th className="py-1.5 px-2">DOF</th>
                        <th className="py-1.5 px-2">Valid</th>
                        <th className="py-1.5 px-2">Freq</th>
                        <th className="py-1.5 px-2">RMS Amp</th>
                        <th className="py-1.5 px-2 text-right">95% U95</th>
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

                {/* Inline Time Waveform Inset synced to playback playhead (click to seek) */}
                {bundleData && (
                  <div className="hidden md:flex flex-col w-[260px] shrink-0 border-l border-[var(--border-hairline)] pl-2.5 gap-1">
                    <span className="font-mono text-xs text-[var(--text-secondary)]">
                      Waveform u(t) · {selectedSensorId || Object.keys(bundleData.channels)[0]} (click to seek)
                    </span>
                    <canvas
                      ref={waveformCanvasRef}
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        if (rect.width <= 0) return;
                        const fraction = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                        setSeekRequest((prev) => ({ seq: (prev?.seq ?? 0) + 1, fraction }));
                      }}
                      className="w-full h-[88px] rounded border border-[var(--border-hairline)] cursor-pointer"
                    />
                  </div>
                )}
              </div>
            )}

            {dockTab === "magnifier" && (
              <div className="h-full flex items-center gap-3 overflow-auto">
                <div className="flex flex-col gap-2 shrink-0">
                  <div className="text-xs font-mono text-amber-400 uppercase tracking-wider">
                    Visual Motion Magnification (Quarantined Aid)
                  </div>
                  {effectiveMachineType === "STRUCTURAL" ? (
                    <div className="flex flex-wrap items-center gap-1.5">
                      {(diagnosticsV2?.layer1_physics?.structural_modes || []).slice(0, 3).map((m) => (
                        <button
                          key={`mag-mode-${m.freq_hz}`}
                          type="button"
                          onClick={() => {
                            setMagnifyFreqOverride({ scope: activeScope, hz: m.freq_hz });
                            handleRunMagnify(m.freq_hz);
                          }}
                          className={`px-2 py-1 rounded font-mono text-xs border cursor-pointer ${
                            targetMagnifyHz != null && Math.abs(targetMagnifyHz - m.freq_hz) < 1.5
                              ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                              : "border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                          }`}
                        >
                          f{m.rank}: {m.freq_hz.toFixed(1)} Hz
                        </button>
                      ))}
                      <button
                        type="button"
                        data-testid="btn-render-magnifier"
                        onClick={() => handleRunMagnify()}
                        disabled={magnifyBusy}
                        className="px-3 py-1 rounded bg-[var(--accent-degraded)] text-slate-950 font-semibold text-xs cursor-pointer flex items-center gap-1.5"
                      >
                        {magnifyBusy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="w-3.5 h-3.5" />
                        )}
                        Magnify {(targetMagnifyHz ?? 20).toFixed(1)} Hz
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5">
                      {([1, 2, 3, 4] as const).map((ord) => (
                        <button
                          key={ord}
                          type="button"
                          onClick={() => {
                            setMagnifyOrder(ord);
                            setMagnifyFreqOverride(null);
                          }}
                          className={`px-2.5 py-1 rounded font-mono text-xs border cursor-pointer ${
                            magnifyOrder === ord && magnifyFreqOverride?.scope !== activeScope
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
                        onClick={() => handleRunMagnify()}
                        disabled={magnifyBusy}
                        className="ml-2 px-3 py-1 rounded bg-[var(--accent-degraded)] text-slate-950 font-semibold text-xs cursor-pointer flex items-center gap-1.5"
                      >
                        {magnifyBusy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Sparkles className="w-3.5 h-3.5" />
                        )}
                        {magnifyFreqOverride?.scope === activeScope
                          ? `Magnify ${magnifyFreqOverride.hz.toFixed(1)} Hz`
                          : `Render ${magnifyOrder}X`}
                      </button>
                    </div>
                  )}
                  {magnifyError && (
                    <span className="text-xs text-rose-400">{magnifyError}</span>
                  )}
                  <span className="text-xs text-[var(--text-muted)] max-w-[340px]">
                    {magnifyResult?.quarantine_note ||
                      "Quarantined bandpass visualization — not used for displacement metrology or diagnostics."}
                  </span>
                </div>

                {magnifyResult && (
                  <div className="h-full flex items-center gap-2.5 ml-auto">
                    <button
                      type="button"
                      data-testid="btn-expand-magnifier-stage"
                      onClick={() =>
                        setMagnifyState((prev) =>
                          prev ? { ...prev, expanded: !prev.expanded } : null,
                        )
                      }
                      className="px-2.5 py-1.5 rounded-lg border border-[var(--accent-telemetry)]/40 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] text-xs font-medium cursor-pointer whitespace-nowrap hover:opacity-90"
                    >
                      {magnifyExpanded ? "Close Main Stage" : "Expand in Main Stage"}
                    </button>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={magnifyResult.media_data_url}
                      alt={`Band-selective ${magnifyResult.target_freq_hz.toFixed(1)} Hz magnification preview`}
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
            className="grid grid-cols-2 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] w-52"
          >
            <button
              type="button"
              role="tab"
              data-testid="btn-view-engineer"
              aria-selected={inspectorView === "engineer"}
              onClick={() => setInspectorView("engineer")}
              className={`px-2.5 py-1 rounded-md text-[13px] font-semibold cursor-pointer transition-colors ${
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
              className={`px-2.5 py-1 rounded-md text-[13px] font-semibold cursor-pointer transition-colors ${
                inspectorView === "operator"
                  ? "bg-[var(--bg-surface-solid)] text-[var(--accent-telemetry)] border border-[var(--border-hairline)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
              }`}
            >
              Operator
            </button>
          </div>

          {referenceRun && (
            <span className="px-2.5 py-0.5 rounded border border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-mono text-xs truncate max-w-[200px]">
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
        ) : !activeRun ? (
          <div
            data-testid="inspect-standby-ready-card"
            className="surface-card rounded-lg p-6 flex-1 min-h-0 flex flex-col items-center justify-center text-center gap-3"
          >
            <Activity className="w-7 h-7 text-[var(--accent-telemetry)] opacity-75" />
            <div className="space-y-1.5 max-w-[300px]">
              <p className="text-[14px] font-semibold text-[var(--text-primary)]">
                Ready to inspect — click Run Analysis to track vibration and compute spectrum
              </p>
              <p className="text-xs text-[var(--text-muted)] font-mono">
                {selectedPresetMeta?.label || (uploadId ? "Uploaded Video" : selectedPresetId)} ·{" "}
                {sensors.filter((s) => s.role === "TARGET").length} targets,{" "}
                {sensors.filter((s) => s.role === "STATIC_ANCHOR").length} anchors staged at 0.00 s
              </p>
            </div>
          </div>
        ) : (
          <>
            {/* 1. Hero Tabular Readout */}
            <div
              data-testid="hero-tabular-readout"
              className="surface-card rounded-lg p-3 flex flex-col gap-1 shrink-0"
            >
              <div className="flex items-center justify-between text-xs font-mono text-[var(--text-secondary)]">
                <span>
                  {heroStats.isExplicitFocus ? "SELECTED SENSOR RESPONSE" : "PEAK STRUCTURAL RESPONSE"}
                </span>
                <span
                  data-testid="uncertainty-state-pill"
                  className={`px-2 py-0.5 rounded border text-xs ${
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

              <div className="flex flex-wrap items-center gap-2 text-[13px] font-mono text-[var(--text-secondary)]">
                <span>{heroStats.freqStr}</span>
                <span>·</span>
                <span>Sensor {heroStats.sensorId}</span>
                {heroStats.isExplicitFocus && (
                  <button
                    type="button"
                    data-testid="btn-clear-selected-sensor"
                    onClick={() => setSelectedSensorId(null)}
                    className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-xs text-[var(--accent-telemetry)] hover:bg-[var(--bg-subtle-hover)] cursor-pointer"
                  >
                    Reset to peak
                  </button>
                )}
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

            {/* 2. Harmonic Phase-Reticle Fingerprint / Modal Resonance Profile */}
            <div className="shrink-0">
              <HarmonicFingerprint
                machineType={diagnosticsV2?.machine_type ?? effectiveMachineType}
                structuralModes={diagnosticsV2?.layer1_physics?.structural_modes ?? null}
                evidence={diagnosticsV2?.layer2_ml?.physical_evidence}
                indicators={diagnosticsV2?.layer1_physics?.indicators ?? null}
                spectrum={spectrumSeries[0] ?? null}
                ods={activeOds}
                activeFreqHz={heroStats.freqNum}
                fMaxHz={fMaxHz}
                nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
                onSelectFreqHz={handleFrequencyClick}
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
                <div className="flex-1 flex flex-col items-center justify-center text-center p-4 gap-2 text-[13px] text-[var(--text-secondary)]">
                  <Activity className="w-6 h-6 text-[var(--accent-telemetry)] opacity-60" />
                  <span className="font-medium">No diagnostic evidence loaded yet</span>
                  <span className="text-xs text-[var(--text-muted)] max-w-[280px]">
                    Click <strong>AutoMesh</strong> or <strong>Run Analysis</strong> above to inspect spatial physics and gated ML triage.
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
