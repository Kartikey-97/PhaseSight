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
import { estimateCalibrationMmPerPx } from "@/lib/calibration";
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
  EngineerVerdictCard,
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
  Compass,
  Crosshair,
  LayoutGrid,
  Loader2,
  Play,
  Plus,
  Ruler,
  ShieldOff,
  SlidersHorizontal,
  Upload,
  X,
  XCircle,
} from "lucide-react";
import { InfoTip } from "./InfoTip";
import {
  formatCompactPresetLabel,
  humanizeDofMode,
  humanizeSensorName,
  pluralize,
  shortSensorCode,
} from "@/lib/labels";

interface InspectWorkspaceProps {
  presets: Preset[];
  activeAsset: Asset | null;
  selectedPresetId: string;
  onSelectPresetId: (presetId: string) => void;
  uploadId: string | null;
  uploadedFileName?: string | null;
  onUploadIdChange: (id: string | null, fileName?: string | null) => void;
  previewImageBase64: string | null;
  nativeWidth: number;
  nativeHeight: number;
  previewFps?: number | null;
  previewFrameCount?: number | null;
  fpsOverride: string;
  onFpsOverrideChange: (val: string) => void;
  sensors: VirtualSensorSpecV2[];
  onSensorsChange: (next: VirtualSensorSpecV2[]) => void;
  activeCalibration: CameraCalibrationV2 | null;
  calibrationSeq?: number;
  activeSpatialBaselineId: string | null;
  spatialBaselines?: StoredSpatialBaselineV2[];
  meshRuns?: StoredMeshRunV2[];
  referenceRun?: StoredMeshRunV2 | null;
  onSelectReferenceRun?: (run: StoredMeshRunV2 | null) => void;
  autoMeshProposal: AutoMeshProposalV3 | null;
  onAcceptAutoMesh: () => void;
  onDiscardAutoMesh: () => void;
  activeRun: StoredMeshRunV2 | null;
  precomputedBundle?: { runId: string; data: ParsedMeshDisplacements } | null;
  precomputedVideoUrl?: string | null;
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
  onSaveBaseline: () => void | Promise<unknown>;
  canSaveBaseline: boolean;
  onOpenCalibrate: () => void;
  onJumpToRunup?: () => void;
  onStartGuidedDemo?: () => void;
  calibrationLabel?: string | null;
  preferredDiagnosticLayer?: "layer1" | "layer2";
  preferredDiagnosticLayerSeq?: number;
  trustSlot?: React.ReactNode;
  theme?: "dark" | "light";
}

type DockTab = "spectrum" | "channels" | "magnifier";

function pickDominantAxisSignal(
  ch: ParsedMeshDisplacements["channels"][string],
  entry: import("@/lib/types").MeshSensorSummaryEntryV2 | undefined,
  calibrated: boolean,
  mmPerPx: number | null,
): number[] {
  const scaleArr = (arr: number[]) =>
    calibrated && mmPerPx && mmPerPx > 0 ? arr.map((v) => v * mmPerPx) : arr;
  const xSig = calibrated && ch.dispDxMm ? ch.dispDxMm : scaleArr(ch.egoDxPx);
  const ySig = calibrated && ch.dispDyMm ? ch.dispDyMm : scaleArr(ch.egoDyPx);
  if (entry?.y_axis && !entry?.x_axis) return ySig;
  if (entry?.x_axis && !entry?.y_axis) return xSig;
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
  uploadedFileName = null,
  onUploadIdChange,
  previewImageBase64,
  nativeWidth,
  nativeHeight,
  previewFps = 60,
  previewFrameCount = null,
  fpsOverride,
  onFpsOverrideChange,
  sensors,
  onSensorsChange,
  activeCalibration,
  calibrationSeq = 0,
  activeSpatialBaselineId,
  spatialBaselines = [],
  meshRuns = [],
  referenceRun = null,
  onSelectReferenceRun,
  autoMeshProposal,
  onAcceptAutoMesh,
  onDiscardAutoMesh,
  activeRun,
  precomputedBundle = null,
  precomputedVideoUrl = null,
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
  onJumpToRunup,
  onStartGuidedDemo,
  calibrationLabel,
  preferredDiagnosticLayer = "layer1",
  preferredDiagnosticLayerSeq = 0,
  trustSlot,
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
  const [hoveredSensorId, setHoveredSensorId] = useState<string | null>(null);
  const [hoveredHarmonicFreqHz, setHoveredHarmonicFreqHz] = useState<number | null>(null);
  const [shutterOverride, setShutterOverride] = useState<{
    scope: string;
    val: ShutterModeV2;
  } | null>(null);
  const shutterMode: ShutterModeV2 =
    shutterOverride?.scope === activeScope
      ? shutterOverride.val
      : uploadId
        ? "UNKNOWN"
        : "GLOBAL";

  const [exposureOverride, setExposureOverride] = useState<{
    scope: string;
    val: string;
  } | null>(null);
  const exposureUs: string =
    exposureOverride?.scope === activeScope
      ? exposureOverride.val
      : uploadId
        ? ""
        : selectedPresetMeta?.recommended_exposure_us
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
        : uploadId
          ? ""
          : selectedPresetMeta?.recommended_nominal_rpm != null
            ? String(selectedPresetMeta.recommended_nominal_rpm)
            : selectedPresetId === "ladisk_plate_2d"
              ? ""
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
  const [placeModeState, setPlaceModeState] = useState<{
    scope: string;
    mode: "TARGET" | "STATIC_ANCHOR" | null;
  } | null>(null);
  const placeMode = placeModeState?.scope === activeScope ? placeModeState.mode : null;
  const setPlaceMode = useCallback(
    (mode: "TARGET" | "STATIC_ANCHOR" | null) => {
      setPlaceModeState({ scope: activeScope, mode });
    },
    [activeScope],
  );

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
  const [waveMode, setWaveMode] = useState<"selected" | "all">("selected");

  const [phaseDeg, setPhaseDeg] = useState<number>(0);
  const [playOverride, setPlayOverride] = useState<{
    runId: string | null;
    playing: boolean;
  } | null>(null);
  const activeRunId = activeRun?.run_id ?? null;
  const isPlaying =
    playOverride?.runId === activeRunId
      ? playOverride.playing
      : Boolean(activeRunId && overlayMode === "phase");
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

  const [runningScope, setRunningScope] = useState<string | null>(null);
  const isRunning = runningScope !== null && runningScope === activeScope;
  const [runError, setRunError] = useState<string | null>(null);
  const runSeqRef = useRef<number>(0);
  const runningGuardRef = useRef<boolean>(false);
  const odsSeqRef = useRef<number>(0);
  const textureSeqRef = useRef<number>(0);
  useEffect(() => {
    runSeqRef.current += 1;
    odsSeqRef.current += 1;
    textureSeqRef.current += 1;
    runningGuardRef.current = false;
  }, [activeScope]);
  const [lockedOdsState, setLockedOdsState] = useState<{
    runId: string;
    hz: number;
    userPicked?: boolean;
  } | null>(null);

  const [bundleState, setBundleState] = useState<{
    runId: string;
    data: ParsedMeshDisplacements;
  } | null>(null);
  const [bundleErrorState, setBundleErrorState] = useState<{
    runId: string;
    msg: string;
  } | null>(null);
  const [bundleRetrySeq, setBundleRetrySeq] = useState<number>(0);
  const bundleData =
    activeRun?.run_id && precomputedBundle?.runId === activeRun.run_id
      ? precomputedBundle.data
      : activeRun?.run_id && bundleState?.runId === activeRun.run_id
        ? bundleState.data
        : null;
  const bundleError =
    activeRun?.run_id && precomputedBundle?.runId === activeRun.run_id
      ? null
      : activeRun?.run_id && bundleErrorState?.runId === activeRun.run_id
        ? bundleErrorState.msg
        : null;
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

  // Load bundle displacements when run changes (with explicit error state + retry support)
  useEffect(() => {
    const rid = activeRun?.run_id;
    if (!rid) return;
    if (precomputedBundle?.runId === rid) return;
    let cancelled = false;
    fetchMeshDisplacementsFromBundle(rid)
      .then((parsed) => {
        if (cancelled) return;
        if (parsed) {
          setBundleState({ runId: rid, data: parsed });
          setBundleErrorState(null);
        } else {
          setBundleErrorState({
            runId: rid,
            msg: "Time-domain displacement bundle unavailable.",
          });
        }
      })
      .catch(() => {
        if (!cancelled) {
          setBundleErrorState({
            runId: rid,
            msg: "Failed to load displacement bundle.",
          });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeRun?.run_id, bundleRetrySeq, precomputedBundle?.runId]);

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

  const effMmPerPx = useMemo(
    () => estimateCalibrationMmPerPx(activeCalibration, nativeWidth, nativeHeight),
    [activeCalibration, nativeWidth, nativeHeight],
  );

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

  // Build Welch PSD series from CSV time histories inside bundle, falling back cleanly to backend summary_psd
  const spectrumSeries: SpectrumSeries[] = useMemo(() => {
    const out: SpectrumSeries[] = [];
    const rmsOf = (sid: string) => {
      const entry = sensorSummaries.find((s) => s.spec.sensor_id === sid);
      if (!entry) return 0;
      return Math.max(
        entry.x_axis?.rms_displacement_px ?? 0,
        entry.y_axis?.rms_displacement_px ?? 0,
      );
    };

    if (bundleData && bundleData.timestamps_s.length >= 32) {
      const ids = Object.keys(bundleData.channels).filter((sid) => {
        const spec = sensors.find((s) => s.sensor_id === sid) || sensorSummaries.find((s) => s.spec.sensor_id === sid)?.spec;
        return !spec || spec.role === "TARGET";
      });
      const byEnergy = [...ids].sort((a, b) => rmsOf(b) - rmsOf(a));
      const ordered = selectedSensorId && byEnergy.includes(selectedSensorId)
        ? [selectedSensorId, ...byEnergy.filter((id) => id !== selectedSensorId)]
        : byEnergy;

      ordered.slice(0, 8).forEach((sid, idx) => {
        const ch = bundleData.channels[sid];
        if (!ch) return;
        const entry = sensorSummaries.find((s) => s.spec.sensor_id === sid);
        const sig = pickDominantAxisSignal(ch, entry, isCalibrated, effMmPerPx);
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
    } else if (summary?.summary_psd && typeof summary.summary_psd === "object") {
      // Graceful canonical backend PSD fallback when audit bundle ZIP is unavailable
      const sp = summary.summary_psd as {
        freqs_hz?: number[];
        psd_by_sensor?: Record<string, number[]>;
        unit?: string;
      };
      const freqs = Array.isArray(sp.freqs_hz) ? sp.freqs_hz : [];
      const byMap = sp.psd_by_sensor && typeof sp.psd_by_sensor === "object" ? sp.psd_by_sensor : {};
      const ids = Object.keys(byMap).filter((sid) => {
        const spec = sensors.find((s) => s.sensor_id === sid) || sensorSummaries.find((s) => s.spec.sensor_id === sid)?.spec;
        return !spec || spec.role === "TARGET";
      });
      const byEnergy = [...ids].sort((a, b) => rmsOf(b) - rmsOf(a));
      const ordered = selectedSensorId && byEnergy.includes(selectedSensorId)
        ? [selectedSensorId, ...byEnergy.filter((id) => id !== selectedSensorId)]
        : byEnergy;
      const runAlreadyMm = sp.unit === "mm";
      const scaleSq = isCalibrated && !runAlreadyMm && effMmPerPx != null ? effMmPerPx * effMmPerPx : 1;
      ordered.slice(0, 8).forEach((sid, idx) => {
        const rawPsd = byMap[sid];
        if (Array.isArray(rawPsd) && rawPsd.length === freqs.length && freqs.length > 2) {
          out.push({
            id: sid,
            label: sid,
            freqsHz: freqs,
            psd: scaleSq !== 1 ? rawPsd.map((v) => v * scaleSq) : rawPsd,
            color: OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
          });
        }
      });
    }
    return out;
  }, [bundleData, sensors, sensorSummaries, selectedSensorId, isCalibrated, effMmPerPx, welchN, summary, fpsOverride]);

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
    const sig = pickDominantAxisSignal(ch, entry, isCalibrated, effMmPerPx);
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
    effMmPerPx,
    summary?.fps_used,
    fpsOverride,
    previewFps,
    playbackFrameIdx,
  ]);

  const activeWaveInfo = useMemo(() => {
    if (!bundleData) return { sensorId: null as string | null, peakAbs: 0 };
    const targetId =
      selectedSensorId ||
      sensorSummaries.find((s) => s.spec.role === "TARGET")?.spec.sensor_id ||
      Object.keys(bundleData.channels)[0];
    if (!targetId || !bundleData.channels[targetId]) {
      return { sensorId: targetId ?? null, peakAbs: 0 };
    }
    const ch = bundleData.channels[targetId];
    const entry = sensorSummaries.find((s) => s.spec.sensor_id === targetId);
    const sig = pickDominantAxisSignal(ch, entry, isCalibrated, effMmPerPx);
    const peakAbs = sig.length > 0 ? Math.max(...sig.map(Math.abs), 1e-6) : 0;
    return { sensorId: targetId, peakAbs };
  }, [bundleData, selectedSensorId, sensorSummaries, isCalibrated, effMmPerPx]);

  // Draw waveform u(t) with Selected | All Channels overlay & synced moving vertical playhead
  useEffect(() => {
    if (dockTab !== "channels" || !bundleData) return;
    const canvas = waveformCanvasRef.current;
    if (!canvas) return;
    const targetIds = sensorSummaries
      .filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED")
      .map((s) => s.spec.sensor_id)
      .filter((sid) => Boolean(bundleData.channels[sid]));
    const fallbackIds = Object.keys(bundleData.channels);
    const allIds = targetIds.length > 0 ? targetIds : fallbackIds;
    const drawIds =
      waveMode === "all" && allIds.length > 0
        ? allIds
        : activeWaveInfo.sensorId && bundleData.channels[activeWaveInfo.sensorId]
          ? [activeWaveInfo.sensorId]
          : [];
    if (drawIds.length === 0) return;

    const traces: Array<{ id: string; sig: number[]; color: string }> = [];
    let globalMax = 1e-6;
    drawIds.forEach((sid, idx) => {
      const ch = bundleData.channels[sid];
      if (!ch) return;
      const entry = sensorSummaries.find((s) => s.spec.sensor_id === sid);
      const sig = pickDominantAxisSignal(ch, entry, isCalibrated, effMmPerPx);
      if (sig.length < 4) return;
      for (const v of sig) {
        const av = Math.abs(v);
        if (av > globalMax) globalMax = av;
      }
      const colorIdx = Math.max(0, allIds.indexOf(sid));
      traces.push({
        id: sid,
        sig,
        color:
          drawIds.length === 1
            ? theme === "light"
              ? "#0F766E"
              : "#2DD4BF"
            : OKABE_ITO_PALETTE[(colorIdx >= 0 ? colorIdx : idx) % OKABE_ITO_PALETTE.length],
      });
    });
    if (traces.length === 0) return;

    const w = 320;
    const h = 88;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isLight = theme === "light";
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0B0B0E";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = isLight ? "rgba(15,23,42,0.12)" : "rgba(255,255,255,0.1)";
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    traces.forEach((tr) => {
      const isFocused = tr.id === activeWaveInfo.sensorId;
      ctx.save();
      ctx.strokeStyle = tr.color;
      ctx.globalAlpha = traces.length === 1 ? 1.0 : isFocused ? 0.95 : 0.65;
      ctx.lineWidth = traces.length === 1 || isFocused ? 1.5 : 1.1;
      ctx.beginPath();
      const n = Math.min(tr.sig.length, 320);
      for (let i = 0; i < n; i++) {
        const sampleIdx = Math.round((i / Math.max(1, n - 1)) * (tr.sig.length - 1));
        const x = (i / Math.max(1, n - 1)) * w;
        const y = h * 0.5 - (tr.sig[sampleIdx] / globalMax) * (h * 0.36);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    });

    // Live vertical playhead synced to video playback timestamp (drawn underneath Y-axis pills)
    const px = Math.max(1, Math.min(w - 1, playbackProgress01 * w));
    ctx.strokeStyle = isLight ? "#EA580C" : "#F59E0B";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(px, 2);
    ctx.lineTo(px, h - 2);
    ctx.stroke();

    // Subtle Y-axis peak bounds anchored cleanly on the right edge with solid backing so early playheads never collide with + / - signs
    const waveUnit = isCalibrated ? "mm" : "px";
    const posLabel = `+${globalMax.toFixed(2)} ${waveUnit}`;
    const negLabel = `-${globalMax.toFixed(2)} ${waveUnit}`;
    ctx.font = "11px monospace";
    const drawBoundPill = (txt: string, yBaseline: number) => {
      const tw = ctx.measureText(txt).width;
      const boxW = tw + 8;
      const boxX = Math.max(6, w - boxW - 6);
      ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.96)" : "rgba(11, 11, 14, 0.95)";
      ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.12)" : "rgba(255, 255, 255, 0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(boxX, yBaseline - 10, boxW, 13, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isLight ? "#52525B" : "#D4D4D8";
      ctx.fillText(txt, boxX + 4, yBaseline);
    };
    drawBoundPill(posLabel, 13);
    drawBoundPill(negLabel, h - 5);
  }, [dockTab, bundleData, waveMode, activeWaveInfo, sensorSummaries, isCalibrated, effMmPerPx, theme, playbackProgress01]);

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
      onUploadIdChange(prev.upload_id || null, file.name);
      e.target.value = "";
    } catch (err) {
      setRunError(err instanceof Error ? err.message : "Failed to preview uploaded video");
    }
  };

  const handleCanvasClickAdd = (xPx: number, yPx: number) => {
    if (!placeMode) return;
    if (autoMeshProposal) onDiscardAutoMesh();
    const box = Math.max(25, Math.min(45, Math.round(Math.min(nativeWidth, nativeHeight) * 0.08)));
    const bx = Math.max(0, Math.min(nativeWidth - box, Math.round(xPx - box / 2)));
    const by = Math.max(0, Math.min(nativeHeight - box, Math.round(yPx - box / 2)));
    const prefix = placeMode === "TARGET" ? "T" : "A";
    // Parse shortSensorCode so AutoMesh IDs ("auto_T1".."auto_T6") increment cleanly to T7 instead of duplicating T1
    const existingNums = sensors
      .map((s) => shortSensorCode(s.sensor_id))
      .filter((code) => code.startsWith(prefix))
      .map((code) => Number(code.slice(1)))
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
    setSelectedSensorId(id);
    setPlaceMode(null);

    const myTexSeq = ++textureSeqRef.current;
    api
      .previewMeshTexture({
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        sensors: updated.map((s) => ({ sensor_id: s.sensor_id, bbox_xywh: s.bbox_xywh })),
      })
      .then((res) => {
        if (textureSeqRef.current !== myTexSeq) return;
        const nextMap: Record<string, TexturePreviewItemV2> = {};
        res.sensors.forEach((entry) => {
          nextMap[entry.sensor_id] = entry;
        });
        onTextureScoresChange(nextMap);
      })
      .catch(() => {});
  };

  const handleMoveSensor = (sensorId: string, nextBbox: [number, number, number, number]) => {
    const [nx, ny, bw, bh] = nextBbox;
    const updated = sensors.map((s) =>
      s.sensor_id === sensorId
        ? {
            ...s,
            bbox_xywh: nextBbox,
            ref_center_px: [nx + bw / 2, ny + bh / 2] as [number, number],
          }
        : s,
    );
    onSensorsChange(updated);
    // Clear stale spatial Mode ODS overlay so moved sensors never sit detached from an old hull
    if (activeVibeField) {
      onVibeFieldChange(null);
      if (overlayMode !== "playback") onOverlayModeChange("playback");
    }
  };

  const handleDeleteSensor = (sensorId: string) => {
    const updated = sensors.filter((s) => s.sensor_id !== sensorId);
    onSensorsChange(updated);
    if (selectedSensorId === sensorId) {
      setSelectedSensorId(updated[0]?.sensor_id ?? null);
    }
    if (spotlightSensorId === sensorId) {
      setSpotlightSensorId(null);
    }
    if (activeVibeField) {
      onVibeFieldChange(null);
      if (overlayMode !== "playback") onOverlayModeChange("playback");
    }
  };

  // Escape cancels manual placement mode
  useEffect(() => {
    if (!placeMode) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPlaceMode(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [placeMode, setPlaceMode]);

  // Recompute VibeField Δ Base delta grids whenever a Pre-Repair Reference run is pinned or changed
  useEffect(() => {
    if (!activeRun?.run_id) return;
    const hasMultiTargetOds =
      (activeRun.ods_results?.length ?? 0) > 0 &&
      sensorSummaries.filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED")
        .length >= 2;
    if (!hasMultiTargetOds) return;
    let cancelled = false;
    api
      .computeRunVibeField(activeRun.run_id, {
        freq_hz: lockedOdsFreqHz ?? activeRun.ods_results?.[0]?.frequency_hz,
        baseline_run_id: referenceRun?.run_id || undefined,
      })
      .then((vf) => {
        if (!cancelled) onVibeFieldChange(vf);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [referenceRun?.run_id, activeRun?.run_id]);
  // Automatically re-run analysis when user activates a calibration over an existing run
  const lastAppliedCalSeqRef = useRef<number>(calibrationSeq);
  const handleRunMeshRef = useRef<(() => Promise<void>) | null>(null);
  useEffect(() => {
    if (calibrationSeq <= 0 || calibrationSeq === lastAppliedCalSeqRef.current) return;
    lastAppliedCalSeqRef.current = calibrationSeq;
    if (!activeCalibration || !activeRun) return;
    if (activeRun.calibration_id === activeCalibration.calibration_id) return;
    void handleRunMeshRef.current?.();
  }, [calibrationSeq, activeCalibration, activeRun]);

  const handleRunMesh = async () => {
    if (runningGuardRef.current) return;
    runningGuardRef.current = true;
    const mySeq = ++runSeqRef.current;
    const startedScope = activeScope;
    setRunningScope(startedScope);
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
          asset_id: uploadId ? "uploaded_video" : activeAsset?.asset_id || "default_asset",
        });
        if (runSeqRef.current !== mySeq) return;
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

      if (sensorsToUse.filter((s) => s.role === "TARGET").length === 0) {
        setRunError("Place at least one target sensor (or click AutoMesh) before running analysis.");
        return;
      }

      const fpsVal = fpsOverride.trim() !== "" && Number(fpsOverride) > 0 ? Number(fpsOverride) : undefined;
      const rpmVal = nominalRpm.trim() !== "" && Number(nominalRpm) > 0 ? Number(nominalRpm) : undefined;
      const expVal = exposureUs.trim() !== "" && Number(exposureUs) > 0 ? Number(exposureUs) : undefined;

      const run = await api.runMeshInspection({
        asset_id: uploadId ? undefined : activeAsset?.asset_id,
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
      if (runSeqRef.current !== mySeq) return;
      // Reset manual sensor selection on new analysis so Hero Card always shows true global Peak ODS
      setSelectedSensorId(null);
      onRunCompleted(run);
      // After Run Analysis returns, open directly into Playback (live slow-motion video playing) with Mode ODS 1 click away
      setPlayOverride({ runId: run.run_id, playing: true });
      setLockedOdsState(
        run.ods_results?.[0]?.frequency_hz != null
          ? { runId: run.run_id, hz: run.ods_results[0].frequency_hz, userPicked: false }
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
          if (runSeqRef.current === mySeq) onVibeFieldChange(vf);
        } catch {
          if (runSeqRef.current === mySeq) onVibeFieldChange(null);
        }
      } else {
        onVibeFieldChange(null);
      }
    } catch (err) {
      if (runSeqRef.current === mySeq) {
        setRunError(err instanceof Error ? err.message : "Mesh analysis failed.");
      }
    } finally {
      if (runSeqRef.current === mySeq) {
        runningGuardRef.current = false;
      }
      setRunningScope((prev) => (prev === startedScope ? null : prev));
    }
  };
  useEffect(() => {
    handleRunMeshRef.current = handleRunMesh;
  });

  const handleFrequencyClick = async (freqHz: number, switchToOdsIfPlayback = false) => {
    if (!activeRun?.run_id) return;
    const rawFreqEnv = summary?.frequency_envelope as
      | { phase_f_max_hz?: number | null; f_max_hz?: number | null }
      | undefined;
    const fMaxGuard =
      rawFreqEnv?.phase_f_max_hz ?? rawFreqEnv?.f_max_hz ?? null;
    if (fMaxGuard != null && Number.isFinite(fMaxGuard) && freqHz > fMaxGuard + 0.5) {
      return;
    }
    setMagnifyFreqOverride({ scope: activeScope, hz: freqHz });
    if (switchToOdsIfPlayback && overlayMode === "playback") {
      onOverlayModeChange("phase");
    }
    const myOdsSeq = ++odsSeqRef.current;
    setLockedOdsState({ runId: activeRun.run_id, hz: freqHz, userPicked: true });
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
      if (odsSeqRef.current !== myOdsSeq) return;
      onOdsQueryChange(odsResp);
      if (vfResp) onVibeFieldChange(vfResp);
    } catch {
      // Ignore single-channel freq query errors gracefully
    }
  };

  // Unified Hero & True-Peak Stats:
  // - Uses narrowband ODS amplitude from initial load whenever activeOds exists (100% parity with VibeField colorbar!)
  // - Exposes broadband RMS cleanly as secondary metadata (never mislabeled as single-frequency Peak)
  // - Computes truePeakStats independently of selectedSensorId so clicking T2 never corrupts Verdict or Operator Peak!
  const { heroStats, truePeakStats } = useMemo(() => {
    const targets = sensorSummaries.filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED");
    const runAlreadyMm = summary?.ods_units === "mm";

    const resolveUnitAndU95 = (entry: import("@/lib/types").MeshSensorSummaryEntryV2 | undefined) => {
      const budget = entry ? uncertaintyBudgets[entry.spec.sensor_id] : undefined;
      const rawU95Px = budget
        ? Math.hypot(budget.u_tracking_px, budget.u_ego_residual_px, budget.u_parallax_px) * budget.k_factor
        : null;
      const hasMmConversion =
        isCalibrated &&
        (budget?.u_expanded_95_disp_mm != null ||
          effMmPerPx != null ||
          entry?.x_axis?.rms_displacement_mm != null ||
          entry?.y_axis?.rms_displacement_mm != null);
      const unit = hasMmConversion ? "mm" : "px";
      const u95 =
        unit === "mm"
          ? budget?.u_expanded_95_disp_mm != null
            ? budget.u_expanded_95_disp_mm
            : rawU95Px != null && effMmPerPx != null
              ? rawU95Px * effMmPerPx
              : null
          : rawU95Px;
      return { unit, u95 };
    };

    const resolveBroadbandRms = (
      entry: import("@/lib/types").MeshSensorSummaryEntryV2 | undefined,
      unit: string,
    ): { rms: number | null; domFreq: number | null } => {
      if (!entry) return { rms: null, domFreq: null };
      const ax =
        entry.x_axis &&
        (!entry.y_axis || entry.x_axis.rms_displacement_px >= entry.y_axis.rms_displacement_px)
          ? entry.x_axis
          : entry.y_axis;
      if (!ax) return { rms: null, domFreq: null };
      const pxVal = ax.rms_displacement_px ?? 0;
      const val =
        unit === "mm"
          ? ax.rms_displacement_mm != null
            ? ax.rms_displacement_mm
            : effMmPerPx != null
              ? pxVal * effMmPerPx
              : pxVal
          : pxVal;
      return { rms: val, domFreq: ax.dominant_frequency_hz ?? null };
    };

    const resolveOdsAmpForSensor = (sid: string, unit: string): number | null => {
      if (!activeOds || !activeOds.sensor_ids.length) return null;
      const idx = activeOds.sensor_ids.indexOf(sid);
      if (idx < 0) return null;
      const raw = activeOds.amplitudes[idx];
      if (!Number.isFinite(raw)) return null;
      return unit === "mm" && !runAlreadyMm && effMmPerPx != null ? raw * effMmPerPx : raw;
    };

    const buildStatsFor = (explicitSid: string | null) => {
      const explicitEntry = explicitSid
        ? sensorSummaries.find((s) => s.spec.sensor_id === explicitSid) || null
        : null;

      let chosenEntry: import("@/lib/types").MeshSensorSummaryEntryV2 | undefined =
        explicitEntry || targets[0] || sensorSummaries[0];

      if (!explicitEntry) {
        // Pick true highest-amplitude valid target: prefer activeOds peak so Hero === Colorbar === Operator
        let bestScore = -1;
        for (const entry of targets) {
          const { unit: u } = resolveUnitAndU95(entry);
          const odsVal = resolveOdsAmpForSensor(entry.spec.sensor_id, u);
          const { rms } = resolveBroadbandRms(entry, u);
          const score = odsVal != null ? odsVal : (rms ?? 0);
          if (score > bestScore) {
            bestScore = score;
            chosenEntry = entry;
          }
        }
      }

      const sensorIdOut = chosenEntry?.spec.sensor_id || "--";
      const { unit, u95 } = resolveUnitAndU95(chosenEntry);
      const { rms: broadbandRms, domFreq } = resolveBroadbandRms(chosenEntry, unit);
      const odsAmp = sensorIdOut !== "--" ? resolveOdsAmpForSensor(sensorIdOut, unit) : null;
      const dispFreq = activeOds?.frequency_hz ?? lockedOdsFreqHz ?? domFreq;

      const useNarrowband = odsAmp != null && activeOds != null;
      const displayAmp = useNarrowband ? odsAmp : (broadbandRms ?? 0);
      const hasAnyAmp = useNarrowband || broadbandRms != null;

      const relUncPct =
        hasAnyAmp && u95 != null && displayAmp > 1e-9 ? (u95 / displayAmp) * 100 : null;

      return {
        sensorId: sensorIdOut,
        isExplicitFocus: Boolean(explicitEntry),
        ampNum: displayAmp,
        ampStr: hasAnyAmp ? displayAmp.toFixed(4) : "--",
        ampKind: (useNarrowband ? "Narrowband" : "RMS") as "RMS" | "Narrowband",
        broadbandRmsStr: broadbandRms != null ? broadbandRms.toFixed(4) : null,
        u95Str: u95 != null ? `± ${u95.toFixed(4)}` : "",
        relUncPct,
        unit,
        freqNum: dispFreq,
        freqStr: dispFreq != null ? `${dispFreq.toFixed(2)} Hz` : "--",
        coverageStatus: validity?.uncertainty_state || "MODEL_ESTIMATED_UNVALIDATED",
        usableMaxHz: (summary?.usable_max_hz as number | undefined) ?? null,
      };
    };

    const peak = buildStatsFor(null);
    const hero = selectedSensorId ? buildStatsFor(selectedSensorId) : peak;
    return { heroStats: hero, truePeakStats: peak };
  }, [
    sensorSummaries,
    selectedSensorId,
    uncertaintyBudgets,
    isCalibrated,
    effMmPerPx,
    lockedOdsFreqHz,
    activeOds,
    validity,
    summary,
  ]);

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
      const clickedSpectrumHz =
        magnifyFreqOverride?.scope === activeScope ? magnifyFreqOverride.hz : undefined;
      const effFreqHz =
        explicitHz ??
        clickedSpectrumHz ??
        (effectiveMachineType === "STRUCTURAL"
          ? targetMagnifyHz ?? (heroStats.usableMaxHz ? Math.min(20, heroStats.usableMaxHz * 0.5) : 20)
          : undefined);
      const tSpec =
        sensors.find(
          (s) => s.sensor_id === selectedSensorId && s.role === "TARGET" && s.dof_mode !== "REJECTED",
        ) || sensors.find((s) => s.role === "TARGET" && s.dof_mode !== "REJECTED") || sensors.find((s) => s.role === "TARGET");
      const aSpec = sensors.find((s) => s.role === "STATIC_ANCHOR");
      // Auto-pad small AutoMesh sensor ROIs (>=48x48 centered on sensor, clamped to frame) so tracker >=32px check passes
      const toPaddedRoi = (s?: VirtualSensorSpecV2) => {
        if (!s) return undefined;
        const [bx, by, bw, bh] = s.bbox_xywh;
        const minDim = 48;
        const pw = Math.min(nativeWidth, Math.max(minDim, Math.round(bw)));
        const ph = Math.min(nativeHeight, Math.max(minDim, Math.round(bh)));
        const cx = bx + bw * 0.5;
        const cy = by + bh * 0.5;
        const px = Math.max(0, Math.min(nativeWidth - pw, Math.round(cx - pw * 0.5)));
        const py = Math.max(0, Math.min(nativeHeight - ph, Math.round(cy - ph * 0.5)));
        return { x: px, y: py, width: pw, height: ph };
      };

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
              target_roi: toPaddedRoi(tSpec),
              anchor_roi: toPaddedRoi(aSpec),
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
    const metadataReady = presets.length > 0 || Boolean(uploadId) || Boolean(activeRun);
    const exceeds1x = metadataReady && hasRpm && rpmVal > max1xRpm;
    const exceeds2x = metadataReady && hasRpm && !exceeds1x && rpmVal > max2xRpm;
    return {
      effFps,
      fMaxPreflight,
      max1xRpm,
      max2xRpm,
      exceeds1x,
      exceeds2x,
      warn: exceeds1x || exceeds2x,
    };
  }, [fpsOverride, uploadId, uploadedFpsState, previewFps, exposureUs, nominalRpm, presets.length, activeRun]);

  return (
    <div
      data-testid="inspect-workspace"
      className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden"
    >
      {/* LEFT STAGE (~57%): Visually distinct recessed workbench stage separated by clean 1px seam */}
      <section className="lg:w-[57%] flex flex-col min-h-0 min-w-0 border-r border-[var(--border-hairline)] overflow-hidden">
        {/* Workbench Stage Toolbar (distinct surface vs Right Inspector header) */}
        <div
          ref={settingsWrapRef}
          className="h-[46px] border-b border-[var(--border-hairline)] bg-[var(--bg-canvas)] [html[data-theme=light]_&]:bg-[var(--bg-elevated)] px-3 flex items-center justify-between gap-2 shrink-0 relative z-20"
        >
          {/* Left Group: Source Selection (Preset · Upload · Settings) */}
          <div className="flex items-center gap-1.5 min-w-0 flex-1">
            <select
              data-testid="select-inspect-preset"
              value={uploadId ? "__upload__" : selectedPresetId}
              onChange={(e) => {
                if (e.target.value !== "__upload__") {
                  onSelectPresetId(e.target.value);
                }
              }}
              className="h-8 font-sans text-[12.5px] font-medium pl-2.5 pr-7 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] hover:border-[var(--border-strong)] text-[var(--text-primary)] min-w-[140px] 2xl:min-w-[215px] w-auto max-w-[195px] 2xl:max-w-[255px] truncate cursor-pointer transition-colors"
            >
              {realPresets.length === 0 && syntheticPresets.length === 0 && !uploadId && (
                <option value={selectedPresetId}>
                  Steel Rotor · 1,000 RPM (Connecting...)
                </option>
              )}
              {realPresets.length > 0 && (
                <optgroup label="Real Hardware Benchmarks">
                  {realPresets.map((p) => (
                    <option key={p.preset_id} value={p.preset_id} disabled={!p.exists} title={p.label}>
                      {formatCompactPresetLabel(p.label)} {!p.exists ? "(Missing)" : ""}
                    </option>
                  ))}
                </optgroup>
              )}
              {syntheticPresets.length > 0 && (
                <optgroup label="Synthetic Validation Fixtures (CI)">
                  {syntheticPresets.map((p) => (
                    <option key={p.preset_id} value={p.preset_id} disabled={!p.exists} title={p.label}>
                      {formatCompactPresetLabel(p.label)} {!p.exists ? "(Missing)" : ""}
                    </option>
                  ))}
                </optgroup>
              )}
              {uploadId && (
                <option value="__upload__">
                  {uploadedFileName ? `Uploaded: ${uploadedFileName}` : `Uploaded clip (${uploadId})`}
                </option>
              )}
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
              title="Upload a custom video clip"
              aria-label="Upload a custom video clip"
              className="h-8 shrink-0 flex items-center gap-1.5 px-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] text-[12px] font-medium whitespace-nowrap cursor-pointer transition-colors"
            >
              <Upload className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden 2xl:inline">Upload</span>
            </button>

            <button
              type="button"
              data-testid="btn-inspect-settings"
              aria-expanded={settingsOpen}
              aria-label="Acquisition and Sensor Settings"
              onClick={() => setSettingsOpen((o) => !o)}
              title={`Acquisition Settings · ${Math.round(cameraPreflight.effFps)} FPS · ${shutterMode} · N=${welchN}`}
              className={`h-8 shrink-0 flex items-center gap-1 px-2 rounded-md border text-[12px] font-medium whitespace-nowrap cursor-pointer transition-colors ${
                settingsOpen
                  ? "border-[var(--accent-telemetry)]/55 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5 shrink-0" />
              <span className="hidden min-[1380px]:inline">Settings</span>
              <ChevronDown
                className={`w-3 h-3 opacity-75 shrink-0 transition-transform duration-150 ${
                  settingsOpen ? "rotate-180" : ""
                }`}
              />
            </button>
          </div>

          <span
            aria-hidden="true"
            className="hidden sm:block h-4 w-px bg-[var(--border-hairline)] shrink-0"
          />

          {/* Right Group: Clean Quiet Utility Buttons (AutoMesh | Calibrate | Baseline) + Primary Cobalt CTA */}
          <div className="flex items-center gap-1.5 shrink-0">
            <div className="inline-flex items-center gap-0.5">
              <button
                type="button"
                data-testid="btn-inspect-automesh"
                onClick={onAutoMesh}
                disabled={isAutoMeshing || isRunning}
                title="Propose adaptive 21/31/45 virtual sensor mesh via structure tensor & CRLB"
                className="h-8 flex items-center gap-1 px-1.5 xl:px-2 rounded-md text-[12px] font-medium whitespace-nowrap cursor-pointer text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-50 transition-colors"
              >
                <LayoutGrid className="w-3.5 h-3.5 shrink-0" />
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
                className={`h-8 flex items-center gap-1 px-1.5 xl:px-2 rounded-md text-[12px] font-medium whitespace-nowrap cursor-pointer hover:bg-[var(--bg-subtle-hover)] transition-colors ${
                  calibrationLabel
                    ? "text-emerald-400 font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Ruler className="w-3.5 h-3.5 shrink-0" />
                <span>Calibrate</span>
                {calibrationLabel && (
                  <span
                    aria-hidden="true"
                    className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0"
                  />
                )}
              </button>

              <button
                type="button"
                data-testid="btn-inspect-baseline"
                onClick={onSaveBaseline}
                disabled={!canSaveBaseline}
                title="Register current measured ODS mesh as healthy baseline"
                className="h-8 flex items-center gap-1 px-1.5 xl:px-2 rounded-md text-[12px] font-medium whitespace-nowrap cursor-pointer text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
              >
                <BookmarkCheck className="w-3.5 h-3.5 shrink-0" />
                <span>Baseline</span>
              </button>
            </div>

            <button
              type="button"
              data-testid="btn-run-mesh-analysis"
              onClick={handleRunMesh}
              disabled={isRunning}
              className="btn-primary-cta h-8 flex items-center gap-1.5 px-3 rounded-md font-semibold text-[12.5px] cursor-pointer disabled:opacity-50 whitespace-nowrap"
            >
              {isRunning ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              <span>{isRunning ? "Running..." : "Run Analysis"}</span>
            </button>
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
                    <option value="GLOBAL">Global Shutter</option>
                    <option value="ROLLING">Rolling Shutter</option>
                    <option value="UNKNOWN">Unknown</option>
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
                    placeholder="e.g. 500"
                    title="Shutter exposure in microseconds (500 µs = 1/2000 s)"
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

        {/* Primary Optical Viewfinder Stage (Unobstructed Hero + Footer/Transport) */}
        <div className="flex-1 min-h-[220px] min-w-0 flex flex-col overflow-hidden bg-[var(--bg-surface-solid)]">
          <div className="flex-1 min-h-0 min-w-0">
            <VibeFieldCanvas
            previewImageBase64={previewImageBase64}
            videoStreamUrl={
              precomputedVideoUrl ||
              getVideoStreamUrl({
                presetId: uploadId ? null : selectedPresetId,
                uploadId,
              })
            }
            playbackTrajectories={bundleData}
            analysisFps={Number(summary?.fps_used || fpsOverride || previewFps || 30)}
            frameCount={Number(summary?.frames_analysed || 0) || previewFrameCount || null}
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
            externalHoverSensorId={hoveredSensorId}
            overlayMode={overlayMode}
            onOverlayModeChange={(nextMode) => {
              onOverlayModeChange(nextMode);
              if (nextMode === "phase" && activeRunId) {
                setPlayOverride({ runId: activeRunId, playing: true });
              }
            }}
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
            onMoveSensor={handleMoveSensor}
            placeMode={placeMode}
          />
          </div>
        </div>

        {/* Bottom Dock Tabs: Spectrum | Channels | Magnifier | ?  +  ODS Locked Badge */}
        <div className="border-t border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] h-[208px] shrink-0 flex flex-col overflow-hidden">
          <div className="h-9 px-3 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 shrink-0 overflow-hidden">
            <div className="flex items-center gap-1.5 shrink-0 whitespace-nowrap">
              <div
                role="tablist"
                aria-label="Bottom Analysis Dock"
                className="inline-flex items-center p-0.5 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] gap-0.5"
              >
                {(
                  [
                    ["spectrum", "Spectrum"],
                    ["channels", `Channels (${sensors.length || sensorSummaries.length})`],
                    ["magnifier", "Magnifier"],
                  ] as const
                ).map(([tid, label]) => (
                  <button
                    key={tid}
                    type="button"
                    role="tab"
                    aria-selected={dockTab === tid}
                    data-testid={`dock-tab-${tid}`}
                    onClick={() => setDockTab(tid)}
                    className={`px-2.5 py-0.5 rounded-md text-[12px] whitespace-nowrap shrink-0 cursor-pointer transition-all duration-150 ${
                      dockTab === tid
                        ? "bg-[var(--bg-surface-solid)] text-[var(--text-primary)] font-semibold shadow-xs"
                        : "text-[var(--text-muted)] hover:text-[var(--text-primary)] font-medium"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <InfoTip
                title="Spectrum, Channels & Magnifier"
                body="Spectrum maps vibration frequencies (in Playback, cyan shows live window FFT over faint Welch average; click any spike to inspect Mode ODS). Channels lists per-sensor amplitudes; Magnifier visually amplifies a single frequency band."
              />
              <div className="inline-flex items-center gap-1 ml-1">
                <button
                  type="button"
                  data-testid="btn-add-target-sensor"
                  onClick={() => {
                    if (autoMeshProposal) onDiscardAutoMesh();
                    onOverlayModeChange("playback");
                    setPlaceMode(placeMode === "TARGET" ? null : "TARGET");
                  }}
                  title="Click video to add a new vibration target sensor (drag existing boxes to reposition)"
                  className={`h-6 inline-flex items-center gap-0.5 px-1.5 rounded text-[11px] font-sans font-medium border cursor-pointer transition-colors ${
                    placeMode === "TARGET"
                      ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <Plus className="w-3 h-3" />
                  <span>Target</span>
                </button>
                <button
                  type="button"
                  data-testid="btn-add-anchor-sensor"
                  onClick={() => {
                    if (autoMeshProposal) onDiscardAutoMesh();
                    onOverlayModeChange("playback");
                    setPlaceMode(placeMode === "STATIC_ANCHOR" ? null : "STATIC_ANCHOR");
                  }}
                  title="Click video to place a stationary camera-shake reference anchor"
                  className={`h-6 inline-flex items-center gap-0.5 px-1.5 rounded text-[11px] font-sans font-medium border cursor-pointer transition-colors ${
                    placeMode === "STATIC_ANCHOR"
                      ? "bg-[var(--accent-degraded-dim)] border-[var(--accent-degraded)] text-[var(--accent-degraded)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <Plus className="w-3 h-3" />
                  <span>Anchor</span>
                </button>
              </div>
            </div>

            <div className="flex items-center gap-2.5 min-w-0">
              <div
                data-testid="camera-preflight-pill"
                title={
                  effectiveMachineType === "STRUCTURAL"
                    ? `Structural Band ≤ ${cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Free Natural Modes`
                    : `Usable Band ≤ ${cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Max 1X: ${cameraPreflight.max1xRpm.toLocaleString("en-US")} RPM · Max 2X: ${cameraPreflight.max2xRpm.toLocaleString("en-US")} RPM`
                }
                className={`hidden md:flex items-center gap-1.5 text-[11px] font-mono tabular-nums min-w-0 truncate ${
                  cameraPreflight.warn && effectiveMachineType === "ROTATING"
                    ? "text-[var(--accent-degraded)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                <span className="truncate">
                  {effectiveMachineType === "STRUCTURAL" ? (
                    `Band ≤ ${cameraPreflight.fMaxPreflight.toFixed(0)} Hz`
                  ) : (
                    <>
                      <span className="hidden 2xl:inline">
                        Band ≤ {cameraPreflight.fMaxPreflight.toFixed(1)} Hz · Max 1X:{" "}
                        {cameraPreflight.max1xRpm.toLocaleString("en-US")} RPM
                      </span>
                      <span className="2xl:hidden">
                        Band ≤ {cameraPreflight.fMaxPreflight.toFixed(0)} Hz · ≤{" "}
                        {cameraPreflight.max1xRpm.toLocaleString("en-US")} RPM
                      </span>
                    </>
                  )}
                </span>
                {cameraPreflight.warn && effectiveMachineType === "ROTATING" && (
                  <span
                    data-testid="camera-preflight-warning"
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 text-[var(--accent-degraded)] font-sans text-[10.5px] font-semibold shrink-0"
                  >
                    <AlertTriangle className="w-3 h-3 shrink-0" />
                    {cameraPreflight.exceeds1x
                      ? "RPM exceeds 1X ceiling"
                      : "RPM exceeds 2X ceiling"}
                  </span>
                )}
              </div>

              {lockedOdsFreqHz != null && (
                <span
                  data-testid="badge-ods-locked-freq"
                  className="text-[11.5px] font-mono font-semibold text-[var(--accent-telemetry)] whitespace-nowrap tabular-nums shrink-0"
                >
                  ODS Locked: {lockedOdsFreqHz.toFixed(2)} Hz
                </span>
              )}
            </div>
          </div>

          <div className="flex-1 min-h-0 p-1.5 overflow-hidden">
            {dockTab === "spectrum" && (
              <div className="h-full min-h-0 flex flex-col overflow-hidden">
                {activeRun && spectrumSeries.length === 0 && bundleError ? (
                  <div
                    data-testid="spectrum-load-error"
                    className="h-full flex flex-col items-center justify-center gap-2 text-xs text-[var(--text-secondary)]"
                  >
                    <span>{bundleError}</span>
                    <button
                      type="button"
                      onClick={() => setBundleRetrySeq((n) => n + 1)}
                      className="px-2.5 py-1 rounded border border-[var(--accent-telemetry)]/50 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-medium cursor-pointer hover:opacity-90"
                    >
                      Retry
                    </button>
                  </div>
                ) : (
                  <div className="flex-1 min-w-0 h-full min-h-0">
                    <SpectrumCanvas
                      series={spectrumSeries}
                      liveSliceSeries={liveSliceSeries}
                      activeFreqHz={activeOds?.frequency_hz ?? null}
                      highlightFreqHz={hoveredHarmonicFreqHz}
                      canonicalPeaksHz={
                        effectiveMachineType === "STRUCTURAL"
                          ? diagnosticsV2?.layer1_physics?.structural_modes?.map((m) => m.freq_hz) ?? null
                          : null
                      }
                      usableMaxHz={fMaxHz}
                      nyquistHz={nyquistHz}
                      nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
                      unitsLabel={isCalibrated ? "mm²/Hz" : "px²/Hz"}
                      theme={theme}
                      onSelectFreqHz={handleFrequencyClick}
                    />
                  </div>
                )}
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
                    className="w-full text-left border-collapse font-mono text-[11px]"
                  >
                    <thead>
                      <tr className="text-[10px] uppercase tracking-wide text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                        <th className="py-1 px-1">Sensor</th>
                        <th className="py-1 px-1">Role</th>
                        <th className="py-1 px-1">DOF</th>
                        <th className="py-1 px-1">Valid</th>
                        <th className="py-1 px-1">Freq</th>
                        <th className="py-1 px-1">RMS Amp</th>
                        <th className="py-1 px-1 text-right whitespace-nowrap">95% CI</th>
                        <th className="py-1 px-1 w-6" aria-label="Remove sensor" />
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-hairline)]">
                      {(() => {
                        const activeSensorIds = new Set(sensors.map((s) => s.sensor_id));
                        const visibleSummaries = sensorSummaries.filter((e) =>
                          activeSensorIds.has(e.spec.sensor_id),
                        );
                        const summaryIds = new Set(visibleSummaries.map((e) => e.spec.sensor_id));
                        const pendingSensors = sensors.filter((s) => !summaryIds.has(s.sensor_id));
                        return (
                          <>
                            {visibleSummaries.map((entry) => {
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
                            const isContaminatedAnchor =
                              spec.role === "STATIC_ANCHOR" &&
                              Boolean(
                                entry.contaminated_anchor ||
                                  (validity?.validity_state === "REJECTED" &&
                                    validity?.reasons?.includes("CONTAMINATED_ANCHOR")),
                              );
                            const rawU95Px = budget
                              ? Math.hypot(
                                  budget.u_tracking_px,
                                  budget.u_ego_residual_px,
                                  budget.u_parallax_px,
                                ) * budget.k_factor
                              : null;
                            const u95Txt = budget
                              ? isCalibrated && budget.u_expanded_95_disp_mm != null
                                ? `±${budget.u_expanded_95_disp_mm.toFixed(4)} mm`
                                : isCalibrated && effMmPerPx != null && rawU95Px != null
                                  ? `±${(rawU95Px * effMmPerPx).toFixed(4)} mm`
                                  : `±${(rawU95Px ?? 0).toFixed(4)} px`
                              : "--";

                            return (
                              <tr
                                key={spec.sensor_id}
                                data-testid={`mesh-channel-row-${spec.sensor_id}`}
                                onClick={() => setSelectedSensorId(spec.sensor_id)}
                                onMouseEnter={() => setHoveredSensorId(spec.sensor_id)}
                                onMouseLeave={() => setHoveredSensorId(null)}
                                className={`cursor-pointer transition-colors ${
                                  isContaminatedAnchor
                                    ? "bg-[var(--accent-fault-dim)] border-l-2 border-l-[var(--accent-fault)] hover:bg-[var(--accent-fault-dim)]"
                                    : isSelected
                                      ? "bg-[var(--accent-telemetry-dim)]"
                                      : "hover:bg-[var(--bg-subtle-hover)]"
                                }`}
                              >
                                <td className="py-0.5 px-1 xl:px-1.5 font-semibold whitespace-nowrap">
                                  {shortSensorCode(spec.sensor_id)}
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap">
                                  <span
                                    className={
                                      isContaminatedAnchor
                                        ? "text-[var(--accent-fault)] font-semibold"
                                        : spec.role === "TARGET"
                                          ? "text-[var(--accent-telemetry)]"
                                          : "text-[var(--accent-degraded)]"
                                    }
                                  >
                                    {isContaminatedAnchor
                                      ? "Vibrating Anchor"
                                      : spec.role === "TARGET"
                                        ? "Target"
                                        : "Anchor"}
                                  </span>
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap font-sans text-[11.5px]">
                                  <span className="inline-flex items-center gap-1">
                                    {rejected ? (
                                      <XCircle className="w-3 h-3 text-slate-400" />
                                    ) : spec.dof_mode === "1D_DIRECTIONAL" ? (
                                      <AlertTriangle className="w-3 h-3 text-amber-400" />
                                    ) : (
                                      <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                                    )}
                                    <span>{humanizeDofMode(spec.dof_mode)}</span>
                                  </span>
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap tabular-nums">
                                  {(entry.valid_frame_fraction * 100).toFixed(0)}%
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap tabular-nums">
                                  {primaryAxis?.dominant_frequency_hz != null
                                    ? `${primaryAxis.dominant_frequency_hz.toFixed(1)} Hz`
                                    : "--"}
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap tabular-nums">
                                  {primaryAxis
                                    ? isCalibrated
                                      ? primaryAxis.rms_displacement_mm != null
                                        ? `${primaryAxis.rms_displacement_mm.toFixed(4)} mm`
                                        : effMmPerPx != null
                                          ? `${(primaryAxis.rms_displacement_px * effMmPerPx).toFixed(4)} mm`
                                          : `${primaryAxis.rms_displacement_px.toFixed(4)} px`
                                      : `${primaryAxis.rms_displacement_px.toFixed(4)} px`
                                    : "--"}
                                </td>
                                <td className="py-0.5 px-1 xl:px-1.5 whitespace-nowrap text-right tabular-nums text-[var(--text-secondary)]">
                                  {u95Txt}
                                </td>
                                <td className="py-0.5 px-0.5 text-right">
                                  <button
                                    type="button"
                                    data-testid={`btn-delete-sensor-${spec.sensor_id}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleDeleteSensor(spec.sensor_id);
                                    }}
                                    title={`Remove ${spec.sensor_id}`}
                                    className="p-0.5 rounded text-[var(--text-muted)] hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                                  >
                                    <X className="w-3 h-3" />
                                  </button>
                                </td>
                              </tr>
                            );
                          })}
                            {pendingSensors.map((spec) => (
                              <tr
                                key={spec.sensor_id}
                                data-testid={`mesh-channel-row-${spec.sensor_id}`}
                                onClick={() => setSelectedSensorId(spec.sensor_id)}
                                onMouseEnter={() => setHoveredSensorId(spec.sensor_id)}
                                onMouseLeave={() => setHoveredSensorId(null)}
                                className={`cursor-pointer transition-colors ${
                                  selectedSensorId === spec.sensor_id
                                    ? "bg-[var(--accent-telemetry-dim)]"
                                    : "hover:bg-[var(--bg-subtle-hover)]"
                                }`}
                              >
                                <td className="py-1 px-1.5 font-semibold">{shortSensorCode(spec.sensor_id)}</td>
                                <td className="py-1 px-1.5 font-sans">
                                  <span
                                    className={
                                      spec.role === "TARGET"
                                        ? "text-[var(--accent-telemetry)]"
                                        : "text-[var(--accent-degraded)]"
                                    }
                                  >
                                    {spec.role === "TARGET" ? "Target" : "Anchor"}
                                  </span>
                                </td>
                                <td className="py-1 px-1.5 font-sans text-[var(--text-muted)]">Pending</td>
                                <td className="py-1 px-1.5">--</td>
                                <td className="py-1 px-1.5">--</td>
                                <td className="py-1 px-1.5">--</td>
                                <td className="py-1 px-1.5 text-right">--</td>
                                <td className="py-1 px-0.5 text-right">
                                  <button
                                    type="button"
                                    data-testid={`btn-delete-sensor-${spec.sensor_id}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleDeleteSensor(spec.sensor_id);
                                    }}
                                    title={`Remove ${spec.sensor_id}`}
                                    className="p-0.5 rounded text-[var(--text-muted)] hover:text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                                  >
                                    <X className="w-3 h-3" />
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </>
                        );
                      })()}
                    </tbody>
                  </table>
                </div>

                {/* Inline Time Waveform Inset with right-edge bound pills so early playheads never overlap bounds */}
                {bundleData ? (
                  <div className="hidden md:flex flex-col w-[205px] min-[1440px]:w-[228px] shrink-0 border-l border-[var(--border-hairline)] pl-2 gap-1">
                    <div className="flex items-center justify-between gap-1.5">
                      <span className="font-sans text-[12px] font-medium text-[var(--text-secondary)] whitespace-nowrap">
                        {waveMode === "all"
                          ? "Waveform · All Targets"
                          : `Waveform · ${shortSensorCode(activeWaveInfo.sensorId)}`}
                      </span>
                      <div className="inline-flex items-center rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 shrink-0">
                        <button
                          type="button"
                          data-testid="btn-wave-selected"
                          onClick={() => setWaveMode("selected")}
                          className={`px-1.5 py-0.5 rounded text-[11px] font-sans cursor-pointer ${
                            waveMode === "selected"
                              ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          Selected
                        </button>
                        <button
                          type="button"
                          data-testid="btn-wave-all"
                          onClick={() => setWaveMode("all")}
                          className={`px-1.5 py-0.5 rounded text-[11px] font-sans cursor-pointer ${
                            waveMode === "all"
                              ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          All Channels
                        </button>
                      </div>
                    </div>
                    {waveMode === "all" && (
                      <div className="flex flex-wrap items-center gap-2 text-[10.5px] font-mono text-[var(--text-secondary)]">
                        {sensorSummaries
                          .filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED")
                          .slice(0, 6)
                          .map((s, idx) => (
                            <span key={s.spec.sensor_id} className="inline-flex items-center gap-1">
                              <span
                                className="w-1.5 h-1.5 rounded-full"
                                style={{
                                  backgroundColor:
                                    OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
                                }}
                              />
                              {shortSensorCode(s.spec.sensor_id)}
                            </span>
                          ))}
                      </div>
                    )}
                    <canvas
                      ref={waveformCanvasRef}
                      data-testid="channels-waveform-canvas"
                      onClick={(e) => {
                        const rect = e.currentTarget.getBoundingClientRect();
                        if (rect.width <= 0) return;
                        const fraction = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
                        setSeekRequest((prev) => ({ seq: (prev?.seq ?? 0) + 1, fraction }));
                      }}
                      className="w-full flex-1 min-h-[76px] rounded border border-[var(--border-hairline)] cursor-pointer"
                    />
                  </div>
                ) : activeRun && bundleError ? (
                  <div className="hidden md:flex flex-col items-center justify-center w-[240px] shrink-0 border-l border-[var(--border-hairline)] pl-2.5 gap-1.5 text-center text-xs text-[var(--text-secondary)]">
                    <span>{bundleError}</span>
                    <button
                      type="button"
                      onClick={() => setBundleRetrySeq((n) => n + 1)}
                      className="px-2 py-0.5 rounded border border-[var(--accent-telemetry)]/50 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-medium cursor-pointer"
                    >
                      Retry Waveform
                    </button>
                  </div>
                ) : null}
              </div>
            )}

            {dockTab === "magnifier" && (
              <div className="h-full grid grid-cols-1 md:grid-cols-2 gap-4 items-center overflow-hidden">
                <div className="flex flex-col gap-2 min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[13px] font-semibold text-[var(--text-primary)]">
                      Phase-Filtered Motion Magnifier
                    </span>
                    <InfoTip
                      title="Motion Magnifier"
                      body="Visually amplifies subtle motion inside a narrow frequency band so small structural flexing becomes visible to the eye. Never alters measured numbers."
                    />
                  </div>
                  <p className="text-[12.5px] text-[var(--text-secondary)] leading-snug">
                    Amplifies invisible micro-motion at a single frequency for visual inspection only — never alters measured metrics.
                  </p>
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
                          className={`px-2 py-1 rounded-md font-mono text-xs tabular-nums border cursor-pointer ${
                            targetMagnifyHz != null && Math.abs(targetMagnifyHz - m.freq_hz) < 1.5
                              ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                              : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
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
                        className="btn-primary-cta px-3 py-1 rounded-md font-semibold text-xs cursor-pointer flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
                      >
                        {magnifyBusy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Activity className="w-3.5 h-3.5" />
                        )}
                        Render {(targetMagnifyHz ?? 20).toFixed(1)} Hz
                      </button>
                    </div>
                  ) : (
                    <div className="flex flex-wrap items-center gap-1.5">
                      {([1, 2, 3, 4] as const).map((ord) => (
                        <button
                          key={ord}
                          type="button"
                          onClick={() => {
                            setMagnifyOrder(ord);
                            setMagnifyFreqOverride(null);
                          }}
                          className={`px-2.5 py-1 rounded-md font-mono text-xs tabular-nums border cursor-pointer ${
                            magnifyOrder === ord && magnifyFreqOverride?.scope !== activeScope
                              ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                              : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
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
                        className="btn-primary-cta ml-1 px-3 py-1 rounded-md font-semibold text-xs cursor-pointer flex items-center gap-1.5 whitespace-nowrap disabled:opacity-50"
                      >
                        {magnifyBusy ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Activity className="w-3.5 h-3.5" />
                        )}
                        {magnifyFreqOverride?.scope === activeScope
                          ? `Render ${magnifyFreqOverride.hz.toFixed(1)} Hz`
                          : `Render Magnified (${magnifyOrder}X)`}
                      </button>
                    </div>
                  )}
                  {magnifyError && (
                    <span className="text-xs text-[var(--accent-fault)]">{magnifyError}</span>
                  )}
                </div>

                {/* Right Column: Original vs. Magnified Preview Card */}
                <div className="h-full min-h-0 surface-elevated rounded-lg border border-[var(--border-hairline)] flex flex-col overflow-hidden">
                  <div className="h-7 px-2.5 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2 shrink-0 text-xs">
                    <span className="font-sans font-medium text-[var(--text-secondary)] truncate">
                      {magnifyResult
                        ? `Original vs. Magnified (${magnifyResult.target_freq_hz.toFixed(1)} Hz)`
                        : "Original vs. Magnified Preview"}
                    </span>
                    {magnifyResult && (
                      <button
                        type="button"
                        data-testid="btn-expand-magnifier-stage"
                        onClick={() =>
                          setMagnifyState((prev) =>
                            prev ? { ...prev, expanded: !prev.expanded } : null,
                          )
                        }
                        className="px-2 py-0.5 rounded border border-[var(--accent-telemetry)]/40 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] text-[11px] font-medium cursor-pointer whitespace-nowrap hover:opacity-90"
                      >
                        {magnifyExpanded ? "Exit Stage" : "Expand in Stage"}
                      </button>
                    )}
                  </div>
                  <div className="flex-1 min-h-0 flex items-center justify-center p-1.5 bg-[var(--bg-viewfinder)]">
                    {magnifyResult ? (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img
                        src={magnifyResult.media_data_url}
                        alt={`Band-selective ${magnifyResult.target_freq_hz.toFixed(1)} Hz magnification preview`}
                        className="max-w-full max-h-full rounded object-contain"
                      />
                    ) : (
                      <span className="text-xs text-[var(--text-muted)] text-center px-3">
                        Click Render to preview side-by-side frequency magnification
                      </span>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* RIGHT INSPECTOR (~45%): Flush Native-Pro Docked Inspector Column */}
      <aside className="lg:w-[43%] flex flex-col min-h-0 min-w-0 bg-[var(--bg-surface-solid)] overflow-hidden">
        <div className="h-[46px] flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] px-3.5 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div
              role="tablist"
              aria-label="Inspector View Mode"
              className="segmented-track relative grid grid-cols-2 p-0.5 rounded-md"
            >
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-[5px] segmented-pill-active transition-transform duration-200 ease-out"
                style={{ transform: `translateX(${inspectorView === "operator" ? 100 : 0}%)` }}
              />
              <button
                type="button"
                role="tab"
                data-testid="btn-view-engineer"
                aria-selected={inspectorView === "engineer"}
                onClick={() => setInspectorView("engineer")}
                className={`relative z-10 px-3 py-1 rounded-[5px] text-[12px] cursor-pointer transition-colors whitespace-nowrap ${
                  inspectorView === "engineer"
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] font-medium"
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
                className={`relative z-10 px-3 py-1 rounded-[5px] text-[12px] cursor-pointer transition-colors whitespace-nowrap ${
                  inspectorView === "operator"
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] font-medium"
                }`}
              >
                Operator
              </button>
            </div>

            {referenceRun && (
              <span
                title={`Pre-repair reference: ${referenceRun.run_id}`}
                className="px-2 py-0.5 rounded-full border border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] text-[11px] font-mono text-[var(--accent-telemetry)] whitespace-nowrap"
              >
                Ref
              </span>
            )}
          </div>

          {trustSlot}
        </div>

        <div className="flex-1 min-h-0 flex flex-col overflow-y-auto divide-y divide-[var(--border-hairline)]">

        {inspectorView === "operator" ? (
          <div className="p-3.5 flex flex-col gap-2.5">
            <OperatorSummaryPanel
              activeRun={activeRun}
              validity={validity}
              diagnosticsV2={diagnosticsV2}
              activeOds={activeOds}
              hotspotSensorId={truePeakStats.sensorId}
              ampStr={truePeakStats.ampStr}
              u95Str={truePeakStats.u95Str}
              unit={truePeakStats.unit}
              freqNum={truePeakStats.freqNum}
              freqStr={truePeakStats.freqStr}
              nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
              isCalibrated={isCalibrated}
              sensors={sensors}
              sensorSummaries={sensorSummaries}
              spotlightSensorId={spotlightSensorId}
              onSpotlightSensor={(sid) => {
                setSpotlightSensorId(sid);
              }}
              onHoverSensor={setHoveredSensorId}
              meshRuns={meshRuns}
              referenceRun={referenceRun}
              onSelectReferenceRun={onSelectReferenceRun}
              repairComparison={repairComparison}
            />
          </div>
        ) : !activeRun ? (
          <div
            data-testid="inspect-standby-ready-card"
            className="flex flex-col divide-y divide-[var(--border-hairline)]"
          >
            {/* Instrument Standby Header Section */}
            <div className="px-4 py-3.5 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="w-2 h-2 rounded-full bg-[var(--accent-telemetry)] shrink-0" />
                  <h2 className="text-[14.5px] font-semibold text-[var(--text-primary)] leading-snug truncate">
                    Optical Vibration Inspection Ready
                  </h2>
                </div>
                {onStartGuidedDemo && (
                  <button
                    type="button"
                    data-testid="btn-preflight-guided-tour"
                    onClick={onStartGuidedDemo}
                    className="h-7 shrink-0 inline-flex items-center gap-1.5 px-2.5 rounded-md border border-[var(--accent-telemetry)]/40 bg-[var(--accent-telemetry-dim)] hover:bg-[var(--accent-telemetry)]/20 text-[var(--accent-telemetry)] font-medium text-[12px] cursor-pointer transition-colors"
                  >
                    <Compass className="w-3.5 h-3.5" />
                    <span>Guided Tour</span>
                  </button>
                )}
              </div>
              <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                Subpixel phase-correlation tracks micro-motion directly from video frames without physical accelerometers.
              </p>
            </div>

            {/* Structured Acquisition & Mesh Pre-Flight Ledger */}
            <div>
              <div className="px-4 py-2 bg-[var(--bg-subtle)]/50 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2">
                <span className="inspector-section-label">
                  Pre-Flight Configuration
                </span>
                <span className="font-mono text-[11.5px] text-[var(--text-muted)] tabular-nums">
                  {Math.round(cameraPreflight.effFps)} FPS · N={welchN}
                </span>
              </div>

              <div className="divide-y divide-[var(--border-hairline)] text-[12.5px]">
                <div className="px-4 py-2.5 flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <span className="mt-1 w-2.5 h-2.5 rounded-[3px] border border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] shrink-0" />
                    <div className="min-w-0">
                      <div className="font-medium text-[var(--text-primary)]">Target Sensors</div>
                      <div className="text-[12px] text-[var(--text-secondary)] leading-snug">
                        Optical reticles measure subpixel deflection and mode shape (ODS).
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-[12px] font-medium text-[var(--text-primary)] whitespace-nowrap tabular-nums shrink-0">
                    {pluralize(sensors.filter((s) => s.role === "TARGET").length, "sensor")}
                  </span>
                </div>

                <div className="px-4 py-2.5 flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <span className="mt-1 w-2.5 h-2.5 rounded-[3px] border border-amber-400 bg-amber-400/20 shrink-0" />
                    <div className="min-w-0">
                      <div className="font-medium text-[var(--text-primary)]">Reference Anchors</div>
                      <div className="text-[12px] text-[var(--text-secondary)] leading-snug">
                        Amber brackets cancel camera shake and gate out vibrating mounts.
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-[12px] font-medium text-[var(--text-primary)] whitespace-nowrap tabular-nums shrink-0">
                    {pluralize(sensors.filter((s) => s.role === "STATIC_ANCHOR").length, "anchor")}
                  </span>
                </div>

                <div className="px-4 py-2.5 flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <span className="mt-1 w-2.5 h-2.5 rounded-full bg-[var(--accent-valid)] shrink-0" />
                    <div className="min-w-0">
                      <div className="font-medium text-[var(--text-primary)]">Alias-Free Band</div>
                      <div className="text-[12px] text-[var(--text-secondary)] leading-snug truncate">
                        {selectedPresetMeta?.label || (uploadId ? "Uploaded Video" : selectedPresetId)}
                      </div>
                    </div>
                  </div>
                  <span className="font-mono text-[12px] font-medium text-[var(--accent-valid)] whitespace-nowrap tabular-nums shrink-0">
                    ≤ {cameraPreflight.fMaxPreflight.toFixed(1)} Hz
                  </span>
                </div>

                <div className="px-4 py-2.5 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Ruler className="w-3.5 h-3.5 text-[var(--text-muted)] shrink-0" />
                    <span className="font-medium text-[var(--text-primary)]">Spatial Scale</span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[12px] text-[var(--text-secondary)] whitespace-nowrap">
                      {isCalibrated ? calibrationLabel || "Planar (mm)" : "Uncalibrated (px)"}
                    </span>
                    {!isCalibrated && (
                      <button
                        type="button"
                        onClick={onOpenCalibrate}
                        className="text-[11.5px] font-medium text-[var(--accent-telemetry)] hover:underline cursor-pointer"
                      >
                        Calibrate
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>

            {/* Curated Hardware & Fault Benchmarks */}
            <div>
              <div className="px-4 py-2 bg-[var(--bg-subtle)]/50 border-b border-[var(--border-hairline)] flex items-center justify-between gap-2">
                <span className="inspector-section-label">Curated Benchmarks</span>
                <span className="font-mono text-[11px] text-[var(--text-muted)]">
                  Click to stage
                </span>
              </div>
              <div className="divide-y divide-[var(--border-hairline)]">
                {[
                  {
                    id: "rotor_1000rpm_unb1",
                    title: "Steel Rotor · 1,000 RPM",
                    meta: "500 FPS · 1X Unbalance & 1D Shaft Mode",
                  },
                  {
                    id: "ladisk_plate_2d",
                    title: "2D Structural Plate · 1,000 FPS",
                    meta: "Calibrated mm · Bounded 2D Modal Shape",
                  },
                  {
                    id: "portable_changed",
                    title: "Portable Rig · Misalignment",
                    meta: "60 FPS · Baseline-Relative AI Diagnosis",
                  },
                ]
                  .filter((b) => presets.some((p) => p.preset_id === b.id && p.exists))
                  .map((b) => {
                    const isSelected = !uploadId && selectedPresetId === b.id;
                    return (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => onSelectPresetId(b.id)}
                        className={`w-full text-left px-4 py-2.5 flex items-center justify-between gap-2.5 cursor-pointer transition-colors ${
                          isSelected
                            ? "bg-[var(--accent-telemetry-dim)]/50"
                            : "hover:bg-[var(--bg-subtle-hover)]"
                        }`}
                      >
                        <div className="min-w-0">
                          <div
                            className={`text-[12.5px] font-medium truncate ${
                              isSelected
                                ? "text-[var(--accent-telemetry)]"
                                : "text-[var(--text-primary)]"
                            }`}
                          >
                            {b.title}
                          </div>
                          <div className="text-[11.5px] text-[var(--text-secondary)] truncate">
                            {b.meta}
                          </div>
                        </div>
                        <span
                          className={`text-[11px] font-mono shrink-0 ${
                            isSelected
                              ? "text-[var(--accent-telemetry)] font-semibold"
                              : "text-[var(--text-muted)]"
                          }`}
                        >
                          {isSelected ? "Active" : "Load"}
                        </span>
                      </button>
                    );
                  })}
              </div>
            </div>

            {/* Quiet Workflow Note */}
            <div className="px-4 py-3 text-[12px] text-[var(--text-muted)] leading-relaxed">
              Click <strong className="text-[var(--text-primary)] font-medium">Run Analysis</strong> above to compute ODS, Welch PSD, and two-layer diagnostics — or upload any <span className="font-mono text-[11.5px]">.mp4</span> / <span className="font-mono text-[11.5px]">.avi</span> clip.
            </div>
          </div>
        ) : (
          <>
            {/* 1+2. Commanding Flush Telemetry Header (Verdict + Hero Peak Readout) */}
            <div className="shrink-0">
              {diagnosticsV2 && (
                <EngineerVerdictCard
                  embedded
                  flush
                  diagnosticsV2={diagnosticsV2}
                  validityV2={validity}
                  ampStr={truePeakStats.ampStr}
                  unit={truePeakStats.unit}
                  freqStr={truePeakStats.freqStr}
                  freqNum={truePeakStats.freqNum}
                  nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
                  hotspotSensorId={truePeakStats.sensorId}
                />
              )}

              <div
                data-testid="hero-tabular-readout"
                className="px-4 py-3 flex flex-col gap-1"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inspector-section-label">
                    {heroStats.isExplicitFocus
                      ? "Selected Sensor Amplitude"
                      : heroStats.ampKind === "Narrowband"
                        ? `Peak @ ${heroStats.freqStr} · ODS`
                        : "Peak Vibration Amplitude · RMS"}
                  </span>
                  <div className="flex items-center gap-1.5">
                    {validity?.validity_state === "REJECTED" && (
                      <span
                        data-testid="hero-rejected-unreliable-tag"
                        className="px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] text-[11px] font-sans font-medium"
                      >
                        Withheld
                      </span>
                    )}
                    {validity?.validity_state !== "REJECTED" && heroStats.sensorId !== "--" && (
                      <button
                        type="button"
                        onClick={() => {
                          const next =
                            spotlightSensorId === heroStats.sensorId ? null : heroStats.sensorId;
                          setSpotlightSensorId(next);
                          if (next) setSelectedSensorId(next);
                        }}
                        onMouseEnter={() => setHoveredSensorId(heroStats.sensorId)}
                        onMouseLeave={() => setHoveredSensorId(null)}
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[11.5px] font-sans font-medium cursor-pointer transition-colors ${
                          spotlightSensorId === heroStats.sensorId
                            ? "border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                            : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        <Crosshair className="w-3 h-3 text-[var(--accent-telemetry)]" />
                        Locate {shortSensorCode(heroStats.sensorId)}
                      </button>
                    )}
                    {heroStats.isExplicitFocus && (
                      <button
                        type="button"
                        data-testid="btn-clear-selected-sensor"
                        onClick={() => setSelectedSensorId(null)}
                        className="px-2 py-0.5 rounded-md bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[11.5px] text-[var(--accent-telemetry)] hover:bg-[var(--bg-subtle-hover)] cursor-pointer"
                      >
                        Reset
                      </button>
                    )}
                  </div>
                </div>

                {validity?.validity_state === "REJECTED" ? (
                  <div className="mt-1 flex flex-col gap-1">
                    <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-1.5 flex items-center justify-between gap-2.5">
                      <div className="flex items-center gap-2 min-w-0">
                        <ShieldOff className="w-4 h-4 text-[var(--text-secondary)] shrink-0" />
                        <div className="flex flex-col min-w-0">
                          <span className="text-[13.5px] font-semibold text-[var(--text-primary)] leading-tight">
                            Measurement Withheld
                          </span>
                          <span className="text-[11.5px] text-[var(--text-secondary)]">
                            Failed physical validity gate — do not use for maintenance decisions
                          </span>
                        </div>
                      </div>
                      <span className="font-mono text-[14px] font-semibold text-[var(--text-muted)] shrink-0">
                        — —
                      </span>
                    </div>
                    <div className="text-[11px] font-mono tabular-nums text-[var(--text-muted)]">
                      Raw tracker reading (unverified): {heroStats.ampStr}
                      {heroStats.u95Str ? ` ${heroStats.u95Str}` : ""} {heroStats.unit} @ {heroStats.freqStr} ·{" "}
                      {humanizeSensorName(heroStats.sensorId)}
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1 font-mono tabular-nums pt-0.5">
                      <span className="text-[36px] leading-none font-bold tracking-tight text-[var(--text-primary)]">
                        {heroStats.ampStr}
                      </span>
                      <span className="text-[13.5px] font-normal text-[var(--text-secondary)]">
                        {heroStats.u95Str ? `${heroStats.u95Str} ` : ""}
                        {heroStats.unit}
                      </span>
                      {heroStats.relUncPct != null && heroStats.relUncPct >= 25 && (
                        <span
                          data-testid="hero-rel-uncertainty-note"
                          className="inline-flex items-center gap-1 font-sans text-[12px] text-[var(--text-muted)]"
                        >
                          <span>
                            Sub-pixel screening (±{Math.round(heroStats.relUncPct)}% rel. U95)
                          </span>
                          <InfoTip
                            title="Relative Sub-Pixel Uncertainty"
                            body={`At tiny ${heroStats.ampStr} ${heroStats.unit} micro-motion amplitudes, even a small optical noise floor (${heroStats.u95Str} ${heroStats.unit}) spans ±${Math.round(heroStats.relUncPct)}% relative uncertainty. Treat absolute amplitude as screening-grade and confirm physically before maintenance.`}
                          />
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-[12.5px] text-[var(--text-secondary)] pt-0.5">
                      <span className="font-mono tabular-nums font-medium text-[var(--text-primary)]">
                        {heroStats.freqStr}
                      </span>
                      {heroStats.ampKind === "Narrowband" && (
                        <>
                          <span className="text-[var(--text-muted)]">·</span>
                          <span className="text-[var(--accent-telemetry)] font-medium">
                            Narrowband ODS
                          </span>
                        </>
                      )}
                      <span className="text-[var(--text-muted)]">·</span>
                      <span>{humanizeSensorName(heroStats.sensorId)}</span>
                      {heroStats.ampKind === "Narrowband" && heroStats.broadbandRmsStr && (
                        <>
                          <span className="text-[var(--text-muted)]">·</span>
                          <span className="font-mono text-[12px] text-[var(--text-muted)] tabular-nums">
                            RMS {heroStats.broadbandRmsStr} {heroStats.unit}
                          </span>
                        </>
                      )}
                      {activeOds?.baseline_mac != null && (
                        <>
                          <span className="text-[var(--text-muted)]">·</span>
                          <span
                            className={`font-mono tabular-nums ${
                              activeOds.baseline_mac < 0.85
                                ? "text-[var(--accent-degraded)] font-semibold"
                                : "text-[var(--accent-valid)]"
                            }`}
                          >
                            MAC {activeOds.baseline_mac.toFixed(3)}
                          </span>
                        </>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>

            {referenceRun && repairComparison && (
              <div className="p-3.5">
                <RepairVerificationCard
                  compact
                  comparison={repairComparison}
                  onClearReference={
                    onSelectReferenceRun ? () => onSelectReferenceRun(null) : undefined
                  }
                />
              </div>
            )}

            {/* 3. Recessed Precision Harmonic / Modal Plot */}
            <div className="shrink-0">
              <HarmonicFingerprint
                flush
                machineType={diagnosticsV2?.machine_type ?? effectiveMachineType}
                structuralModes={diagnosticsV2?.layer1_physics?.structural_modes ?? null}
                evidence={diagnosticsV2?.layer2_ml?.physical_evidence}
                indicators={diagnosticsV2?.layer1_physics?.indicators ?? null}
                spectrum={spectrumSeries[0] ?? null}
                ods={activeOds}
                activeFreqHz={heroStats.freqNum}
                fMaxHz={fMaxHz}
                nominalRpm={effectiveMachineType === "ROTATING" ? Number(nominalRpm) || null : null}
                isSpeedRampClip={!uploadId && selectedPresetId === "rotor_4s_unb1"}
                isRejected={validity?.validity_state === "REJECTED"}
                onOpenRunup={onJumpToRunup}
                onSelectFreqHz={(hz) => handleFrequencyClick(hz, true)}
                onHoverFreqHz={setHoveredHarmonicFreqHz}
                theme={theme}
              />
            </div>

            {/* 4. Flush Two-Layer Evidence & Methodology */}
            <div className="px-4 py-3 shrink-0 flex flex-col">
              {diagnosticsV2 ? (
                <StructuredDiagnosticLedger
                  diagnosticsV2={diagnosticsV2}
                  validityV2={validity}
                  isCalibrated={isCalibrated}
                  calibrationLabel={calibrationLabel}
                  baselineLabel={linkedSpatialBaseline?.spatial_baseline.baseline_id ?? activeSpatialBaselineId}
                  onSaveBaseline={onSaveBaseline}
                  canSaveBaseline={canSaveBaseline}
                  onRerunWithBaseline={handleRunMesh}
                  isRerunning={isRunning}
                  onLoadBaselinedDemo={
                    selectedPresetId !== "portable_changed" &&
                    presets.some((p) => p.preset_id === "portable_changed" && p.exists)
                      ? () => onSelectPresetId("portable_changed")
                      : undefined
                  }
                  onOpenCalibrate={onOpenCalibrate}
                  onOpenSettings={() => setSettingsOpen(true)}
                  preferredLayer={preferredDiagnosticLayer}
                  preferredLayerSeq={preferredDiagnosticLayerSeq}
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
        </div>
      </aside>
    </div>
  );
};
