"use client";

import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import type {
  Asset,
  AutoMeshProposalV3,
  CameraCalibrationV2,
  DisturbanceConfigV3,
  DisturbanceExperimentResultV3,
  DisturbanceSweepParamV3,
  MeasurementValidityV2,
  OdsQueryResponseV2,
  OperatingBoundaryCurveV3,
  Preset,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  TexturePreviewItemV2,
  TransientAnalyzeResponseV3,
  TransientOdsSliceResponseV3,
  VibeFieldResultV3,
  VirtualSensorSpecV2,
} from "@/lib/types";
import { api, downloadMeshAuditBundle } from "@/lib/api";
import type { ParsedMeshDisplacements } from "@/lib/meshBundle";
import {
  AppShell,
  TrustAnnunciatorPill,
  type GuidedDemoStep,
  type TrustAnnunciator,
  type WorkspaceTab,
} from "@/components/AppShell";
import { InspectWorkspace } from "@/components/InspectWorkspace";
import { RunupWorkspace } from "@/components/RunupWorkspace";
import { LiveWorkspace } from "@/components/LiveWorkspace";
import { DisturbanceWorkspace } from "@/components/DisturbanceWorkspace";
import { AssetsWorkspace } from "@/components/AssetsWorkspace";
import { CalibrationModal } from "@/components/CalibrationModal";
import type { ViewfinderOverlayMode } from "@/components/VibeFieldCanvas";

function formatUncertaintyShort(uncState: string | undefined): string {
  if (!uncState) return "";
  if (uncState === "MODEL_ESTIMATED_UNVALIDATED") return "U95 Model-Est.";
  if (uncState === "EMPIRICALLY_VALIDATED") return "U95 Lab-Cal.";
  if (uncState === "INSUFFICIENT_EVIDENCE") return "No U95";
  return uncState;
}

function buildTrustAnnunciatorFromValidity(v: MeasurementValidityV2): TrustAnnunciator {
  const st = v.validity_state;
  const uShort = formatUncertaintyShort(v.uncertainty_state);
  const calTag = v.calibration_state === "PIXEL_ONLY" ? "px" : uShort;
  const nReasons = v.reasons?.length ?? 0;
  let label = `${st}`;
  if (st === "REJECTED") {
    label = "REJECTED · Gate Locked";
  } else if (st === "DEGRADED") {
    label =
      nReasons > 0
        ? `DEGRADED · ${nReasons} Notice${nReasons > 1 ? "s" : ""}`
        : `DEGRADED · ${calTag}`;
  } else if (st === "VALID") {
    label =
      v.calibration_state === "PIXEL_ONLY"
        ? "Signal Valid · Uncalibrated"
        : "Signal Valid · Calibrated";
  }
  const fmaxTxt =
    v.frequency_envelope?.f_max_hz != null
      ? `fmax ${v.frequency_envelope.f_max_hz.toFixed(1)} Hz`
      : null;
  const calCoverage =
    v.calibration_state === "PIXEL_ONLY" ? "Uncalibrated (px)" : "Calibrated (mm)";
  const coverage = [calCoverage, uShort || null, fmaxTxt]
    .filter(Boolean)
    .join(" · ");
  return {
    state: st,
    label,
    detail: v.reasons.join(" · ") || coverage,
    reasons: v.reasons,
    coverage,
  };
}

function resolvePresetAssetSpec(presetId: string): {
  asset_id: string;
  name: string;
  nominal_rpm?: number;
  expected_fps: number;
} {
  if (presetId.startsWith("rotor_")) {
    const rpm = presetId.includes("2000")
      ? 2000
      : presetId.includes("3000")
        ? 3000
        : presetId.includes("4s")
          ? 2100
          : 1000;
    return {
      asset_id: "steel_rotor_rig",
      name: "Steel Rotor Test Rig",
      nominal_rpm: rpm,
      expected_fps: 500,
    };
  }
  if (presetId === "ladisk_plate_2d") {
    return {
      asset_id: "ladisk_plate_2d_fixture",
      name: "2D Aluminum Plate Fixture",
      expected_fps: 1000,
    };
  }
  return {
    asset_id: "portable_rotor_bench",
    name: "Portable Rotor Bench (510 RPM)",
    nominal_rpm: 510,
    expected_fps: 60,
  };
}

function buildPresetFallbackSensors(
  preset: Preset | null,
  assetId = "default_asset",
): VirtualSensorSpecV2[] | null {
  if (!preset) return null;
  if (preset.default_sensors && preset.default_sensors.length > 0) {
    return preset.default_sensors;
  }
  const t = preset.default_target_roi;
  const a = preset.default_anchor_roi;
  if (!t) return null;
  const out: VirtualSensorSpecV2[] = [
    {
      sensor_id: "T1",
      label: "Primary Target",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: [t.x, t.y, t.width, t.height],
      ref_center_px: [t.x + t.width / 2, t.y + t.height / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
  ];
  if (
    a &&
    !(a.x === t.x && a.y === t.y && a.width === t.width && a.height === t.height)
  ) {
    out.push({
      sensor_id: "A1",
      label: "Static Reference Anchor",
      role: "STATIC_ANCHOR",
      asset_id: assetId,
      bbox_xywh: [a.x, a.y, a.width, a.height],
      ref_center_px: [a.x + a.width / 2, a.y + a.height / 2],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    });
  }
  return out;
}

function buildDefaultSensorsForDims(
  w: number,
  h: number,
  assetId = "default_asset",
): VirtualSensorSpecV2[] {
  const box = Math.max(31, Math.min(45, Math.round(Math.min(w, h) * 0.08)));
  return [
    {
      sensor_id: "T1",
      label: "Primary Rotor Bearing",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: [Math.round(w * 0.45), Math.round(h * 0.32), box, box],
      ref_center_px: [Math.round(w * 0.45 + box / 2), Math.round(h * 0.32 + box / 2)],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    },
    {
      sensor_id: "T2",
      label: "Drive End Housing",
      role: "TARGET",
      asset_id: assetId,
      bbox_xywh: [Math.round(w * 0.62), Math.round(h * 0.34), box, box],
      ref_center_px: [Math.round(w * 0.62 + box / 2), Math.round(h * 0.34 + box / 2)],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "UNKNOWN_DEPTH",
    },
    {
      sensor_id: "A1",
      label: "Base Frame Anchor",
      role: "STATIC_ANCHOR",
      asset_id: assetId,
      bbox_xywh: [Math.round(w * 0.14), Math.round(h * 0.28), box, box],
      ref_center_px: [Math.round(w * 0.14 + box / 2), Math.round(h * 0.28 + box / 2)],
      tracker_algo: "AUTO",
      dof_mode: "2D_FULL",
      plane_relation: "COPLANAR_VERIFIED",
    },
  ];
}

function subscribeTheme(onStoreChange: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onStorage = (e: StorageEvent) => {
    if (e.key === null || e.key === "phasesight-theme") {
      onStoreChange();
    }
  };
  const onCustom = () => onStoreChange();
  window.addEventListener("storage", onStorage);
  window.addEventListener("phasesight-theme-change", onCustom);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener("phasesight-theme-change", onCustom);
  };
}

function getClientTheme(): "dark" | "light" {
  if (typeof window === "undefined") return "dark";
  return window.localStorage.getItem("phasesight-theme") === "light" ? "light" : "dark";
}

function getServerTheme(): "dark" | "light" {
  return "dark";
}

export default function PhaseSightWorkstationPage() {
  const theme = useSyncExternalStore(subscribeTheme, getClientTheme, getServerTheme);

  useEffect(() => {
    if (typeof document === "undefined") return;
    document.documentElement.dataset.theme = theme;
    document.documentElement.classList.toggle("dark", theme === "dark");
    document.documentElement.classList.toggle("light", theme === "light");
    document.documentElement.style.colorScheme = theme;
  }, [theme]);

  const [tab, setTab] = useState<WorkspaceTab>("inspect");
  const [assets, setAssets] = useState<Asset[]>([]);
  const [activeAsset, setActiveAsset] = useState<Asset | null>(null);
  const [assetsFilterAsset, setAssetsFilterAsset] = useState<Asset | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("rotor_1000rpm_unb1");
  const [uploadId, setUploadId] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);

  const bootStartedRef = useRef<boolean>(false);
  const bootInFlightRef = useRef<boolean>(false);
  const runBootSequenceRef = useRef<(() => Promise<void>) | null>(null);
  const userInteractedRef = useRef<boolean>(false);
  const scaleSensorsNextPreviewRef = useRef<boolean>(false);
  const uploadAutoMeshSeqRef = useRef<number>(0);

  const [previewImg, setPreviewImg] = useState<string | null>(null);
  const [previewNonce, setPreviewNonce] = useState<number>(0);
  const [nativeDims, setNativeDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });
  const [previewFps, setPreviewFps] = useState<number>(500);
  const [previewFrameCount, setPreviewFrameCount] = useState<number | null>(null);
  const [fpsOverride, setFpsOverride] = useState<string>("500");

  const [sensors, setSensors] = useState<VirtualSensorSpecV2[]>(() =>
    buildDefaultSensorsForDims(640, 480),
  );
  const [textureScores, setTextureScores] = useState<Record<string, TexturePreviewItemV2>>({});
  const [autoMeshProposal, setAutoMeshProposal] = useState<AutoMeshProposalV3 | null>(null);
  const [autoMeshing, setAutoMeshing] = useState<boolean>(false);

  const [activeCalibration, setActiveCalibration] = useState<CameraCalibrationV2 | null>(null);
  const [calibrationScope, setCalibrationScope] = useState<string | null>(null);
  const [calibrationSeq, setCalibrationSeq] = useState<number>(0);
  const [isCalModalOpen, setIsCalModalOpen] = useState<boolean>(false);

  const [meshRuns, setMeshRuns] = useState<StoredMeshRunV2[]>([]);
  const [spatialBaselines, setSpatialBaselines] = useState<StoredSpatialBaselineV2[]>([]);
  const [activeRun, setActiveRun] = useState<StoredMeshRunV2 | null>(null);
  const [referenceRun, setReferenceRun] = useState<StoredMeshRunV2 | null>(null);
  const [activeVibeField, setActiveVibeField] = useState<VibeFieldResultV3 | null>(null);
  const [activeOdsQuery, setActiveOdsQuery] = useState<OdsQueryResponseV2 | null>(null);
  const [overlayMode, setOverlayMode] = useState<ViewfinderOverlayMode>("playback");
  const [usingPrecomputedDemo, setUsingPrecomputedDemo] = useState<boolean>(false);
  const usingPrecomputedDemoRef = useRef<boolean>(false);
  const [precomputedBundle, setPrecomputedBundle] = useState<{
    runId: string;
    data: ParsedMeshDisplacements;
  } | null>(null);
  const [precomputedVideoUrl, setPrecomputedVideoUrl] = useState<string | null>(null);

  // Run-up & Disturbance Workspace state persisted across tabs
  const [transientResult, setTransientResult] = useState<TransientAnalyzeResponseV3 | null>(
    null,
  );
  const [transientSlice, setTransientSlice] = useState<TransientOdsSliceResponseV3 | null>(null);
  const [disturbanceResult, setDisturbanceResult] =
    useState<DisturbanceExperimentResultV3 | null>(null);
  const [disturbanceCurve, setDisturbanceCurve] = useState<OperatingBoundaryCurveV3 | null>(null);
  const [disturbanceConfig, setDisturbanceConfig] = useState<DisturbanceConfigV3>({
    camera_shake_px: 0,
    camera_roll_deg: 0,
    blur_sigma_px: 0,
    lighting_flicker_amp: 0,
    frame_drop_rate: 0,
    rolling_shutter_row_us: null,
    seed: 42,
  });
  const [disturbanceSweepParam, setDisturbanceSweepParam] =
    useState<DisturbanceSweepParamV3>("camera_roll_deg");
  const [preferredDiagLayer, setPreferredDiagLayer] = useState<"layer1" | "layer2">("layer1");
  const [preferredDiagLayerSeq, setPreferredDiagLayerSeq] = useState<number>(0);

  // Guided Demo State
  const [guidedDemoActive, setGuidedDemoActive] = useState<boolean>(false);
  const [guidedDemoStep, setGuidedDemoStep] = useState<GuidedDemoStep>(1);
  const [guidedDemoBusy, setGuidedDemoBusy] = useState<boolean>(false);
  const demoSeqRef = useRef<number>(0);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => {
      setToastMsg((prev) => (prev === msg ? null : prev));
    }, 2400);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    if (typeof document !== "undefined") {
      document.documentElement.dataset.theme = next;
      document.documentElement.classList.toggle("dark", next === "dark");
      document.documentElement.classList.toggle("light", next === "light");
      document.documentElement.style.colorScheme = next;
      window.localStorage.setItem("phasesight-theme", next);
      window.dispatchEvent(new Event("phasesight-theme-change"));
    }
  };

  const ensuredAssetIdsRef = useRef<Set<string>>(new Set());

  const ensureAssetRegistered = useCallback(
    async (
      assetListSnapshot: Asset[],
      payload: {
        asset_id: string;
        name: string;
        nominal_rpm?: number;
        expected_fps?: number;
        default_target_roi: { x: number; y: number; width: number; height: number };
        default_anchor_roi: { x: number; y: number; width: number; height: number };
      },
    ): Promise<Asset | null> => {
      const existing = assetListSnapshot.find((a) => a.asset_id === payload.asset_id);
      if (existing) {
        ensuredAssetIdsRef.current.add(payload.asset_id);
        return existing;
      }
      if (ensuredAssetIdsRef.current.has(payload.asset_id)) {
        return null;
      }
      ensuredAssetIdsRef.current.add(payload.asset_id);
      try {
        const created = await api.createAsset(payload);
        setAssets((prev) =>
          prev.some((a) => a.asset_id === created.asset_id) ? prev : [created, ...prev],
        );
        return created;
      } catch {
        ensuredAssetIdsRef.current.delete(payload.asset_id);
        return null;
      }
    },
    [],
  );

  const refreshMetadata = useCallback(async () => {
    try {
      const [assetList, presetList, runFetch, sbList, calList] = await Promise.all([
        api.getAssets().catch(() => []),
        api.getPresets().catch(() => []),
        api
          .listMeshRuns({ limit: 100 })
          .then((list) => ({ ok: true as const, list }))
          .catch(() => ({ ok: false as const, list: [] as StoredMeshRunV2[] })),
        api.listSpatialBaselines().catch(() => []),
        api.listCalibrations().catch(() => []),
      ]);
      assetList.forEach((a) => ensuredAssetIdsRef.current.add(a.asset_id));
      setAssets(assetList);
      setActiveAsset((prev) => prev || assetList[0] || null);
      setPresets(presetList);
      setSpatialBaselines(sbList);
      if (runFetch.ok) {
        const runList = runFetch.list;
        setMeshRuns(runList);
        setReferenceRun((prev) =>
          prev && !runList.some((r) => r.run_id === prev.run_id) ? null : prev,
        );
        setActiveRun((prev) => {
          if (prev && !usingPrecomputedDemoRef.current && !runList.some((r) => r.run_id === prev.run_id)) {
            setActiveVibeField(null);
            setActiveOdsQuery(null);
            return null;
          }
          return prev;
        });
      }
      // Do not auto-attach unrelated stored calibrations on boot unless explicitly scoped
      void calList;
    } catch {
      // Backend still starting up
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const initBoot = async () => {
      if (bootInFlightRef.current) return;
      bootInFlightRef.current = true;
      try {
        const [assetList, presetList, runList, sbList] = await Promise.all([
          api.getAssets().catch(() => []),
          api.getPresets().catch(() => []),
          api.listMeshRuns({ limit: 100 }).catch(() => []),
          api.listSpatialBaselines().catch(() => []),
        ]);
        if (cancelled) return;
        assetList.forEach((a) => ensuredAssetIdsRef.current.add(a.asset_id));
        setAssets(assetList);
        setPresets(presetList);
        setMeshRuns(runList);
        setSpatialBaselines(sbList);

        if (bootStartedRef.current || userInteractedRef.current) return;

        const bootPreset =
          presetList.find((p) => p.preset_id === "rotor_1000rpm_unb1" && p.exists) ||
          presetList.find((p) => p.preset_id === "ladisk_plate_2d" && p.exists) ||
          presetList.find((p) => p.preset_id === "portable_baseline" && p.exists) ||
          presetList.find((p) => p.exists) ||
          null;
        if (!bootPreset) return;
        bootStartedRef.current = true;

        const targetAssetSpec = resolvePresetAssetSpec(bootPreset.preset_id);
        const matchedBootAsset = await ensureAssetRegistered(assetList, {
          asset_id: targetAssetSpec.asset_id,
          name: targetAssetSpec.name,
          nominal_rpm: targetAssetSpec.nominal_rpm,
          expected_fps: targetAssetSpec.expected_fps,
          default_target_roi: bootPreset.default_target_roi || { x: 200, y: 120, width: 64, height: 64 },
          default_anchor_roi: bootPreset.default_anchor_roi || { x: 60, y: 120, width: 64, height: 64 },
        });
        setActiveAsset(matchedBootAsset || assetList[0] || null);

        setSelectedPresetId(bootPreset.preset_id);
        if (bootPreset.recommended_fps_override) {
          setFpsOverride(String(bootPreset.recommended_fps_override));
        }

        const bootCal = bootPreset.default_calibration ?? null;
        if (bootCal) {
          setActiveCalibration(bootCal);
          setCalibrationScope(`preset:${bootPreset.preset_id}`);
        } else {
          setActiveCalibration(null);
          setCalibrationScope(null);
        }

        const bootAssetId = (matchedBootAsset || assetList[0])?.asset_id || targetAssetSpec.asset_id;
        const curatedBoot = buildPresetFallbackSensors(bootPreset, bootAssetId);
        if (curatedBoot && curatedBoot.length > 0) {
          scaleSensorsNextPreviewRef.current = false;
          setSensors(curatedBoot);
        } else {
          scaleSensorsNextPreviewRef.current = true;
        }
        // Always open in clean Standby on cold boot (zero unsolicited/fake results before user clicks Run Analysis).
        usingPrecomputedDemoRef.current = false;
        setUsingPrecomputedDemo(false);
        setPrecomputedBundle(null);
        setPrecomputedVideoUrl(null);
        setActiveRun(null);
        setActiveVibeField(null);
        setActiveOdsQuery(null);
        setOverlayMode("playback");
        setPreviewNonce((n) => n + 1);
      } catch {
        // Backend still starting up
      } finally {
        bootInFlightRef.current = false;
      }
    };
    runBootSequenceRef.current = initBoot;
    initBoot();

    // Cold-start visual stage preview: if live backend takes >1500ms (e.g. Render wake-up),
    // show ONLY the static Frame-0 reference image in clean Standby — never hydrate unsolicited
    // precomputed results or phantom run IDs before the user clicks Run Analysis.
    const demoTimer = setTimeout(() => {
      if (cancelled || bootStartedRef.current || userInteractedRef.current) return;
      setNativeDims({ w: 960, h: 600 });
      setPreviewImg("/demo/kang_1000rpm_frame0.jpg");
    }, 1500);

    return () => {
      cancelled = true;
      bootInFlightRef.current = false;
      clearTimeout(demoTimer);
    };
  }, [ensureAssetRegistered]);

  // Fetch Frame 0 preview whenever preset or uploadId changes
  useEffect(() => {
    let cancelled = false;
    const loadPreview = async () => {
      try {
        const res = await api.getPreview(
          uploadId ? { upload_id: uploadId } : { preset_id: selectedPresetId },
        );
        if (cancelled) return;
        const w = res.frame_width || res.width || 640;
        const h = res.frame_height || res.height || 480;
        setNativeDims({ w, h });
        setPreviewImg(res.preview_image_base64 || res.preview_png_base64 || null);
        const rawContainerFps = Number(res.container_fps || res.fps || 0);
        if (Number.isFinite(rawContainerFps) && rawContainerFps > 0) {
          setPreviewFps(rawContainerFps);
        }
        const rawFrameCount = Number(res.frame_count || 0);
        setPreviewFrameCount(Number.isFinite(rawFrameCount) && rawFrameCount >= 2 ? rawFrameCount : null);
        if (res.recommended_fps_override) {
          setFpsOverride(String(res.recommended_fps_override));
        } else {
          setFpsOverride("");
        }
        if (scaleSensorsNextPreviewRef.current) {
          scaleSensorsNextPreviewRef.current = false;
          setSensors(buildDefaultSensorsForDims(w, h));
        }
      } catch {
        // Preset might not be present
      }
    };
    loadPreview();
    return () => {
      cancelled = true;
    };
  }, [selectedPresetId, uploadId, previewNonce]);

  const [pinnedUploadBaseline, setPinnedUploadBaseline] = useState<{
    uploadId: string;
    baselineId: string;
  } | null>(null);

  const activeSpatialBaselineId = useMemo(() => {
    if (uploadId) {
      return pinnedUploadBaseline?.uploadId === uploadId
        ? pinnedUploadBaseline.baselineId
        : null;
    }
    const presetMeta = presets.find((p) => p.preset_id === selectedPresetId);
    const expectedHz =
      presetMeta?.recommended_nominal_rpm && presetMeta.recommended_nominal_rpm > 0
        ? presetMeta.recommended_nominal_rpm / 60
        : null;
    const candidates = activeAsset
      ? spatialBaselines.filter((b) => b.spatial_baseline.asset_id === activeAsset.asset_id)
      : spatialBaselines;
    if (expectedHz != null) {
      const speedMatched = candidates.find((b) => {
        const freqs = Object.keys(b.spatial_baseline.reference_ods_by_freq || {})
          .map((k) => Number(k))
          .filter((n) => Number.isFinite(n) && n > 0);
        if (freqs.length === 0) return true;
        return freqs.some((f) => Math.abs(f - expectedHz) / expectedHz <= 0.25);
      });
      return speedMatched?.spatial_baseline.baseline_id ?? null;
    }
    return candidates[0]?.spatial_baseline.baseline_id ?? null;
  }, [uploadId, pinnedUploadBaseline, activeAsset, spatialBaselines, presets, selectedPresetId]);

  const currentInspectScope = uploadId ? `upload:${uploadId}` : `preset:${selectedPresetId}`;
  const scopedCalibration =
    activeCalibration && calibrationScope === currentInspectScope
      ? activeCalibration
      : null;

  // Trust Annunciator derived dynamically from live active workspace results
  const [liveValidity, setLiveValidity] = useState<MeasurementValidityV2 | null>(null);

  const trustAnnunciator: TrustAnnunciator = useMemo(() => {
    if (tab === "disturbance") {
      if (disturbanceResult) {
        const st = disturbanceResult.perturbed_validity_state;
        const nReasons = disturbanceResult.perturbed_reasons?.length ?? 0;
        return {
          state: st,
          label:
            st === "REJECTED"
              ? "REJECTED · Gate Locked"
              : st === "DEGRADED"
                ? `DEGRADED · ${nReasons || 1} Notice${nReasons === 1 ? "" : "s"}`
                : "Signal Valid · Gate Passed",
          detail: disturbanceResult.perturbed_reasons.join(" · "),
          reasons: disturbanceResult.perturbed_reasons,
          coverage: `Valid ${(disturbanceResult.perturbed_valid_frame_fraction * 100).toFixed(0)}% · ZNCC ${(disturbanceResult.perturbed_mean_zncc ?? 0).toFixed(3)}`,
        };
      }
      return {
        state: "STANDBY",
        label: "Standby · Ready",
        detail: "Adjust physical disturbance sliders and click Inject & Test to verify gates",
      };
    }
    if (tab === "runup") {
      if (transientResult?.measurement_validity) {
        return buildTrustAnnunciatorFromValidity(transientResult.measurement_validity);
      }
      return {
        state: "STANDBY",
        label: "Standby · Ready",
        detail: "Click Compute Campbell to inspect transient STFT and localized validity gates",
      };
    }
    if (tab === "live") {
      if (liveValidity) {
        return buildTrustAnnunciatorFromValidity(liveValidity);
      }
      return {
        state: "STANDBY",
        label: "Standby · Ready",
        detail: "Start M ≤ 8 Live Mesh stream to monitor real-time tracking validity",
      };
    }
    if (activeRun?.validity) {
      // If user just calibrated this clip and activeRun predates calibration, never show stale "Uncalibrated"
      if (
        scopedCalibration &&
        (scopedCalibration.level === "PLANAR_CALIBRATED" ||
          scopedCalibration.level === "SCALAR_LEGACY") &&
        activeRun.calibration_id !== scopedCalibration.calibration_id &&
        activeRun.validity.calibration_state === "PIXEL_ONLY"
      ) {
        return {
          state: "VALID",
          label: "Signal Valid · Calibrated",
          detail: `Active calibration (${scopedCalibration.calibration_id}) — re-applying millimeter scale`,
          reasons: [],
          coverage: "Calibrated (mm) · Updating",
        };
      }
      return buildTrustAnnunciatorFromValidity(activeRun.validity);
    }
    if (
      scopedCalibration &&
      (scopedCalibration.level === "PLANAR_CALIBRATED" ||
        scopedCalibration.level === "SCALAR_LEGACY")
    ) {
      return {
        state: "VALID",
        label: "Calibrated · Ready",
        detail: `Calibration ${scopedCalibration.calibration_id} active — click Run Analysis for millimeter readings`,
        reasons: [],
        coverage: "Calibrated (mm)",
      };
    }
    return {
      state: "STANDBY",
      label: "Standby · Ready",
      detail: "Place sensors or invoke AutoMesh to execute calibrated optical metrology",
    };
  }, [tab, disturbanceResult, transientResult, liveValidity, activeRun, scopedCalibration]);

  // Action: Top Bar AutoMesh Proposal (always runs on currently active Inspect clip)
  const handleAutoMesh = useCallback(async () => {
    userInteractedRef.current = true;
    setAutoMeshing(true);
    try {
      const prop = await api.proposeAutoMesh({
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        max_targets: 6,
        max_anchors: 2,
        preview_frames: 24,
        asset_id: uploadId ? "uploaded_video" : activeAsset?.asset_id || "default_asset",
      });
      setNativeDims({ w: prop.frame_width, h: prop.frame_height });
      setAutoMeshProposal(prop);
      setOverlayMode("playback");
      setTab("inspect");
      showToast(
        `AutoMesh proposed ${prop.targets.length} targets & ${prop.anchors.length} anchors on current clip`,
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "AutoMesh proposal failed");
    } finally {
      setAutoMeshing(false);
    }
  }, [uploadId, selectedPresetId, activeAsset, showToast]);

  const handleAcceptAutoMesh = useCallback(() => {
    if (!autoMeshProposal) return;
    const committed: VirtualSensorSpecV2[] = [
      ...autoMeshProposal.targets.map((c) => c.spec),
      ...autoMeshProposal.anchors.map((c) => ({
        ...c.spec,
        plane_relation: "COPLANAR_VERIFIED" as const,
      })),
    ];
    const texMap: Record<string, TexturePreviewItemV2> = {};
    [...autoMeshProposal.targets, ...autoMeshProposal.anchors].forEach((c) => {
      texMap[c.spec.sensor_id] = c.texture_score;
    });
    setSensors(committed);
    setTextureScores(texMap);
    setAutoMeshProposal(null);
    showToast(`Committed ${committed.length} confirmed sensors to active mesh`);
  }, [autoMeshProposal, showToast]);

  // Action: Top Bar / AI Panel Register SpatialBaseline
  const handleSaveBaseline = async () => {
    if (!activeRun?.run_id) return;
    let targetAssetId = activeRun.asset_id || activeAsset?.asset_id;
    try {
      if (!targetAssetId) {
        const created = await api.createAsset({
          name: "PhaseSight Bench Asset",
          default_target_roi: { x: 200, y: 120, width: 80, height: 80 },
          default_anchor_roi: { x: 60, y: 120, width: 80, height: 80 },
        });
        targetAssetId = created.asset_id;
        setActiveAsset(created);
      }
      const saved = await api.createSpatialBaseline({
        asset_id: targetAssetId,
        run_id: activeRun.run_id,
        notes: "Registered from Spatial Workstation",
      });
      setSpatialBaselines((prev) => [
        saved,
        ...prev.filter(
          (b) => b.spatial_baseline.baseline_id !== saved.spatial_baseline.baseline_id,
        ),
      ]);
      if (uploadId) {
        setPinnedUploadBaseline({
          uploadId,
          baselineId: saved.spatial_baseline.baseline_id,
        });
      }
      await refreshMetadata();
      showToast(`Saved healthy baseline ${saved.spatial_baseline.baseline_id}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to register SpatialBaseline");
    }
  };

  // Action: Open Historical / Live Run in Inspect (restores source, dims, calibration & clears precomputed demo)
  const handleOpenRunInInspect = async (run: StoredMeshRunV2) => {
    userInteractedRef.current = true;
    usingPrecomputedDemoRef.current = false;
    setUsingPrecomputedDemo(false);
    setPrecomputedBundle(null);
    setPrecomputedVideoUrl(null);
    setAutoMeshProposal(null);
    setTextureScores({});

    // Match preset source from video_path when possible so the correct clip & preview load
    const vp = (run.video_path || "").toLowerCase();
    const matchedPreset = presets.find((p) => {
      if (!p.rel_path) return false;
      const base = p.rel_path.split("/").pop()?.toLowerCase() || "";
      return base.length > 3 && vp.endsWith(base);
    });
    let nextScope = currentInspectScope;
    if (matchedPreset) {
      setUploadId(null);
      setUploadedFileName(null);
      setSelectedPresetId(matchedPreset.preset_id);
      nextScope = `preset:${matchedPreset.preset_id}`;
    }

    const acq = run.summary?.acquisition_metadata as
      | { width?: number; height?: number; measured_fps?: number }
      | undefined;
    if (acq?.width && acq?.height) {
      setNativeDims({ w: Number(acq.width), h: Number(acq.height) });
    }
    if (acq?.measured_fps && Number.isFinite(Number(acq.measured_fps))) {
      setPreviewFps(Number(acq.measured_fps));
    }

    const runCal = (run.summary?.calibration as CameraCalibrationV2 | null | undefined) ?? null;
    if (runCal && run.calibration_id) {
      setActiveCalibration(runCal);
      setCalibrationScope(nextScope);
    } else if (!run.calibration_id) {
      setActiveCalibration(null);
      setCalibrationScope(null);
    }

    setActiveRun(run);
    setActiveOdsQuery(null);
    const extracted = ((run.summary?.sensors as import("@/lib/types").MeshSensorSummaryEntryV2[]) || []).map(
      (s) => s.spec,
    );
    if (extracted.length > 0) setSensors(extracted);
    setTab("inspect");
    const hasMultiTargetOds =
      (run.ods_results?.length ?? 0) > 0 &&
      extracted.filter((s) => s.role === "TARGET" && s.dof_mode !== "REJECTED").length >= 2;
    if (!hasMultiTargetOds) {
      setActiveVibeField(null);
      setOverlayMode("playback");
      return;
    }
    try {
      const vf = await api.computeRunVibeField(run.run_id, {});
      setActiveVibeField(vf);
      setOverlayMode("playback");
    } catch {
      setActiveVibeField(null);
    }
  };

  // 4-Step Live Guided Demo Runner
  const executeDemoStep = async (step: GuidedDemoStep) => {
    const myDemoSeq = ++demoSeqRef.current;
    const isCanceled = () => demoSeqRef.current !== myDemoSeq;
    usingPrecomputedDemoRef.current = false;
    setUsingPrecomputedDemo(false);
    setPrecomputedBundle(null);
    setPrecomputedVideoUrl(null);
    setGuidedDemoStep(step);
    setGuidedDemoBusy(true);
    try {
      // Ensure demo asset exists for clean baseline registration
      const demoAssetId = "guided_demo_rotor";
      const ensuredAsset = await ensureAssetRegistered(assets, {
        asset_id: demoAssetId,
        name: "Portable Rotor Bench (510 RPM)",
        nominal_rpm: 510,
        expected_fps: 60,
        default_target_roi: { x: 360, y: 110, width: 160, height: 160 },
        default_anchor_roi: { x: 60, y: 100, width: 160, height: 160 },
      });
      if (isCanceled()) return;
      if (ensuredAsset) setActiveAsset(ensuredAsset);

      if (step === 1) {
        // Step 1: Real 2D Structural Plate (1,000 FPS) AutoMesh + Bounded Convex Hull VibeField
        const ladPreset = presets.find((p) => p.preset_id === "ladisk_plate_2d" && p.exists);
        const step1PresetId = ladPreset ? "ladisk_plate_2d" : "portable_baseline";
        const step1AssetSpec = resolvePresetAssetSpec(step1PresetId);
        const step1Asset = await ensureAssetRegistered(assets, {
          asset_id: step1AssetSpec.asset_id,
          name: step1AssetSpec.name,
          nominal_rpm: step1AssetSpec.nominal_rpm,
          expected_fps: step1AssetSpec.expected_fps,
          default_target_roi: ladPreset?.default_target_roi || { x: 150, y: 145, width: 32, height: 32 },
          default_anchor_roi: ladPreset?.default_anchor_roi || { x: 150, y: 145, width: 32, height: 32 },
        });
        if (isCanceled()) return;
        const step1AssetId = step1Asset?.asset_id || demoAssetId;
        if (step1Asset) setActiveAsset(step1Asset);
        const step1Scope = `preset:${step1PresetId}`;
        setTab("inspect");
        setUploadId(null);
        setReferenceRun(null);
        setSelectedPresetId(step1PresetId);
        if (ladPreset?.default_calibration) {
          setActiveCalibration(ladPreset.default_calibration);
          setCalibrationScope(step1Scope);
        } else {
          setActiveCalibration(null);
          setCalibrationScope(null);
        }
        if (ladPreset?.recommended_fps_override) {
          setFpsOverride(String(ladPreset.recommended_fps_override));
        }

        let step1Sensors: VirtualSensorSpecV2[] = ladPreset?.default_sensors || [];
        if (step1Sensors.length === 0) {
          const prop = await api.proposeAutoMesh({
            preset_id: step1PresetId,
            max_targets: 6,
            max_anchors: 2,
            preview_frames: 24,
            asset_id: step1AssetId,
          });
          if (isCanceled()) return;
          step1Sensors = [
            ...prop.targets.map((c) => c.spec),
            ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
          ];
        }
        setSensors(step1Sensors);
        setAutoMeshProposal(null);
        const run = await api.runMeshInspection({
          asset_id: step1AssetId,
          preset_id: step1PresetId,
          sensors: step1Sensors,
          calibration_id: ladPreset?.default_calibration?.homography_px_to_mm
            ? ladPreset.default_calibration.calibration_id
            : undefined,
          calibration: ladPreset?.default_calibration || undefined,
          fps_override: ladPreset?.recommended_fps_override ?? undefined,
          nominal_rpm: ladPreset?.recommended_nominal_rpm ?? undefined,
          nperseg: ladPreset?.recommended_nperseg ?? 64,
          shutter_mode: "GLOBAL",
          exposure_us: ladPreset?.recommended_exposure_us ?? 100,
          machine_type: ladPreset?.machine_type ?? (ladPreset ? "STRUCTURAL" : "ROTATING"),
        });
        if (isCanceled()) return;
        setActiveRun(run);
        setActiveOdsQuery(null);
        const vf = await api.computeRunVibeField(run.run_id, {}).catch(() => null);
        if (isCanceled()) return;
        setActiveVibeField(vf);
        setOverlayMode(vf && vf.status === "OK" ? "phase" : "playback");
        await refreshMetadata();
      } else if (step === 2) {
        // Step 2: Transient Run-Up Campbell Spectrogram (4s-Unb1.avi) — clear stale Inspect & Run-up state
        setActiveRun(null);
        setActiveVibeField(null);
        setActiveOdsQuery(null);
        setTransientResult(null);
        setTransientSlice(null);
        const use4s = presets.some((p) => p.preset_id === "rotor_4s_unb1" && p.exists);
        const targetPreset = use4s ? "rotor_4s_unb1" : "portable_changed";
        const targetPresetMeta = presets.find((p) => p.preset_id === targetPreset);
        setTab("runup");
        setUploadId(null);
        setSelectedPresetId(targetPreset);
        setActiveCalibration(null);
        setCalibrationScope(null);
        const transientSensors: VirtualSensorSpecV2[] =
          targetPresetMeta?.default_sensors && targetPresetMeta.default_sensors.length > 0
            ? targetPresetMeta.default_sensors
            : await (async () => {
                const prop = await api.proposeAutoMesh({
                  preset_id: targetPreset,
                  max_targets: 5,
                  max_anchors: 2,
                  preview_frames: 15,
                  asset_id: demoAssetId,
                });
                return [
                  ...prop.targets.map((c) => c.spec),
                  ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
                ];
              })();
        if (isCanceled()) return;
        setSensors(transientSensors);
        const tr = await api.analyzeTransient({
          preset_id: targetPreset,
          sensors: transientSensors,
          fps_override: targetPresetMeta?.recommended_fps_override ?? (use4s ? 500 : undefined),
          shutter_mode: "GLOBAL",
          nperseg: 128,
          overlap_frac: 0.75,
        });
        if (isCanceled()) return;
        setTransientResult(tr);
        const cr = tr.campbell.candidate_crossings[0];
        const mid = Math.floor((tr.stft.times_s.length || 1) / 2);
        const sl = await api.extractTransientOdsSlice({
          transient_id: tr.transient_id,
          time_s: cr?.time_s ?? tr.stft.times_s[mid] ?? 0,
          freq_hz: cr?.frequency_hz ?? tr.stft.ridge_freqs_hz[mid] ?? 20,
          min_coherence: 0.35,
        });
        if (isCanceled()) return;
        setTransientSlice(sl);
      } else if (step === 3) {
        // Step 3: Two-Layer Fault Diagnosis on portable_changed against healthy baseline (auto-open AI Diagnostics)
        setTab("inspect");
        setUploadId(null);
        setActiveRun(null);
        setActiveVibeField(null);
        setActiveOdsQuery(null);
        setSelectedPresetId("portable_changed");
        setActiveCalibration(null);
        setCalibrationScope(null);
        const pbMeta = presets.find((p) => p.preset_id === "portable_baseline");
        const tRoi = pbMeta?.default_target_roi || { x: 360, y: 110, width: 160, height: 160 };
        const aRoi = pbMeta?.default_anchor_roi || { x: 60, y: 100, width: 160, height: 160 };
        const pairedSensors: VirtualSensorSpecV2[] = [
          {
            sensor_id: "T1",
            label: "Primary Rotor Bearing",
            role: "TARGET",
            asset_id: demoAssetId,
            bbox_xywh: [tRoi.x, tRoi.y, 80, 80],
            ref_center_px: [tRoi.x + 40, tRoi.y + 40],
            tracker_algo: "AUTO",
            dof_mode: "2D_FULL",
            plane_relation: "COPLANAR_VERIFIED",
          },
          {
            sensor_id: "T2",
            label: "Drive End Housing",
            role: "TARGET",
            asset_id: demoAssetId,
            bbox_xywh: [tRoi.x + 80, tRoi.y + 80, 80, 80],
            ref_center_px: [tRoi.x + 120, tRoi.y + 120],
            tracker_algo: "AUTO",
            dof_mode: "2D_FULL",
            plane_relation: "COPLANAR_VERIFIED",
          },
          {
            sensor_id: "A1",
            label: "Static Reference Anchor",
            role: "STATIC_ANCHOR",
            asset_id: demoAssetId,
            bbox_xywh: [aRoi.x, aRoi.y, 80, 80],
            ref_center_px: [aRoi.x + 40, aRoi.y + 40],
            tracker_algo: "AUTO",
            dof_mode: "2D_FULL",
            plane_relation: "COPLANAR_VERIFIED",
          },
        ];
        setSensors(pairedSensors);

        const runPairedChanged = async (sbId?: string) =>
          api.runMeshInspection({
            asset_id: demoAssetId,
            preset_id: "portable_changed",
            sensors: pairedSensors,
            spatial_baseline_id: sbId || undefined,
            nominal_rpm: 510,
            nperseg: 128,
            shutter_mode: "GLOBAL",
            exposure_us: 1000,
          });

        const createFreshBaseline = async (): Promise<string | undefined> => {
          const baseRun = await api.runMeshInspection({
            asset_id: demoAssetId,
            preset_id: "portable_baseline",
            sensors: pairedSensors,
            nominal_rpm: 510,
            nperseg: 128,
            shutter_mode: "GLOBAL",
            exposure_us: 1000,
          });
          const created = await api
            .createSpatialBaseline({ asset_id: demoAssetId, run_id: baseRun.run_id })
            .catch(() => null);
          return created?.spatial_baseline.baseline_id;
        };

        const existingSbs = await api.listSpatialBaselines(demoAssetId).catch(() => []);
        if (isCanceled()) return;
        let sbId: string | undefined = existingSbs[0]?.spatial_baseline.baseline_id;
        if (!sbId) {
          sbId = await createFreshBaseline();
          if (isCanceled()) return;
        }
        let run = await runPairedChanged(sbId);
        if (isCanceled()) return;
        if (run.diagnostics_v2?.layer2_ml?.status !== "CANDIDATE_MECHANISMS") {
          const freshSbId = await createFreshBaseline();
          if (isCanceled()) return;
          if (freshSbId) {
            run = await runPairedChanged(freshSbId);
            if (isCanceled()) return;
          }
        }
        setActiveRun(run);
        setActiveOdsQuery(null);
        setPreferredDiagLayer("layer2");
        setPreferredDiagLayerSeq((n) => n + 1);
        const vf = await api.computeRunVibeField(run.run_id, {}).catch(() => null);
        if (isCanceled()) return;
        setActiveVibeField(vf);
        setOverlayMode("playback");
        await refreshMetadata();
      } else if (step === 4) {
        // Step 4: Break the Measurement via Disturbance Lab -> Hard AI Interlock (sliders 100% synced!)
        setActiveRun(null);
        setActiveVibeField(null);
        setActiveOdsQuery(null);
        const rejectedCfg: DisturbanceConfigV3 = {
          camera_shake_px: 10.0,
          camera_roll_deg: 2.0,
          blur_sigma_px: 2.8,
          lighting_flicker_amp: 0.15,
          frame_drop_rate: 0.35,
          rolling_shutter_row_us: 85.0,
          seed: 42,
        };
        setSelectedPresetId("portable_baseline");
        setDisturbanceConfig(rejectedCfg);
        setDisturbanceSweepParam("camera_roll_deg");
        setTab("disturbance");
        const prop = await api.proposeAutoMesh({
          preset_id: "portable_baseline",
          max_targets: 4,
          max_anchors: 1,
          preview_frames: 15,
          asset_id: demoAssetId,
        });
        if (isCanceled()) return;
        const distSensors = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
        ];
        const resp = await api.runDisturbanceLab({
          preset_id: "portable_baseline",
          sensors: distSensors,
          max_frames: 96,
          nperseg: 64,
          config: rejectedCfg,
        });
        if (isCanceled()) return;
        if (resp.result) setDisturbanceResult(resp.result);
        const sweepResp = await api
          .runDisturbanceLab({
            preset_id: "portable_baseline",
            sensors: distSensors,
            max_frames: 64,
            nperseg: 64,
            config: {
              camera_shake_px: 0,
              camera_roll_deg: 0,
              blur_sigma_px: 0,
              lighting_flicker_amp: 0,
              frame_drop_rate: 0,
              rolling_shutter_row_us: null,
              seed: 42,
            },
            sweep_param: "camera_roll_deg",
            sweep_values: [0, 0.5, 1.0, 2.0, 3.0, 4.0],
          })
          .catch(() => null);
        if (isCanceled()) return;
        if (sweepResp?.sweep) setDisturbanceCurve(sweepResp.sweep);
      }
    } catch (err) {
      if (!isCanceled()) {
        showToast(err instanceof Error ? err.message : `Guided Demo Step ${step} failed`);
      }
    } finally {
      if (!isCanceled()) {
        setGuidedDemoBusy(false);
      }
    }
  };

  const handleInspectPresetSelect = useCallback(
    (nextId: string) => {
      userInteractedRef.current = true;
      const nextScope = `preset:${nextId}`;
      const nextMeta = presets.find((p) => p.preset_id === nextId) || null;
      const spec = resolvePresetAssetSpec(nextId);
      const matchedAsset = assets.find((a) => a.asset_id === spec.asset_id) || null;
      if (matchedAsset) {
        ensuredAssetIdsRef.current.add(matchedAsset.asset_id);
        setActiveAsset(matchedAsset);
      } else {
        void ensureAssetRegistered(assets, {
          asset_id: spec.asset_id,
          name: spec.name,
          nominal_rpm: spec.nominal_rpm,
          expected_fps: spec.expected_fps,
          default_target_roi: nextMeta?.default_target_roi || { x: 200, y: 120, width: 64, height: 64 },
          default_anchor_roi: nextMeta?.default_anchor_roi || { x: 60, y: 120, width: 64, height: 64 },
        }).then((created) => {
          if (created) setActiveAsset(created);
        });
      }
      uploadAutoMeshSeqRef.current += 1;
      usingPrecomputedDemoRef.current = false;
      setUsingPrecomputedDemo(false);
      setPrecomputedBundle(null);
      setPrecomputedVideoUrl(null);
      setUploadId(null);
      setUploadedFileName(null);
      setSelectedPresetId(nextId);
      setActiveRun(null);
      setReferenceRun(null);
      setActiveVibeField(null);
      setActiveOdsQuery(null);
      setTransientResult(null);
      setTransientSlice(null);
      setAutoMeshProposal(null);
      setTextureScores({});
      setOverlayMode("playback");

      if (nextMeta?.recommended_fps_override) {
        setFpsOverride(String(nextMeta.recommended_fps_override));
      } else {
        setFpsOverride("");
      }

      const curatedNext = buildPresetFallbackSensors(
        nextMeta,
        matchedAsset?.asset_id || spec.asset_id,
      );
      if (curatedNext && curatedNext.length > 0) {
        scaleSensorsNextPreviewRef.current = false;
        setSensors(curatedNext);
      } else {
        scaleSensorsNextPreviewRef.current = true;
      }

      if (nextMeta?.default_calibration) {
        setActiveCalibration(nextMeta.default_calibration);
        setCalibrationScope(nextScope);
      } else {
        setActiveCalibration(null);
        setCalibrationScope(null);
      }

      // Pick up any background-seeded SpatialBaseline (e.g. sb_portable_healthy_510rpm)
      api
        .listSpatialBaselines()
        .then((sbList) => {
          if (Array.isArray(sbList) && sbList.length > 0) {
            setSpatialBaselines(sbList);
          }
        })
        .catch(() => {});
    },
    [presets, assets, ensureAssetRegistered],
  );

  const handleInspectUploadChange = useCallback(
    (nextUploadId: string | null, fileName?: string | null) => {
      userInteractedRef.current = true;
      uploadAutoMeshSeqRef.current += 1;
      usingPrecomputedDemoRef.current = false;
      setUsingPrecomputedDemo(false);
      setPrecomputedBundle(null);
      setPrecomputedVideoUrl(null);
      const mySeq = uploadAutoMeshSeqRef.current;
      const nextScope = nextUploadId ? `upload:${nextUploadId}` : `preset:${selectedPresetId}`;
      setUploadId(nextUploadId);
      setUploadedFileName(nextUploadId ? (fileName ?? null) : null);
      setReferenceRun(null);
      setActiveRun(null);
      setActiveVibeField(null);
      setActiveOdsQuery(null);
      setAutoMeshProposal(null);
      setTextureScores({});
      setOverlayMode("playback");
      if (calibrationScope !== nextScope) {
        setActiveCalibration(null);
        setCalibrationScope(null);
      }
      if (nextUploadId) {
        scaleSensorsNextPreviewRef.current = false;
        setFpsOverride("");
        setAutoMeshing(true);
        void api
          .proposeAutoMesh({
            upload_id: nextUploadId,
            max_targets: 6,
            max_anchors: 2,
            preview_frames: 24,
            asset_id: "uploaded_video",
          })
          .then((prop) => {
            if (uploadAutoMeshSeqRef.current !== mySeq) return;
            const committed: VirtualSensorSpecV2[] = [
              ...prop.targets.map((c) => c.spec),
              ...prop.anchors.map((c) => ({
                ...c.spec,
                plane_relation: "COPLANAR_VERIFIED" as const,
              })),
            ];
            if (committed.length > 0) {
              const texMap: Record<string, TexturePreviewItemV2> = {};
              [...prop.targets, ...prop.anchors].forEach((c) => {
                texMap[c.spec.sensor_id] = c.texture_score;
              });
              setNativeDims({ w: prop.frame_width, h: prop.frame_height });
              setSensors(committed);
              setTextureScores(texMap);
              setAutoMeshProposal(null);
              showToast(
                `AutoMesh placed ${prop.targets.length} targets & ${prop.anchors.length} anchors on ${fileName || "uploaded clip"}`,
              );
            } else {
              setSensors(buildDefaultSensorsForDims(prop.frame_width, prop.frame_height));
              showToast("AutoMesh found no textured targets — staged default mesh");
            }
          })
          .catch(() => {
            if (uploadAutoMeshSeqRef.current !== mySeq) return;
            scaleSensorsNextPreviewRef.current = true;
          })
          .finally(() => {
            if (uploadAutoMeshSeqRef.current === mySeq) {
              setAutoMeshing(false);
            }
          });
      }
    },
    [calibrationScope, selectedPresetId, showToast],
  );

  const handleToggleGuidedDemo = () => {
    userInteractedRef.current = true;
    if (guidedDemoActive) {
      demoSeqRef.current += 1;
      setGuidedDemoBusy(false);
      setGuidedDemoActive(false);
    } else {
      setActiveRun(null);
      setActiveVibeField(null);
      setActiveOdsQuery(null);
      setAutoMeshProposal(null);
      setGuidedDemoActive(true);
      executeDemoStep(1);
    }
  };

  const handleTabChange = useCallback(
    (nextTab: WorkspaceTab) => {
      userInteractedRef.current = true;
      if (nextTab === "runup" && tab !== "runup" && !uploadId) {
        const isNonTransient =
          selectedPresetId === "ladisk_plate_2d" ||
          selectedPresetId === "portable_baseline" ||
          selectedPresetId === "portable_changed" ||
          selectedPresetId === "portable_camera_only" ||
          selectedPresetId === "rotor_1000rpm_unb1" ||
          selectedPresetId === "rotor_2000rpm_unb1" ||
          selectedPresetId === "rotor_3000rpm_unb1";
        const hasTransientPreset = presets.some(
          (p) => p.preset_id === "rotor_4s_unb1" && p.exists,
        );
        if (isNonTransient && hasTransientPreset) {
          handleInspectPresetSelect("rotor_4s_unb1");
        }
      }
      setTab(nextTab);
    },
    [tab, uploadId, selectedPresetId, presets, handleInspectPresetSelect],
  );

  const trustSlot = <TrustAnnunciatorPill annunciator={trustAnnunciator} />;

  return (
    <AppShell
      currentTab={tab}
      onTabChange={handleTabChange}
      theme={theme}
      onToggleTheme={toggleTheme}
      trustAnnunciator={trustAnnunciator}
      guidedDemoActive={guidedDemoActive}
      guidedDemoStep={guidedDemoStep}
      guidedDemoBusy={guidedDemoBusy}
      onToggleGuidedDemo={handleToggleGuidedDemo}
      onSelectDemoStep={executeDemoStep}
      onExportBundle={() => {
        if (!activeRun?.run_id) return;
        downloadMeshAuditBundle(activeRun.run_id).catch((err) => {
          showToast(err instanceof Error ? err.message : "Failed to export audit bundle");
        });
      }}
      canExportBundle={Boolean(activeRun?.run_id)}
      presets={presets}
      usingPrecomputedDemo={usingPrecomputedDemo}
      onSelectPreset={(pid) => {
        handleInspectPresetSelect(pid);
        setTab("inspect");
      }}
      onEngineReady={() => {
        if (!bootStartedRef.current) {
          void runBootSequenceRef.current?.();
        } else {
          void refreshMetadata();
        }
      }}
    >
      {tab === "inspect" && (
        <InspectWorkspace
          presets={presets}
          activeAsset={activeAsset}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={handleInspectPresetSelect}
          uploadId={uploadId}
          uploadedFileName={uploadedFileName}
          onUploadIdChange={handleInspectUploadChange}
          previewImageBase64={previewImg}
          nativeWidth={nativeDims.w}
          nativeHeight={nativeDims.h}
          previewFps={previewFps}
          previewFrameCount={previewFrameCount}
          fpsOverride={fpsOverride}
          onFpsOverrideChange={setFpsOverride}
          sensors={sensors}
          onSensorsChange={setSensors}
          activeCalibration={scopedCalibration}
          calibrationSeq={calibrationSeq}
          activeSpatialBaselineId={activeSpatialBaselineId}
          spatialBaselines={spatialBaselines}
          meshRuns={meshRuns}
          referenceRun={referenceRun}
          onSelectReferenceRun={setReferenceRun}
          autoMeshProposal={autoMeshProposal}
          onAcceptAutoMesh={handleAcceptAutoMesh}
          onDiscardAutoMesh={() => setAutoMeshProposal(null)}
          activeRun={activeRun}
          precomputedBundle={precomputedBundle}
          precomputedVideoUrl={precomputedVideoUrl}
          onRunCompleted={(run) => {
            userInteractedRef.current = true;
            usingPrecomputedDemoRef.current = false;
            setUsingPrecomputedDemo(false);
            setPrecomputedBundle(null);
            setPrecomputedVideoUrl(null);
            setActiveRun(run);
            setActiveOdsQuery(null);
            refreshMetadata();
          }}
          activeVibeField={activeVibeField}
          onVibeFieldChange={setActiveVibeField}
          activeOdsQuery={activeOdsQuery}
          onOdsQueryChange={setActiveOdsQuery}
          textureScores={textureScores}
          onTextureScoresChange={setTextureScores}
          overlayMode={overlayMode}
          onOverlayModeChange={setOverlayMode}
          onAutoMesh={handleAutoMesh}
          isAutoMeshing={autoMeshing}
          onSaveBaseline={handleSaveBaseline}
          canSaveBaseline={Boolean(activeRun?.run_id && activeRun.ods_results?.length)}
          onOpenCalibrate={() => setIsCalModalOpen(true)}
          onJumpToRunup={() => handleTabChange("runup")}
          onStartGuidedDemo={handleToggleGuidedDemo}
          calibrationLabel={scopedCalibration?.calibration_id}
          preferredDiagnosticLayer={preferredDiagLayer}
          preferredDiagnosticLayerSeq={preferredDiagLayerSeq}
          trustSlot={trustSlot}
          theme={theme}
        />
      )}

      {tab === "runup" && (
        <RunupWorkspace
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={handleInspectPresetSelect}
          sensors={sensors}
          onSensorsChange={setSensors}
          activeCalibration={scopedCalibration}
          transientResult={transientResult}
          onTransientResultChange={setTransientResult}
          sliceResult={transientSlice}
          onSliceResultChange={setTransientSlice}
          previewImageBase64={previewImg}
          trustSlot={trustSlot}
          theme={theme}
        />
      )}

      {tab === "live" && (
        <LiveWorkspace
          presets={presets}
          activeAsset={activeAsset}
          sensors={sensors}
          activeCalibration={scopedCalibration}
          calibrationSourceKey={scopedCalibration ? calibrationScope : null}
          inspectPresetId={selectedPresetId}
          inspectUploadId={uploadId}
          activeSpatialBaselineId={activeSpatialBaselineId}
          trustSlot={trustSlot}
          theme={theme}
          onValidityChange={setLiveValidity}
          onSnapshotSaved={() => refreshMetadata()}
          onOpenRunInInspect={handleOpenRunInInspect}
        />
      )}

      {tab === "disturbance" && (
        <DisturbanceWorkspace
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={handleInspectPresetSelect}
          sensors={sensors}
          activeCalibration={scopedCalibration}
          experimentResult={disturbanceResult}
          onExperimentResultChange={setDisturbanceResult}
          boundaryCurve={disturbanceCurve}
          onBoundaryCurveChange={setDisturbanceCurve}
          config={disturbanceConfig}
          onConfigChange={setDisturbanceConfig}
          sweepParam={disturbanceSweepParam}
          onSweepParamChange={setDisturbanceSweepParam}
          trustSlot={trustSlot}
          theme={theme}
        />
      )}

      {tab === "assets" && (
        <AssetsWorkspace
          assets={assets}
          presets={presets}
          activeAsset={assetsFilterAsset}
          onSelectActiveAsset={setAssetsFilterAsset}
          meshRuns={meshRuns}
          spatialBaselines={spatialBaselines}
          referenceRunId={referenceRun?.run_id ?? null}
          onRefresh={refreshMetadata}
          onOpenRunInInspect={handleOpenRunInInspect}
          trustSlot={trustSlot}
          onCompareAsReference={(run) => {
            setReferenceRun(run);
            showToast(`Pre-repair reference pinned: ${run.run_id}`);
            if (activeRun && activeRun.run_id !== run.run_id) {
              setTab("inspect");
            }
          }}
        />
      )}

      <CalibrationModal
        isOpen={isCalModalOpen}
        onClose={() => setIsCalModalOpen(false)}
        previewImageBase64={previewImg}
        nativeWidth={nativeDims.w}
        nativeHeight={nativeDims.h}
        assetId={activeAsset?.asset_id}
        activeCalibration={scopedCalibration}
        onCalibrationSelected={(cal) => {
          setActiveCalibration(cal);
          setCalibrationScope(currentInspectScope);
          setCalibrationSeq((n) => n + 1);
          showToast(`Calibration active (${cal.level === "PLANAR_CALIBRATED" ? "Planar mm" : "Scalar mm"}) — updating analysis`);
        }}
        onClearCalibration={() => {
          setActiveCalibration(null);
          setCalibrationScope(null);
          showToast("Calibration cleared — returning to pixel units on next run");
        }}
      />

      {toastMsg && (
        <div
          role="status"
          className={`fixed bottom-5 right-5 z-50 ${
            theme === "light" ? "glass-pill-light text-slate-900" : "glass-pill"
          } px-3.5 py-1.5 rounded-full text-xs font-mono shadow-xl max-w-md pointer-events-none`}
        >
          {toastMsg}
        </div>
      )}
    </AppShell>
  );
}
