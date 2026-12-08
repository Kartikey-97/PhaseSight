"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import type {
  Asset,
  AutoMeshProposalV3,
  CameraCalibrationV2,
  DisturbanceExperimentResultV3,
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
import {
  AppShell,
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
  const calTag = v.calibration_state === "PIXEL_ONLY" ? "PIXEL_ONLY" : uShort;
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
    label = calTag ? `VALID · ${calTag}` : "VALID · READY";
  }
  const fmaxTxt =
    v.frequency_envelope?.f_max_hz != null
      ? `fmax ${v.frequency_envelope.f_max_hz.toFixed(1)} Hz`
      : null;
  const coverage = [v.calibration_state, v.uncertainty_state, fmaxTxt]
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

export default function PhaseSightWorkstationPage() {
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    if (typeof window !== "undefined") {
      return window.localStorage.getItem("phasesight-theme") === "light"
        ? "light"
        : "dark";
    }
    return "dark";
  });

  const [tab, setTab] = useState<WorkspaceTab>("inspect");
  const [assets, setAssets] = useState<Asset[]>([]);
  const [activeAsset, setActiveAsset] = useState<Asset | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("portable_baseline");
  const [uploadId, setUploadId] = useState<string | null>(null);

  const [previewImg, setPreviewImg] = useState<string | null>(null);
  const [nativeDims, setNativeDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });
  const [previewFps, setPreviewFps] = useState<number>(60);
  const [fpsOverride, setFpsOverride] = useState<string>("");

  const [sensors, setSensors] = useState<VirtualSensorSpecV2[]>(() =>
    buildDefaultSensorsForDims(640, 480),
  );
  const [textureScores, setTextureScores] = useState<Record<string, TexturePreviewItemV2>>({});
  const [autoMeshProposal, setAutoMeshProposal] = useState<AutoMeshProposalV3 | null>(null);
  const [autoMeshing, setAutoMeshing] = useState<boolean>(false);

  const [activeCalibration, setActiveCalibration] = useState<CameraCalibrationV2 | null>(null);
  const [calibrationScope, setCalibrationScope] = useState<string | null>(null);
  const [isCalModalOpen, setIsCalModalOpen] = useState<boolean>(false);

  const [meshRuns, setMeshRuns] = useState<StoredMeshRunV2[]>([]);
  const [spatialBaselines, setSpatialBaselines] = useState<StoredSpatialBaselineV2[]>([]);
  const [activeRun, setActiveRun] = useState<StoredMeshRunV2 | null>(null);
  const [referenceRun, setReferenceRun] = useState<StoredMeshRunV2 | null>(null);
  const [activeVibeField, setActiveVibeField] = useState<VibeFieldResultV3 | null>(null);
  const [activeOdsQuery, setActiveOdsQuery] = useState<OdsQueryResponseV2 | null>(null);
  const [overlayMode, setOverlayMode] = useState<ViewfinderOverlayMode>("nodes");

  // Run-up & Disturbance Workspace state persisted across tabs
  const [transientResult, setTransientResult] = useState<TransientAnalyzeResponseV3 | null>(
    null,
  );
  const [transientSlice, setTransientSlice] = useState<TransientOdsSliceResponseV3 | null>(null);
  const [disturbanceResult, setDisturbanceResult] =
    useState<DisturbanceExperimentResultV3 | null>(null);
  const [disturbanceCurve, setDisturbanceCurve] = useState<OperatingBoundaryCurveV3 | null>(null);

  // Guided Demo State
  const [guidedDemoActive, setGuidedDemoActive] = useState<boolean>(false);
  const [guidedDemoStep, setGuidedDemoStep] = useState<GuidedDemoStep>(1);
  const [guidedDemoBusy, setGuidedDemoBusy] = useState<boolean>(false);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  const showToast = useCallback((msg: string) => {
    setToastMsg(msg);
    setTimeout(() => setToastMsg((prev) => (prev === msg ? null : prev)), 1800);
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    if (typeof document !== "undefined") {
      document.documentElement.dataset.theme = next;
      document.documentElement.classList.toggle("dark", next === "dark");
      document.documentElement.classList.toggle("light", next === "light");
      document.documentElement.style.colorScheme = next;
      window.localStorage.setItem("phasesight-theme", next);
    }
  };

  const refreshMetadata = useCallback(async () => {
    try {
      const [assetList, presetList, runList, sbList, calList] = await Promise.all([
        api.getAssets().catch(() => []),
        api.getPresets().catch(() => []),
        api.listMeshRuns({ limit: 100 }).catch(() => []),
        api.listSpatialBaselines().catch(() => []),
        api.listCalibrations().catch(() => []),
      ]);
      setAssets(assetList);
      setActiveAsset((prev) => prev || assetList[0] || null);
      setPresets(presetList);
      setMeshRuns(runList);
      setSpatialBaselines(sbList);
      // Do not auto-attach unrelated stored calibrations on boot unless explicitly scoped
      void calList;
    } catch {
      // Backend still starting up
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      api.getAssets().catch(() => []),
      api.getPresets().catch(() => []),
      api.listMeshRuns({ limit: 100 }).catch(() => []),
      api.listSpatialBaselines().catch(() => []),
      api.listCalibrations().catch(() => []),
    ])
      .then(([assetList, presetList, runList, sbList, calList]) => {
        if (cancelled) return;
        setAssets(assetList);
        setActiveAsset((prev) => prev || assetList[0] || null);
        setPresets(presetList);
        setMeshRuns(runList);
        setSpatialBaselines(sbList);
        void calList;
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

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
        if (res.recommended_fps_override) {
          setFpsOverride(String(res.recommended_fps_override));
        } else {
          setFpsOverride("");
        }
      } catch {
        // Preset might not be present
      }
    };
    loadPreview();
    return () => {
      cancelled = true;
    };
  }, [selectedPresetId, uploadId]);

  const activeSpatialBaselineId = useMemo(() => {
    if (!activeAsset) return spatialBaselines[0]?.spatial_baseline.baseline_id ?? null;
    const match = spatialBaselines.find(
      (b) => b.spatial_baseline.asset_id === activeAsset.asset_id,
    );
    return match?.spatial_baseline.baseline_id ?? null;
  }, [activeAsset, spatialBaselines]);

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
              ? "REJECTED · ML Locked"
              : st === "DEGRADED"
                ? `DEGRADED · ${nReasons || 1} Notice${nReasons === 1 ? "" : "s"}`
                : "VALID · Gate Passed",
          detail: disturbanceResult.perturbed_reasons.join(" · "),
          reasons: disturbanceResult.perturbed_reasons,
          coverage: `Valid ${(disturbanceResult.perturbed_valid_frame_fraction * 100).toFixed(0)}% · ZNCC ${(disturbanceResult.perturbed_mean_zncc ?? 0).toFixed(3)}`,
        };
      }
      return {
        state: "STANDBY",
        label: "STANDBY · READY",
        detail: "Adjust physical disturbance sliders and click Inject & Test to verify gates",
      };
    }
    if (tab === "runup") {
      if (transientResult?.measurement_validity) {
        return buildTrustAnnunciatorFromValidity(transientResult.measurement_validity);
      }
      return {
        state: "STANDBY",
        label: "STANDBY · READY",
        detail: "Click Compute Campbell to inspect transient STFT and localized validity gates",
      };
    }
    if (tab === "live") {
      if (liveValidity) {
        return buildTrustAnnunciatorFromValidity(liveValidity);
      }
      return {
        state: "STANDBY",
        label: "STANDBY · READY",
        detail: "Start M ≤ 8 Live Mesh stream to monitor real-time tracking validity",
      };
    }
    if (activeRun?.validity) {
      return buildTrustAnnunciatorFromValidity(activeRun.validity);
    }
    return {
      state: "STANDBY",
      label: "STANDBY · READY",
      detail: "Place sensors or invoke AutoMesh to execute calibrated optical metrology",
    };
  }, [tab, disturbanceResult, transientResult, liveValidity, activeRun]);

  // Action: Top Bar AutoMesh Proposal
  const handleAutoMesh = useCallback(async () => {
    setAutoMeshing(true);
    try {
      const prop = await api.proposeAutoMesh({
        preset_id: uploadId ? undefined : selectedPresetId,
        upload_id: uploadId || undefined,
        max_targets: 6,
        max_anchors: 2,
        preview_frames: 24,
        asset_id: activeAsset?.asset_id || "default_asset",
      });
      setNativeDims({ w: prop.frame_width, h: prop.frame_height });
      setAutoMeshProposal(prop);
      setOverlayMode("nodes");
      setTab("inspect");
      showToast(
        `AutoMesh proposed ${prop.targets.length} targets & ${prop.anchors.length} stationary anchors (confirm to commit)`,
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

  // Action: Top Bar Register SpatialBaseline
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
      }
      await api.createSpatialBaseline({
        asset_id: targetAssetId,
        run_id: activeRun.run_id,
        notes: "Registered from Spatial Workstation",
      });
      await refreshMetadata();
      showToast(`Registered SpatialBaseline from ${activeRun.run_id}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to register SpatialBaseline");
    }
  };

  // Action: Open Historical / Live Run in Inspect
  const handleOpenRunInInspect = async (run: StoredMeshRunV2) => {
    setActiveRun(run);
    setActiveOdsQuery(null);
    const extracted = ((run.summary?.sensors as import("@/lib/types").MeshSensorSummaryEntryV2[]) || []).map(
      (s) => s.spec,
    );
    if (extracted.length > 0) setSensors(extracted);
    setTab("inspect");
    try {
      const vf = await api.computeRunVibeField(run.run_id, {});
      setActiveVibeField(vf);
      if (vf.status === "OK") setOverlayMode("phase");
    } catch {
      setActiveVibeField(null);
    }
  };

  // 4-Step Live Guided Demo Runner
  const executeDemoStep = async (step: GuidedDemoStep) => {
    setGuidedDemoStep(step);
    setGuidedDemoBusy(true);
    try {
      // Ensure demo asset exists for clean baseline registration
      const demoAssetId = "guided_demo_rotor";
      let ensuredAsset = assets.find((a) => a.asset_id === demoAssetId) || null;
      if (!ensuredAsset) {
        ensuredAsset = await api
          .createAsset({
            asset_id: demoAssetId,
            name: "Portable Rotor Bench (510 RPM)",
            nominal_rpm: 510,
            expected_fps: 60,
            default_target_roi: { x: 360, y: 110, width: 160, height: 160 },
            default_anchor_roi: { x: 60, y: 100, width: 160, height: 160 },
          })
          .catch(() => null);
      }
      if (ensuredAsset) setActiveAsset(ensuredAsset);

      if (step === 1) {
        // Step 1: AutoMesh + Bounded Convex Hull VibeField on healthy portable_baseline
        setTab("inspect");
        setUploadId(null);
        setSelectedPresetId("portable_baseline");
        setActiveCalibration(null);
        setCalibrationScope(null);
        const prop = await api.proposeAutoMesh({
          preset_id: "portable_baseline",
          max_targets: 6,
          max_anchors: 2,
          preview_frames: 24,
          asset_id: demoAssetId,
        });
        const committed: VirtualSensorSpecV2[] = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
        ];
        setSensors(committed);
        setAutoMeshProposal(null);
        const run = await api.runMeshInspection({
          asset_id: demoAssetId,
          preset_id: "portable_baseline",
          sensors: committed,
          nominal_rpm: 510,
          nperseg: 128,
          shutter_mode: "GLOBAL",
          exposure_us: 1000,
        });
        setActiveRun(run);
        setActiveOdsQuery(null);
        await api
          .createSpatialBaseline({ asset_id: demoAssetId, run_id: run.run_id })
          .catch(() => null);
        const vf = await api.computeRunVibeField(run.run_id, {}).catch(() => null);
        setActiveVibeField(vf);
        setOverlayMode(vf?.status === "OK" ? "phase" : "nodes");
        await refreshMetadata();
      } else if (step === 2) {
        // Step 2: Transient Run-Up Campbell Spectrogram (4s-Unb1.avi)
        setTab("runup");
        const use4s = presets.some((p) => p.preset_id === "rotor_4s_unb1" && p.exists);
        const targetPreset = use4s ? "rotor_4s_unb1" : "portable_changed";
        setSelectedPresetId(targetPreset);
        const prop = await api.proposeAutoMesh({
          preset_id: targetPreset,
          max_targets: 5,
          max_anchors: 2,
          preview_frames: 15,
          asset_id: demoAssetId,
        });
        const transientSensors = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
        ];
        setSensors(transientSensors);
        const targetPresetMeta = presets.find((p) => p.preset_id === targetPreset);
        const tr = await api.analyzeTransient({
          preset_id: targetPreset,
          sensors: transientSensors,
          fps_override: targetPresetMeta?.recommended_fps_override ?? (use4s ? 500 : undefined),
          shutter_mode: "GLOBAL",
          nperseg: 128,
          overlap_frac: 0.75,
        });
        setTransientResult(tr);
        const cr = tr.campbell.candidate_crossings[0];
        const mid = Math.floor((tr.stft.times_s.length || 1) / 2);
        const sl = await api.extractTransientOdsSlice({
          transient_id: tr.transient_id,
          time_s: cr?.time_s ?? tr.stft.times_s[mid] ?? 0,
          freq_hz: cr?.frequency_hz ?? tr.stft.ridge_freqs_hz[mid] ?? 20,
          min_coherence: 0.35,
        });
        setTransientSlice(sl);
      } else if (step === 3) {
        // Step 3: Two-Layer Fault Diagnosis on portable_changed against healthy baseline
        setTab("inspect");
        setUploadId(null);
        setSelectedPresetId("portable_changed");
        const prop = await api.proposeAutoMesh({
          preset_id: "portable_changed",
          max_targets: 6,
          max_anchors: 2,
          preview_frames: 24,
          asset_id: demoAssetId,
        });
        const changedSensors = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
        ];
        setSensors(changedSensors);
        const sbs = await api.listSpatialBaselines(demoAssetId).catch(() => []);
        const run = await api.runMeshInspection({
          asset_id: demoAssetId,
          preset_id: "portable_changed",
          sensors: changedSensors,
          spatial_baseline_id: sbs[0]?.spatial_baseline.baseline_id,
          nominal_rpm: 510,
          nperseg: 128,
          shutter_mode: "GLOBAL",
          exposure_us: 1000,
        });
        setActiveRun(run);
        const vf = await api.computeRunVibeField(run.run_id, {}).catch(() => null);
        setActiveVibeField(vf);
        setOverlayMode(vf?.status === "OK" ? "phase" : "nodes");
        await refreshMetadata();
      } else if (step === 4) {
        // Step 4: Break the Measurement via Disturbance Lab -> Hard AI Interlock
        setTab("disturbance");
        const prop = await api.proposeAutoMesh({
          preset_id: "portable_baseline",
          max_targets: 4,
          max_anchors: 1,
          preview_frames: 15,
          asset_id: demoAssetId,
        });
        const distSensors = [
          ...prop.targets.map((c) => c.spec),
          ...prop.anchors.map((c) => ({ ...c.spec, plane_relation: "COPLANAR_VERIFIED" as const })),
        ];
        const resp = await api.runDisturbanceLab({
          preset_id: "portable_baseline",
          sensors: distSensors,
          max_frames: 96,
          nperseg: 64,
          config: {
            camera_shake_px: 10.0,
            camera_roll_deg: 2.0,
            blur_sigma_px: 2.6,
            lighting_flicker_amp: 0.15,
            frame_drop_rate: 0.3,
            rolling_shutter_row_us: 80,
            seed: 42,
          },
        });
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
            sweep_param: "camera_shake_px",
            sweep_values: [0, 3, 6, 9, 12],
          })
          .catch(() => null);
        if (sweepResp?.sweep) setDisturbanceCurve(sweepResp.sweep);
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : `Guided Demo Step ${step} failed`);
    } finally {
      setGuidedDemoBusy(false);
    }
  };

  const currentInspectScope = uploadId ? `upload:${uploadId}` : `preset:${selectedPresetId}`;

  const handleInspectPresetSelect = useCallback((nextId: string) => {
    const nextScope = `preset:${nextId}`;
    setSelectedPresetId(nextId);
    setActiveRun(null);
    setActiveVibeField(null);
    setActiveOdsQuery(null);
    setAutoMeshProposal(null);
    setTextureScores({});
    if (calibrationScope !== nextScope) {
      setActiveCalibration(null);
      setCalibrationScope(null);
    }
  }, [calibrationScope]);

  const handleInspectUploadChange = useCallback((nextUploadId: string | null) => {
    const nextScope = nextUploadId ? `upload:${nextUploadId}` : `preset:${selectedPresetId}`;
    setUploadId(nextUploadId);
    setActiveRun(null);
    setActiveVibeField(null);
    setActiveOdsQuery(null);
    setAutoMeshProposal(null);
    setTextureScores({});
    if (calibrationScope !== nextScope) {
      setActiveCalibration(null);
      setCalibrationScope(null);
    }
  }, [calibrationScope, selectedPresetId]);

  const handleToggleGuidedDemo = () => {
    if (guidedDemoActive) {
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

  return (
    <AppShell
      currentTab={tab}
      onTabChange={setTab}
      theme={theme}
      onToggleTheme={toggleTheme}
      trustAnnunciator={trustAnnunciator}
      guidedDemoActive={guidedDemoActive}
      guidedDemoStep={guidedDemoStep}
      guidedDemoBusy={guidedDemoBusy}
      onToggleGuidedDemo={handleToggleGuidedDemo}
      onSelectDemoStep={executeDemoStep}
      onAutoMesh={handleAutoMesh}
      onSaveBaseline={handleSaveBaseline}
      onOpenCalibrate={() => setIsCalModalOpen(true)}
      onExportBundle={() => activeRun?.run_id && downloadMeshAuditBundle(activeRun.run_id)}
      canSaveBaseline={Boolean(activeRun?.run_id && activeRun.ods_results?.length)}
      canExportBundle={Boolean(activeRun?.run_id)}
      isAutoMeshing={autoMeshing}
      calibrationLabel={activeCalibration?.calibration_id}
    >
      {tab === "inspect" && (
        <InspectWorkspace
          presets={presets}
          activeAsset={activeAsset}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={handleInspectPresetSelect}
          uploadId={uploadId}
          onUploadIdChange={handleInspectUploadChange}
          previewImageBase64={previewImg}
          nativeWidth={nativeDims.w}
          nativeHeight={nativeDims.h}
          previewFps={previewFps}
          fpsOverride={fpsOverride}
          onFpsOverrideChange={setFpsOverride}
          sensors={sensors}
          onSensorsChange={setSensors}
          activeCalibration={activeCalibration}
          activeSpatialBaselineId={activeSpatialBaselineId}
          spatialBaselines={spatialBaselines}
          meshRuns={meshRuns}
          referenceRun={referenceRun}
          onSelectReferenceRun={setReferenceRun}
          autoMeshProposal={autoMeshProposal}
          onAcceptAutoMesh={handleAcceptAutoMesh}
          onDiscardAutoMesh={() => setAutoMeshProposal(null)}
          activeRun={activeRun}
          onRunCompleted={(run) => {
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
          theme={theme}
        />
      )}

      {tab === "runup" && (
        <RunupWorkspace
          presets={presets}
          selectedPresetId={selectedPresetId}
          onSelectPresetId={setSelectedPresetId}
          sensors={sensors}
          activeCalibration={activeCalibration}
          transientResult={transientResult}
          onTransientResultChange={setTransientResult}
          sliceResult={transientSlice}
          onSliceResultChange={setTransientSlice}
          previewImageBase64={previewImg}
          theme={theme}
        />
      )}

      {tab === "live" && (
        <LiveWorkspace
          presets={presets}
          activeAsset={activeAsset}
          sensors={sensors}
          activeCalibration={activeCalibration}
          calibrationSourceKey={calibrationScope}
          inspectPresetId={selectedPresetId}
          inspectUploadId={uploadId}
          activeSpatialBaselineId={activeSpatialBaselineId}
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
          onSelectPresetId={setSelectedPresetId}
          sensors={sensors}
          activeCalibration={activeCalibration}
          experimentResult={disturbanceResult}
          onExperimentResultChange={setDisturbanceResult}
          boundaryCurve={disturbanceCurve}
          onBoundaryCurveChange={setDisturbanceCurve}
          theme={theme}
        />
      )}

      {tab === "assets" && (
        <AssetsWorkspace
          assets={assets}
          activeAsset={activeAsset}
          onSelectActiveAsset={setActiveAsset}
          meshRuns={meshRuns}
          spatialBaselines={spatialBaselines}
          referenceRunId={referenceRun?.run_id ?? null}
          onRefresh={refreshMetadata}
          onOpenRunInInspect={handleOpenRunInInspect}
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
        activeCalibration={activeCalibration}
        onCalibrationSelected={(cal) => {
          setActiveCalibration(cal);
          setCalibrationScope(currentInspectScope);
          showToast(`Calibration activated: ${cal.calibration_id} (${cal.level})`);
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
