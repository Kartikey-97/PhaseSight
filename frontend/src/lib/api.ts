import { API_BASE } from "./config";
import { clientAuthHeaders, getPhaseSightClientId } from "./clientSession";
import type {
  Asset,
  BaselineSummary,
  CheckROIsResult,
  DemoPresetId,
  DiagnosticCopilotResponse,
  DiagnosticResult,
  HealthStatus,
  MagnifyResult,
  ModelCardInfo,
  Preset,
  ROI,
  RunItem,
  ScaleCalibration,
  SessionReport,
  VideoPreview,
} from "./types";

class ApiError extends Error {
  status: number;
  data: unknown;
  constructor(message: string, status: number, data?: unknown) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const method = (options?.method || "GET").toUpperCase();
  const isFormData =
    typeof FormData !== "undefined" && options?.body instanceof FormData;
  const isRetryable =
    method === "GET" ||
    method === "HEAD" ||
    (method === "POST" && path === "/api/v1/videos/preview" && !isFormData);
  const timeoutMs = method === "GET" || method === "HEAD" ? 30_000 : 180_000;
  const maxRetries = isRetryable ? 2 : 0;

  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    if (options?.signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    let signal: AbortSignal | undefined = options?.signal ?? undefined;
    if (
      !signal &&
      typeof AbortSignal !== "undefined" &&
      typeof AbortSignal.timeout === "function"
    ) {
      signal = AbortSignal.timeout(timeoutMs);
    }

    try {
      const response = await fetch(url, {
        ...options,
        signal,
        headers: {
          ...clientAuthHeaders(),
          ...options?.headers,
        },
      });

      if (!response.ok) {
        if (
          isRetryable &&
          attempt < maxRetries &&
          (response.status === 502 || response.status === 503 || response.status === 504)
        ) {
          await sleepMs(attempt === 0 ? 600 : 1500);
          continue;
        }
        let errBody: unknown;
        try {
          errBody = await response.json();
        } catch {
          errBody = await response.text();
        }
        const errObj =
          typeof errBody === "object" && errBody !== null
            ? (errBody as Record<string, unknown>)
            : null;
        const msg =
          (typeof errObj?.detail === "string" && errObj.detail) ||
          (typeof errObj?.message === "string" && errObj.message) ||
          `Request failed with status ${response.status}`;
        throw new ApiError(msg, response.status, errBody);
      }

      return response.json();
    } catch (err: unknown) {
      lastErr = err;
      if (err instanceof ApiError || options?.signal?.aborted) {
        throw err;
      }
      if (
        err instanceof DOMException &&
        (err.name === "AbortError" || err.name === "TimeoutError")
      ) {
        throw err;
      }
      if (isRetryable && attempt < maxRetries && err instanceof TypeError) {
        await sleepMs(attempt === 0 ? 600 : 1500);
        continue;
      }
      throw err;
    }
  }
  throw lastErr;
}

export const api = {
  // Health
  getHealth: () => request<HealthStatus>("/api/v1/health"),

  // Assets
  getAssets: () => request<Asset[]>("/api/v1/assets"),
  getAsset: (assetId: string) =>
    request<Asset>(`/api/v1/assets/${encodeURIComponent(assetId)}`),
  createAsset: (data: {
    asset_id?: string | null;
    name: string;
    nominal_rpm?: number | null;
    expected_fps?: number | null;
    default_target_roi?: ROI | null;
    default_anchor_roi?: ROI | null;
    scale_calibration?: ScaleCalibration | null;
  }) =>
    request<Asset>("/api/v1/assets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  updateAsset: (
    assetId: string,
    data: {
      name?: string;
      nominal_rpm?: number | null;
      expected_fps?: number | null;
      target_roi?: ROI | null;
      anchor_roi?: ROI | null;
      scale_calibration?: ScaleCalibration | null;
    },
  ) =>
    request<Asset>(`/api/v1/assets/${encodeURIComponent(assetId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  deleteAsset: (assetId: string) =>
    request<{ status: string; asset_id: string }>(
      `/api/v1/assets/${encodeURIComponent(assetId)}`,
      {
        method: "DELETE",
      },
    ),

  // Presets & Video Previews
  getPresets: () => request<Preset[]>("/api/v1/videos/presets"),
  getPreview: (params: { preset_id?: string; upload_id?: string; file?: File }) => {
    if (params.file) {
      const fd = new FormData();
      fd.append("file", params.file);
      return request<VideoPreview>("/api/v1/videos/preview", {
        method: "POST",
        body: fd,
      });
    }
    return request<VideoPreview>("/api/v1/videos/preview", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset_id: params.preset_id,
        upload_id: params.upload_id,
      }),
    });
  },
  checkROIs: (data: {
    target_roi: ROI;
    anchor_roi: ROI;
    preset_id?: string | null;
    upload_id?: string | null;
  }) =>
    request<CheckROIsResult>("/api/v1/videos/check-rois", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  grabStreamSnapshot: (data: { stream_url: string; timeout_s?: number }) =>
    request<VideoPreview>("/api/v1/videos/stream-snapshot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  // Sessions
  getActiveSession: async () => {
    try {
      return await request<{
        active?: boolean;
        session_id?: string | null;
        [key: string]: unknown;
      }>("/api/v1/sessions/active");
    } catch (e: unknown) {
      if (e instanceof ApiError && e.status === 404) return null;
      throw e;
    }
  },
  getSession: (sessionId: string) =>
    request<Record<string, unknown>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}`,
    ),
  startSession: (data: {
    source_type: "browser_webcam" | "video_replay" | "rtsp_stream";
    target_roi: ROI;
    anchor_roi: ROI;
    asset_id?: string | null;
    preset_id?: string | null;
    upload_id?: string | null;
    stream_url?: string | null;
    playback_rate?: number;
    loop?: boolean;
    fps_override?: number | null;
    nperseg?: number;
    min_texture_std?: number;
    min_response?: number;
    scale_calibration?: ScaleCalibration | null;
  }) =>
    request<Record<string, unknown>>("/api/v1/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  recalibrateSession: (sessionId: string) =>
    request<Record<string, unknown>>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/recalibrate`,
      {
        method: "POST",
      },
    ),
  stopSession: (sessionId: string) =>
    request<SessionReport>(
      `/api/v1/sessions/${encodeURIComponent(sessionId)}/stop`,
      {
        method: "POST",
      },
    ),

  // Runs
  getRuns: (params?: { asset_id?: string; status?: string }) => {
    const q = new URLSearchParams();
    if (params?.asset_id) q.set("asset_id", params.asset_id);
    if (params?.status) q.set("status", params.status);
    const qs = q.toString();
    return request<RunItem[]>(`/api/v1/runs${qs ? `?${qs}` : ""}`);
  },
  getRun: (runId: string) =>
    request<Record<string, unknown>>(`/api/v1/runs/${encodeURIComponent(runId)}`),
  analyzeRun: (data: {
    file?: File;
    preset_id?: string;
    upload_id?: string;
    target_roi: ROI;
    anchor_roi: ROI;
    asset_id?: string | null;
    fps_override?: number | null;
    nperseg?: number;
    scale_calibration?: ScaleCalibration | null;
  }) => {
    if (data.file) {
      const fd = new FormData();
      fd.append("file", data.file);
      fd.append("target_roi", JSON.stringify(data.target_roi));
      fd.append("anchor_roi", JSON.stringify(data.anchor_roi));
      if (data.asset_id) fd.append("asset_id", data.asset_id);
      if (data.fps_override) fd.append("fps_override", String(data.fps_override));
      if (data.nperseg) fd.append("nperseg", String(data.nperseg));
      if (data.scale_calibration) {
        fd.append("scale_calibration", JSON.stringify(data.scale_calibration));
      }
      return request<Record<string, unknown>>("/api/v1/runs/analyze", {
        method: "POST",
        body: fd,
      });
    }
    return request<Record<string, unknown>>("/api/v1/runs/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset_id: data.preset_id,
        upload_id: data.upload_id,
        target_roi: data.target_roi,
        anchor_roi: data.anchor_roi,
        asset_id: data.asset_id,
        fps_override: data.fps_override,
        nperseg: data.nperseg,
        scale_calibration: data.scale_calibration ?? null,
      }),
    });
  },

  // Baselines
  getBaselines: (assetId?: string) => {
    const qs = assetId ? `?asset_id=${encodeURIComponent(assetId)}` : "";
    return request<BaselineSummary[]>(`/api/v1/baselines${qs}`);
  },
  buildBaseline: (data: {
    asset_id: string;
    run_ids: string[];
    require_valid_axes?: string[];
  }) =>
    request<BaselineSummary>("/api/v1/baselines/build", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  // Local AI Fault-Mechanism Diagnostics
  getDiagnosticsModelCard: () =>
    request<ModelCardInfo>("/api/v1/diagnostics/model-card"),
  evaluateDiagnostics: (data: {
    run_id: string;
    baseline_run_id?: string | null;
    nominal_rpm_override?: number | null;
    force_evaluate?: boolean;
  }) =>
    request<DiagnosticResult>("/api/v1/diagnostics/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  evaluateLiveDiagnostics: (data: {
    session_id: string;
    baseline_run_id?: string | null;
    nominal_rpm_override?: number | null;
    force_evaluate?: boolean;
  }) =>
    request<DiagnosticResult>("/api/v1/diagnostics/evaluate-live", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  askDiagnosticsCopilot: (data: {
    diagnostic_result: DiagnosticResult;
    question: string;
    model?: string | null;
  }) =>
    request<DiagnosticCopilotResponse>("/api/v1/diagnostics/copilot", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  magnifyDiagnostics: (data: {
    run_id: string;
    harmonic_order?: number;
    target_freq_hz?: number | null;
    gain?: number;
    nominal_rpm_override?: number | null;
  }) =>
    request<MagnifyResult>("/api/v1/diagnostics/magnify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  magnifyPreset: (data: {
    preset_id?: string | null;
    upload_id?: string | null;
    harmonic_order?: number;
    target_freq_hz?: number | null;
    gain?: number;
    nominal_rpm_override?: number | null;
    fps_override?: number | null;
    target_roi?: ROI | null;
    anchor_roi?: ROI | null;
  }) =>
    request<MagnifyResult>("/api/v1/diagnostics/magnify-preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),
  analyzeDemoPreset: (data: { preset_id: DemoPresetId }) =>
    request<Record<string, unknown>>("/api/v1/runs/analyze-demo-preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  // -------------------------------------------------------------------------
  // PhaseSight V2 Multi-Sensor & Planar Calibration Endpoints (/api/...)
  // -------------------------------------------------------------------------

  calibrateIntrinsics: (data: {
    calibration_id: string;
    camera_id?: string;
    asset_id?: string | null;
    preset_id?: string | null;
    upload_id?: string | null;
    video_path?: string | null;
    frame_paths?: string[] | null;
    board_size?: [number, number];
    square_size_mm: number;
    max_views?: number;
    min_valid_views?: number;
    max_reprojection_rmse_px?: number;
    fix_k3?: boolean;
  }) =>
    request<import("./types").IntrinsicsCalibrationResponseV2>(
      "/api/calibrations/intrinsics",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      },
    ),

  calibratePlanar: (data: {
    calibration_id: string;
    asset_id?: string | null;
    image_points_px: Array<[number, number]>;
    world_points_mm: Array<[number, number]>;
    intrinsics_id?: string | null;
    max_reprojection_rmse_px?: number;
    physical_scale_rel_unc?: number | null;
    plane_label?: string;
  }) =>
    request<import("./types").PlanarCalibrationResponseV2>(
      "/api/calibrations/planar",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      },
    ),

  listCalibrations: (assetId?: string | null) => {
    const qs = assetId ? `?asset_id=${encodeURIComponent(assetId)}` : "";
    return request<import("./types").StoredCalibrationV2[]>(
      `/api/calibrations${qs}`,
    );
  },

  getCalibration: (calibrationId: string) =>
    request<import("./types").StoredCalibrationV2>(
      `/api/calibrations/${encodeURIComponent(calibrationId)}`,
    ),

  previewMeshTexture: (data: {
    preset_id?: string | null;
    upload_id?: string | null;
    video_path?: string | null;
    image_base64?: string | null;
    frame_index?: number;
    sensors: Array<{
      sensor_id: string;
      bbox_xywh: [number, number, number, number];
    }>;
  }) =>
    request<import("./types").TexturePreviewResponseV2>(
      "/api/mesh/preview-texture",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      },
    ),

  runMeshInspection: (data: {
    run_id?: string | null;
    asset_id?: string | null;
    preset_id?: string | null;
    upload_id?: string | null;
    video_path?: string | null;
    sensors: import("./types").VirtualSensorSpecV2[];
    calibration_id?: string | null;
    calibration?: import("./types").CameraCalibrationV2 | null;
    spatial_baseline_id?: string | null;
    nominal_rpm?: number | null;
    fps_override?: number | null;
    nperseg?: number;
    shutter_mode?: import("./types").ShutterModeV2;
    exposure_us?: number | null;
    row_readout_us?: number | null;
    ods_frequencies_hz?: number[] | null;
    auto_expand_subset?: boolean;
    min_zncc?: number;
    min_valid_frame_fraction?: number;
    sensor_groups?: Record<string, string> | null;
    machine_type?: "ROTATING" | "STRUCTURAL";
    force_evaluate?: boolean;
  }) =>
    request<import("./types").StoredMeshRunV2>("/api/runs/mesh", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  listMeshRuns: (params?: { asset_id?: string | null; limit?: number }) => {
    const query = new URLSearchParams();
    if (params?.asset_id) query.set("asset_id", params.asset_id);
    if (params?.limit) query.set("limit", String(params.limit));
    const qs = query.toString() ? `?${query.toString()}` : "";
    return request<import("./types").StoredMeshRunV2[]>(`/api/runs/mesh${qs}`);
  },

  deleteMeshRun: (runId: string) =>
    request<{ deleted: boolean; run_id: string }>(
      `/api/runs/mesh/${encodeURIComponent(runId)}`,
      { method: "DELETE" },
    ),

  clearMeshRuns: (params?: { asset_id?: string | null; preserve_pinned_baselines?: boolean }) => {
    const query = new URLSearchParams();
    if (params?.asset_id) query.set("asset_id", params.asset_id);
    if (params?.preserve_pinned_baselines !== undefined) {
      query.set("preserve_pinned_baselines", String(params.preserve_pinned_baselines));
    }
    const qs = query.toString() ? `?${query.toString()}` : "";
    return request<{ deleted_count: number; preserve_pinned_baselines: boolean }>(
      `/api/runs/mesh${qs}`,
      { method: "DELETE" },
    );
  },

  getMeshRun: (runId: string) =>
    request<import("./types").StoredMeshRunV2>(
      `/api/runs/mesh/${encodeURIComponent(runId)}`,
    ),

  getMeshOds: (
    runId: string,
    params?: {
      freq_hz?: number | null;
      reference_sensor_id?: string | null;
      min_coherence?: number;
    },
  ) => {
    const query = new URLSearchParams();
    if (params?.freq_hz != null) query.set("freq_hz", String(params.freq_hz));
    if (params?.reference_sensor_id) {
      query.set("reference_sensor_id", params.reference_sensor_id);
    }
    if (params?.min_coherence != null) {
      query.set("min_coherence", String(params.min_coherence));
    }
    const qs = query.toString() ? `?${query.toString()}` : "";
    return request<import("./types").OdsQueryResponseV2>(
      `/api/runs/mesh/${encodeURIComponent(runId)}/ods${qs}`,
    );
  },

  createSpatialBaseline: (data: {
    baseline_id?: string | null;
    asset_id: string;
    sensor_ids?: string[] | null;
    reference_ods_by_freq?: Record<string, import("./types").OdsResultV2> | null;
    run_id?: string | null;
    mac_alert_threshold?: number;
    amp_ratio_alert_threshold?: number;
    notes?: string;
  }) =>
    request<import("./types").StoredSpatialBaselineV2>("/api/baselines/spatial", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    }),

  listSpatialBaselines: (assetId?: string | null) => {
    const qs = assetId ? `?asset_id=${encodeURIComponent(assetId)}` : "";
    return request<import("./types").StoredSpatialBaselineV2[]>(
      `/api/baselines/spatial${qs}`,
    );
  },

  startMeshSession: (data: import("./types").MeshSessionStartRequestV2) =>
    request<import("./types").MeshSessionStartResponseV2>(
      "/api/v1/sessions/mesh/start",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(data),
      },
    ),

  getMeshSession: (sessionId: string) =>
    request<import("./types").MeshTelemetryPacketV2>(
      `/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}`,
    ),

  recalibrateMeshSession: (sessionId: string) =>
    request<{ status: string; session_id: string }>(
      `/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/recalibrate`,
      { method: "POST" },
    ),

  setMeshOdsFreq: (sessionId: string, freqHz: number | null) =>
    request<{
      session_id: string;
      pinned_ods_freq_hz: number | null;
      telemetry: import("./types").MeshTelemetryPacketV2;
    }>(`/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/ods-freq`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ freq_hz: freqHz }),
    }),

  captureMeshSnapshot: (sessionId: string) =>
    request<import("./types").MeshSnapshotResponseV2>(
      `/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/snapshot`,
      { method: "POST" },
    ),

  stopMeshSession: (sessionId: string, persistRun = true) =>
    request<import("./types").MeshSessionStopResponseV2>(
      `/api/v1/sessions/mesh/${encodeURIComponent(sessionId)}/stop`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ persist_run: persistRun }),
      },
    ),

  stopActiveSession: () =>
    request<{
      stopped: boolean;
      mode: string | null;
      session_id: string | null;
      state: string;
    }>("/api/v1/sessions/stop-active", { method: "POST" }),

  // V3 Spatial Metrology, AutoMesh, VibeField, Transient Campbell & Disturbance Lab
  proposeAutoMesh: (payload: import("./types").AutoMeshProposeRequestV3) =>
    request<import("./types").AutoMeshProposalV3>("/api/automesh/propose", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  computeRunVibeField: (runId: string, payload: import("./types").VibeFieldRequestV3 = {}) =>
    request<import("./types").VibeFieldResultV3>(
      `/api/runs/mesh/${encodeURIComponent(runId)}/vibefield`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    ),

  analyzeTransient: (payload: import("./types").TransientAnalyzeRequestV3) =>
    request<import("./types").TransientAnalyzeResponseV3>("/api/transient/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  extractTransientOdsSlice: (payload: import("./types").TransientOdsSliceRequestV3) =>
    request<import("./types").TransientOdsSliceResponseV3>("/api/transient/ods-slice", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  runDisturbanceLab: (payload: import("./types").DisturbanceLabRunRequestV3) =>
    request<import("./types").DisturbanceLabResponseV3>("/api/disturbance-lab/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
};

export function getVideoStreamUrl(params: {
  presetId?: string | null;
  uploadId?: string | null;
}): string | null {
  const qs = new URLSearchParams();
  if (params.uploadId) {
    qs.set("upload_id", params.uploadId);
    qs.set("client_id", getPhaseSightClientId());
  } else if (params.presetId) {
    qs.set("preset_id", params.presetId);
  } else {
    return null;
  }
  return `${API_BASE}/api/v1/videos/stream?${qs.toString()}`;
}

export {
  buildFocusedChannelTelemetry,
  computeWelchSpectralMetrics,
  computeWindowedFftSpectrum,
  connectMeshProgressSocket,
  downloadMeshAuditBundle,
  fetchMeshDisplacementsFromBundle,
  previewMeshTextureWithFile,
} from "./meshBundle";
export type { ParsedMeshDisplacements } from "./meshBundle";
