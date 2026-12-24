export interface ROI {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ScaleCalibration {
  pixel_distance: number;
  physical_mm: number;
  mm_per_px: number;
  reference_label?: string;
  point_a?: [number, number] | null;
  point_b?: [number, number] | null;
}

export interface Asset {
  asset_id: string;
  name: string;
  nominal_speed_rpm?: number | null;
  nominal_rpm?: number | null;
  expected_fps?: number | null;
  default_target_roi?: ROI | null;
  default_anchor_roi?: ROI | null;
  scale_calibration?: ScaleCalibration | null;
  created_at: string;
  baseline_count?: number;
  run_count?: number;
  active_baseline?: BaselineSummary | null;
}

export interface Preset {
  preset_id: string;
  label: string;
  category: "real_benchmark" | "synthetic_validation" | "rotor_benchmark" | string;
  machine_type?: "ROTATING" | "STRUCTURAL";
  rel_path: string;
  exists: boolean;
  recommended_fps_override?: number | null;
  recommended_playback_rate?: number | null;
  recommended_nperseg?: number | null;
  recommended_exposure_us?: number | null;
  recommended_nominal_rpm?: number | null;
  default_target_roi?: ROI | null;
  default_anchor_roi?: ROI | null;
  default_sensors?: VirtualSensorSpecV2[] | null;
  default_calibration?: CameraCalibrationV2 | null;
  description: string;
}

export interface VideoPreview {
  frame_width?: number;
  frame_height?: number;
  fps?: number;
  total_frames?: number;
  preview_image_base64?: string;
  width?: number;
  height?: number;
  container_fps?: number;
  frame_count?: number;
  preview_png_base64?: string;
  duration_s?: number;
  recommended_fps_override?: number | null;
  default_target_roi?: ROI | null;
  default_anchor_roi?: ROI | null;
  preset_id?: string | null;
  upload_id?: string | null;
}

export interface CheckROIsResult {
  valid: boolean;
  target_std?: number;
  anchor_std?: number;
  target_texture_std?: number;
  anchor_texture_std?: number;
  overlap?: boolean;
  errors: string[];
}

export interface SpectralMetrics {
  dominant_frequency_hz: number;
  dominant_period_s?: number;
  rms_displacement_px: number;
  rms_displacement_mm?: number | null;
  rms_displacement_um?: number | null;
  estimated_velocity_mm_s?: number | null;
  peak_to_median_db: number;
  second_harmonic_ratio?: number | null;
  signal_quality: "VALID" | "LOW_SIGNAL" | "CONTAMINATED" | string;
  usable_max_hz?: number;
  nyquist_hz?: number;
  frequencies?: number[];
  psd?: number[];
  frequency_resolution_hz?: number;
}

export interface BaselineFeatureZ {
  feature_name: string;
  current_value: number;
  median_baseline: number;
  mad_scaled: number;
  z_score: number;
}

export interface BaselineDeviationDetail {
  feature_name: string;
  axis: string;
  current_value?: number | null;
  baseline_median?: number | null;
  baseline_mad?: number | null;
  z_robust?: number | null;
  is_trigger?: boolean;
  notes?: string;
}

export interface BaselineAssessment {
  baseline_id: string;
  overall_status: "NORMAL" | "REVIEW" | "LOW_CONFIDENCE" | string;
  status?: string;
  max_z_score: number;
  z_scores?: Record<string, number>;
  triggered_features?: string[];
  trigger_features?: string[];
  deviations?: Record<string, BaselineDeviationDetail>;
  reasons?: string[];
  interpretation?: string;
  x_features?: BaselineFeatureZ[];
  y_features?: BaselineFeatureZ[];
  warnings?: string[];
}

export interface RollingUpdate {
  message_type: "rolling_update";
  session_id: string;
  seq: number;
  state: "CREATED" | "BUFFERING" | "WARMING_UP" | "ACTIVE" | "DEGRADED" | string;
  warmup_progress?: {
    filled_samples: number;
    required_samples: number;
    percentage: number;
  } | null;
  measured_fps?: number | null;
  timebase_source?: string | null;
  timing_status?: string | null;
  jitter_ratio?: number | null;
  dropped_frames?: number | null;
  x_metrics?: SpectralMetrics | null;
  y_metrics?: SpectralMetrics | null;
  baseline_assessment?: BaselineAssessment | null;
  scale_calibration?: ScaleCalibration | null;
  warnings: string[];
  mean_target_response?: number | null;
  mean_anchor_response?: number | null;
  timestamp: number;
}

export interface TraceSample {
  t: number;
  rel_dx_px: number;
  rel_dy_px: number;
  target_corr?: number;
  anchor_corr?: number;
  raw_target_dx?: number;
  raw_target_dy?: number;
  raw_anchor_dx?: number;
  raw_anchor_dy?: number;
}

export interface TraceBatch {
  message_type: "trace_batch";
  session_id: string;
  samples: TraceSample[];
}

export interface TelemetrySnapshot {
  message_type?: "snapshot";
  type?: "snapshot";
  session_id: string;
  state?: string;
  source_type?: string;
  fps_override?: number | null;
  target_roi?: ROI;
  anchor_roi?: ROI;
  recent_samples: TraceSample[];
  latest_update?: RollingUpdate | null;
}

export interface SessionReport {
  session_id: string;
  run_id?: string | null;
  asset_id?: string | null;
  source_type: string;
  duration_s: number;
  frames_analysed: number;
  measured_fps: number;
  timebase_source: string;
  temporal_stability?: {
    status: string;
    median_dt_s?: number;
    jitter_ratio?: number;
    dropped_frames_count?: number;
  } | null;
  x_metrics?: SpectralMetrics | null;
  y_metrics?: SpectralMetrics | null;
  baseline_assessment?: BaselineAssessment | null;
  scale_calibration?: ScaleCalibration | null;
  disclosures?: {
    measurement_units: string;
    optical_method: string;
    bandwidth_disclosure: string;
    screening_purpose_only: boolean;
  } | null;
  diagnostic_result?: DiagnosticResult | null;
}

export interface RunItem {
  run_id: string;
  asset_id: string;
  mode: string;
  timestamp: string;
  fps: number;
  duration_s: number;
  x_frequency_hz?: number | null;
  y_frequency_hz?: number | null;
  x_dominant_frequency_hz?: number | null;
  y_dominant_frequency_hz?: number | null;
  x_rms_px?: number | null;
  y_rms_px?: number | null;
  x_signal_quality?: string | null;
  y_signal_quality?: string | null;
  source_type?: string;
  status: "NORMAL" | "REVIEW" | "LOW_CONFIDENCE" | "UNASSESSED" | string;
  summary?: Record<string, unknown>;
}

export interface BaselineAxisStats {
  dominant_frequency_hz_median: number;
  dominant_frequency_hz_mad: number;
  rms_displacement_px_median: number;
  rms_displacement_px_mad: number;
  peak_to_median_db_median: number;
  peak_to_median_db_mad: number;
  second_harmonic_ratio_median?: number | null;
  second_harmonic_ratio_mad?: number | null;
}

export interface BaselineSummary {
  baseline_id: string;
  asset_id: string;
  created_at: string;
  run_ids: string[];
  x_baseline?: BaselineAxisStats | null;
  y_baseline?: BaselineAxisStats | null;
}

export type DiagnosticStatus =
  | "MEASUREMENT_REJECTED"
  | "OUTSIDE_ENVELOPE"
  | "WITHIN_BASELINE"
  | "UNKNOWN_FAULT_PATTERN"
  | "MECHANISM_UNCERTAIN"
  | "CANDIDATE_MECHANISMS";

export interface DiagnosticPhysicalEvidence {
  delta_1x_db?: number | null;
  delta_2x_db?: number | null;
  delta_3x_db?: number | null;
  delta_4x_db?: number | null;
  delta_sub_db?: number | null;
  delta_half_orders_db?: number | null;
  delta_broadband_db?: number | null;
  delta_2x_minus_1x_db?: number | null;
  delta_3x_minus_1x_db?: number | null;
  elevated_harmonic_count?: number | null;
  prominence_1x_db?: number | null;
  refined_1x_hz?: number | null;
  observability_tier?: "TIER_2X" | "TIER_3X" | "TIER_4X" | string | null;
  axis_used?: string | null;
  axis_anisotropy_ratio?: number | null;
  anchor_status?: string | null;
  nominal_rpm?: number | null;
  f_usable_hz?: number | null;
}

export interface DiagnosticCandidateMechanism {
  mechanism: string;
  label: string;
  probability: number;
}

export interface EvidenceDeltaRow {
  feature: string;
  label: string;
  delta_db: number;
  sensitivity_delta_prob?: number | null;
}

export interface EvidenceGatesSummary {
  physics_gate: "PASS" | "LOCKED" | string;
  envelope_ood_gate: "PASS" | "LOCKED" | "PENDING" | "ABSTAINED" | "BYPASSED" | string;
  ensemble_gate: "ACTIVE" | "LOCKED" | "ABSTAINED" | "WITHIN_BASELINE" | string;
  tier?: string | null;
  knn_distance?: number | null;
  knn_threshold?: number | null;
  top_prob?: number | null;
  margin?: number | null;
  min_prob?: number | null;
  min_margin?: number | null;
}

export interface EvidenceReasoning {
  gates: EvidenceGatesSummary;
  sensitivity_method?: string;
  delta_rows: EvidenceDeltaRow[];
  why_ranked: string;
  what_challenges: string;
}

export interface NextInspectionAction {
  priority: "BLOCKER" | "RECOMMENDED" | "VERIFY" | string;
  code: string;
  title: string;
  detail: string;
  unlocks: string;
  ui_action?: "save_baseline" | "open_calibrate" | "open_settings" | null;
}

export interface DiagnosticModelEvidence {
  model_architecture: string;
  model_source: string;
  candidate_mechanisms: DiagnosticCandidateMechanism[];
  abstention_label: string;
  abstention_reason: string;
  inference_ms: number;
  knn_distance?: number | null;
  scope_disclosure: string;
  evidence_reasoning?: EvidenceReasoning | null;
}

export interface DiagnosticResult {
  status: DiagnosticStatus | string;
  physical_evidence: DiagnosticPhysicalEvidence;
  model_evidence: DiagnosticModelEvidence;
  recommended_inspection: string;
  run_id?: string | null;
  reference_source?: string | null;
  reference_id?: string | null;
  baseline_status?: string | null;
  forced_evaluation?: boolean;
  baseline_z_scores?: Record<string, number> | null;
}

export interface ModelCardInfo {
  schema_version?: string;
  selected_model: string;
  artifact_loaded: boolean;
  model_source: string;
  artifact_size_kb?: number | null;
  supported_tiers?: string[];
  cpu_latency_ms_per_sample?: Record<string, number>;
  experiment_1_shootout?: Record<string, unknown>;
  experiment_2_transfer_and_ood?: Record<string, unknown>;
  experiment2c_qasim_cold?: Record<string, unknown>;
  limitations?: string[];
}

export interface DiagnosticCopilotResponse {
  available: boolean;
  model: string;
  ollama_url?: string;
  answer: string;
  deterministic_fallback?: string;
  detail?: string;
}

export type DemoPresetId =
  | "misalignment_fault"
  | "camera_shake_refusal"
  | "industrial_rotor_1000";

export interface MagnifyResult {
  run_id?: string;
  preset_id?: string;
  media_data_url: string;
  mime_type: string;
  target_freq_hz: number;
  harmonic_order: number;
  gain: number;
  frames_rendered: number;
  render_ms: number;
  stabilized: boolean;
  fps_used?: number;
  quarantine_note: string;
}

export interface HealthStatus {
  status: string;
  python_version: string;
  versions: {
    numpy: string;
    scipy: string;
    cv2: string;
    fastapi: string;
  };
  active_session_id?: string | null;
  storage_ready: boolean;
  asset_count: number;
  run_count: number;
  model_loaded?: boolean;
  architecture?: string;
  hosted_demo_mode?: boolean;
}

// ---------------------------------------------------------------------------
// PhaseSight V2 Types (Virtual Sensor Mesh, Planar Calibration, ODS, Diagnostics)
// ---------------------------------------------------------------------------

export type ShutterModeV2 = "GLOBAL" | "ROLLING" | "UNKNOWN";

export interface AcquisitionMetadataV2 {
  camera_id: string;
  width: number;
  height: number;
  nominal_fps: number;
  measured_fps: number;
  timestamp_jitter_ratio: number;
  dropped_frame_fraction: number;
  shutter_mode: ShutterModeV2;
  exposure_us?: number | null;
  row_readout_us?: number | null;
}

export type CalibrationLevelV2 = "PIXEL_ONLY" | "SCALAR_LEGACY" | "PLANAR_CALIBRATED";

export interface CameraCalibrationV2 {
  calibration_id: string;
  level: CalibrationLevelV2;
  camera_matrix_k?: number[][] | null;
  dist_coeffs?: number[] | null;
  homography_px_to_mm?: number[][] | null;
  scalar_mm_per_px?: number | null;
  reprojection_rmse_px?: number | null;
  physical_scale_rel_unc?: number | null;
  plane_label: string;
}

export interface StoredCalibrationV2 {
  calibration_id: string;
  asset_id: string | null;
  level: CalibrationLevelV2;
  calibration: CameraCalibrationV2;
  created_at: string;
}

export interface PlanarCalibrationResponseV2 {
  calibration: CameraCalibrationV2;
  sample_jacobian_mm_per_px: number[][];
  sample_scale_mm_per_px: number;
  stored: StoredCalibrationV2;
}

export interface IntrinsicsCalibrationResponseV2 {
  calibration: CameraCalibrationV2;
  reprojection_rmse_px: number | null;
  stored: StoredCalibrationV2;
}

export type SensorRoleV2 = "TARGET" | "STATIC_ANCHOR";
export type TrackerAlgoV2 = "AUTO" | "ICGN_2D" | "DIRECTIONAL_1D" | "UPSAMPLED_ZNCC" | "PYRLK";
export type DofModeV2 = "2D_FULL" | "1D_DIRECTIONAL" | "REJECTED";
export type PlaneRelationV2 = "COPLANAR_VERIFIED" | "OFF_PLANE_KNOWN_DEPTH" | "UNKNOWN_DEPTH";

export interface VirtualSensorSpecV2 {
  sensor_id: string;
  label: string;
  role: SensorRoleV2;
  asset_id: string;
  bbox_xywh: [number, number, number, number];
  ref_center_px: [number, number];
  tracker_algo: TrackerAlgoV2;
  dof_mode: DofModeV2;
  valid_axis_unit?: [number, number] | null;
  plane_relation: PlaneRelationV2;
  depth_ratio_za_over_zt?: number | null;
  physical_pos_mm?: [number, number] | null;
  local_jacobian_mm_per_px?: number[][] | null;
}

export type TextureClassificationV2 =
  | "ICGN_2D"
  | "DIRECTIONAL_1D"
  | "REJECTED_LOW_TEXTURE"
  | "REJECTED_SATURATED";

export interface TexturePreviewItemV2 {
  sensor_id: string;
  bbox_xywh: [number, number, number, number];
  classification: TextureClassificationV2;
  dof_mode: DofModeV2;
  lambda_1: number;
  lambda_2: number;
  kappa: number;
  sssig: number;
  saturation_fraction: number;
  e1: [number, number] | null;
  e2: [number, number] | null;
  unobservable_axis_reason: string | null;
  tau_1d: number;
  tau_2d: number;
}

export interface TexturePreviewResponseV2 {
  frame_width: number;
  frame_height: number;
  sensors: TexturePreviewItemV2[];
}

export type CalibrationStateV2 = "CALIBRATED_PLANAR" | "CALIBRATED_SCALAR_LEGACY" | "PIXEL_ONLY";
export type ValidityStateV2 = "VALID" | "DEGRADED" | "REJECTED";
export type UncertaintyStateV2 =
  | "EMPIRICALLY_VALIDATED"
  | "MODEL_ESTIMATED_UNVALIDATED"
  | "INSUFFICIENT_EVIDENCE";

export interface FrequencyEnvelopeV2 {
  f_min_hz: number;
  f_max_hz: number;
  nyquist_hz: number;
  limiting_factor: "NYQUIST_GUARD" | "EXPOSURE_SINC" | "JITTER" | "ROLLING_SHUTTER_PHASE";
  phase_f_max_hz: number | null;
  exposure_attenuation_quantified: boolean;
}

export interface UncertaintyBudgetV2 {
  u_tracking_px: number;
  u_ego_residual_px: number;
  u_parallax_px: number;
  u_calibration_rel: number;
  u_combined_disp_mm: number | null;
  u_expanded_95_disp_mm: number | null;
  k_factor: number;
  dof_effective: number;
}

export interface MeasurementValidityV2 {
  calibration_state: CalibrationStateV2;
  validity_state: ValidityStateV2;
  uncertainty_state: UncertaintyStateV2;
  frequency_envelope: FrequencyEnvelopeV2;
  permitted_analyses: string[];
  reasons: string[];
}

export interface OdsResultV2 {
  frequency_hz: number;
  order_multiple: number | null;
  reference_sensor_id: string;
  sensor_ids: string[];
  amplitudes: number[];
  phases_deg: number[];
  phase_unc_deg: (number | null)[];
  coherences: number[];
  valid_mask: boolean[];
  baseline_mac: number | null;
  amplitude_ratio_vs_baseline: number | null;
}

export interface OdsQueryResponseV2 {
  run_id: string;
  ods: OdsResultV2;
  coherence_matrix: number[][];
  df_hz: number;
  enbw_hz: number;
  n_segments_eff: number;
  validity_state: ValidityStateV2 | null;
}

export interface PhysicalEvidenceItemV2 {
  indicator_name: string;
  value: number | null;
  uncertainty: number | null;
  unit: string;
  interpretation: string;
  supports: string[];
  contradicts: string[];
}

export interface FaultHypothesisV2 {
  hypothesis_id: string;
  label: string;
  confidence_tier: "LOW" | "MODERATE" | "HIGH";
  supporting_evidence: string[];
  contradicting_evidence: string[];
  required_verification: string;
}

export interface StructuralModePeakV2 {
  rank: number;
  freq_hz: number;
  prominence_db: number;
}

export interface SpatialPhysicsReportV2 {
  status:
    | "EVIDENCE_AVAILABLE"
    | "HEALTHY_CONSISTENT"
    | "INSUFFICIENT_MEASUREMENT_VALIDITY"
    | "SINGLE_CHANNEL_LIMITED";
  machine_type?: "ROTATING" | "STRUCTURAL";
  indicators: PhysicalEvidenceItemV2[];
  hypotheses: FaultHypothesisV2[];
  structural_modes?: StructuralModePeakV2[];
  caveats: string[];
}

export interface TwoLayerDiagnosticResultV2 {
  machine_type?: "ROTATING" | "STRUCTURAL";
  layer1_physics: SpatialPhysicsReportV2;
  layer2_ml: (DiagnosticResult & {
    provenance_tag?: string;
    primary_sensor_id?: string | null;
  }) | null;
  validity_summary: MeasurementValidityV2 | Record<string, unknown>;
  next_inspection_plan?: NextInspectionAction[];
}

export interface SensorAxisSummaryV2 {
  dominant_frequency_hz: number | null;
  rms_displacement_px: number;
  peak_to_median_db: number | null;
  signal_quality: string;
  rms_displacement_mm?: number;
  rms_displacement_um?: number;
}

export interface MeshSensorSummaryEntryV2 {
  spec: VirtualSensorSpecV2;
  texture_score: TexturePreviewItemV2;
  unobservable_axis_reason: string | null;
  valid_frame_fraction: number;
  max_invalid_gap_frames: number;
  mean_valid_zncc: number;
  contaminated_anchor: boolean;
  spectrum_status: string;
  x_axis: SensorAxisSummaryV2 | null;
  y_axis: SensorAxisSummaryV2 | null;
}

export interface MeshRunSummaryV2 {
  video?: string;
  machine_type?: "ROTATING" | "STRUCTURAL";
  fps_used: number;
  frames_analysed: number;
  duration_s: number;
  timestamp_source?: string;
  acquisition_metadata: AcquisitionMetadataV2;
  frequency_envelope: FrequencyEnvelopeV2;
  temporal_stability: Record<string, unknown>;
  calibration: CameraCalibrationV2 | null;
  ego_motion: Record<string, unknown>;
  measurement_validity: MeasurementValidityV2;
  uncertainty_budgets: Record<string, UncertaintyBudgetV2>;
  metrology_summary: Record<string, unknown>;
  ods_units: "mm" | "px" | null;
  ods_results: OdsResultV2[];
  csd_summary: {
    sensor_ids: string[];
    df_hz: number;
    enbw_hz: number;
    n_segments_eff: number;
    channel_valid: boolean[];
  } | null;
  target_sensor_ids: string[];
  sensors: MeshSensorSummaryEntryV2[];
}

export interface StoredMeshRunV2 {
  run_id: string;
  asset_id: string | null;
  calibration_id: string | null;
  spatial_baseline_id: string | null;
  schema_version: string;
  timestamp: string;
  video_path: string;
  sensor_count: number;
  validity: MeasurementValidityV2;
  ods_results: OdsResultV2[];
  diagnostics_v2: TwoLayerDiagnosticResultV2 | null;
  summary: MeshRunSummaryV2;
  npz_rel_path: string | null;
}

export interface SpatialBaselineV2 {
  baseline_id: string;
  asset_id: string;
  sensor_ids: string[];
  sensor_layout_hash: string;
  reference_ods_by_freq: Record<string, OdsResultV2>;
  mac_alert_threshold: number;
  amp_ratio_alert_threshold: number;
  freq_shift_alert_threshold?: number;
  notes: string;
  created_at: string;
}

export interface StoredSpatialBaselineV2 {
  baseline_id: string;
  asset_id: string;
  sensor_layout_hash: string;
  spatial_baseline: SpatialBaselineV2;
  created_at: string;
}

export interface MeshProgressEventV2 {
  run_id: string;
  stage: string;
  frame_idx: number;
  total_frames: number;
  eta_s: number | null;
}

export type MeshLiveSourceTypeV2 = "browser_webcam" | "replay" | "rtsp";

export interface MeshLiveTraceSampleV2 {
  t: number;
  channels: Record<string, [number, number, number, boolean]>;
}

export interface MeshTelemetrySensorV2 {
  sensor_id: string;
  label: string;
  role: SensorRoleV2;
  dof_mode: DofModeV2;
  classification: TextureClassificationV2 | null;
  ref_center_px: [number, number];
  bbox_xywh: [number, number, number, number];
  latest_disp_px: [number, number];
  latest_disp_mm: [number, number] | null;
  rms_px: number;
  rms_mm: number | null;
  dominant_freq_hz: number | null;
  synchronous_1x_frequency_hz: number | null;
  synchronous_1x_amplitude: number | null;
  zncc: number;
  mean_valid_zncc: number;
  signal_quality: string;
  valid_fraction: number;
  contaminated_anchor: boolean;
  u_expanded_95_disp_mm: number | null;
}

export interface MeshEgoMotionSummaryV2 {
  tier_used: string;
  anchor_rms_px: number;
  loao_rmse_px: number | null;
  contaminated_anchor_ids: string[];
  used_anchor_ids: string[];
  parallax_assessment?: {
    status: string;
    u_parallax_px: number;
    reasons: string[];
  };
}

export interface MeshLayer1SummaryV2 {
  status: string;
  top_hypothesis: FaultHypothesisV2 | null;
  caveats: string[];
}

export interface MeshTelemetryPacketV2 {
  session_id: string;
  state: string;
  seq: number;
  timestamp_utc: string;
  buffer_filled: number;
  buffer_capacity: number;
  required_warmup_samples: number;
  window_duration_s: number;
  valid_ratio: number;
  measured_fps: number;
  dropped_frames: number;
  jitter_ratio: number | null;
  timing_status: string;
  timebase_source: string;
  pinned_ods_freq_hz: number | null;
  active_ods_freq_hz: number | null;
  ods_units: "mm" | "px" | null;
  validity: MeasurementValidityV2;
  sensors: MeshTelemetrySensorV2[];
  ego_motion_summary: MeshEgoMotionSummaryV2;
  ods_live: OdsResultV2 | null;
  baseline_mac: number | null;
  layer1_status: string;
  layer1_summary: MeshLayer1SummaryV2 | null;
  warnings: string[];
  error_message: string | null;
}

export interface MeshSessionStartRequestV2 {
  session_id?: string | null;
  source_type: MeshLiveSourceTypeV2;
  sensors: VirtualSensorSpecV2[];
  preset_id?: string | null;
  upload_id?: string | null;
  video_path?: string | null;
  stream_url?: string | null;
  webcam_device_index?: number;
  calibration_id?: string | null;
  calibration?: CameraCalibrationV2 | null;
  spatial_baseline_id?: string | null;
  asset_id?: string | null;
  nominal_rpm?: number | null;
  expected_fps?: number;
  fps_override?: number | null;
  playback_rate?: number;
  loop?: boolean;
  buffer_capacity?: number;
  analysis_interval_s?: number;
  min_frame_stride?: number;
  nperseg_override?: number | null;
  shutter_mode?: ShutterModeV2;
  exposure_us?: number | null;
  row_readout_us?: number | null;
  auto_expand_subset?: boolean;
  min_zncc?: number;
  min_valid_frame_fraction?: number;
  pinned_ods_freq_hz?: number | null;
  sensor_groups?: Record<string, string> | null;
  force_replace?: boolean;
}

export interface MeshSessionStartResponseV2 {
  session_id: string;
  state: string;
  source_type: string;
  mode: "v2_mesh";
  sensor_count: number;
}

export interface MeshSnapshotResponseV2 {
  session_id: string;
  run_id?: string | null;
  status?: string;
  captured_at_utc?: string;
  summary?: MeshRunSummaryV2;
  ods_results?: OdsResultV2[];
  diagnostics_v2?: TwoLayerDiagnosticResultV2 | null;
  validity?: MeasurementValidityV2;
}

export interface MeshSessionStopResponseV2 {
  session_id: string;
  run_id: string | null;
  state: string;
  report: MeshSnapshotResponseV2;
}

// ============================================================================
// PhaseSight V3 Spatial Metrology, AutoMesh, VibeField, Campbell & Disturbance
// ============================================================================

export interface ProposedSensorCandidateV3 {
  spec: VirtualSensorSpecV2;
  texture_score: TexturePreviewItemV2;
  chosen_subset_size: number;
  blur_laplacian_var: number;
  estimated_crlb_px: number;
  preview_rms_px: number | null;
  requires_user_confirmation: boolean;
  selection_rationale: string;
}

export interface AutoMeshProposalV3 {
  frame_width: number;
  frame_height: number;
  targets: ProposedSensorCandidateV3[];
  anchors: ProposedSensorCandidateV3[];
  sensors: VirtualSensorSpecV2[];
  rejected_count: number;
  evaluated_grid_count: number;
  preview_frames_used: number;
  summary_notes: string[];
}

export interface AutoMeshProposeRequestV3 {
  preset_id?: string | null;
  upload_id?: string | null;
  video_path?: string | null;
  image_base64?: string | null;
  frame_start?: number;
  preview_frames?: number;
  max_targets?: number;
  max_anchors?: number;
  min_spacing_px?: number | null;
  candidate_subset_sizes?: number[];
  sigma_intensity?: number;
  crlb_target_px?: number;
  asset_id?: string;
  motion_threshold_px?: number;
}

export type VibeFieldStatusV3 =
  | "OK"
  | "INSUFFICIENT_VALID_SENSORS"
  | "COLLINEAR_1D_SUPPORT"
  | "BLOCKED_BY_METROLOGY_GATE";

export interface ShaftSpineNodeV3 {
  sensor_id: string;
  x: number;
  y: number;
  real: number;
  imag: number;
  amp: number;
  phase_deg: number;
}

export interface VibeFieldResultV3 {
  run_id?: string;
  status: VibeFieldStatusV3;
  frequency_hz: number;
  grid_width: number;
  grid_height: number;
  frame_width: number;
  frame_height: number;
  valid_sensor_ids: string[];
  sensor_positions_px: Record<string, [number, number]>;
  hull_vertices_px: [number, number][];
  amplitude_grid: (number | null)[][];
  real_grid: (number | null)[][];
  imag_grid: (number | null)[][];
  lono_rel_error: number | null;
  lono_method: string | null;
  lono_evaluated_count: number;
  baseline_diff_mag_grid: (number | null)[][] | null;
  baseline_amp_delta_grid: (number | null)[][] | null;
  shaft_spine_nodes?: ShaftSpineNodeV3[];
  disclosure_note: string;
  reasons: string[];
}

export interface VibeFieldRequestV3 {
  freq_hz?: number | null;
  grid_width?: number;
  grid_height?: number;
  baseline_run_id?: string | null;
  reference_sensor_id?: string | null;
  min_coherence?: number;
  interpolation_method?: "linear" | "cubic";
}

export interface MultipointStftResultV3 {
  freqs_hz: number[];
  times_s: number[];
  sensor_ids: string[];
  magnitude_spectrogram: number[][];
  ridge_freqs_hz: number[];
  ridge_amplitudes: number[];
  fs_hz: number;
  df_hz: number;
  dt_s: number;
  channel_valid: boolean[];
  overlap_frac: number;
  nperseg: number;
  stft_real?: number[][][];
  stft_imag?: number[][][];
}

export interface OrderCurveV3 {
  order_multiple: number;
  times_s: number[];
  rpms: number[];
  order_freqs_hz: number[];
  amplitudes: number[];
}

export interface ResonanceCrossingV3 {
  time_s: number;
  frequency_hz: number;
  amplitude: number;
  prominence_db: number;
  rpm: number | null;
  order_multiple: number | null;
  aligns_with_structural_ridge: boolean;
  note: string;
}

export interface CampbellResultV3 {
  mode: "TACHOMETER_ASSISTED" | "TACHOMETER_LESS_RIDGE_ESTIMATE";
  order_tracking_method: "STFT_RPM_SLICED_ORDER_TRACKING" | "RIDGE_TRACKING_ESTIMATE";
  mode_disclosure: string;
  times_s: number[];
  freqs_hz: number[];
  rpms_at_times: number[] | null;
  ridge_freqs_hz: number[];
  ridge_amplitudes: number[];
  structural_ridge_freqs_hz: number[];
  order_curves: OrderCurveV3[];
  candidate_crossings: ResonanceCrossingV3[];
}

export interface TransientAnalyzeRequestV3 {
  preset_id?: string | null;
  upload_id?: string | null;
  video_path?: string | null;
  sensors: VirtualSensorSpecV2[];
  calibration_id?: string | null;
  calibration?: CameraCalibrationV2 | null;
  fps_override?: number | null;
  shutter_mode?: ShutterModeV2;
  exposure_us?: number | null;
  row_readout_us?: number | null;
  nperseg?: number;
  overlap_frac?: number;
  f_max_hz?: number | null;
  rpm_trace_t_s?: number[] | null;
  rpm_trace_rpm?: number[] | null;
  orders?: number[];
  include_complex_stft?: boolean;
}

export interface TransientAnalyzeResponseV3 {
  transient_id: string;
  frames_analysed: number;
  fps_used: number;
  ods_units?: "mm" | "px";
  analysis_axis: "x" | "y";
  frame_width: number;
  frame_height: number;
  sensor_positions_px: Record<string, [number, number]>;
  measurement_validity: MeasurementValidityV2;
  ego_motion: Record<string, unknown>;
  stft: MultipointStftResultV3;
  campbell: CampbellResultV3;
}

export interface TransientOdsSliceRequestV3 {
  transient_id?: string | null;
  run_id?: string | null;
  preset_id?: string | null;
  upload_id?: string | null;
  video_path?: string | null;
  sensors?: VirtualSensorSpecV2[] | null;
  fps_override?: number | null;
  time_s: number;
  freq_hz: number;
  neighbor_time_bins?: number;
  reference_sensor_id?: string | null;
  min_coherence?: number;
  order_multiple?: number | null;
  grid_width?: number;
  grid_height?: number;
  interpolation_method?: "linear" | "cubic";
  nperseg?: number;
  overlap_frac?: number;
}

export interface TransientOdsSliceResponseV3 {
  time_s: number;
  freq_hz: number;
  ods: OdsResultV2;
  vibefield: VibeFieldResultV3;
}

export interface DisturbanceConfigV3 {
  camera_shake_px: number;
  camera_roll_deg: number;
  blur_sigma_px: number;
  lighting_flicker_amp: number;
  frame_drop_rate: number;
  rolling_shutter_row_us: number | null;
  seed?: number;
}

export type DisturbanceSweepParamV3 =
  | "camera_shake_px"
  | "camera_roll_deg"
  | "blur_sigma_px"
  | "lighting_flicker_amp"
  | "frame_drop_rate"
  | "rolling_shutter_row_us";

export interface DisturbanceLabRunRequestV3 {
  preset_id?: string | null;
  upload_id?: string | null;
  video_path?: string | null;
  sensors: VirtualSensorSpecV2[];
  calibration_id?: string | null;
  calibration?: CameraCalibrationV2 | null;
  fps_override?: number | null;
  nperseg?: number;
  nominal_rpm?: number | null;
  exposure_us?: number | null;
  max_frames?: number | null;
  config: DisturbanceConfigV3;
  sweep_param?: DisturbanceSweepParamV3 | null;
  sweep_values?: number[] | null;
}

export interface DisturbanceExperimentResultV3 {
  config: DisturbanceConfigV3;
  baseline_validity_state: ValidityStateV2;
  perturbed_validity_state: ValidityStateV2;
  baseline_reasons: string[];
  perturbed_reasons: string[];
  baseline_permitted_analyses: string[];
  perturbed_permitted_analyses: string[];
  baseline_valid_frame_fraction: number;
  perturbed_valid_frame_fraction: number;
  perturbed_mean_zncc: number | null;
  baseline_dominant_freq_hz: number | null;
  perturbed_dominant_freq_hz: number | null;
  freq_error_hz: number | null;
  rms_error_px: number | null;
  layer2_ml_status: string;
  baseline_layer2_ml_status: string;
  frames_kept: number;
  frames_total: number;
  preview_corrupted_jpeg_b64: string;
}

export interface OperatingBoundaryPointV3 {
  param_value: number;
  perturbed_validity_state: ValidityStateV2;
  layer2_ml_status: string;
  valid_frame_fraction: number;
  mean_valid_zncc: number | null;
  rms_error_px: number | null;
  freq_error_hz: number | null;
  reasons: string[];
}

export interface OperatingBoundaryCurveV3 {
  param_name: DisturbanceSweepParamV3;
  points: OperatingBoundaryPointV3[];
}

export interface DisturbanceLabResponseV3 {
  mode: "single" | "sweep";
  result?: DisturbanceExperimentResultV3;
  sweep?: OperatingBoundaryCurveV3;
}

