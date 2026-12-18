/** Human-readable display helpers for backend telemetry IDs, metrics, and sensors. */

const INDICATOR_LABELS: Record<string, string> = {
  order_1x_prominence_db: "1X Peak Prominence",
  prominence_1x_db: "1X Peak Prominence",
  order_2x_prominence_db: "2X Harmonic Prominence",
  prominence_2x_db: "2X Harmonic Prominence",
  order_3x_prominence_db: "3X Harmonic Prominence",
  prominence_3x_db: "3X Harmonic Prominence",
  order_4x_prominence_db: "4X Harmonic Prominence",
  order_0_5x_prominence_db: "0.5X Sub-Synchronous",
  half_order_prominence_db: "Sub-Synchronous Energy",
  structural_mode_1_hz: "Primary Natural Mode (f₁)",
  structural_mode_2_hz: "Secondary Natural Mode (f₂)",
  structural_mode_3_hz: "Tertiary Natural Mode (f₃)",
  structural_modal_prominence_db: "Peak Resonance Prominence",
  peak_to_noise_db: "Peak-to-Noise Ratio",
  spectral_flatness: "Spectral Noise Flatness",
  broadband_rms_ratio: "Broadband Noise Floor",
  phase_coherence_score: "Spatial Phase Coherence",
};

export function humanizeIndicatorName(rawName: string): string {
  const mapped = INDICATOR_LABELS[rawName];
  if (mapped) return mapped;
  return rawName
    .replace(/_/g, " ")
    .replace(/\bdb\b/gi, "dB")
    .replace(/\bhz\b/gi, "Hz")
    .replace(/\b1x\b/gi, "1X")
    .replace(/\b2x\b/gi, "2X")
    .replace(/\b3x\b/gi, "3X")
    .replace(/\b\w/g, (m) => m.toUpperCase());
}

/**
 * Turn raw sensor IDs such as "auto_T4" or "T4" into clean "Sensor T4" or "T4".
 * Stripping the "auto_" prefix avoids showing internal AutoMesh slug noise.
 */
export function shortSensorCode(sensorId: string | null | undefined): string {
  if (!sensorId) return "--";
  const cleaned = sensorId.replace(/^auto_/i, "").trim();
  return cleaned || sensorId;
}

export function humanizeSensorName(sensorId: string | null | undefined): string {
  const code = shortSensorCode(sensorId);
  if (code === "--") return "--";
  if (/^sensor\s+/i.test(code)) return code;
  return `Sensor ${code}`;
}

export function humanizeGateNotice(reason: string): string {
  const map: Record<string, string> = {
    CONTAMINATED_ANCHOR: "Reference anchor is on a vibrating surface",
    EXCESSIVE_CAMERA_SHAKE: "Excessive translational camera shake",
    EXCESSIVE_CAMERA_ROLL: "Excessive camera rotation / roll",
    PARALLAX_EXCEEDS_SNR: "Out-of-plane depth parallax exceeds vibration SNR",
    DEGRADED_PARALLAX_UNVERIFIED: "Camera-to-target planar alignment unverified",
    NO_VALID_SENSORS: "No valid virtual sensors tracked",
    INSUFFICIENT_BANDWIDTH: "Frame rate too low for target harmonic",
    LOW_TEXTURE_SNR: "Low surface texture contrast in region",
    EGO_RESIDUAL_HIGH: "Residual camera motion remains after stabilization",
    ROLLING_SHUTTER_RISK: "Rolling shutter phase lag across frame height",
    FUNDAMENTAL_ABOVE_NYQUIST: "Entered RPM exceeds the video's alias-free frequency limit — record at a higher frame rate (>=60-240 FPS)",
    PIXEL_ONLY: "Uncalibrated pixel scale",
    PIXEL_ONLY_UNCALIBRATED: "Measurements reported in pixels — run Calibrate for millimeter units",
    MODEL_ESTIMATED_UNVALIDATED: "Estimated bounds (< 30 validation trials)",
    UNOBSERVABLE_APERTURE: "1D edge tracking — perpendicular vibration measured; along-edge motion unobservable",
    EXPOSURE_UNQUANTIFIED: "Camera exposure time not provided — motion blur attenuation estimated",
  };
  return map[reason] || reason.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
}

export function humanizeGateTitle(reason: string): string {
  const map: Record<string, string> = {
    CONTAMINATED_ANCHOR: "Anchor Vibration Detected",
    EXCESSIVE_CAMERA_SHAKE: "Excessive Camera Shake",
    EXCESSIVE_CAMERA_ROLL: "Excessive Camera Roll",
    PARALLAX_EXCEEDS_SNR: "Depth Parallax Exceeds SNR",
    DEGRADED_PARALLAX_UNVERIFIED: "Planar Alignment Unverified",
    NO_VALID_SENSORS: "No Valid Sensors",
    INSUFFICIENT_BANDWIDTH: "Insufficient Frame Rate",
    LOW_TEXTURE_SNR: "Low Surface Contrast",
    EGO_RESIDUAL_HIGH: "High Ego-Motion Residual",
    ROLLING_SHUTTER_RISK: "Rolling Shutter Skew",
    FUNDAMENTAL_ABOVE_NYQUIST: "Running Speed Above Usable Band",
    PIXEL_ONLY: "Uncalibrated Pixel Scale",
    PIXEL_ONLY_UNCALIBRATED: "Uncalibrated Pixel Scale",
    MODEL_ESTIMATED_UNVALIDATED: "Model-Estimated Uncertainty",
    UNOBSERVABLE_APERTURE: "1D Edge Aperture",
    EXPOSURE_UNQUANTIFIED: "Exposure Time Unspecified",
  };
  return (
    map[reason] ||
    reason
      .replace(/_/g, " ")
      .toLowerCase()
      .replace(/\b\w/g, (c) => c.toUpperCase())
  );
}

export function humanizeDofMode(dofMode: string | null | undefined): string {
  if (!dofMode) return "--";
  if (dofMode === "2D_FULL") return "2D Tracking";
  if (dofMode === "1D_DIRECTIONAL") return "1D Radial";
  if (dofMode === "REJECTED") return "Rejected";
  return dofMode.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeLiveState(state: string | null | undefined): string {
  if (!state) return "Standby";
  if (state === "ACTIVE") return "Active";
  if (state === "WARMING_UP") return "Warming Up";
  if (state === "STOPPED") return "Stopped";
  if (state === "IDLE") return "Standby";
  if (state === "ERROR") return "Error";
  return state.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizePhysicsStatus(status: string | null | undefined): string {
  if (!status || status === "STANDBY") return "Standby";
  if (status === "EVIDENCE_AVAILABLE") return "Physics Active";
  if (status === "HEALTHY_CONSISTENT") return "Screening Complete";
  if (status === "SINGLE_CHANNEL_LIMITED") return "Single-Channel Screening";
  if (status === "INSUFFICIENT_MEASUREMENT_VALIDITY") return "Insufficient Signal Validity";
  if (status === "LOCKED") return "Locked";
  if (status === "NO_SPECTRUM") return "Warming Up";
  return status.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeMlStatus(status: string | null | undefined): string {
  if (!status || status === "ABSENT") return "Not Run";
  if (status === "CANDIDATE_MECHANISMS") return "Fault Ranking Active";
  if (status === "MEASUREMENT_REJECTED") return "Locked — Measurement Rejected";
  if (status === "OUTSIDE_ENVELOPE") return "Baseline Pending";
  if (status === "BASELINE_REQUIRED") return "Baseline Required";
  return status.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeValidityState(state: string | null | undefined): string {
  if (!state) return "Standby";
  if (state === "VALID") return "Valid";
  if (state === "DEGRADED") return "Degraded";
  if (state === "REJECTED") return "Rejected";
  if (state === "STANDBY") return "Standby";
  return state.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeCalibrationLevel(level: string | null | undefined): string {
  if (!level) return "Uncalibrated";
  if (level === "PLANAR_CALIBRATED" || level === "CALIBRATED_PLANAR") return "Planar Calibrated";
  if (level === "SCALAR_APPROXIMATE" || level === "CALIBRATED_SCALAR") return "Scalar Scale";
  if (level === "PIXEL_ONLY") return "Uncalibrated (px)";
  return level.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeTimebaseSource(src: string | null | undefined): string {
  if (!src) return "Fixed FPS";
  if (src === "ASSUMED_UNIFORM" || src === "explicit_fps_override") return "Fixed FPS";
  if (src === "LIVE_TIMESTAMPS") return "Live Clock";
  return src.replace(/_/g, " ").toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
}

export function humanizeAssetSlug(assetId: string | null | undefined): string {
  if (!assetId) return "Machine Fixture";
  const map: Record<string, string> = {
    steel_rotor_rig: "Steel Rotor Test Rig",
    ladisk_plate_2d_fixture: "2D Aluminum Plate",
    portable_rotor_bench: "Portable Rotor Bench",
    portable_rotor_510: "Portable Rotor Bench",
    guided_demo_rotor: "Portable Rotor Bench",
  };
  if (map[assetId]) return map[assetId];
  return assetId.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function pluralize(count: number, singular: string, plural?: string): string {
  return `${count} ${count === 1 ? singular : (plural ?? `${singular}s`)}`;
}

export function humanizeRepairOutcome(outcome: string): string {
  if (outcome === "REPAIR_VERIFIED") return "Repair Verified";
  if (outcome === "DEGRADATION_DETECTED") return "Vibration Elevated";
  if (outcome === "INCONCLUSIVE_MEASUREMENT") return "Inconclusive";
  return outcome.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
}

/** Replace any raw uppercase gate/calibration tokens in backend prose strings for clean UI copy. */
export function cleanTechnicalProse(text: string | null | undefined): string {
  if (!text) return "";
  return text
    .replace(/\bCONTAMINATED_ANCHOR\b/g, "an unstable reference anchor")
    .replace(/\bEXCESSIVE_CAMERA_SHAKE\b/g, "excessive camera shake")
    .replace(/\bEXCESSIVE_CAMERA_ROLL\b/g, "excessive camera rotation")
    .replace(/\bPIXEL_ONLY_UNCALIBRATED\b/g, "uncalibrated pixel scale")
    .replace(/\bMODEL_ESTIMATED_UNVALIDATED\b/g, "estimated bounds (< 30 validation trials)")
    .replace(/\bINCONCLUSIVE_MEASUREMENT\b/g, "inconclusive comparison")
    .replace(/MECHANISM_UNCERTAIN:\s*[^.]*\.?/gi, "Measured order shifts sit between multiple fault candidates with close probability margins.")
    .replace(/OUTSIDE_ENVELOPE:\s*/gi, "");
}

/**
 * Condense verbose preset catalog titles so <select> controls never clip at 1280x800 or 1440x900
 * while keeping distinctive FPS / RPM / condition descriptors scannable.
 */
export function formatCompactPresetLabel(label: string): string {
  const trimmed = (label || "").trim();
  if (!trimmed) return "Preset";
  const exactMap: Record<string, string> = {
    "2D Structural Plate (1,000 FPS)": "2D Structural Plate · 1k FPS",
    "2D Structural Plate (1,000 FPS, 130×350 mm)": "2D Structural Plate · 1k FPS",
    "Steel Rotor — 1,000 RPM (500 FPS)": "Steel Rotor · 1,000 RPM",
    "Steel Rotor — 2,000 RPM (500 FPS)": "Steel Rotor · 2,000 RPM",
    "Steel Rotor — 3,000 RPM (500 FPS)": "Steel Rotor · 3,000 RPM",
    "Steel Rotor — Transient Run-Up": "Steel Rotor · Run-Up",
    "Steel Rotor — Transient Run-Up (500 FPS)": "Steel Rotor · Run-Up",
    "Portable Rig — Healthy Baseline": "Portable Rig · Healthy",
    "Portable Rig — Healthy Baseline (60 FPS)": "Portable Rig · Healthy",
    "Portable Rig — Faulty/Changed": "Portable Rig · Fault",
    "Portable Rig — Mechanical Fault (60 FPS)": "Portable Rig · Fault",
    "Portable Rig — Camera Shake (Rejected)": "Portable Rig · Shake (Rejected)",
    "Portable Rig — Excessive Camera Shake (60 FPS)": "Portable Rig · Camera Shake",
  };
  if (exactMap[trimmed]) return exactMap[trimmed];

  // Fallback for synthetic or future catalog items: normalize dash separator and trim trailing parens if long
  let compact = trimmed
    .replace(/\s+—\s+Transient Run-Up\s*\([^)]*\)/i, " · Run-Up")
    .replace(/\s+—\s+/g, " · ")
    .replace(/Healthy Baseline/i, "Healthy")
    .replace(/Mechanical Fault/i, "Fault")
    .replace(/Excessive Camera Shake/i, "Camera Shake");
  if (compact.length > 32) {
    compact = compact.replace(/\s*\([^)]*\)\s*$/, "").trim();
  }
  return compact;
}
