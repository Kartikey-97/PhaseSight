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
    PIXEL_ONLY: "Uncalibrated pixel scale",
    PIXEL_ONLY_UNCALIBRATED: "Measurements reported in pixels — run Calibrate for millimeter units",
    MODEL_ESTIMATED_UNVALIDATED: "Estimated bounds (< 30 validation trials)",
    UNOBSERVABLE_APERTURE: "1D edge tracking — perpendicular vibration measured; along-edge motion unobservable",
    EXPOSURE_UNQUANTIFIED: "Camera exposure time not provided — motion blur attenuation estimated",
  };
  return map[reason] || reason.replace(/_/g, " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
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
