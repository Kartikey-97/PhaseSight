import type { ScaleCalibration, SpectralMetrics } from "./types";

export const CALIBRATION_DISCLOSURE =
  "Narrowband sinusoidal peak velocity estimate from 2-point co-planar fiducial scale";

export function formatPhysicalRms(
  metrics: SpectralMetrics | null | undefined,
  scale: ScaleCalibration | null | undefined,
): string | null {
  if (!scale || !metrics) return null;
  const mm =
    metrics.rms_displacement_mm ??
    (Number.isFinite(metrics.rms_displacement_px) && scale.mm_per_px > 0
      ? metrics.rms_displacement_px * scale.mm_per_px
      : null);
  if (mm == null || !Number.isFinite(mm)) return null;
  const um = metrics.rms_displacement_um ?? mm * 1000;
  return `${mm.toFixed(3)} mm (${Math.round(um)} µm)`;
}

export function formatPeakVelocity(
  metrics: SpectralMetrics | null | undefined,
  scale: ScaleCalibration | null | undefined,
): string | null {
  if (!scale || !metrics) return null;
  if (metrics.signal_quality !== "VALID") return null;
  if (metrics.estimated_velocity_mm_s != null && Number.isFinite(metrics.estimated_velocity_mm_s)) {
    return `~${metrics.estimated_velocity_mm_s.toFixed(1)} mm/s`;
  }
  const mm =
    metrics.rms_displacement_mm ??
    (Number.isFinite(metrics.rms_displacement_px) && scale.mm_per_px > 0
      ? metrics.rms_displacement_px * scale.mm_per_px
      : null);
  const f = metrics.dominant_frequency_hz;
  if (mm == null || !Number.isFinite(mm) || !Number.isFinite(f) || f <= 0) {
    return null;
  }
  const vel = 2 * Math.PI * f * Math.SQRT2 * mm;
  return `~${vel.toFixed(1)} mm/s`;
}

export function formatScaleBadge(scale: ScaleCalibration | null | undefined): string | null {
  if (!scale || !Number.isFinite(scale.mm_per_px) || scale.mm_per_px <= 0) return null;
  const label = scale.reference_label?.trim() || "2-Point Fiducial";
  return `SCALE: ${scale.mm_per_px.toFixed(4)} mm/px · ${label}`;
}
