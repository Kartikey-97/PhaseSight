import type { CameraCalibrationV2, ScaleCalibration, SpectralMetrics } from "./types";

export const CALIBRATION_DISCLOSURE =
  "Narrowband sinusoidal peak velocity estimate from 2-point co-planar fiducial scale";

/**
 * Estimate physical mm/px scale from planar homography center Jacobian or scalar fallback.
 * Returns null if no calibration profile is active.
 */
export function estimateCalibrationMmPerPx(
  cal: CameraCalibrationV2 | null | undefined,
  widthPx = 320,
  heightPx = 320,
): number | null {
  if (!cal) return null;
  if (cal.level === "PLANAR_CALIBRATED" && cal.homography_px_to_mm) {
    const cx = widthPx * 0.5;
    const cy = heightPx * 0.5;
    const h = cal.homography_px_to_mm;
    const w = h[2][0] * cx + h[2][1] * cy + h[2][2];
    const nx = h[0][0] * cx + h[0][1] * cy + h[0][2];
    const ny = h[1][0] * cx + h[1][1] * cy + h[1][2];
    if (Math.abs(w) > 1e-6) {
      const iw2 = 1 / (w * w);
      const j00 = (h[0][0] * w - h[2][0] * nx) * iw2;
      const j01 = (h[0][1] * w - h[2][1] * nx) * iw2;
      const j10 = (h[1][0] * w - h[2][0] * ny) * iw2;
      const j11 = (h[1][1] * w - h[2][1] * ny) * iw2;
      const mmPerPx = Math.sqrt(0.5 * (j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11));
      if (Number.isFinite(mmPerPx) && mmPerPx > 1e-6) return mmPerPx;
    }
  }
  if (cal.scalar_mm_per_px && cal.scalar_mm_per_px > 0) {
    return cal.scalar_mm_per_px;
  }
  return null;
}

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
