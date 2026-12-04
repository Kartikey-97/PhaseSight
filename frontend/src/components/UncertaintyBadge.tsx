"use client";

import React from "react";
import type {
  CameraCalibrationV2,
  MeasurementValidityV2,
  UncertaintyStateV2,
} from "@/lib/types";
import { ShieldCheck, ShieldAlert, AlertTriangle, Compass, Activity } from "lucide-react";

interface UncertaintyBadgeProps {
  validity?: MeasurementValidityV2 | null;
  calibration?: CameraCalibrationV2 | null;
  compact?: boolean;
}

export function formatUncertaintyStateLabel(state: UncertaintyStateV2 | string | undefined): {
  label: string;
  tone: "emerald" | "amber" | "rose";
  detail: string;
} {
  if (state === "EMPIRICALLY_VALIDATED") {
    return {
      label: "Empirically Validated",
      tone: "emerald",
      detail: "Coverage intervals verified against physical reference transducer measurements.",
    };
  }
  if (state === "INSUFFICIENT_EVIDENCE") {
    return {
      label: "Insufficient Evidence",
      tone: "rose",
      detail: "Metrology quality gates rejected quantitative uncertainty propagation.",
    };
  }
  return {
    label: "Model-Estimated — Lab Coverage Unvalidated",
    tone: "amber",
    detail:
      "JCGM 100 analytical Type A/B propagation from image gradient, ego-motion residual, parallax bound, and calibration covariance; physical coverage awaits empirical ground-truth verification.",
  };
}

export const UncertaintyBadge: React.FC<UncertaintyBadgeProps> = ({
  validity,
  calibration,
  compact = false,
}) => {
  if (!validity) return null;

  const valTone =
    validity.validity_state === "VALID"
      ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
      : validity.validity_state === "DEGRADED"
        ? "bg-amber-500/10 text-amber-300 border-amber-500/25"
        : "bg-rose-500/10 text-rose-300 border-rose-500/30";

  const ValIcon =
    validity.validity_state === "VALID"
      ? ShieldCheck
      : validity.validity_state === "DEGRADED"
        ? AlertTriangle
        : ShieldAlert;

  const calLabel =
    validity.calibration_state === "CALIBRATED_PLANAR"
      ? `Planar H (${calibration?.plane_label || "primary plane"})`
      : validity.calibration_state === "CALIBRATED_SCALAR_LEGACY"
        ? "Scalar Legacy (Perspective Unquantified)"
        : "Pixel-Only (Unscaled px)";

  const calTone =
    validity.calibration_state === "CALIBRATED_PLANAR"
      ? "bg-sky-500/10 text-sky-300 border-sky-500/25"
      : validity.calibration_state === "CALIBRATED_SCALAR_LEGACY"
        ? "bg-amber-500/10 text-amber-300 border-amber-500/25"
        : "bg-zinc-800/80 text-zinc-300 border-white/[0.1]";

  const uncMeta = formatUncertaintyStateLabel(validity.uncertainty_state);
  const uncTone =
    uncMeta.tone === "emerald"
      ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
      : uncMeta.tone === "amber"
        ? "bg-amber-500/10 text-amber-300 border-amber-500/25"
        : "bg-rose-500/10 text-rose-300 border-rose-500/30";

  const env = validity.frequency_envelope;

  return (
    <div
      data-testid="uncertainty-badge-bar"
      className="flex flex-col gap-2 p-3.5 bg-[#111317] border border-white/[0.08] rounded-xl text-xs"
    >
      <div className="flex flex-wrap items-center gap-2">
        <span
          data-testid="validity-state-pill"
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-semibold border ${valTone}`}
        >
          <ValIcon className="w-3.5 h-3.5 shrink-0" />
          Validity: {validity.validity_state}
        </span>

        <span
          data-testid="calibration-state-pill"
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-medium border ${calTone}`}
        >
          <Compass className="w-3.5 h-3.5 shrink-0" />
          {calLabel}
        </span>

        <span
          data-testid="uncertainty-state-pill"
          title={uncMeta.detail}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full font-medium border ${uncTone}`}
        >
          <Activity className="w-3.5 h-3.5 shrink-0" />
          {uncMeta.label}
        </span>
      </div>

      {!compact && (
        <div className="flex flex-wrap items-center justify-between gap-2 pt-1.5 border-t border-white/[0.06] text-[11px] text-zinc-400">
          <div className="flex flex-wrap items-center gap-3 font-mono tabular-nums">
            <span>
              Usable Band:{" "}
              <strong className="text-zinc-200">
                {env.f_min_hz.toFixed(2)}–{env.f_max_hz.toFixed(1)} Hz
              </strong>
            </span>
            <span>
              Nyquist: <strong className="text-zinc-200">{env.nyquist_hz.toFixed(1)} Hz</strong>
            </span>
            <span>
              Limiting: <strong className="text-sky-300">{env.limiting_factor}</strong>
            </span>
            {env.phase_f_max_hz != null && (
              <span>
                Cross-Phase Max:{" "}
                <strong className="text-amber-300">{env.phase_f_max_hz.toFixed(1)} Hz</strong>
              </span>
            )}
          </div>
          {calibration?.reprojection_rmse_px != null && (
            <span className="font-mono tabular-nums text-zinc-400">
              RMSE:{" "}
              <strong className="text-zinc-200">
                {calibration.reprojection_rmse_px.toFixed(3)} px
              </strong>
            </span>
          )}
        </div>
      )}

      {!compact && validity.reasons.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1">
          <span className="text-[10px] uppercase tracking-wider text-zinc-500 mr-1">
            Metrology Gates:
          </span>
          {validity.reasons.map((reason) => (
            <span
              key={reason}
              className="px-2 py-0.5 rounded bg-white/[0.04] border border-white/[0.08] font-mono text-[10px] text-zinc-300"
            >
              {reason}
            </span>
          ))}
        </div>
      )}
    </div>
  );
};
