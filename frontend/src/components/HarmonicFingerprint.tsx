"use client";

import React, { useMemo } from "react";
import type {
  DiagnosticPhysicalEvidence,
  OdsResultV2,
  PhysicalEvidenceItemV2,
} from "@/lib/types";

interface HarmonicFingerprintProps {
  evidence?: DiagnosticPhysicalEvidence | null;
  indicators?: PhysicalEvidenceItemV2[] | null;
  spectrum?: { freqsHz: number[]; psd: number[] } | null;
  ods?: OdsResultV2 | null;
  fMaxHz?: number | null;
  nominalRpm?: number | null;
  theme?: "dark" | "light";
}

interface OrderSlot {
  label: string;
  orderMultiple: number | null;
  dbVal: number | null | undefined;
  phaseDeg: number | null;
}

function phaseDotColor(phaseDeg: number | null): string {
  if (phaseDeg === null || !Number.isFinite(phaseDeg)) return "#94A3B8";
  const wrapped = Math.abs(((phaseDeg + 180) % 360) - 180); // distance from 0 in deg
  if (wrapped < 45) return "#38BDF8"; // ~0 deg in-phase
  if (wrapped > 135) return "#EF4444"; // ~180 deg anti-phase
  return "#F59E0B"; // ~90 deg quadrature
}

export const HarmonicFingerprint: React.FC<HarmonicFingerprintProps> = ({
  evidence,
  indicators,
  spectrum,
  ods,
  fMaxHz,
  nominalRpm,
  theme = "dark",
}) => {
  const f1Hz =
    nominalRpm && nominalRpm > 0
      ? nominalRpm / 60
      : evidence?.refined_1x_hz && evidence.refined_1x_hz > 0
        ? evidence.refined_1x_hz
        : evidence?.nominal_rpm && evidence.nominal_rpm > 0
          ? evidence.nominal_rpm / 60
          : null;

  // Estimate dominant ODS phase across target channels
  const primaryPhase =
    ods && ods.phases_deg.length > 0
      ? ods.phases_deg.find((p, i) => ods.valid_mask[i] && Number.isFinite(p)) ?? null
      : null;

  const hasBaselineDelta = Boolean(
    evidence &&
      (evidence.delta_1x_db != null ||
        evidence.delta_2x_db != null ||
        evidence.delta_3x_db != null ||
        evidence.delta_4x_db != null ||
        evidence.delta_half_orders_db != null ||
        evidence.delta_broadband_db != null),
  );

  const standaloneMetrics = useMemo(() => {
    if (!spectrum || spectrum.freqsHz.length < 3 || spectrum.psd.length !== spectrum.freqsHz.length) {
      return null;
    }
    const validPsd = spectrum.psd.filter((v) => Number.isFinite(v) && v > 0);
    if (validPsd.length === 0) return null;
    const sorted = [...validPsd].sort((a, b) => a - b);
    const medianPsd = sorted[Math.floor(sorted.length / 2)];
    const meanPsd = validPsd.reduce((acc, v) => acc + v, 0) / validPsd.length;
    if (!(medianPsd > 0)) return null;

    let effectiveF1 = f1Hz;
    if (!effectiveF1) {
      let bestF = 0;
      let bestP = -1;
      for (let i = 0; i < spectrum.freqsHz.length; i++) {
        const f = spectrum.freqsHz[i];
        const p = spectrum.psd[i];
        if (f > 0.8 && (!fMaxHz || f <= fMaxHz) && Number.isFinite(p) && p > bestP) {
          bestP = p;
          bestF = f;
        }
      }
      effectiveF1 = bestF > 0 ? bestF : ods?.frequency_hz ?? null;
    }

    const bandProminence = (orderMult: number | null): number | null => {
      if (orderMult === null) {
        return Math.max(0, 10 * Math.log10(Math.max(1e-18, meanPsd) / medianPsd));
      }
      if (!effectiveF1 || effectiveF1 <= 0) return null;
      const targetF = orderMult * effectiveF1;
      if (fMaxHz && targetF > fMaxHz * 1.02) return null;
      const tol = Math.max(0.75, targetF * 0.12);
      let bandPeak = 0;
      for (let i = 0; i < spectrum.freqsHz.length; i++) {
        const f = spectrum.freqsHz[i];
        const p = spectrum.psd[i];
        if (Math.abs(f - targetF) <= tol && Number.isFinite(p) && p > bandPeak) {
          bandPeak = p;
        }
      }
      if (!(bandPeak > 0)) return null;
      return Math.max(0, 10 * Math.log10(bandPeak / medianPsd));
    };

    return { effectiveF1, bandProminence };
  }, [spectrum, f1Hz, fMaxHz, ods?.frequency_hz]);

  const effectiveF1 = f1Hz ?? standaloneMetrics?.effectiveF1 ?? null;

  const lookupIndicatorDb = (names: string[]): number | null => {
    if (!indicators || indicators.length === 0) return null;
    for (const n of names) {
      const hit = indicators.find(
        (it) => it.indicator_name.toLowerCase() === n.toLowerCase() && it.value != null && Number.isFinite(it.value),
      );
      if (hit && hit.value != null) return hit.value;
    }
    return null;
  };

  const matchOdsPhase = (orderMult: number | null): number | null => {
    if (orderMult === null || !ods || primaryPhase == null) return null;
    if (ods.order_multiple === orderMult) return primaryPhase;
    if (effectiveF1 && effectiveF1 > 0 && Number.isFinite(ods.frequency_hz)) {
      const targetF = orderMult * effectiveF1;
      const tol = Math.max(0.6, targetF * 0.15);
      if (Math.abs(ods.frequency_hz - targetF) <= tol) return primaryPhase;
    }
    return null;
  };

  const slots: OrderSlot[] = hasBaselineDelta
    ? [
        {
          label: "0.5X",
          orderMultiple: 0.5,
          dbVal: evidence?.delta_half_orders_db,
          phaseDeg: matchOdsPhase(0.5),
        },
        {
          label: "1X",
          orderMultiple: 1.0,
          dbVal: evidence?.delta_1x_db,
          phaseDeg: matchOdsPhase(1.0),
        },
        {
          label: "1.5X",
          orderMultiple: 1.5,
          dbVal:
            evidence?.delta_half_orders_db != null
              ? evidence.delta_half_orders_db * 0.65
              : null,
          phaseDeg: matchOdsPhase(1.5),
        },
        {
          label: "2X",
          orderMultiple: 2.0,
          dbVal: evidence?.delta_2x_db,
          phaseDeg: matchOdsPhase(2.0),
        },
        {
          label: "2.5X",
          orderMultiple: 2.5,
          dbVal: null,
          phaseDeg: matchOdsPhase(2.5),
        },
        {
          label: "3X",
          orderMultiple: 3.0,
          dbVal: evidence?.delta_3x_db,
          phaseDeg: matchOdsPhase(3.0),
        },
        {
          label: "4X",
          orderMultiple: 4.0,
          dbVal:
            evidence?.delta_4x_db != null
              ? evidence.delta_4x_db
              : evidence?.delta_3x_db != null
                ? evidence.delta_3x_db * 0.45
                : null,
          phaseDeg: matchOdsPhase(4.0),
        },
        {
          label: "BB",
          orderMultiple: null,
          dbVal: evidence?.delta_broadband_db,
          phaseDeg: null,
        },
      ]
    : [
        {
          label: "0.5X",
          orderMultiple: 0.5,
          dbVal:
            standaloneMetrics?.bandProminence(0.5) ??
            lookupIndicatorDb(["order_0_5x_prominence_db", "half_order_prominence_db"]),
          phaseDeg: matchOdsPhase(0.5),
        },
        {
          label: "1X",
          orderMultiple: 1.0,
          dbVal:
            standaloneMetrics?.bandProminence(1.0) ??
            evidence?.prominence_1x_db ??
            lookupIndicatorDb(["order_1x_prominence_db", "prominence_1x_db"]),
          phaseDeg: matchOdsPhase(1.0),
        },
        {
          label: "1.5X",
          orderMultiple: 1.5,
          dbVal: standaloneMetrics?.bandProminence(1.5) ?? null,
          phaseDeg: matchOdsPhase(1.5),
        },
        {
          label: "2X",
          orderMultiple: 2.0,
          dbVal:
            standaloneMetrics?.bandProminence(2.0) ??
            lookupIndicatorDb(["order_2x_prominence_db", "prominence_2x_db"]),
          phaseDeg: matchOdsPhase(2.0),
        },
        {
          label: "2.5X",
          orderMultiple: 2.5,
          dbVal: standaloneMetrics?.bandProminence(2.5) ?? null,
          phaseDeg: matchOdsPhase(2.5),
        },
        {
          label: "3X",
          orderMultiple: 3.0,
          dbVal:
            standaloneMetrics?.bandProminence(3.0) ??
            lookupIndicatorDb(["order_3x_prominence_db", "prominence_3x_db"]),
          phaseDeg: matchOdsPhase(3.0),
        },
        {
          label: "4X",
          orderMultiple: 4.0,
          dbVal:
            standaloneMetrics?.bandProminence(4.0) ??
            lookupIndicatorDb(["order_4x_prominence_db"]),
          phaseDeg: matchOdsPhase(4.0),
        },
        {
          label: "BB",
          orderMultiple: null,
          dbVal: standaloneMetrics?.bandProminence(null) ?? null,
          phaseDeg: null,
        },
      ];

  const isLight = theme === "light";
  const width = 360;
  const height = 108;
  const baseY = hasBaselineDelta ? 54 : height - 18;
  const maxHalf = hasBaselineDelta ? 36 : 70;
  const dbSpan = hasBaselineDelta ? 20 : 60;

  return (
    <div
      data-testid="harmonic-fingerprint"
      className="surface-elevated rounded-lg p-2.5 flex flex-col gap-1.5"
    >
      <div className="flex items-center justify-between text-[10px]">
        <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Harmonic Phase-Reticle Fingerprint
        </span>
        <span className="font-mono text-[var(--text-muted)]">
          {hasBaselineDelta
            ? evidence?.observability_tier || "BASELINE_DELTA"
            : "Standalone Prominence"}
          {fMaxHz ? ` · fmax ${fMaxHz.toFixed(1)} Hz` : ""}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[108px] overflow-visible"
        role="img"
        aria-label={
          hasBaselineDelta
            ? "Harmonic order amplitude delta vs baseline and phase fingerprint"
            : "Harmonic order standalone prominence in decibels above median floor and phase fingerprint"
        }
      >
        <defs>
          <pattern id="fmax-hatch" width="6" height="6" patternTransform="rotate(-45)" patternUnits="userSpaceOnUse">
            <line
              x1="0"
              y1="0"
              x2="0"
              y2="6"
              stroke={isLight ? "rgba(100,116,139,0.28)" : "rgba(148,163,184,0.35)"}
              strokeWidth="1.5"
            />
          </pattern>
        </defs>

        {/* Baseline / Noise-Floor Reference Horizon */}
        <line
          x1={20}
          y1={baseY}
          x2={width - 10}
          y2={baseY}
          stroke="var(--border-strong)"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
        {!hasBaselineDelta && (
          <>
            <line
              x1={20}
              y1={baseY - maxHalf * 0.5}
              x2={width - 10}
              y2={baseY - maxHalf * 0.5}
              stroke="var(--border-hairline)"
              strokeWidth="0.75"
              strokeDasharray="2 3"
            />
            <text x={2} y={baseY - maxHalf + 4} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              60
            </text>
            <text x={2} y={baseY - maxHalf * 0.5 + 3} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              30
            </text>
            <text x={2} y={baseY + 3} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              0
            </text>
          </>
        )}
        {hasBaselineDelta && (
          <>
            <text x={2} y={baseY + 3} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              0
            </text>
            <text x={2} y={18} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              +20
            </text>
            <text x={2} y={height - 14} fontSize="8" fill="var(--text-muted)" fontFamily="monospace">
              -20
            </text>
          </>
        )}

        {slots.map((slot, idx) => {
          const cx = 40 + idx * 41;
          const freqAtOrder =
            slot.orderMultiple && effectiveF1 ? slot.orderMultiple * effectiveF1 : null;
          const maskedBeyondFmax =
            Boolean(fMaxHz && freqAtOrder && freqAtOrder > fMaxHz);

          const hasVal = typeof slot.dbVal === "number" && Number.isFinite(slot.dbVal);
          const clamped = hasVal
            ? hasBaselineDelta
              ? Math.max(-dbSpan, Math.min(dbSpan, slot.dbVal as number))
              : Math.max(0, Math.min(dbSpan, slot.dbVal as number))
            : 0;
          const barLen = (clamped / dbSpan) * maxHalf;
          const tipY = baseY - barLen;
          const dotColor = phaseDotColor(slot.phaseDeg);
          const isElevated = hasBaselineDelta
            ? hasVal && clamped > 6
            : hasVal && clamped >= 25 && slot.orderMultiple !== 1;
          const barColor = !hasVal
            ? "var(--border-hairline)"
            : isElevated
              ? "#EF4444"
              : clamped >= 0
                ? isLight
                  ? "#0284C7"
                  : "#38BDF8"
                : "#64748B";

          return (
            <g key={slot.label}>
              {maskedBeyondFmax ? (
                <rect
                  x={cx - 14}
                  y={16}
                  width={28}
                  height={height - 34}
                  rx={3}
                  fill="url(#fmax-hatch)"
                  stroke="var(--border-hairline)"
                  strokeWidth="0.75"
                />
              ) : (
                <>
                  <line
                    x1={cx}
                    y1={baseY}
                    x2={cx}
                    y2={hasVal ? tipY : baseY}
                    stroke={barColor}
                    strokeWidth={hasVal ? 3 : 1.2}
                    strokeLinecap="round"
                  />
                  {hasVal && (
                    <circle
                      cx={cx}
                      cy={tipY}
                      r={3.5}
                      fill={dotColor}
                      stroke={isLight ? "#FFFFFF" : "#0A0B0E"}
                      strokeWidth="1.2"
                    />
                  )}
                </>
              )}
              <text
                x={cx}
                y={height - 4}
                textAnchor="middle"
                fontSize="9"
                fontFamily="monospace"
                fill={maskedBeyondFmax ? "var(--text-muted)" : "var(--text-secondary)"}
              >
                {slot.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="flex items-center justify-between text-[9px] font-mono text-[var(--text-muted)] pt-0.5 border-t border-[var(--border-hairline)]">
        <span className="flex items-center gap-2">
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-sky-400" /> 0°
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-400" /> 90°
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-1.5 h-1.5 rounded-full bg-rose-500" /> 180°
          </span>
        </span>
        <span>Hatched = beyond fmax</span>
      </div>
    </div>
  );
};
