"use client";

import React, { useMemo } from "react";
import type {
  DiagnosticPhysicalEvidence,
  OdsResultV2,
  PhysicalEvidenceItemV2,
  StructuralModePeakV2,
} from "@/lib/types";

interface HarmonicFingerprintProps {
  machineType?: "ROTATING" | "STRUCTURAL";
  structuralModes?: StructuralModePeakV2[] | null;
  evidence?: DiagnosticPhysicalEvidence | null;
  indicators?: PhysicalEvidenceItemV2[] | null;
  spectrum?: { freqsHz: number[]; psd: number[] } | null;
  ods?: OdsResultV2 | null;
  activeFreqHz?: number | null;
  fMaxHz?: number | null;
  nominalRpm?: number | null;
  onSelectFreqHz?: (freqHz: number) => void;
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
  machineType = "ROTATING",
  structuralModes,
  evidence,
  indicators,
  spectrum,
  ods,
  activeFreqHz,
  fMaxHz,
  nominalRpm,
  onSelectFreqHz,
  theme = "dark",
}) => {
  const isLight = theme === "light";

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

  const resolvedStructuralModes = useMemo<StructuralModePeakV2[]>(() => {
    if (machineType !== "STRUCTURAL") return [];
    const base =
      structuralModes && structuralModes.length > 0
        ? structuralModes.filter(
            (m) =>
              Number.isFinite(m.freq_hz) &&
              m.freq_hz > 0 &&
              (!fMaxHz || m.freq_hz <= fMaxHz * 1.02),
          )
        : [];
    if (base.length > 0) return base.slice(0, 6);
    if (!spectrum || spectrum.freqsHz.length < 5 || spectrum.psd.length !== spectrum.freqsHz.length) {
      return [];
    }
    const validPsd = spectrum.psd.filter((v) => Number.isFinite(v) && v > 0);
    if (validPsd.length === 0) return [];
    const sorted = [...validPsd].sort((a, b) => a - b);
    const med = sorted[Math.floor(sorted.length / 2)];
    if (!(med > 0)) return [];
    const peaks: Array<{ freq_hz: number; prominence_db: number; psd: number }> = [];
    for (let i = 1; i < spectrum.freqsHz.length - 1; i++) {
      const f = spectrum.freqsHz[i];
      const p = spectrum.psd[i];
      if (f < 1.0 || (fMaxHz && f > fMaxHz)) continue;
      if (p > spectrum.psd[i - 1] && p >= spectrum.psd[i + 1] && p > med * 2) {
        peaks.push({
          freq_hz: f,
          prominence_db: Math.max(0, 10 * Math.log10(p / med)),
          psd: p,
        });
      }
    }
    peaks.sort((a, b) => b.psd - a.psd);
    const chosen: StructuralModePeakV2[] = [];
    for (const pk of peaks) {
      if (chosen.some((c) => Math.abs(c.freq_hz - pk.freq_hz) < 3.0)) continue;
      chosen.push({
        rank: chosen.length + 1,
        freq_hz: pk.freq_hz,
        prominence_db: pk.prominence_db,
      });
      if (chosen.length >= 6) break;
    }
    chosen.sort((a, b) => a.freq_hz - b.freq_hz);
    return chosen.map((m, idx) => ({ ...m, rank: idx + 1 }));
  }, [machineType, structuralModes, spectrum, fMaxHz]);

  if (machineType === "STRUCTURAL") {
    const selectedHz = activeFreqHz ?? ods?.frequency_hz ?? null;
    const width = 400;
    const height = 142;
    const baseY = height - 28;
    const maxH = 82;
    const maxDb = Math.max(
      40,
      Math.ceil(
        Math.max(...resolvedStructuralModes.map((m) => m.prominence_db), 30) / 10,
      ) * 10,
    );
    const count = Math.max(1, resolvedStructuralModes.length);
    const spanW = width - 64;
    const step = count > 1 ? spanW / count : spanW;

    return (
      <div
        data-testid="modal-resonance-profile"
        className="surface-elevated rounded-lg p-3 flex flex-col gap-2"
      >
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
            Modal Resonance Profile (Hz)
          </span>
          <span className="font-mono text-xs text-[var(--text-muted)]">
            Structural Natural Modes
          </span>
        </div>

        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-[142px] overflow-visible select-none"
          role="img"
          aria-label="Structural modal resonance profile in hertz"
        >
          <line
            x1={28}
            y1={baseY}
            x2={width - 8}
            y2={baseY}
            stroke="var(--border-strong)"
            strokeWidth="1.2"
          />
          <line
            x1={28}
            y1={baseY - maxH}
            x2={width - 8}
            y2={baseY - maxH}
            stroke="var(--border-hairline)"
            strokeDasharray="2 3"
          />
          <text x={2} y={baseY - maxH + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
            {maxDb}
          </text>
          <text x={8} y={baseY + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
            0
          </text>

          {resolvedStructuralModes.length === 0 ? (
            <text
              x={width / 2}
              y={baseY - maxH * 0.45}
              textAnchor="middle"
              fontSize="12"
              fill="var(--text-muted)"
            >
              No distinct structural modal peaks detected above noise floor
            </text>
          ) : (
            resolvedStructuralModes.map((m, idx) => {
              const cx = 42 + idx * step + step * 0.4;
              const barH = Math.max(4, (Math.min(maxDb, Math.max(0, m.prominence_db)) / maxDb) * maxH);
              const tipY = baseY - barH;
              const isSelected = Boolean(
                selectedHz && Math.abs(m.freq_hz - selectedHz) <= Math.max(1.5, m.freq_hz * 0.06),
              );
              const fill = isSelected
                ? isLight
                  ? "#0284C7"
                  : "#22D3EE"
                : isLight
                  ? "#0EA5E9"
                  : "#38BDF8";

              return (
                <g
                  key={`mode-${m.rank}-${m.freq_hz}`}
                  onClick={() => onSelectFreqHz?.(m.freq_hz)}
                  className={onSelectFreqHz ? "cursor-pointer" : undefined}
                >
                  {isSelected && (
                    <rect
                      x={cx - 24}
                      y={12}
                      width={48}
                      height={height - 16}
                      rx={6}
                      fill={isLight ? "rgba(2, 132, 199, 0.10)" : "rgba(34, 211, 238, 0.14)"}
                      stroke={isLight ? "rgba(2, 132, 199, 0.40)" : "rgba(34, 211, 238, 0.45)"}
                      strokeWidth="1"
                    />
                  )}
                  <rect
                    x={cx - 10}
                    y={tipY}
                    width={20}
                    height={barH}
                    rx={3}
                    fill={fill}
                    opacity={isSelected ? 1 : 0.82}
                  />
                  <text
                    x={cx}
                    y={Math.max(12, tipY - 5)}
                    textAnchor="middle"
                    fontSize="11.5"
                    fontWeight="600"
                    fontFamily="monospace"
                    fill={isLight ? "#0F172A" : "#E2E8F0"}
                  >
                    {m.prominence_db.toFixed(0)}dB
                  </text>
                  <text
                    x={cx}
                    y={height - 5}
                    textAnchor="middle"
                    fontSize="12"
                    fontWeight={isSelected ? "700" : "600"}
                    fontFamily="monospace"
                    fill={isSelected ? fill : "var(--text-secondary)"}
                  >
                    {m.freq_hz.toFixed(1)}Hz
                  </text>
                </g>
              );
            })
          )}
        </svg>

        <div className="flex items-center justify-between text-xs font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-hairline)]">
          <span>
            {resolvedStructuralModes[0]
              ? `f1 = ${resolvedStructuralModes[0].freq_hz.toFixed(2)} Hz`
              : "Awaiting modal scan"}
          </span>
          <span>Click mode bar to inspect ODS</span>
        </div>
      </div>
    );
  }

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

  const width = 400;
  const height = 142;
  const baseY = hasBaselineDelta ? 74 : height - 24;
  const maxHalf = hasBaselineDelta ? 44 : 88;
  const dbSpan = hasBaselineDelta ? 20 : 60;

  return (
    <div
      data-testid="harmonic-fingerprint"
      className="surface-elevated rounded-lg p-3 flex flex-col gap-2"
    >
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
          Harmonic Phase-Reticle Fingerprint
        </span>
        <span className="font-mono text-xs text-[var(--text-muted)]">
          {hasBaselineDelta
            ? evidence?.observability_tier || "BASELINE_DELTA"
            : "Standalone Prominence"}
          {fMaxHz ? ` · fmax ${fMaxHz.toFixed(1)} Hz` : ""}
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-[142px] overflow-visible"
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
          x1={28}
          y1={baseY}
          x2={width - 8}
          y2={baseY}
          stroke="var(--border-strong)"
          strokeWidth="1.2"
          strokeDasharray="3 3"
        />
        {!hasBaselineDelta && (
          <>
            <line
              x1={28}
              y1={baseY - maxHalf * 0.5}
              x2={width - 8}
              y2={baseY - maxHalf * 0.5}
              stroke="var(--border-hairline)"
              strokeWidth="0.9"
              strokeDasharray="2 3"
            />
            <text x={2} y={baseY - maxHalf + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              60
            </text>
            <text x={2} y={baseY - maxHalf * 0.5 + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              30
            </text>
            <text x={6} y={baseY + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              0
            </text>
          </>
        )}
        {hasBaselineDelta && (
          <>
            <text x={8} y={baseY + 4} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              0
            </text>
            <text x={2} y={24} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              +20
            </text>
            <text x={2} y={height - 20} fontSize="11.5" fill="var(--text-muted)" fontFamily="monospace">
              -20
            </text>
          </>
        )}

        {slots.map((slot, idx) => {
          const cx = 56 + idx * 45;
          const freqAtOrder =
            slot.orderMultiple && effectiveF1 ? slot.orderMultiple * effectiveF1 : null;
          const maskedBeyondFmax =
            Boolean(fMaxHz && freqAtOrder && freqAtOrder > fMaxHz);
          const selectedHz = activeFreqHz ?? ods?.frequency_hz ?? null;
          const isOrderSelected = Boolean(
            !maskedBeyondFmax &&
              freqAtOrder &&
              selectedHz &&
              Math.abs(freqAtOrder - selectedHz) <= Math.max(0.75, freqAtOrder * 0.12),
          );

          const hasVal = typeof slot.dbVal === "number" && Number.isFinite(slot.dbVal);
          const rawDb = hasVal ? (slot.dbVal as number) : 0;
          const clamped = hasVal
            ? hasBaselineDelta
              ? Math.max(-dbSpan, Math.min(dbSpan, rawDb))
              : Math.max(0, Math.min(dbSpan, rawDb))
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
          const valLabel =
            hasVal && Math.abs(rawDb) >= 0.5
              ? `${hasBaselineDelta && rawDb > 0 ? "+" : ""}${rawDb.toFixed(1)}`
              : null;
          const labelY =
            clamped >= 0
              ? Math.max(13, tipY - 10)
              : Math.min(height - 24, tipY + 17);

          return (
            <g key={slot.label}>
              {isOrderSelected && (
                <rect
                  x={cx - 19}
                  y={16}
                  width={38}
                  height={height - 38}
                  rx={6}
                  fill={isLight ? "rgba(2, 132, 199, 0.10)" : "rgba(56, 189, 248, 0.12)"}
                  stroke={isLight ? "rgba(2, 132, 199, 0.35)" : "rgba(56, 189, 248, 0.42)"}
                  strokeWidth="1"
                />
              )}
              {maskedBeyondFmax ? (
                <rect
                  x={cx - 15}
                  y={20}
                  width={30}
                  height={height - 44}
                  rx={4}
                  fill="url(#fmax-hatch)"
                  stroke="var(--border-hairline)"
                  strokeWidth="0.9"
                />
              ) : (
                <>
                  {hasVal && (
                    <line
                      x1={cx}
                      y1={baseY}
                      x2={cx}
                      y2={tipY}
                      stroke={barColor}
                      strokeWidth={9}
                      strokeLinecap="round"
                      opacity={isOrderSelected ? 0.34 : 0.16}
                    />
                  )}
                  <line
                    x1={cx}
                    y1={baseY}
                    x2={cx}
                    y2={hasVal ? tipY : baseY}
                    stroke={barColor}
                    strokeWidth={hasVal ? 4 : 1.5}
                    strokeLinecap="round"
                  />
                  {hasVal && (
                    <>
                      {isOrderSelected && (
                        <circle
                          cx={cx}
                          cy={tipY}
                          r={8.5}
                          fill="none"
                          stroke={isLight ? "#0284C7" : "#38BDF8"}
                          strokeWidth="1.5"
                          opacity="0.85"
                        />
                      )}
                      <circle
                        cx={cx}
                        cy={tipY}
                        r={5.5}
                        fill={dotColor}
                        stroke={isLight ? "#FFFFFF" : "#0A0B0E"}
                        strokeWidth="1.8"
                      />
                      {valLabel && (
                        <text
                          x={cx}
                          y={labelY}
                          textAnchor="middle"
                          fontSize="11.5"
                          fontWeight="600"
                          fontFamily="monospace"
                          fill={
                            isElevated
                              ? isLight
                                ? "#DC2626"
                                : "#FCA5A5"
                              : isLight
                                ? "#0F172A"
                                : "#E2E8F0"
                          }
                        >
                          {valLabel}
                        </text>
                      )}
                    </>
                  )}
                </>
              )}
              <text
                x={cx}
                y={height - 4}
                textAnchor="middle"
                fontSize="12"
                fontWeight={isOrderSelected ? "700" : "500"}
                fontFamily="monospace"
                fill={
                  isOrderSelected
                    ? isLight
                      ? "#0284C7"
                      : "#38BDF8"
                    : maskedBeyondFmax
                      ? "var(--text-muted)"
                      : "var(--text-secondary)"
                }
              >
                {slot.label}
              </text>
            </g>
          );
        })}
      </svg>

      <div className="flex items-center justify-between text-xs font-mono text-[var(--text-muted)] pt-1 border-t border-[var(--border-hairline)]">
        <span className="flex items-center gap-2.5">
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-sky-400" /> 0°
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-amber-400" /> 90°
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-rose-500" /> 180°
          </span>
        </span>
        <span>dB peak labels · Hatched &gt; fmax</span>
      </div>
    </div>
  );
};
