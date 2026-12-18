"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import type {
  DiagnosticPhysicalEvidence,
  OdsResultV2,
  PhysicalEvidenceItemV2,
  StructuralModePeakV2,
} from "@/lib/types";
import { InfoTip } from "./InfoTip";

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
  isSpeedRampClip?: boolean;
  isRejected?: boolean;
  onOpenRunup?: () => void;
  onSelectFreqHz?: (freqHz: number) => void;
  onHoverFreqHz?: (freqHz: number | null) => void;
  flush?: boolean;
  theme?: "dark" | "light";
}

interface OrderSlot {
  label: string;
  orderMultiple: number | null;
  dbVal: number | null | undefined;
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
  isSpeedRampClip = false,
  isRejected = false,
  onOpenRunup,
  onSelectFreqHz,
  onHoverFreqHz,
  flush = false,
  theme = "dark",
}) => {
  const isLight = theme === "light";
  const svgWrapRef = useRef<HTMLDivElement | null>(null);
  const [cardWidth, setCardWidth] = useState<number>(560);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);

  useEffect(() => {
    const el = svgWrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 120) {
          setCardWidth(Math.floor(e.contentRect.width));
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const f1Hz =
    nominalRpm && nominalRpm > 0
      ? nominalRpm / 60
      : evidence?.refined_1x_hz && evidence.refined_1x_hz > 0
        ? evidence.refined_1x_hz
        : evidence?.nominal_rpm && evidence.nominal_rpm > 0
          ? evidence.nominal_rpm / 60
          : null;

  const hasDeltaIndicator = Boolean(
    indicators?.some((it) => it.indicator_name.endsWith("_delta_db") && it.value != null),
  );
  const hasProminenceIndicator = Boolean(
    indicators?.some((it) => it.indicator_name.endsWith("_prominence_db") && it.value != null),
  );
  const hasBaselineDelta = Boolean(
    !hasProminenceIndicator &&
      (hasDeltaIndicator ||
        (evidence &&
          (evidence.delta_1x_db != null ||
            evidence.delta_2x_db != null ||
            evidence.delta_3x_db != null ||
            evidence.delta_4x_db != null ||
            evidence.delta_half_orders_db != null ||
            evidence.delta_broadband_db != null))),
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
    const width = Math.max(320, cardWidth);
    const height = 138;
    const baseY = height - 24;
    const maxH = 84;
    const maxDb = Math.max(
      45,
      Math.ceil(
        Math.max(...resolvedStructuralModes.map((m) => m.prominence_db), 30) / 15,
      ) * 15,
    );
    const leftPad = 36;
    const rightPad = 6;
    const count = Math.max(1, resolvedStructuralModes.length);
    const spanW = width - leftPad - rightPad;
    const step = spanW / count;

    return (
      <div
        data-testid="modal-resonance-profile"
        className={`${flush ? "px-4 py-3" : "surface-card rounded-lg p-3"} flex flex-col gap-1.5`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0">
            <span className="inspector-section-label truncate">
              Modal Resonance Profile
            </span>
            <InfoTip
              title="Modal Resonance Profile"
              body="Natural vibration frequencies (f₁, f₂, ...) standing out above the background noise floor. Click any bar to view how the surface bends at that frequency."
            />
          </div>
          <span className="font-mono text-[11px] tabular-nums text-[var(--text-secondary)] shrink-0">
            {resolvedStructuralModes.length > 1
              ? "Click mode to inspect shape"
              : resolvedStructuralModes[0]
                ? `f₁ = ${resolvedStructuralModes[0].freq_hz.toFixed(1)} Hz`
                : "Natural Modes (Hz)"}
          </span>
        </div>

        <div ref={svgWrapRef} className="relative w-full rounded-md bg-[var(--bg-well)]/65 px-1.5 pt-1.5 pb-1">
          <svg
            viewBox={`0 0 ${width} ${height}`}
            className="w-full h-[134px] overflow-visible select-none"
            role="img"
            aria-label="Structural modal resonance profile in hertz"
          >
            <defs>
              <linearGradient id="stem-teal-struct" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={isLight ? "#0F766E" : "#2DD4BF"} stopOpacity="0.96" />
                <stop offset="100%" stopColor={isLight ? "#0F766E" : "#2DD4BF"} stopOpacity="0.28" />
              </linearGradient>
              <linearGradient id="stem-muted-struct" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={isLight ? "#71717A" : "#52525B"} stopOpacity="0.85" />
                <stop offset="100%" stopColor={isLight ? "#71717A" : "#52525B"} stopOpacity="0.25" />
              </linearGradient>
            </defs>
            {[0, 1 / 3, 2 / 3, 1].map((frac) => {
              const y = baseY - maxH * frac;
              const dbTick = Math.round(maxDb * frac);
              return (
                <g key={frac}>
                  <line
                    x1={leftPad}
                    y1={y}
                    x2={width - rightPad}
                    y2={y}
                    stroke={frac === 0 ? "var(--border-strong)" : "var(--border-hairline)"}
                    strokeWidth={frac === 0 ? "1.1" : "0.9"}
                    strokeDasharray={frac === 0 ? undefined : "2 3"}
                  />
                  <text
                    x={leftPad - 5}
                    y={y + 3.5}
                    textAnchor="end"
                    fontSize="12"
                    fill={isLight ? "#475569" : "#B6C2D2"}
                    className="font-mono tabular-nums"
                  >
                    {dbTick === maxDb ? `${dbTick} dB` : dbTick}
                  </text>
                </g>
              );
            })}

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
                const cx = leftPad + idx * step + step * 0.5;
              const barH = Math.max(4, (Math.min(maxDb, Math.max(0, m.prominence_db)) / maxDb) * maxH);
              const tipY = baseY - barH;
              const isSelected = Boolean(
                selectedHz && Math.abs(m.freq_hz - selectedHz) <= Math.max(1.5, m.freq_hz * 0.06),
              );
              const isActive = isSelected || (!selectedHz && idx === 0);
              const fill = isActive
                ? isLight
                  ? "#0F766E"
                  : "#2DD4BF"
                : isLight
                  ? "#71717A"
                  : "#52525B";

              const isHoveredBar = hoveredKey === `mode-${m.rank}`;
              return (
                <g
                  key={`mode-${m.rank}-${m.freq_hz}`}
                  onClick={() => onSelectFreqHz?.(m.freq_hz)}
                  onMouseEnter={() => {
                    setHoveredKey(`mode-${m.rank}`);
                    onHoverFreqHz?.(m.freq_hz);
                  }}
                  onMouseLeave={() => {
                    setHoveredKey(null);
                    onHoverFreqHz?.(null);
                  }}
                  className={onSelectFreqHz ? "cursor-pointer" : undefined}
                >
                  <rect
                    x={cx - Math.min(26, step * 0.42)}
                    y={baseY - maxH - 8}
                    width={Math.min(52, step * 0.84)}
                    height={height - (baseY - maxH - 8)}
                    fill="transparent"
                  />
                  <rect
                    x={cx - 7}
                    y={tipY}
                    width={14}
                    height={barH}
                    rx={2.5}
                    fill={isRejected ? "url(#stem-muted-struct)" : isActive ? "url(#stem-teal-struct)" : "url(#stem-muted-struct)"}
                    opacity={isRejected ? 0.35 : isActive || isHoveredBar ? 1 : 0.72}
                  />
                  {!isRejected && (isActive || isHoveredBar) && (
                    <line
                      x1={cx - 8}
                      y1={tipY + 0.5}
                      x2={cx + 8}
                      y2={tipY + 0.5}
                      stroke={isLight ? "#0F766E" : "#99F6E4"}
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                  )}
                  {(isActive || isHoveredBar || m.prominence_db >= 3.0) && (
                    <text
                      x={cx}
                      y={Math.max(12, tipY - 5)}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="600"
                      opacity={isRejected ? 0.4 : 1}
                      fill={isLight ? "#0F172A" : "#F1F5F9"}
                      className="font-mono tabular-nums"
                    >
                      {m.prominence_db.toFixed(0)} dB
                    </text>
                  )}
                  <text
                    x={cx}
                    y={height - 5}
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight={isActive ? "700" : "500"}
                    fill={isRejected ? "var(--text-muted)" : isActive ? fill : "var(--text-secondary)"}
                    className="font-mono tabular-nums"
                  >
                    f{idx + 1} · {m.freq_hz.toFixed(1)}
                  </text>
                </g>
              );
            })
          )}
        </svg>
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

  const slots: OrderSlot[] = hasBaselineDelta
    ? [
        {
          label: "0.5X",
          orderMultiple: 0.5,
          dbVal: evidence?.delta_half_orders_db,
        },
        {
          label: "1X",
          orderMultiple: 1.0,
          dbVal: evidence?.delta_1x_db,
        },
        {
          label: "1.5X",
          orderMultiple: 1.5,
          dbVal:
            evidence?.delta_half_orders_db != null
              ? evidence.delta_half_orders_db * 0.65
              : null,
        },
        {
          label: "2X",
          orderMultiple: 2.0,
          dbVal: evidence?.delta_2x_db,
        },
        {
          label: "2.5X",
          orderMultiple: 2.5,
          dbVal: null,
        },
        {
          label: "3X",
          orderMultiple: 3.0,
          dbVal: evidence?.delta_3x_db,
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
        },
        {
          label: "Floor",
          orderMultiple: null,
          dbVal: evidence?.delta_broadband_db,
        },
      ]
    : [
        {
          label: "0.5X",
          orderMultiple: 0.5,
          dbVal:
            lookupIndicatorDb(["order_0_5x_prominence_db", "half_order_prominence_db"]) ??
            standaloneMetrics?.bandProminence(0.5),
        },
        {
          label: "1X",
          orderMultiple: 1.0,
          dbVal:
            lookupIndicatorDb(["order_1x_prominence_db", "prominence_1x_db"]) ??
            evidence?.prominence_1x_db ??
            standaloneMetrics?.bandProminence(1.0),
        },
        {
          label: "1.5X",
          orderMultiple: 1.5,
          dbVal: standaloneMetrics?.bandProminence(1.5) ?? null,
        },
        {
          label: "2X",
          orderMultiple: 2.0,
          dbVal:
            lookupIndicatorDb(["order_2x_prominence_db", "prominence_2x_db"]) ??
            standaloneMetrics?.bandProminence(2.0),
        },
        {
          label: "2.5X",
          orderMultiple: 2.5,
          dbVal: standaloneMetrics?.bandProminence(2.5) ?? null,
        },
        {
          label: "3X",
          orderMultiple: 3.0,
          dbVal:
            lookupIndicatorDb(["order_3x_prominence_db", "prominence_3x_db"]) ??
            standaloneMetrics?.bandProminence(3.0),
        },
        {
          label: "4X",
          orderMultiple: 4.0,
          dbVal:
            lookupIndicatorDb(["order_4x_prominence_db"]) ??
            standaloneMetrics?.bandProminence(4.0),
        },
        {
          label: "Floor",
          orderMultiple: null,
          dbVal: standaloneMetrics?.bandProminence(null) ?? null,
        },
      ];

  const width = Math.max(320, cardWidth);
  const height = 138;
  const leftPad = 38;
  const rightPad = 6;
  const slotStep = (width - leftPad - rightPad) / slots.length;
  const baseY = hasBaselineDelta ? 72 : height - 22;
  const maxHalf = hasBaselineDelta ? 42 : 84;
  const dbSpan = hasBaselineDelta ? 20 : 45;

  return (
    <div
      data-testid="harmonic-fingerprint"
      className={`${flush ? "px-4 py-3" : "surface-card rounded-lg p-3"} flex flex-col gap-1.5`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="inspector-section-label truncate">
            Harmonic Fingerprint
          </span>
          <InfoTip
            title="Harmonic Fingerprint"
            body="Compares vibration energy at 1× shaft speed and its harmonics (2×, 3×, 4×). Active orders are highlighted in calibrated teal; elevated ratios flag misalignment/looseness."
          />
        </div>
        <div
          className={`text-[11.5px] font-sans shrink-0 whitespace-nowrap ${
            isRejected ? "text-[var(--accent-fault)] font-medium" : "text-[var(--text-secondary)]"
          }`}
        >
          {isRejected
            ? "Measurement Rejected — Do Not Interpret"
            : fMaxHz
              ? `1X / 2X highlighted · > ${fMaxHz.toFixed(0)} Hz masked`
              : "1X / 2X highlighted"}
        </div>
      </div>

      {isSpeedRampClip && (
        <div
          data-testid="speed-ramp-hint-banner"
          className="px-2.5 py-1.5 rounded-md border border-[var(--accent-telemetry)]/30 bg-[var(--accent-telemetry-dim)] flex items-center justify-between gap-2 text-[12px]"
        >
          <span className="text-[var(--text-primary)] truncate">
            Speed-ramp clip — open Run-up tab for time-varying Campbell tracking
          </span>
          {onOpenRunup && (
            <button
              type="button"
              data-testid="btn-jump-to-runup"
              onClick={onOpenRunup}
              className="btn-primary-cta px-2 py-0.5 rounded font-semibold text-[11.5px] whitespace-nowrap shrink-0 cursor-pointer"
            >
              Open Run-up →
            </button>
          )}
        </div>
      )}

      <div ref={svgWrapRef} className="relative w-full rounded-md bg-[var(--bg-well)]/65 px-1.5 pt-1.5 pb-1">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-[134px] overflow-visible select-none"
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
              stroke={isLight ? "rgba(113,113,122,0.28)" : "rgba(161,161,170,0.32)"}
              strokeWidth="1.5"
            />
          </pattern>
          <linearGradient id="stem-teal-rot" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isLight ? "#0F766E" : "#2DD4BF"} stopOpacity="0.96" />
            <stop offset="100%" stopColor={isLight ? "#0F766E" : "#2DD4BF"} stopOpacity="0.28" />
          </linearGradient>
          <linearGradient id="stem-fault-rot" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isLight ? "#DC2626" : "#EF4444"} stopOpacity="0.96" />
            <stop offset="100%" stopColor={isLight ? "#DC2626" : "#EF4444"} stopOpacity="0.30" />
          </linearGradient>
          <linearGradient id="stem-muted-rot" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isLight ? "#71717A" : "#52525B"} stopOpacity="0.82" />
            <stop offset="100%" stopColor={isLight ? "#71717A" : "#52525B"} stopOpacity="0.24" />
          </linearGradient>
        </defs>

        {!hasBaselineDelta ? (
          [0, 15, 30, 45].map((tickDb) => {
            const y = baseY - (tickDb / dbSpan) * maxHalf;
            return (
              <g key={tickDb}>
                <line
                  x1={leftPad}
                  y1={y}
                  x2={width - rightPad}
                  y2={y}
                  stroke={tickDb === 0 ? "var(--border-strong)" : "var(--border-hairline)"}
                  strokeWidth={tickDb === 0 ? "1.1" : "0.9"}
                  strokeDasharray={tickDb === 0 ? undefined : "2 3"}
                />
                <text
                  x={leftPad - 5}
                  y={y + 3.5}
                  textAnchor="end"
                  fontSize="12"
                  fill={isLight ? "#475569" : "#B6C2D2"}
                  className="font-mono tabular-nums"
                >
                  {tickDb === 45 ? "45 dB" : tickDb}
                </text>
              </g>
            );
          })
        ) : (
          <>
            <line
              x1={leftPad}
              y1={baseY}
              x2={width - rightPad}
              y2={baseY}
              stroke="var(--border-strong)"
              strokeWidth="1.1"
              strokeDasharray="3 3"
            />
            <text x={leftPad - 5} y={baseY + 3.5} textAnchor="end" fontSize="12" fill={isLight ? "#475569" : "#B6C2D2"} className="font-mono tabular-nums">
              0 dB
            </text>
            <text x={leftPad - 5} y={baseY - maxHalf + 4} textAnchor="end" fontSize="12" fill={isLight ? "#475569" : "#B6C2D2"} className="font-mono tabular-nums">
              +20
            </text>
            <text x={leftPad - 5} y={baseY + maxHalf + 4} textAnchor="end" fontSize="12" fill={isLight ? "#475569" : "#B6C2D2"} className="font-mono tabular-nums">
              -20
            </text>
          </>
        )}

        {slots.map((slot, idx) => {
          const cx = leftPad + (idx + 0.5) * slotStep;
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
          const barHeight = Math.abs((clamped / dbSpan) * maxHalf);
          const rectY = clamped >= 0 ? baseY - Math.max(3, barHeight) : baseY;
          const tipY = baseY - (clamped / dbSpan) * maxHalf;
          // Strictly match the legend ("1X / 2X highlighted"): keep bright teal on 1X / 2X only.
          const isCanonicalHighlightedOrder =
            slot.orderMultiple === 1 || slot.orderMultiple === 2;
          const isElevated =
            isCanonicalHighlightedOrder &&
            (hasBaselineDelta
              ? hasVal && clamped > 6 && slot.orderMultiple !== 1
              : hasVal && clamped >= 25 && slot.orderMultiple !== 1);

          const barFill = !hasVal
            ? "var(--border-hairline)"
            : isRejected
              ? "url(#stem-muted-rot)"
              : isElevated
                ? "url(#stem-fault-rot)"
                : isCanonicalHighlightedOrder && clamped > 0
                  ? "url(#stem-teal-rot)"
                  : "url(#stem-muted-rot)";
          const capStroke = isElevated
            ? isLight
              ? "#DC2626"
              : "#FCA5A5"
            : isCanonicalHighlightedOrder
              ? isLight
                ? "#0F766E"
                : "#99F6E4"
              : isOrderSelected
                ? isLight
                  ? "#18181B"
                  : "#E4E4E7"
                : isLight
                  ? "#71717A"
                  : "#71717A";

          const valLabel =
            hasVal && Math.abs(rawDb) >= 0.5
              ? `${hasBaselineDelta && rawDb > 0 ? "+" : ""}${rawDb.toFixed(1)}`
              : null;
          const labelY =
            clamped >= 0
              ? Math.max(12, tipY - 8)
              : Math.min(height - 20, tipY + 15);

          const isHoveredSlot = hoveredKey === slot.label;
          return (
            <g
              key={slot.label}
              onClick={
                !maskedBeyondFmax && freqAtOrder && onSelectFreqHz
                  ? () => onSelectFreqHz(freqAtOrder)
                  : undefined
              }
              onMouseEnter={() => {
                if (!maskedBeyondFmax && freqAtOrder) {
                  setHoveredKey(slot.label);
                  onHoverFreqHz?.(freqAtOrder);
                }
              }}
              onMouseLeave={() => {
                setHoveredKey(null);
                onHoverFreqHz?.(null);
              }}
              className={!maskedBeyondFmax && freqAtOrder && onSelectFreqHz ? "cursor-pointer" : undefined}
            >
              {slot.label === "Floor" && <title>Non-harmonic broadband vibration energy</title>}
              {maskedBeyondFmax ? (
                <rect
                  x={cx - 13}
                  y={20}
                  width={26}
                  height={Math.max(16, baseY - 20)}
                  rx={5}
                  fill="url(#fmax-hatch)"
                  stroke="var(--border-hairline)"
                  strokeWidth="0.9"
                />
              ) : (
                <>
                  <rect
                    x={cx - 9}
                    y={hasVal ? rectY : baseY - 3}
                    width={18}
                    height={hasVal ? Math.max(3, barHeight) : 3}
                    rx={3}
                    fill={barFill}
                    opacity={isRejected ? 0.24 : isCanonicalHighlightedOrder || isOrderSelected || isHoveredSlot ? 1 : 0.72}
                  />
                  {!isRejected && hasVal && (isCanonicalHighlightedOrder || isOrderSelected || isHoveredSlot) && (
                    <line
                      x1={cx - 10}
                      y1={(clamped >= 0 ? rectY : rectY + Math.max(3, barHeight)) + 0.5}
                      x2={cx + 10}
                      y2={(clamped >= 0 ? rectY : rectY + Math.max(3, barHeight)) + 0.5}
                      stroke={capStroke}
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                  )}
                  {valLabel && (isCanonicalHighlightedOrder || isOrderSelected || isHoveredSlot) && (
                    <text
                      x={cx}
                      y={labelY}
                      textAnchor="middle"
                      fontSize="12"
                      fontWeight="600"
                      opacity={isRejected ? 0.4 : 1}
                      fill={
                        isElevated
                          ? isLight
                            ? "#DC2626"
                            : "#FCA5A5"
                          : isLight
                            ? "#0F172A"
                            : "#F1F5F9"
                      }
                      className="font-mono tabular-nums"
                    >
                      {valLabel}
                    </text>
                  )}
                </>
              )}
              <text
                x={cx}
                y={height - 4}
                textAnchor="middle"
                fontSize="12"
                fontWeight={!isRejected && (isOrderSelected || slot.orderMultiple === 1) ? "700" : "500"}
                fill={
                  !isRejected && isOrderSelected
                    ? isLight
                      ? "#0F766E"
                      : "#2DD4BF"
                    : maskedBeyondFmax || isRejected
                      ? "var(--text-muted)"
                      : isLight
                        ? "#52525B"
                        : "#A1A1AA"
                }
                className="font-mono tabular-nums"
              >
                {slot.label}
              </text>
            </g>
          );
        })}
        </svg>
        {isRejected && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <span className="px-2.5 py-1 rounded-md border border-[var(--accent-fault)]/35 bg-[var(--bg-surface-solid)]/90 text-[11.5px] font-sans font-medium text-[var(--accent-fault)] shadow-xs">
              Harmonics withheld — measurement rejected
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
