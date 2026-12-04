"use client";

import React, { useState, useMemo, useEffect } from "react";
import type { SpectralMetrics } from "@/lib/types";
import { BarChart2, ShieldAlert } from "lucide-react";

interface SpectrumPlotProps {
  xMetrics?: SpectralMetrics | null;
  yMetrics?: SpectralMetrics | null;
  baselineFreqHz?: number | null;
  baselineFreqX?: number | null;
  baselineFreqY?: number | null;
  nominalRpm?: number | null;
  showHarmonicOrders?: boolean;
  overlayFrequenciesHz?: number[];
  overlayPsd?: number[];
  overlayLabel?: string;
  height?: number;
  selectedFreqHz?: number | null;
  onFrequencySelect?: (freqHz: number) => void;
  clickablePeaks?: Array<{ freqHz: number; label: string }>;
}

export const SpectrumPlot: React.FC<SpectrumPlotProps> = ({
  xMetrics,
  yMetrics,
  baselineFreqHz,
  baselineFreqX,
  baselineFreqY,
  nominalRpm = null,
  showHarmonicOrders,
  overlayFrequenciesHz,
  overlayPsd,
  overlayLabel,
  height = 240,
  selectedFreqHz = null,
  onFrequencySelect,
  clickablePeaks,
}) => {
  const effectiveBaselineFreqX = baselineFreqHz ?? baselineFreqX ?? null;
  const [useLogScale, setUseLogScale] = useState<boolean>(true);
  const [activeAxis, setActiveAxis] = useState<"both" | "x" | "y">("both");
  const [ordersEnabled, setOrdersEnabled] = useState<boolean>(
    showHarmonicOrders ?? (nominalRpm != null && nominalRpm > 0),
  );
  const [rpmInput, setRpmInput] = useState<string>(
    nominalRpm != null && nominalRpm > 0 ? String(nominalRpm) : "",
  );
  const [hoverCoord, setHoverCoord] = useState<{
    freq: number;
    psdX?: number;
    psdY?: number;
    xPx: number;
    yPx: number;
  } | null>(null);

  useEffect(() => {
    if (showHarmonicOrders !== undefined) {
      setOrdersEnabled(showHarmonicOrders);
    }
  }, [showHarmonicOrders]);

  useEffect(() => {
    if (nominalRpm != null && nominalRpm > 0) {
      setRpmInput(String(nominalRpm));
      if (showHarmonicOrders === undefined) {
        setOrdersEnabled(true);
      }
    } else {
      setRpmInput("");
      if (showHarmonicOrders === undefined) {
        setOrdersEnabled(false);
      }
    }
  }, [nominalRpm, showHarmonicOrders]);

  // Extract frequencies and PSD arrays
  const freqs = xMetrics?.frequencies || yMetrics?.frequencies || [];
  const psdX = xMetrics?.psd || [];
  const psdY = yMetrics?.psd || [];

  const nyquistHz = xMetrics?.nyquist_hz || yMetrics?.nyquist_hz || 30.0;
  const usableMaxHz = xMetrics?.usable_max_hz || yMetrics?.usable_max_hz || nyquistHz * 0.85;

  // Max PSD calculations for scaling (Power decibels = 10 * log10(PSD px²/Hz))
  const { maxPsd, minPsdDb, maxPsdDb } = useMemo(() => {
    let maxVal = 1e-12;
    if (activeAxis !== "y") {
      for (const v of psdX) if (v > maxVal) maxVal = v;
      if (overlayPsd) {
        for (const v of overlayPsd) if (v > maxVal) maxVal = v;
      }
    }
    if (activeAxis !== "x") {
      for (const v of psdY) if (v > maxVal) maxVal = v;
    }
    const rawMaxDb = 10 * Math.log10(Math.max(maxVal, 1e-12));
    const maxDb = Math.ceil(rawMaxDb / 5) * 5;
    const minDb = maxDb - 50; // 50 dB dynamic range
    return { maxPsd: maxVal, minPsdDb: minDb, maxPsdDb: maxDb };
  }, [psdX, psdY, overlayPsd, activeAxis]);

  // SVG dimensions
  const padding = { top: 20, right: 30, bottom: 30, left: 55 };
  const plotWidth = 700; // virtual SVG units
  const plotHeight = height;
  const innerW = plotWidth - padding.left - padding.right;
  const innerH = plotHeight - padding.top - padding.bottom;

  // Coordinates transform functions
  const scaleX = (freq: number) => {
    return padding.left + (Math.min(freq, nyquistHz) / nyquistHz) * innerW;
  };

  const scaleY = (psdVal: number) => {
    if (useLogScale) {
      const dbVal = 10 * Math.log10(Math.max(psdVal, 1e-12));
      const norm = (dbVal - minPsdDb) / Math.max(1, maxPsdDb - minPsdDb);
      return padding.top + innerH * (1 - Math.max(0, Math.min(1, norm)));
    }
    const norm = psdVal / Math.max(maxPsd, 1e-9);
    return padding.top + innerH * (1 - Math.max(0, Math.min(1, norm)));
  };

  // Build SVG path strings
  const pathX = useMemo(() => {
    if (activeAxis === "y" || freqs.length === 0 || psdX.length === 0) return "";
    return freqs
      .map((f, i) => {
        const x = scaleX(f);
        const y = scaleY(psdX[i] || 0);
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  }, [freqs, psdX, activeAxis, useLogScale, minPsdDb, maxPsdDb, maxPsd, nyquistHz]);

  const pathY = useMemo(() => {
    if (activeAxis === "x" || freqs.length === 0 || psdY.length === 0) return "";
    return freqs
      .map((f, i) => {
        const x = scaleX(f);
        const y = scaleY(psdY[i] || 0);
        return `${i === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  }, [freqs, psdY, activeAxis, useLogScale, minPsdDb, maxPsdDb, maxPsd, nyquistHz]);

  const pathOverlay = useMemo(() => {
    if (
      activeAxis === "y" ||
      !overlayFrequenciesHz ||
      !overlayPsd ||
      overlayFrequenciesHz.length === 0 ||
      overlayPsd.length === 0
    ) {
      return "";
    }
    const cmds: string[] = [];
    for (let i = 0; i < overlayFrequenciesHz.length; i++) {
      const f = overlayFrequenciesHz[i];
      if (f > nyquistHz) continue;
      const x = scaleX(f);
      const y = scaleY(overlayPsd[i] || 0);
      cmds.push(`${cmds.length === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`);
    }
    return cmds.join(" ");
  }, [
    overlayFrequenciesHz,
    overlayPsd,
    activeAxis,
    useLogScale,
    minPsdDb,
    maxPsdDb,
    maxPsd,
    nyquistHz,
  ]);

  // Usable limit x coord
  const usableEdgeX = scaleX(usableMaxHz);
  const nyquistEdgeX = scaleX(nyquistHz);

  const parsedRpm = useMemo(() => {
    const val = Number(rpmInput);
    return Number.isFinite(val) && val > 0 ? val : 0;
  }, [rpmInput]);

  const harmonicOrders = useMemo(() => {
    if (!ordersEnabled || parsedRpm <= 0) return [];
    const f1 = parsedRpm / 60.0;
    return [1, 2, 3, 4]
      .map((order) => {
        const freqHz = order * f1;
        return {
          order,
          freqHz,
          label: `${order}X ${freqHz.toFixed(1)}Hz`,
          inRollOff: freqHz > usableMaxHz,
          color: order % 2 === 1 ? "#A78BFA" : "#F59E0B",
        };
      })
      .filter((item) => item.freqHz > 0 && item.freqHz <= nyquistHz);
  }, [ordersEnabled, parsedRpm, usableMaxHz, nyquistHz]);

  // Mouse hover event on SVG
  const handleSvgMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (freqs.length === 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const clientX = e.clientX - rect.left;
    const normX = (clientX / rect.width) * plotWidth;
    const clampedX = Math.max(padding.left, Math.min(padding.left + innerW, normX));
    const targetFreq = ((clampedX - padding.left) / innerW) * nyquistHz;

    // Find closest bin
    let closestIdx = 0;
    let minDiff = 1e9;
    for (let i = 0; i < freqs.length; i++) {
      const diff = Math.abs(freqs[i] - targetFreq);
      if (diff < minDiff) {
        minDiff = diff;
        closestIdx = i;
      }
    }

    setHoverCoord({
      freq: freqs[closestIdx],
      psdX: psdX[closestIdx],
      psdY: psdY[closestIdx],
      xPx: scaleX(freqs[closestIdx]),
      yPx: scaleY(psdX[closestIdx] || psdY[closestIdx] || 0),
    });
  };

  return (
    <div className="flex flex-col gap-3 p-4 bg-[#111317] border border-white/[0.08] rounded-xl">
      {/* Title Row */}
      <div className="flex items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 min-w-0">
          <BarChart2 className="w-3.5 h-3.5 text-sky-400 shrink-0" />
          <span className="font-semibold text-zinc-100 truncate">
            Welch Power Spectral Density
          </span>
          {pathOverlay && (
            <span
              data-testid="spectrum-overlay-chip"
              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 font-mono text-[10px] shrink-0"
            >
              <span className="w-2 border-t-2 border-dashed border-emerald-400" />
              vs {overlayLabel || "Reference"}
            </span>
          )}
        </div>
        <span className="text-[11px] text-zinc-400 font-mono tabular-nums shrink-0">
          Δf = {(xMetrics?.frequency_resolution_hz ?? 0.23).toFixed(2)} Hz
        </span>
      </div>

      {/* Single-Row Control Strip */}
      <div className="flex items-center justify-between gap-1.5 flex-nowrap overflow-x-auto text-[11px]">
        {/* Kinematic RPM & Harmonic Orders (1X–4X) */}
        <div className="flex items-center gap-1 bg-[#161920] border border-white/[0.08] rounded-md p-0.5 shrink-0">
          <button
            type="button"
            data-testid="toggle-harmonic-orders"
            onClick={() => setOrdersEnabled((v) => !v)}
            title="Toggle 1X–4X harmonic order markers"
            className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
              ordersEnabled
                ? "bg-violet-500/20 text-violet-200 border border-violet-400/35 font-medium"
                : "text-zinc-400 hover:text-zinc-100 border border-transparent"
            }`}
          >
            Orders
          </button>
          <input
            type="number"
            min="1"
            step="1"
            data-testid="input-spectrum-rpm"
            value={rpmInput}
            onChange={(e) => {
              const next = e.target.value;
              setRpmInput(next);
              if (Number(next) > 0 && !ordersEnabled) {
                setOrdersEnabled(true);
              }
            }}
            placeholder="RPM"
            aria-label="Shaft speed RPM"
            className="w-12 bg-[#09090b] border border-white/[0.08] rounded px-1.5 py-0.5 text-right font-mono text-zinc-100 placeholder:text-zinc-600 tabular-nums"
          />
        </div>

        {/* Axis Visibility Toggle */}
        <div className="flex items-center bg-[#161920] border border-white/[0.08] rounded-md p-0.5 shrink-0">
          <button
            type="button"
            onClick={() => setActiveAxis("both")}
            className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
              activeAxis === "both"
                ? "bg-zinc-700 text-white font-medium"
                : "text-zinc-400 hover:text-zinc-100"
            }`}
          >
            Both
          </button>
          <button
            type="button"
            onClick={() => setActiveAxis("x")}
            className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
              activeAxis === "x"
                ? "bg-sky-500 text-slate-950 font-semibold"
                : "text-sky-300 hover:text-sky-200"
            }`}
          >
            X
          </button>
          <button
            type="button"
            onClick={() => setActiveAxis("y")}
            className={`px-2 py-0.5 rounded transition cursor-pointer whitespace-nowrap ${
              activeAxis === "y"
                ? "bg-amber-500 text-slate-950 font-semibold"
                : "text-amber-300 hover:text-amber-200"
            }`}
          >
            Y
          </button>
        </div>

        {/* Linear vs Log10 dB Toggle */}
        <button
          type="button"
          onClick={() => setUseLogScale(!useLogScale)}
          className={`px-2 py-1 rounded-md border font-mono text-[10px] transition shrink-0 whitespace-nowrap cursor-pointer ${
            useLogScale
              ? "bg-zinc-800 text-zinc-100 border-white/[0.16]"
              : "bg-[#161920] text-zinc-400 border-white/[0.08] hover:text-zinc-100"
          }`}
        >
          {useLogScale ? "Log dB" : "Linear"}
        </button>
      </div>

      {/* Main SVG spectrum chart */}
      <div className="relative w-full bg-[#09090b] border border-white/[0.08] rounded-lg overflow-hidden select-none">
        <svg
          viewBox={`0 0 ${plotWidth} ${plotHeight}`}
          className="w-full h-auto cursor-crosshair"
          onMouseMove={handleSvgMouseMove}
          onMouseLeave={() => setHoverCoord(null)}
        >
          {/* Y-axis unit indicator */}
          <text
            x={padding.left + 6}
            y={padding.top - 6}
            textAnchor="start"
            fill="rgba(255, 255, 255, 0.45)"
            fontSize="9"
            fontFamily="var(--font-mono)"
          >
            <title>dB re px²/Hz</title>
            {useLogScale ? "dB re px²/Hz" : "px²/Hz"}
          </text>

          {/* Grid lines */}
          {[0, 0.25, 0.5, 0.75, 1.0].map((ratio) => {
            const y = padding.top + innerH * (1 - ratio);
            const dbVal = minPsdDb + ratio * (maxPsdDb - minPsdDb);
            return (
              <g key={`ygrid-${ratio}`}>
                <line
                  x1={padding.left}
                  y1={y}
                  x2={padding.left + innerW}
                  y2={y}
                  stroke="rgba(255, 255, 255, 0.06)"
                  strokeWidth="1"
                />
                <text
                  x={padding.left - 6}
                  y={y + 3}
                  textAnchor="end"
                  fill="rgba(255, 255, 255, 0.35)"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                >
                  <title>dB re px²/Hz</title>
                  {useLogScale
                    ? `${Math.round(dbVal)} dB`
                    : (ratio * maxPsd).toExponential(1)}
                </text>
              </g>
            );
          })}

          {/* Freq X grid */}
          {[0, 0.25, 0.5, 0.75, 1.0].map((ratio) => {
            const freqVal = ratio * nyquistHz;
            const x = scaleX(freqVal);
            return (
              <g key={`xgrid-${ratio}`}>
                <line
                  x1={x}
                  y1={padding.top}
                  x2={x}
                  y2={padding.top + innerH}
                  stroke="rgba(255, 255, 255, 0.06)"
                  strokeWidth="1"
                />
                <text
                  x={x}
                  y={padding.top + innerH + 16}
                  textAnchor="middle"
                  fill="rgba(255, 255, 255, 0.4)"
                  fontSize="9"
                  fontFamily="var(--font-mono)"
                >
                  {freqVal.toFixed(1)} Hz
                </text>
              </g>
            );
          })}

          {/* Bandwidth honesty: Unusable near-Nyquist zone shading */}
          <rect
            x={usableEdgeX}
            y={padding.top}
            width={Math.max(0, nyquistEdgeX - usableEdgeX)}
            height={innerH}
            fill="rgba(251, 113, 133, 0.08)"
            stroke="none"
          />
          <line
            x1={usableEdgeX}
            y1={padding.top}
            x2={usableEdgeX}
            y2={padding.top + innerH}
            stroke="#FB7185"
            strokeDasharray="4 4"
            strokeWidth="1.25"
          />
          <text
            x={usableEdgeX > plotWidth - 160 ? plotWidth - padding.right - 8 : usableEdgeX + 4}
            y={padding.top + 12}
            textAnchor={usableEdgeX > plotWidth - 160 ? "end" : "start"}
            fill="#FB7185"
            fontSize="8"
            fontFamily="var(--font-mono)"
          >
            ROLL-OFF / ALIASING MARGIN
          </text>

          {/* Nyquist boundary */}
          <line
            x1={nyquistEdgeX}
            y1={padding.top}
            x2={nyquistEdgeX}
            y2={padding.top + innerH}
            stroke="rgba(255, 255, 255, 0.3)"
            strokeWidth="1.5"
          />

          {/* PSD Curves */}
          {pathOverlay && (
            <path
              data-testid="spectrum-overlay-path"
              d={pathOverlay}
              fill="none"
              stroke="#10B981"
              strokeWidth="1.75"
              strokeDasharray="5 3"
              strokeOpacity="0.85"
              strokeLinejoin="round"
            />
          )}
          {pathY && (
            <path
              d={pathY}
              fill="none"
              stroke="#F59E0B"
              strokeWidth="1.75"
              strokeLinejoin="round"
            />
          )}
          {pathX && (
            <path
              d={pathX}
              fill="none"
              stroke="#38bdf8"
              strokeWidth="2"
              strokeLinejoin="round"
            />
          )}

          {/* 1X Dominant frequency pin for X */}
          {xMetrics && xMetrics.dominant_frequency_hz > 0 && activeAxis !== "y" && (
            <g>
              <line
                x1={scaleX(xMetrics.dominant_frequency_hz)}
                y1={padding.top}
                x2={scaleX(xMetrics.dominant_frequency_hz)}
                y2={padding.top + innerH}
                stroke="#38bdf8"
                strokeWidth="1"
                strokeDasharray="2 3"
              />
              <circle
                cx={scaleX(xMetrics.dominant_frequency_hz)}
                cy={scaleY(
                  xMetrics.psd?.[
                    freqs.findIndex(
                      (f) =>
                        Math.abs(f - xMetrics.dominant_frequency_hz) < 0.1
                    )
                  ] || maxPsd
                )}
                r="3.5"
                fill="#38bdf8"
              />
              <text
                x={scaleX(xMetrics.dominant_frequency_hz) + 4}
                y={padding.top + 24}
                fill="#38bdf8"
                fontSize="9"
                fontWeight="bold"
                fontFamily="var(--font-mono)"
              >
                1X {xMetrics.dominant_frequency_hz != null ? `${xMetrics.dominant_frequency_hz.toFixed(2)} Hz` : "--"}{" "}
                ({xMetrics.peak_to_median_db != null ? `${xMetrics.peak_to_median_db.toFixed(1)} dB` : "--"})
              </text>
            </g>
          )}

          {/* 2X Harmonic callout pin */}
          {xMetrics &&
            xMetrics.dominant_frequency_hz > 0 &&
            xMetrics.second_harmonic_ratio &&
            xMetrics.second_harmonic_ratio > 0.05 && (
              <g>
                <line
                  x1={scaleX(xMetrics.dominant_frequency_hz * 2)}
                  y1={padding.top + 30}
                  x2={scaleX(xMetrics.dominant_frequency_hz * 2)}
                  y2={padding.top + innerH}
                  stroke="rgba(34, 211, 238, 0.4)"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
                <text
                  x={scaleX(xMetrics.dominant_frequency_hz * 2) + 3}
                  y={padding.top + 40}
                  fill="rgba(34, 211, 238, 0.8)"
                  fontSize="8"
                  fontFamily="var(--font-mono)"
                >
                  2X ({xMetrics.second_harmonic_ratio != null ? `${(xMetrics.second_harmonic_ratio * 100).toFixed(0)}%` : "--"})
                </text>
              </g>
            )}

          {/* Harmonic order markers (1X–4X shaft orders from RPM) */}
          {harmonicOrders.map((ord) => {
            const x = scaleX(ord.freqHz);
            const pillW = Math.max(48, ord.label.length * 5.2 + 8);
            const pillH = 13;
            const pillY = padding.top + (ord.order % 2 === 1 ? 2 : 17);
            const pillX = Math.max(
              padding.left + 2,
              Math.min(padding.left + innerW - pillW - 2, x - pillW / 2),
            );
            const lineOpacity = ord.inRollOff ? 0.3 : 0.78;
            const pillOpacity = ord.inRollOff ? 0.42 : 0.96;

            return (
              <g
                key={`order-${ord.order}`}
                data-testid={`harmonic-order-${ord.order}x`}
              >
                <title>
                  {`${ord.label}${ord.inRollOff ? " (Inside near-Nyquist roll-off margin)" : ""}`}
                </title>
                <line
                  x1={x}
                  y1={padding.top}
                  x2={x}
                  y2={padding.top + innerH}
                  stroke={ord.color}
                  strokeWidth="1.25"
                  strokeDasharray="3 3"
                  opacity={lineOpacity}
                />
                <rect
                  x={pillX}
                  y={pillY}
                  width={pillW}
                  height={pillH}
                  rx="2.5"
                  fill="rgba(7, 10, 15, 0.92)"
                  stroke={ord.color}
                  strokeWidth="0.9"
                  opacity={pillOpacity}
                />
                <text
                  x={pillX + pillW / 2}
                  y={pillY + 9.5}
                  textAnchor="middle"
                  fill={ord.color}
                  fontSize="7.5"
                  fontWeight="bold"
                  fontFamily="var(--font-mono)"
                  opacity={pillOpacity}
                >
                  {ord.label}
                </text>
              </g>
            );
          })}

          {/* Baseline reference marker (if asset baseline provided) */}
          {effectiveBaselineFreqX != null &&
            effectiveBaselineFreqX > 0 &&
            effectiveBaselineFreqX <= nyquistHz && (
              <g>
                <line
                  x1={scaleX(effectiveBaselineFreqX)}
                  y1={padding.top}
                  x2={scaleX(effectiveBaselineFreqX)}
                  y2={padding.top + innerH}
                  stroke="#10B981"
                  strokeWidth="1.5"
                  strokeDasharray="3 3"
                />
                <text
                  x={
                    scaleX(effectiveBaselineFreqX) > plotWidth - 120
                      ? scaleX(effectiveBaselineFreqX) - 4
                      : scaleX(effectiveBaselineFreqX) + 4
                  }
                  y={padding.top + innerH - 8}
                  textAnchor={
                    scaleX(effectiveBaselineFreqX) > plotWidth - 120
                      ? "end"
                      : "start"
                  }
                  fill="#10B981"
                  fontSize="8.5"
                  fontWeight="bold"
                  fontFamily="var(--font-mono)"
                >
                  BASELINE {effectiveBaselineFreqX.toFixed(2)} Hz
                </text>
              </g>
            )}

          {/* Selected ODS Query Marker */}
          {selectedFreqHz != null &&
            selectedFreqHz > 0 &&
            nyquistHz != null &&
            selectedFreqHz <= nyquistHz && (
              <g data-testid="spectrum-selected-freq-marker">
                <line
                  x1={scaleX(selectedFreqHz)}
                  y1={padding.top}
                  x2={scaleX(selectedFreqHz)}
                  y2={padding.top + innerH}
                  stroke="#fb7185"
                  strokeWidth="1.5"
                  strokeDasharray="4 2"
                />
                <text
                  x={Math.min(padding.left + innerW - 60, scaleX(selectedFreqHz) + 4)}
                  y={padding.top + innerH - 22}
                  fill="#fda4af"
                  fontSize="8.5"
                  fontWeight="bold"
                  fontFamily="var(--font-mono)"
                >
                  ODS {selectedFreqHz.toFixed(2)} Hz
                </text>
              </g>
            )}

          {/* Hover Crosshair */}
          {hoverCoord && (
            <g>
              <line
                x1={hoverCoord.xPx}
                y1={padding.top}
                x2={hoverCoord.xPx}
                y2={padding.top + innerH}
                stroke="rgba(255, 255, 255, 0.5)"
                strokeWidth="1"
              />
              <circle
                cx={hoverCoord.xPx}
                cy={hoverCoord.yPx}
                r="4"
                fill="none"
                stroke="white"
                strokeWidth="1.5"
              />
            </g>
          )}

          {/* Optional Click Layer for ODS Frequency Selection */}
          {onFrequencySelect && nyquistHz != null && nyquistHz > 0 && (
            <rect
              data-testid="spectrum-click-layer"
              x={padding.left}
              y={padding.top}
              width={innerW}
              height={innerH}
              fill="transparent"
              className="cursor-pointer"
              onClick={(e) => {
                if (hoverCoord && hoverCoord.freq > 0) {
                  onFrequencySelect(hoverCoord.freq);
                  return;
                }
                const rect = e.currentTarget.getBoundingClientRect();
                if (rect.width > 0) {
                  const frac = Math.max(
                    0.02,
                    Math.min(0.98, (e.clientX - rect.left) / rect.width),
                  );
                  onFrequencySelect(frac * nyquistHz);
                }
              }}
            />
          )}
        </svg>

        {/* Empty state prompt */}
        {freqs.length === 0 && (
          <div className="absolute inset-0 flex items-center justify-center text-zinc-500 text-xs">
            Warming up rolling spectral buffer...
          </div>
        )}
      </div>

      {/* Hover Readout Footer */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 bg-[#161920] border border-white/[0.08] rounded-lg text-[11px]">
        <div className="flex items-center gap-3">
          <span className="text-zinc-400">Cursor</span>
          <span className="font-mono text-zinc-100 font-medium tabular-nums">
            {hoverCoord ? `${hoverCoord.freq.toFixed(2)} Hz` : "--"}
          </span>
          {hoverCoord?.psdX !== undefined && (
            <span className="font-mono text-sky-300 tabular-nums" title="dB re px²/Hz">
              X:{" "}
              {useLogScale
                ? `${(10 * Math.log10(Math.max(hoverCoord.psdX, 1e-12))).toFixed(1)} dB`
                : hoverCoord.psdX.toExponential(2)}
            </span>
          )}
          {hoverCoord?.psdY !== undefined && (
            <span className="font-mono text-amber-300 tabular-nums" title="dB re px²/Hz">
              Y:{" "}
              {useLogScale
                ? `${(10 * Math.log10(Math.max(hoverCoord.psdY, 1e-12))).toFixed(1)} dB`
                : hoverCoord.psdY.toExponential(2)}
            </span>
          )}
        </div>

        <div className="flex items-center gap-3 font-mono text-[10px] text-zinc-400 tabular-nums">
          <span>Nyquist {nyquistHz != null ? `${nyquistHz.toFixed(1)} Hz` : "--"}</span>
          <span>Usable 0.5–{usableMaxHz != null ? `${usableMaxHz.toFixed(1)} Hz` : "--"}</span>
        </div>
      </div>

      {/* Accessible Clickable Peak Pills for ODS Query */}
      {onFrequencySelect && clickablePeaks && clickablePeaks.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
          <span className="text-zinc-400">Select ODS Peak:</span>
          {clickablePeaks.map((pk, idx) => {
            const active =
              selectedFreqHz != null && Math.abs(selectedFreqHz - pk.freqHz) < 0.05;
            return (
              <button
                key={`${pk.label}-${idx}`}
                type="button"
                data-testid={`spectrum-peak-btn-${idx}`}
                onClick={() => onFrequencySelect(pk.freqHz)}
                className={`px-2 py-0.5 rounded border cursor-pointer transition ${
                  active
                    ? "bg-rose-500/20 border-rose-400 text-rose-200"
                    : "bg-[#161920] border-white/[0.1] text-zinc-300 hover:border-sky-400/50 hover:text-white"
                }`}
              >
                {pk.label} ({pk.freqHz.toFixed(2)} Hz)
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
};
