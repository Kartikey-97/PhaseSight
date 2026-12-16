"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { OKABE_ITO_PALETTE } from "@/lib/colormaps";
import { shortSensorCode } from "@/lib/labels";

const SPECTRUM_PAD = { l: 46, r: 14, t: 24, b: 26 } as const;

export interface SpectrumSeries {
  id: string;
  label: string;
  freqsHz: number[];
  psd: number[];
  color?: string;
}

interface SpectrumCanvasProps {
  series: SpectrumSeries[];
  referenceSeries?: SpectrumSeries | null;
  liveSliceSeries?: { freqsHz: number[]; psd: number[]; label?: string } | null;
  activeFreqHz?: number | null;
  canonicalPeaksHz?: number[] | null;
  usableMaxHz?: number | null;
  nyquistHz?: number | null;
  nominalRpm?: number | null;
  unitsLabel?: string;
  theme?: "dark" | "light";
  onSelectFreqHz?: (freqHz: number) => void;
}

export const SpectrumCanvas: React.FC<SpectrumCanvasProps> = ({
  series,
  referenceSeries,
  liveSliceSeries,
  activeFreqHz,
  canonicalPeaksHz,
  usableMaxHz,
  nyquistHz,
  nominalRpm,
  unitsLabel = "px²/Hz",
  theme = "dark",
  onSelectFreqHz,
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 560, h: 164 });
  const [hoverInfo, setHoverInfo] = useState<{ freq: number; val: number; x: number } | null>(
    null,
  );
  const canUseActiveBand = Boolean(
    nominalRpm &&
      nominalRpm > 0 &&
      (usableMaxHz || nyquistHz || 30) > Math.max(5 * (nominalRpm / 60), 100) * 1.15,
  );
  const [bandOverride, setBandOverride] = useState<{ key: string; mode: "active" | "full" } | null>(
    null,
  );
  const [channelView, setChannelView] = useState<"focus" | "all">("focus");
  const bandKey = `${nominalRpm ?? "none"}:${nyquistHz ?? "none"}`;
  const bandMode: "active" | "full" = !canUseActiveBand
    ? "full"
    : bandOverride?.key === bandKey
      ? bandOverride.mode
      : "active";

  useEffect(() => {
    const el = wrapRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) {
        if (e.contentRect.width > 20 && e.contentRect.height > 20) {
          setSize({
            w: Math.floor(e.contentRect.width),
            h: Math.floor(e.contentRect.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fBounds = useMemo(() => {
    let fullMaxF = nyquistHz || 30;
    let minVal = Infinity;
    let maxVal = -Infinity;
    const all = [
      ...series,
      ...(referenceSeries ? [referenceSeries] : []),
      ...(liveSliceSeries ? [{ id: "__live__", label: "Live", ...liveSliceSeries }] : []),
    ];
    for (const s of all) {
      for (let i = 0; i < s.freqsHz.length; i++) {
        const f = s.freqsHz[i];
        const v = s.psd[i];
        if (Number.isFinite(f) && f > fullMaxF) fullMaxF = f;
        if (Number.isFinite(v) && v > 0) {
          const db = 10 * Math.log10(Math.max(1e-12, v));
          if (db < minVal) minVal = db;
          if (db > maxVal) maxVal = db;
        }
      }
    }
    if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
      minVal = -100;
      maxVal = 0;
    }
    const f1 = nominalRpm && nominalRpm > 0 ? nominalRpm / 60 : 0;
    const activeCap =
      bandMode === "active" && f1 > 0
        ? Math.min(
            usableMaxHz && usableMaxHz > 0 ? usableMaxHz : fullMaxF,
            Math.max(5 * f1, 100),
          )
        : fullMaxF;
    const viewMaxF =
      bandMode === "active" && activeFreqHz && activeFreqHz > activeCap * 0.95
        ? Math.min(fullMaxF, Math.max(activeCap, activeFreqHz * 1.15))
        : activeCap;
    return {
      fullMaxF: Math.max(5, fullMaxF),
      maxF: Math.max(5, viewMaxF),
      minDb: Math.floor(minVal / 10) * 10,
      maxDb: Math.ceil(maxVal / 10) * 10 + 8,
    };
  }, [series, referenceSeries, liveSliceSeries, nyquistHz, bandMode, nominalRpm, usableMaxHz, activeFreqHz]);

  const pad = SPECTRUM_PAD;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = typeof window !== "undefined" ? Math.min(window.devicePixelRatio || 1, 2.5) : 1;
    if (
      canvas.width !== Math.round(size.w * dpr) ||
      canvas.height !== Math.round(size.h * dpr)
    ) {
      canvas.width = Math.round(size.w * dpr);
      canvas.height = Math.round(size.h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const w = size.w;
    const h = size.h;
    const pw = Math.max(20, w - pad.l - pad.r);
    const ph = Math.max(20, h - pad.t - pad.b);
    const isLight = theme === "light";

    // Theme-aligned substrate inside plot for clean spectral contrast in both Obsidian Dark & Ceramic Light
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0A0D12";
    ctx.fillRect(0, 0, w, h);

    const xOfF = (f: number) => pad.l + (f / fBounds.maxF) * pw;
    const yOfDb = (db: number) =>
      pad.t + (1 - (db - fBounds.minDb) / Math.max(1, fBounds.maxDb - fBounds.minDb)) * ph;

    // Horizontal dB gridlines (projector-safe contrast 12px)
    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.09)" : "rgba(241, 245, 249, 0.08)";
    ctx.lineWidth = 1;
    ctx.font = "12px monospace";
    ctx.fillStyle = isLight ? "#475569" : "#B6C2D2";
    const dbStep = 20;
    for (let db = fBounds.minDb; db <= fBounds.maxDb; db += dbStep) {
      const y = yOfDb(db);
      if (y < pad.t || y > pad.t + ph) continue;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillText(`${db}`, 4, y + 4);
    }

    // Frequency ticks
    const fTicks = 6;
    for (let k = 0; k <= fTicks; k++) {
      const f = (fBounds.maxF * k) / fTicks;
      const x = xOfF(f);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.fillText(`${f.toFixed(0)}`, Math.max(pad.l, Math.min(w - 28, x - 10)), h - 6);
    }

    // Diagonal hatch zone beyond usableMaxHz (Nyquist / Shutter attenuation boundary)
    if (usableMaxHz && usableMaxHz < fBounds.maxF) {
      const ux = xOfF(usableMaxHz);
      ctx.save();
      ctx.beginPath();
      ctx.rect(ux, pad.t, pad.l + pw - ux, ph);
      ctx.clip();
      ctx.fillStyle = isLight ? "rgba(100, 116, 139, 0.10)" : "rgba(245, 158, 11, 0.08)";
      ctx.fillRect(ux, pad.t, pad.l + pw - ux, ph);
      ctx.strokeStyle = isLight ? "rgba(100, 116, 139, 0.26)" : "rgba(245, 158, 11, 0.25)";
      ctx.lineWidth = 1;
      for (let d = -ph; d < pw + ph; d += 9) {
        ctx.beginPath();
        ctx.moveTo(ux + d, pad.t);
        ctx.lineTo(ux + d - ph, pad.t + ph);
        ctx.stroke();
      }
      ctx.restore();
      ctx.save();
      ctx.fillStyle = isLight ? "#334155" : "rgba(251, 191, 36, 0.95)";
      ctx.font = "600 11px sans-serif";
      const zoneW = w - 6 - ux;
      const singleLine = `Above Usable Band (> ${usableMaxHz.toFixed(0)} Hz)`;
      const singleW = ctx.measureText(singleLine).width;
      if (zoneW >= singleW + 12) {
        ctx.fillText(singleLine, ux + 6, pad.t + 14);
      } else {
        ctx.textAlign = "right";
        ctx.fillText("Above Usable Band", w - 8, pad.t + 13);
        ctx.fillText(`> ${usableMaxHz.toFixed(0)} Hz`, w - 8, pad.t + 26);
      }
      ctx.restore();
    }

    // Nominal 1X..3X markers with crisp top-margin labels above curves (hide if beyond usableMaxHz)
    if (nominalRpm && nominalRpm > 0) {
      const f1 = nominalRpm / 60;
      const limitHz = usableMaxHz && usableMaxHz > 0 ? usableMaxHz * 0.96 : fBounds.maxF;
      [1, 2, 3].forEach((ord) => {
        const f = f1 * ord;
        if (f <= limitHz && f <= fBounds.maxF) {
          const x = xOfF(f);
          ctx.save();
          ctx.strokeStyle = isLight ? "rgba(71, 85, 105, 0.34)" : "rgba(168, 181, 199, 0.34)";
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x, pad.t);
          ctx.lineTo(x, pad.t + ph);
          ctx.stroke();
          ctx.fillStyle = isLight ? "#475569" : "#B6C2D2";
          ctx.font = "600 11.5px monospace";
          ctx.textAlign = "center";
          ctx.fillText(`${ord}X`, x, pad.t - 8);
          ctx.restore();
        }
      });
    }

    // Reference baseline spectrum (dashed)
    if (referenceSeries && referenceSeries.freqsHz.length > 1) {
      ctx.save();
      ctx.strokeStyle = isLight ? "rgba(100, 116, 139, 0.65)" : "rgba(148, 163, 184, 0.55)";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      referenceSeries.freqsHz.forEach((f, idx) => {
        const db = 10 * Math.log10(Math.max(1e-12, referenceSeries.psd[idx] || 1e-12));
        const x = xOfF(f);
        const y = yOfDb(db);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    const showAll = channelView === "all" && series.length > 1;

    // Active sensor Welch PSD curves (selected sensor always BOLD primary line so peak callout sits dead-center on it)
    series.forEach((s, idx) => {
      if (s.freqsHz.length < 2) return;
      const strokeColor =
        idx === 0
          ? isLight
            ? "#0284C7"
            : "#38BDF8"
          : s.color || OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t - 4, pw, ph + 6);
      ctx.clip();
      ctx.beginPath();
      let firstX: number = pad.l;
      let lastX: number = pad.l;
      let started = false;
      s.freqsHz.forEach((f, j) => {
        if (f > fBounds.maxF * 1.05) return;
        const db = 10 * Math.log10(Math.max(1e-12, s.psd[j] || 1e-12));
        const x = xOfF(f);
        const y = yOfDb(db);
        if (!started) {
          firstX = x;
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
        lastX = x;
      });
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = idx === 0 ? 1.0 : showAll ? 0.9 : 0.26;
      ctx.lineWidth = idx === 0 ? 2.4 : showAll ? 1.65 : 1.05;
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      if (idx === 0 && !showAll) {
        ctx.lineTo(lastX, pad.t + ph);
        ctx.lineTo(firstX, pad.t + ph);
        ctx.closePath();
        const areaGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        if (isLight) {
          areaGrad.addColorStop(0, "rgba(2, 132, 199, 0.16)");
          areaGrad.addColorStop(0.65, "rgba(2, 132, 199, 0.05)");
          areaGrad.addColorStop(1, "rgba(2, 132, 199, 0.0)");
        } else {
          areaGrad.addColorStop(0, "rgba(56, 189, 248, 0.24)");
          areaGrad.addColorStop(0.55, "rgba(56, 189, 248, 0.09)");
          areaGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
        }
        ctx.fillStyle = areaGrad;
        ctx.fill();
      }
      ctx.restore();
    });

    // Dynamic sliding-window FFT drawn as translucent secondary dashed trace during Playback so Welch peak stays dominant
    if (liveSliceSeries && liveSliceSeries.freqsHz.length > 1) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t - 4, pw, ph + 6);
      ctx.clip();
      ctx.beginPath();
      let startedLive = false;
      liveSliceSeries.freqsHz.forEach((f) => {
        if (f > fBounds.maxF * 1.05) return;
      });
      liveSliceSeries.freqsHz.forEach((f, j) => {
        if (f > fBounds.maxF * 1.05) return;
        const db = 10 * Math.log10(Math.max(1e-12, liveSliceSeries.psd[j] || 1e-12));
        const x = xOfF(f);
        const y = yOfDb(db);
        if (!startedLive) {
          ctx.moveTo(x, y);
          startedLive = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.strokeStyle = isLight ? "rgba(14, 116, 144, 0.60)" : "rgba(34, 211, 238, 0.58)";
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    }

    // Selected Active Frequency Cursor + In-Chart Callout Tag on Peak
    if (activeFreqHz && activeFreqHz <= fBounds.maxF) {
      const ax = xOfF(activeFreqHz);
      const cursorColor = isLight ? "#0284C7" : "#38BDF8";
      ctx.save();
      ctx.strokeStyle = cursorColor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(ax, pad.t);
      ctx.lineTo(ax, pad.t + ph);
      ctx.stroke();

      // Lookup PSD magnitude near activeFreqHz for clean in-chart callout
      const primary = series[0];
      let peakDb: number | null = null;
      if (primary && primary.freqsHz.length > 0) {
        let bestIdx = 0;
        let bestDiff = Infinity;
        for (let i = 0; i < primary.freqsHz.length; i++) {
          const d = Math.abs(primary.freqsHz[i] - activeFreqHz);
          if (d < bestDiff) {
            bestDiff = d;
            bestIdx = i;
          }
        }
        const v = primary.psd[bestIdx];
        if (Number.isFinite(v) && v > 0) {
          peakDb = 10 * Math.log10(Math.max(1e-12, v));
        }
      }
      const py = peakDb != null ? Math.max(pad.t + 12, Math.min(pad.t + ph - 6, yOfDb(peakDb))) : pad.t + 14;
      ctx.fillStyle = cursorColor;
      ctx.beginPath();
      ctx.arc(ax, py, 3.5, 0, Math.PI * 2);
      ctx.fill();

      // Order label if rotating speed matches
      let ordPrefix = "Peak";
      if (nominalRpm && nominalRpm > 0) {
        const f1 = nominalRpm / 60;
        const ratio = activeFreqHz / f1;
        const nearInt = Math.round(ratio);
        if (nearInt >= 1 && nearInt <= 4 && Math.abs(ratio - nearInt) <= 0.12) {
          ordPrefix = `${nearInt}X`;
        }
      }
      const tagText =
        peakDb != null
          ? `${ordPrefix} = ${peakDb.toFixed(1)} dB @ ${activeFreqHz.toFixed(1)} Hz`
          : `${activeFreqHz.toFixed(1)} Hz`;
      ctx.font = "600 11px monospace";
      const tagW = ctx.measureText(tagText).width + 12;
      const tagH = 18;
      // Keep peak annotation below top margin guide labels (1X/2X/3X) and above the curve peak
      const tagX = Math.max(pad.l + 4, Math.min(w - tagW - 8, ax - tagW * 0.5));
      const tagY = Math.max(pad.t + 2, Math.min(pad.t + ph - tagH - 6, py - tagH - 8));
      ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.94)" : "rgba(23, 29, 40, 0.94)";
      ctx.strokeStyle = cursorColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(tagX, tagY, tagW, tagH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isLight ? "#0F172A" : "#F1F5F9";
      ctx.fillText(tagText, tagX + 6, tagY + 12.5);
      ctx.restore();
    }

    // Hover crosshair
    if (hoverInfo) {
      ctx.save();
      ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.24)" : "rgba(255, 255, 255, 0.28)";
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hoverInfo.x, pad.t);
      ctx.lineTo(hoverInfo.x, pad.t + ph);
      ctx.stroke();
      ctx.restore();
    }
  }, [size, series, referenceSeries, liveSliceSeries, activeFreqHz, usableMaxHz, nominalRpm, fBounds, hoverInfo, pad, theme, channelView]);

  const topPeaks = useMemo(() => {
    const primary = series[0];
    if (!primary || primary.freqsHz.length < 3) {
      if (canonicalPeaksHz && canonicalPeaksHz.length > 0) {
        return canonicalPeaksHz.slice(0, 4).map((f) => ({ f, v: 1 }));
      }
      return [];
    }
    const dfEst =
      primary.freqsHz.length >= 2 ? Math.abs(primary.freqsHz[1] - primary.freqsHz[0]) : 2;
    const rawPeaks: Array<{ f: number; v: number }> = [];
    for (let i = 1; i < primary.freqsHz.length - 1; i++) {
      const f = primary.freqsHz[i];
      if (f <= 0.4) continue;
      if (usableMaxHz && f > usableMaxHz) continue;
      const v = primary.psd[i];
      if (v > primary.psd[i - 1] && v >= primary.psd[i + 1]) {
        // 3-bin parabolic log-PSD peak interpolation so peak chips match backend precision
        let fInterp = f;
        const y0 = Math.log(Math.max(1e-30, primary.psd[i - 1]));
        const y1 = Math.log(Math.max(1e-30, v));
        const y2 = Math.log(Math.max(1e-30, primary.psd[i + 1]));
        const denom = y0 - 2 * y1 + y2;
        if (Math.abs(denom) > 1e-12) {
          const offset = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
          const df = primary.freqsHz[i + 1] - f;
          fInterp = f + offset * df;
        }
        rawPeaks.push({ f: fInterp, v });
      }
    }
    rawPeaks.sort((a, b) => b.v - a.v);

    if (canonicalPeaksHz && canonicalPeaksHz.length > 0) {
      const merged: Array<{ f: number; v: number }> = [];
      const dedupeTol = Math.max(dfEst * 0.9, 1.5);
      for (const cf of canonicalPeaksHz) {
        if (!Number.isFinite(cf) || cf <= 0.4) continue;
        if (usableMaxHz && cf > usableMaxHz) continue;
        if (!merged.some((m) => Math.abs(m.f - cf) < dedupeTol)) {
          merged.push({ f: cf, v: 1 });
        }
      }
      for (const pk of rawPeaks) {
        if (merged.length >= 4) break;
        if (!merged.some((m) => Math.abs(m.f - pk.f) < dedupeTol)) {
          merged.push(pk);
        }
      }
      return merged.slice(0, 4);
    }

    return rawPeaks.slice(0, 4);
  }, [series, usableMaxHz, canonicalPeaksHz]);

  const mapPointerToFreq = (clientX: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const pw = Math.max(20, size.w - pad.l - pad.r);
    const norm = Math.max(0, Math.min(1, (x - pad.l) / pw));
    const freq = norm * fBounds.maxF;
    const primary = series[0];
    if (!primary || primary.freqsHz.length === 0) return { freq, val: 0, x };
    let bestIdx = 0;
    let bestDiff = Infinity;
    primary.freqsHz.forEach((f, idx) => {
      const d = Math.abs(f - freq);
      if (d < bestDiff) {
        bestDiff = d;
        bestIdx = idx;
      }
    });
    return { freq: primary.freqsHz[bestIdx], val: primary.psd[bestIdx], x };
  };

  return (
    <div className="flex flex-col gap-1.5 h-full min-h-0">
      <div className="flex items-center justify-between gap-2 text-xs min-h-[26px] shrink-0 overflow-hidden">
        <div className="flex items-center gap-1.5 min-w-0 overflow-hidden whitespace-nowrap">
          {topPeaks.map((pk, idx) => (
            <button
              key={pk.f}
              type="button"
              data-testid={`spectrum-peak-btn-${idx}`}
              onClick={() => onSelectFreqHz?.(pk.f)}
              title={`Lock Mode ODS to ${pk.f.toFixed(2)} Hz`}
              className={`px-2.5 py-0.5 rounded-md font-mono text-xs border cursor-pointer transition-all shrink-0 ${
                activeFreqHz && Math.abs(activeFreqHz - pk.f) < 0.3
                  ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold shadow-xs"
                  : "border-[var(--border-strong)] bg-[var(--bg-subtle)] text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] hover:border-[var(--accent-telemetry)]/60"
              }`}
            >
              {pk.f.toFixed(2)} Hz
            </button>
          ))}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {series.length > 1 && (
            channelView === "all" ? (
              <div className="hidden xl:flex items-center gap-2 text-[11px] font-mono text-[var(--text-secondary)]">
                {series.slice(0, 6).map((s, idx) => (
                  <span key={s.id} className="inline-flex items-center gap-1 whitespace-nowrap">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{
                        backgroundColor:
                          idx === 0
                            ? theme === "light"
                              ? "#0284C7"
                              : "#38BDF8"
                            : s.color || OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length],
                      }}
                    />
                    {shortSensorCode(s.id)}
                  </span>
                ))}
              </div>
            ) : null
          )}
          {series.length > 1 && (
            <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
              <button
                type="button"
                data-testid="btn-spectrum-focus-one"
                onClick={() => setChannelView("focus")}
                className={`px-2 py-0.5 rounded text-[11.5px] font-sans cursor-pointer whitespace-nowrap ${
                  channelView === "focus"
                    ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Focus {shortSensorCode(series[0].id)}
              </button>
              <button
                type="button"
                data-testid="btn-spectrum-focus-all"
                onClick={() => setChannelView("all")}
                className={`px-2 py-0.5 rounded text-[11.5px] font-sans cursor-pointer whitespace-nowrap ${
                  channelView === "all"
                    ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                All Channels
              </button>
            </div>
          )}
          {canUseActiveBand && (
            <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
              <button
                type="button"
                data-testid="btn-spectrum-band-active"
                onClick={() => setBandOverride({ key: bandKey, mode: "active" })}
                className={`px-2 py-0.5 rounded text-[11.5px] font-sans cursor-pointer whitespace-nowrap ${
                  bandMode === "active"
                    ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Active Band
              </button>
              <button
                type="button"
                data-testid="btn-spectrum-band-full"
                onClick={() => setBandOverride({ key: bandKey, mode: "full" })}
                className={`px-2 py-0.5 rounded text-[11.5px] font-sans cursor-pointer whitespace-nowrap ${
                  bandMode === "full"
                    ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Full Band
              </button>
            </div>
          )}
          <span className="font-mono text-[12px] text-[var(--text-secondary)] whitespace-nowrap tabular-nums shrink-0">
            {hoverInfo
              ? `${hoverInfo.freq.toFixed(2)} Hz · ${(10 * Math.log10(Math.max(1e-12, hoverInfo.val))).toFixed(1)} dB (${unitsLabel})`
              : `Welch PSD (${unitsLabel})`}
          </span>
        </div>
      </div>

      <div
        ref={wrapRef}
        className="recessed-well relative flex-1 min-h-0 rounded-lg overflow-hidden"
      >
        <canvas
          ref={canvasRef}
          data-testid="spectrum-canvas"
          className="w-full h-full block cursor-crosshair"
          onMouseMove={(e) => {
            const p = mapPointerToFreq(e.clientX);
            if (p) setHoverInfo(p);
          }}
          onMouseLeave={() => setHoverInfo(null)}
          onClick={(e) => {
            const p = mapPointerToFreq(e.clientX);
            if (p && p.freq > 0.2) onSelectFreqHz?.(p.freq);
          }}
        />
        {series.length === 0 && (
          <div
            data-testid="spectrum-standby-overlay"
            className="pointer-events-none absolute inset-0 flex items-center justify-center"
          >
            <span className="px-3 py-1 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]/90 text-[12px] font-sans text-[var(--text-muted)] shadow-sm">
              Run analysis to compute live Welch PSD
            </span>
          </div>
        )}
      </div>
    </div>
  );
};
