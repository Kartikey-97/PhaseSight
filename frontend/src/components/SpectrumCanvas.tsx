"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import { OKABE_ITO_PALETTE } from "@/lib/colormaps";

const SPECTRUM_PAD = { l: 44, r: 14, t: 14, b: 24 } as const;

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
    let maxF = nyquistHz || 30;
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
        if (Number.isFinite(f) && f > maxF) maxF = f;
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
    return {
      maxF: Math.max(5, maxF),
      minDb: Math.floor(minVal / 10) * 10,
      maxDb: Math.ceil(maxVal / 10) * 10 + 5,
    };
  }, [series, referenceSeries, liveSliceSeries, nyquistHz]);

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

    // Theme-aligned substrate inside plot for clean spectral contrast in both Obsidian & Alabaster
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0D0F14";
    ctx.fillRect(0, 0, w, h);

    const xOfF = (f: number) => pad.l + (f / fBounds.maxF) * pw;
    const yOfDb = (db: number) =>
      pad.t + (1 - (db - fBounds.minDb) / Math.max(1, fBounds.maxDb - fBounds.minDb)) * ph;

    // Horizontal dB gridlines
    ctx.strokeStyle = isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    ctx.font = "12px monospace";
    ctx.fillStyle = isLight ? "#475569" : "#94A3B8";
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
      ctx.fillStyle = isLight ? "#475569" : "rgba(251, 191, 36, 0.90)";
      ctx.fillText(`fmax ${usableMaxHz.toFixed(1)}Hz`, Math.min(w - 92, ux + 4), pad.t + 12);
    }

    // Nominal 1X..3X markers (hide if beyond usableMaxHz to avoid colliding with fmax label)
    if (nominalRpm && nominalRpm > 0) {
      const f1 = nominalRpm / 60;
      const limitHz = usableMaxHz && usableMaxHz > 0 ? usableMaxHz * 0.96 : fBounds.maxF;
      [1, 2, 3].forEach((ord) => {
        const f = f1 * ord;
        if (f <= limitHz && f <= fBounds.maxF) {
          const x = xOfF(f);
          ctx.save();
          ctx.strokeStyle = isLight ? "rgba(100, 116, 139, 0.30)" : "rgba(148, 163, 184, 0.28)";
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(x, pad.t);
          ctx.lineTo(x, pad.t + ph);
          ctx.stroke();
          ctx.restore();
          ctx.fillStyle = isLight ? "#64748B" : "#94A3B8";
          ctx.fillText(`${ord}X`, x + 2, pad.t + 11);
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

    const hasLiveSlice = Boolean(liveSliceSeries && liveSliceSeries.freqsHz.length > 1);

    // Active sensor PSD curves (primary gets translucent vertical gradient area fill; softened when live STFT slice overlays)
    series.forEach((s, idx) => {
      if (s.freqsHz.length < 2) return;
      const strokeColor =
        idx === 0 && isLight
          ? "#111827"
          : s.color || OKABE_ITO_PALETTE[idx % OKABE_ITO_PALETTE.length];
      ctx.save();
      ctx.beginPath();
      let firstX: number = pad.l;
      let lastX: number = pad.l;
      s.freqsHz.forEach((f, j) => {
        const db = 10 * Math.log10(Math.max(1e-12, s.psd[j] || 1e-12));
        const x = xOfF(f);
        const y = yOfDb(db);
        if (j === 0) {
          firstX = x;
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        lastX = x;
      });
      ctx.strokeStyle = strokeColor;
      ctx.globalAlpha = hasLiveSlice ? (idx === 0 ? 0.36 : 0.22) : idx === 0 ? 1.0 : 0.58;
      ctx.lineWidth = idx === 0 ? (hasLiveSlice ? 1.5 : 2.3) : 1.15;
      ctx.stroke();
      ctx.globalAlpha = 1.0;

      if (idx === 0 && !hasLiveSlice) {
        ctx.lineTo(lastX, pad.t + ph);
        ctx.lineTo(firstX, pad.t + ph);
        ctx.closePath();
        const areaGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        if (isLight) {
          areaGrad.addColorStop(0, "rgba(14, 165, 233, 0.18)");
          areaGrad.addColorStop(0.65, "rgba(14, 165, 233, 0.06)");
          areaGrad.addColorStop(1, "rgba(14, 165, 233, 0.0)");
        } else {
          areaGrad.addColorStop(0, "rgba(56, 189, 248, 0.30)");
          areaGrad.addColorStop(0.55, "rgba(56, 189, 248, 0.11)");
          areaGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
        }
        ctx.fillStyle = areaGrad;
        ctx.fill();
      }
      ctx.restore();
    });

    // Dynamic sliding-window FFT overlaid during Video Playback / Scrubbing
    if (liveSliceSeries && liveSliceSeries.freqsHz.length > 1) {
      ctx.save();
      ctx.beginPath();
      let firstX: number = pad.l;
      let lastX: number = pad.l;
      liveSliceSeries.freqsHz.forEach((f, j) => {
        const db = 10 * Math.log10(Math.max(1e-12, liveSliceSeries.psd[j] || 1e-12));
        const x = xOfF(f);
        const y = yOfDb(db);
        if (j === 0) {
          firstX = x;
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        lastX = x;
      });
      ctx.strokeStyle = isLight ? "#0284C7" : "#22D3EE";
      ctx.lineWidth = 2.4;
      ctx.stroke();

      ctx.lineTo(lastX, pad.t + ph);
      ctx.lineTo(firstX, pad.t + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
      grad.addColorStop(0, isLight ? "rgba(2, 132, 199, 0.20)" : "rgba(34, 211, 238, 0.28)");
      grad.addColorStop(1, "rgba(34, 211, 238, 0.0)");
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.restore();
    }

    // Selected Active Frequency Cursor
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
      ctx.fillStyle = cursorColor;
      ctx.beginPath();
      ctx.arc(ax, pad.t + 4, 3, 0, Math.PI * 2);
      ctx.fill();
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
  }, [size, series, referenceSeries, liveSliceSeries, activeFreqHz, usableMaxHz, nominalRpm, fBounds, hoverInfo, pad, theme]);

  const topPeaks = useMemo(() => {
    const primary = series[0];
    if (!primary || primary.freqsHz.length < 3) return [];
    const peaks: Array<{ f: number; v: number }> = [];
    for (let i = 1; i < primary.freqsHz.length - 1; i++) {
      const f = primary.freqsHz[i];
      if (f <= 0.4) continue;
      if (usableMaxHz && f > usableMaxHz) continue;
      const v = primary.psd[i];
      if (v > primary.psd[i - 1] && v >= primary.psd[i + 1]) {
        peaks.push({ f, v });
      }
    }
    peaks.sort((a, b) => b.v - a.v);
    return peaks.slice(0, 4);
  }, [series, usableMaxHz]);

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
      <div className="flex items-center justify-between gap-2 text-xs min-h-[24px] shrink-0 overflow-hidden">
        <div className="flex items-center gap-1.5 min-w-0 overflow-hidden whitespace-nowrap">
          {topPeaks.map((pk, idx) => (
            <button
              key={pk.f}
              type="button"
              data-testid={`spectrum-peak-btn-${idx}`}
              onClick={() => onSelectFreqHz?.(pk.f)}
              className={`px-2 py-0.5 rounded font-mono text-xs border cursor-pointer transition-colors shrink-0 ${
                activeFreqHz && Math.abs(activeFreqHz - pk.f) < 0.3
                  ? "bg-[var(--accent-telemetry-dim)] border-[var(--accent-telemetry)] text-[var(--accent-telemetry)] font-semibold"
                  : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              }`}
            >
              {pk.f.toFixed(2)} Hz
            </button>
          ))}
          {topPeaks.length > 0 && (
            <span className="text-xs text-[var(--text-muted)] hidden sm:inline truncate">
              Click any peak to switch mode shape
            </span>
          )}
        </div>

        <span className="font-mono text-xs text-[var(--text-muted)] whitespace-nowrap tabular-nums shrink-0">
          {hoverInfo
            ? `${hoverInfo.freq.toFixed(2)} Hz · ${(10 * Math.log10(Math.max(1e-12, hoverInfo.val))).toFixed(1)} dB (${unitsLabel})`
            : `Welch PSD (${unitsLabel})`}
        </span>
      </div>

      <div ref={wrapRef} className="flex-1 min-h-[120px] rounded-lg overflow-hidden border border-[var(--border-hairline)]">
        <canvas
          ref={canvasRef}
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
      </div>
    </div>
  );
};
