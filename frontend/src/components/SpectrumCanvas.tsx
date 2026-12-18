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
  highlightFreqHz?: number | null;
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
  highlightFreqHz,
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

    // Theme-aligned substrate inside plot for clean spectral contrast in Carbon Dark & Machined Light
    ctx.fillStyle = isLight ? "#FFFFFF" : "#0B0B0E";
    ctx.fillRect(0, 0, w, h);

    const xOfF = (f: number) => pad.l + (f / fBounds.maxF) * pw;
    const yOfDb = (db: number) =>
      pad.t + (1 - (db - fBounds.minDb) / Math.max(1, fBounds.maxDb - fBounds.minDb)) * ph;

    // Horizontal dB gridlines (projector-safe contrast 12px)
    ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.085)" : "rgba(255, 255, 255, 0.075)";
    ctx.lineWidth = 1;
    ctx.font = "11.5px monospace";
    ctx.fillStyle = isLight ? "#334155" : "#CBD5E1";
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
      ctx.fillStyle = isLight ? "rgba(113, 113, 122, 0.08)" : "rgba(245, 158, 11, 0.075)";
      ctx.fillRect(ux, pad.t, pad.l + pw - ux, ph);
      ctx.strokeStyle = isLight ? "rgba(113, 113, 122, 0.22)" : "rgba(245, 158, 11, 0.22)";
      ctx.lineWidth = 1;
      for (let d = -ph; d < pw + ph; d += 9) {
        ctx.beginPath();
        ctx.moveTo(ux + d, pad.t);
        ctx.lineTo(ux + d - ph, pad.t + ph);
        ctx.stroke();
      }
      // Subtle vertical dashed divider separating usable band from aliased tail
      ctx.strokeStyle = isLight ? "rgba(113, 113, 122, 0.45)" : "rgba(245, 158, 11, 0.42)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(ux, pad.t);
      ctx.lineTo(ux, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      // Solid-backed micro-pill centered strictly within the hatched zone so it never clips or overflows
      const zoneRight = pad.l + pw;
      const zoneW = zoneRight - ux;
      if (zoneW >= 34) {
        ctx.font = "600 10.5px sans-serif";
        const hzTxt = usableMaxHz.toFixed(0);
        const candidates = [
          `Above Usable Band (> ${hzTxt} Hz)`,
          `Above Band · > ${hzTxt} Hz`,
          `> ${hzTxt} Hz`,
        ];
        const label =
          candidates.find((c) => ctx.measureText(c).width + 14 <= zoneW - 6) ??
          `>${hzTxt} Hz`;
        const pillW = Math.min(zoneW - 6, ctx.measureText(label).width + 12);
        const pillH = 18;
        const pillX = ux + Math.max(3, (zoneW - pillW) * 0.5);
        const pillY = pad.t + 5;
        ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.94)" : "rgba(17, 17, 20, 0.92)";
        ctx.strokeStyle = isLight ? "rgba(113, 113, 122, 0.30)" : "rgba(245, 158, 11, 0.35)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(pillX, pillY, pillW, pillH, 4);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = isLight ? "#52525B" : "#FCD34D";
        ctx.textAlign = "center";
        ctx.fillText(label, pillX + pillW * 0.5, pillY + 12.5);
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
            ? "#0F766E"
            : "#2DD4BF"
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
      ctx.lineWidth = idx === 0 ? 2.2 : showAll ? 1.6 : 1.05;
      if (idx === 0 && !isLight) {
        ctx.shadowColor = "rgba(45, 212, 191, 0.40)";
        ctx.shadowBlur = 7;
      }
      ctx.stroke();
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 1.0;

      if (idx === 0 && !showAll) {
        ctx.lineTo(lastX, pad.t + ph);
        ctx.lineTo(firstX, pad.t + ph);
        ctx.closePath();
        const areaGrad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
        if (isLight) {
          areaGrad.addColorStop(0, "rgba(15, 118, 110, 0.16)");
          areaGrad.addColorStop(0.65, "rgba(15, 118, 110, 0.05)");
          areaGrad.addColorStop(1, "rgba(15, 118, 110, 0.0)");
        } else {
          areaGrad.addColorStop(0, "rgba(45, 212, 191, 0.22)");
          areaGrad.addColorStop(0.55, "rgba(45, 212, 191, 0.08)");
          areaGrad.addColorStop(1, "rgba(45, 212, 191, 0.0)");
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
      const cursorColor = isLight ? "#0F766E" : "#2DD4BF";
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
      ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.96)" : "rgba(22, 22, 26, 0.95)";
      ctx.strokeStyle = cursorColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(tagX, tagY, tagW, tagH, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isLight ? "#0C0C0E" : "#F4F4F5";
      ctx.fillText(tagText, tagX + 6, tagY + 12.5);
      ctx.restore();
    }

    // Cross-panel hover highlight guide (e.g. hovering 1X/2X or f1/f2 in Harmonic Fingerprint)
    if (highlightFreqHz && highlightFreqHz > 0 && highlightFreqHz <= fBounds.maxF) {
      const hx = xOfF(highlightFreqHz);
      ctx.save();
      ctx.strokeStyle = isLight ? "rgba(217, 119, 6, 0.9)" : "rgba(251, 191, 36, 0.9)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(hx, pad.t);
      ctx.lineTo(hx, pad.t + ph);
      ctx.stroke();

      const hTag = `${highlightFreqHz.toFixed(1)} Hz`;
      ctx.font = "600 10.5px monospace";
      const hW = ctx.measureText(hTag).width + 10;
      const hX = Math.max(pad.l + 4, Math.min(w - hW - 6, hx - hW * 0.5));
      ctx.fillStyle = isLight ? "rgba(254, 243, 199, 0.95)" : "rgba(45, 32, 10, 0.94)";
      ctx.strokeStyle = isLight ? "#D97706" : "#F59E0B";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(hX, pad.t + 3, hW, 17, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isLight ? "#92400E" : "#FDE68A";
      ctx.fillText(hTag, hX + 5, pad.t + 14.5);
      ctx.restore();
    }

    // Hover crosshair + crisp inline telemetry readout badge (f, dB, order ratio)
    if (hoverInfo) {
      ctx.save();
      ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.28)" : "rgba(255, 255, 255, 0.30)";
      ctx.setLineDash([2, 2]);
      ctx.beginPath();
      ctx.moveTo(hoverInfo.x, pad.t);
      ctx.lineTo(hoverInfo.x, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      const dbHover = 10 * Math.log10(Math.max(1e-12, hoverInfo.val || 1e-12));
      const orderStr =
        nominalRpm && nominalRpm > 0
          ? ` · ${(hoverInfo.freq / (nominalRpm / 60)).toFixed(2)}×`
          : "";
      const readTxt = `${hoverInfo.freq.toFixed(1)} Hz · ${dbHover.toFixed(1)} dB${orderStr}`;
      ctx.font = "600 10.5px monospace";
      const rw = ctx.measureText(readTxt).width + 12;
      const rx = w - rw - pad.r - 4;
      const ry = pad.t + 4;
      ctx.fillStyle = isLight ? "rgba(255, 255, 255, 0.94)" : "rgba(17, 17, 20, 0.92)";
      ctx.strokeStyle = isLight ? "rgba(12, 12, 14, 0.16)" : "rgba(255, 255, 255, 0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(rx, ry, rw, 17, 3);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = isLight ? "#0C0C0E" : "#F4F4F5";
      ctx.fillText(readTxt, rx + 6, ry + 12);
      ctx.restore();
    }
  }, [size, series, referenceSeries, liveSliceSeries, activeFreqHz, highlightFreqHz, usableMaxHz, nominalRpm, fBounds, hoverInfo, pad, theme, channelView]);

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
        <div className="flex items-center gap-1 min-w-0 overflow-hidden whitespace-nowrap">
          {topPeaks.slice(0, 3).map((pk, idx) => {
            const isActivePeak = Boolean(activeFreqHz && Math.abs(activeFreqHz - pk.f) < 0.3);
            return (
              <button
                key={pk.f}
                type="button"
                data-testid={`spectrum-peak-btn-${idx}`}
                onClick={() => onSelectFreqHz?.(pk.f)}
                title={`Lock Mode ODS to ${pk.f.toFixed(2)} Hz`}
                className={`px-1.5 py-0.5 rounded-md font-mono text-[11px] cursor-pointer transition-colors shrink-0 ${
                  isActivePeak
                    ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)]"
                }`}
              >
                {pk.f.toFixed(2)} Hz
              </button>
            );
          })}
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
                              ? "#0F766E"
                              : "#2DD4BF"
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
            <div className="relative grid grid-cols-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-[4px] bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] shadow-2xs transition-transform duration-200 ease-out"
                style={{ transform: `translateX(${channelView === "all" ? 100 : 0}%)` }}
              />
              <button
                type="button"
                data-testid="btn-spectrum-focus-one"
                onClick={() => setChannelView("focus")}
                className={`relative z-10 px-2 py-0.5 rounded-[4px] text-[11.5px] font-sans cursor-pointer whitespace-nowrap transition-colors ${
                  channelView === "focus"
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Focus {shortSensorCode(series[0].id)}
              </button>
              <button
                type="button"
                data-testid="btn-spectrum-focus-all"
                onClick={() => setChannelView("all")}
                className={`relative z-10 px-2 py-0.5 rounded-[4px] text-[11.5px] font-sans cursor-pointer whitespace-nowrap transition-colors ${
                  channelView === "all"
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                All Channels
              </button>
            </div>
          )}
          {canUseActiveBand && (
            <div className="relative grid grid-cols-2 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5">
              <span
                aria-hidden="true"
                className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-[4px] bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] shadow-2xs transition-transform duration-200 ease-out"
                style={{ transform: `translateX(${bandMode === "full" ? 100 : 0}%)` }}
              />
              <button
                type="button"
                data-testid="btn-spectrum-band-active"
                onClick={() => setBandOverride({ key: bandKey, mode: "active" })}
                className={`relative z-10 px-2 py-0.5 rounded-[4px] text-[11.5px] font-sans cursor-pointer whitespace-nowrap transition-colors ${
                  bandMode === "active"
                    ? "text-[var(--accent-telemetry)] font-semibold"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                Active Band
              </button>
              <button
                type="button"
                data-testid="btn-spectrum-band-full"
                onClick={() => setBandOverride({ key: bandKey, mode: "full" })}
                className={`relative z-10 px-2 py-0.5 rounded-[4px] text-[11.5px] font-sans cursor-pointer whitespace-nowrap transition-colors ${
                  bandMode === "full"
                    ? "text-[var(--accent-telemetry)] font-semibold"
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
