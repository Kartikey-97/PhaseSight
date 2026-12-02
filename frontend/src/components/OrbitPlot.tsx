"use client";

import React, { useEffect, useMemo, useRef } from "react";
import type { TraceSample } from "@/lib/types";
import { Compass } from "lucide-react";

interface OrbitPlotProps {
  samples: TraceSample[];
  anisotropyRatio?: number | null;
  height?: number;
}

export const OrbitPlot: React.FC<OrbitPlotProps> = ({
  samples,
  anisotropyRatio = null,
  height = 210,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  const stats = useMemo(() => {
    if (!samples || samples.length < 4) {
      return {
        xs: [] as number[],
        ys: [] as number[],
        maxExtent: 0.25,
        rmsRadius: 0.0,
      };
    }
    const rawX = samples.map((s) => s.rel_dx_px);
    const rawY = samples.map((s) => s.rel_dy_px);
    const meanX = rawX.reduce((a, b) => a + b, 0) / rawX.length;
    const meanY = rawY.reduce((a, b) => a + b, 0) / rawY.length;
    const xs = rawX.map((v) => v - meanX);
    const ys = rawY.map((v) => v - meanY);

    let maxVal = 0.05;
    let sumSq = 0.0;
    for (let i = 0; i < xs.length; i++) {
      const r = Math.hypot(xs[i], ys[i]);
      sumSq += r * r;
      if (Math.abs(xs[i]) > maxVal) maxVal = Math.abs(xs[i]);
      if (Math.abs(ys[i]) > maxVal) maxVal = Math.abs(ys[i]);
    }
    const rmsRadius = Math.sqrt(sumSq / xs.length);
    return {
      xs,
      ys,
      maxExtent: maxVal * 1.18,
      rmsRadius,
    };
  }, [samples]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const draw = () => {
      const rect = container.getBoundingClientRect();
      const width = Math.max(200, Math.floor(rect.width));
      const dpr = window.devicePixelRatio || 1;
      canvas.width = width * dpr;
      canvas.height = height * dpr;
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;

      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Clean dark zinc canvas background
      ctx.fillStyle = "#09090b";
      ctx.fillRect(0, 0, width, height);

      const pad = 22;
      const plotRadius = Math.max(36, Math.min(width - pad * 2, height - pad * 2) / 2);
      const cx = width / 2;
      const cy = height / 2;

      // Subtle concentric reference circles
      ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
      ctx.lineWidth = 1;
      for (const frac of [0.5, 1.0]) {
        ctx.beginPath();
        ctx.arc(cx, cy, plotRadius * frac, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Crosshairs
      ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx - plotRadius, cy);
      ctx.lineTo(cx + plotRadius, cy);
      ctx.moveTo(cx, cy - plotRadius);
      ctx.lineTo(cx, cy + plotRadius);
      ctx.stroke();
      ctx.setLineDash([]);

      // Axis labels & scale
      ctx.fillStyle = "#71717a";
      ctx.font = "10px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.fillText(`+ΔX ${stats.maxExtent.toFixed(2)} px`, width - 8, cy - 5);
      ctx.textAlign = "center";
      ctx.fillText("+ΔY", cx, 13);

      const { xs, ys, maxExtent } = stats;
      if (xs.length >= 2 && maxExtent > 0) {
        const scale = plotRadius / maxExtent;
        const totalSeg = xs.length - 1;
        const startIdx = Math.max(0, xs.length - 360);
        for (let i = startIdx + 1; i < xs.length; i++) {
          const progress = (i - startIdx) / Math.max(1, totalSeg - startIdx);
          const alpha = 0.18 + 0.78 * progress;
          ctx.strokeStyle = `rgba(56, 189, 248, ${alpha.toFixed(2)})`;
          ctx.lineWidth = progress > 0.7 ? 1.8 : 1.1;
          ctx.beginPath();
          ctx.moveTo(cx + xs[i - 1] * scale, cy - ys[i - 1] * scale);
          ctx.lineTo(cx + xs[i] * scale, cy - ys[i] * scale);
          ctx.stroke();
        }

        // Latest sample marker
        const lx = cx + xs[xs.length - 1] * scale;
        const ly = cy - ys[ys.length - 1] * scale;
        ctx.fillStyle = "#f59e0b";
        ctx.beginPath();
        ctx.arc(lx, ly, 3.2, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = "#71717a";
        ctx.textAlign = "center";
        ctx.fillText("Awaiting 2D orbit samples", cx, cy + 4);
      }
    };

    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(container);
    return () => ro.disconnect();
  }, [stats, height]);

  return (
    <div
      data-testid="orbit-plot-card"
      className="bg-[#111317] border border-white/[0.08] rounded-xl p-4 flex flex-col gap-3"
    >
      <div className="flex items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2 text-zinc-100 font-semibold">
          <Compass className="w-3.5 h-3.5 text-sky-400 shrink-0" />
          <span>2D Rotor Orbit (ΔX vs ΔY)</span>
        </div>
        <div className="flex items-center gap-2 text-[11px]">
          <span className="text-zinc-400">
            RMS:{" "}
            <strong className="font-mono text-sky-300 tabular-nums font-medium">
              {stats.rmsRadius.toFixed(3)} px
            </strong>
          </span>
          {anisotropyRatio != null && Number.isFinite(anisotropyRatio) && (
            <span className="px-1.5 py-0.5 rounded bg-amber-500/10 border border-amber-500/20 text-amber-300 font-mono text-[10px] tabular-nums">
              {anisotropyRatio.toFixed(2)}×
            </span>
          )}
        </div>
      </div>

      <div
        ref={containerRef}
        className="w-full relative bg-[#09090b] border border-white/[0.08] rounded-lg overflow-hidden"
      >
        <canvas ref={canvasRef} className="block w-full" />
      </div>
    </div>
  );
};
