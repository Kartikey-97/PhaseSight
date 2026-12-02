"use client";

import React, { useCallback, useEffect, useState } from "react";
import { api } from "@/lib/api";
import type { MagnifyResult } from "@/lib/types";
import {
  AlertTriangle,
  Eye,
  Loader2,
  Lock,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

interface MotionMagnifierCardProps {
  runId: string | null | undefined;
  fpsUsed: number | null | undefined;
  nominalRpm: number | null | undefined;
  defaultHarmonicOrder?: number;
  autoTriggerKey?: string | null;
  measurementRejected?: boolean;
}

export const MotionMagnifierCard: React.FC<MotionMagnifierCardProps> = ({
  runId,
  fpsUsed,
  nominalRpm,
  defaultHarmonicOrder = 2,
  autoTriggerKey = null,
  measurementRejected = false,
}) => {
  const [harmonicOrder, setHarmonicOrder] = useState<number>(defaultHarmonicOrder);
  const [gain, setGain] = useState<number>(20);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [result, setResult] = useState<MagnifyResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const safeFps = fpsUsed && fpsUsed > 0 ? fpsUsed : 60;
  const f1Hz = nominalRpm && nominalRpm > 0 ? nominalRpm / 60 : null;
  const maxSafeHz = 0.43 * safeFps;

  const isOrderSafe = useCallback(
    (order: number) => {
      if (f1Hz == null) return true;
      return order * f1Hz <= maxSafeHz;
    },
    [f1Hz, maxSafeHz],
  );

  const handleRender = useCallback(
    async (orderOverride?: number, gainOverride?: number) => {
      if (!runId) return;
      const targetOrder = orderOverride ?? harmonicOrder;
      const targetGain = gainOverride ?? gain;
      try {
        setIsLoading(true);
        setErrorMsg(null);
        const res = await api.magnifyDiagnostics({
          run_id: runId,
          harmonic_order: targetOrder,
          gain: targetGain,
          nominal_rpm_override: nominalRpm ?? null,
        });
        setResult(res);
      } catch (err: any) {
        setResult(null);
        setErrorMsg(
          err?.message ||
            "Motion magnification unavailable for this clip or exceeds 0.43 × FPS Nyquist limit.",
        );
      } finally {
        setIsLoading(false);
      }
    },
    [runId, harmonicOrder, gain, nominalRpm],
  );

  useEffect(() => {
    setResult(null);
    setErrorMsg(null);
    const chosen = isOrderSafe(defaultHarmonicOrder) ? defaultHarmonicOrder : 1;
    setHarmonicOrder(chosen);
    if (autoTriggerKey && runId && !measurementRejected) {
      handleRender(chosen, gain);
    }
    // Only auto-trigger when a guided preset/run trigger explicitly increments
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoTriggerKey, runId]);

  const nyquistBlocked = f1Hz != null && harmonicOrder * f1Hz > maxSafeHz;

  return (
    <div
      data-testid="motion-magnifier-card"
      className="bg-[#111317] border border-white/[0.08] rounded-xl p-5 flex flex-col gap-4 h-full"
    >
      {/* Header + Quarantine Badge */}
      <div className="flex flex-wrap items-start justify-between gap-2.5 border-b border-white/[0.08] pb-3.5">
        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-md bg-sky-500/15 border border-sky-400/25 flex items-center justify-center shrink-0">
            <Eye className="w-4 h-4 text-sky-400" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white tracking-tight">
              Band-selective motion magnifier
            </h3>
            <p className="text-xs text-zinc-400 mt-0.5">
              Anchor-stabilized Y-channel Laplacian bandpass visualization
            </p>
          </div>
        </div>

        <span
          data-testid="magnifier-quarantine-badge"
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-[11px] font-medium whitespace-nowrap"
        >
          <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
          Visualization only · Quarantined from metrics
        </span>
      </div>

      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 p-3 bg-[#161920] border border-white/[0.08] rounded-lg text-xs">
        <div className="flex items-center gap-1.5">
          <span className="text-[11px] text-zinc-400 mr-1">Mode band</span>
          {[1, 2, 3].map((ord) => {
            const safe = isOrderSafe(ord);
            const active = harmonicOrder === ord;
            const hzLabel = f1Hz != null ? `${(ord * f1Hz).toFixed(1)} Hz` : "";
            return (
              <button
                key={ord}
                type="button"
                data-testid={`btn-magnify-order-${ord}x`}
                disabled={!safe || isLoading || !runId}
                title={
                  safe
                    ? `Magnify ${ord}X shaft harmonic`
                    : `${ord}X exceeds safe 0.43 × FPS (${maxSafeHz.toFixed(1)} Hz) Nyquist limit`
                }
                onClick={() => {
                  setHarmonicOrder(ord);
                  handleRender(ord, gain);
                }}
                className={`px-2.5 py-1 rounded-md border text-xs font-medium transition flex items-center gap-1 cursor-pointer ${
                  active
                    ? "bg-sky-500 text-slate-950 border-sky-400 font-semibold"
                    : safe
                    ? "bg-[#111317] text-zinc-200 border-white/[0.1] hover:border-white/[0.2]"
                    : "bg-[#111317]/40 text-zinc-600 border-white/[0.05] cursor-not-allowed"
                }`}
              >
                {!safe && <Lock className="w-3 h-3" />}
                <span>{ord}X</span>
                {hzLabel && (
                  <span className={`font-mono text-[10px] tabular-nums ${active ? "text-slate-900" : "text-zinc-400"}`}>
                    {hzLabel}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <span className="text-[11px] text-zinc-400">Gain</span>
          <div className="flex items-center gap-1">
            {[10, 20, 30].map((g) => (
              <button
                key={g}
                type="button"
                disabled={isLoading || !runId}
                onClick={() => {
                  setGain(g);
                  handleRender(harmonicOrder, g);
                }}
                className={`px-2 py-0.5 rounded border font-mono text-[11px] tabular-nums transition cursor-pointer ${
                  gain === g
                    ? "bg-amber-500/15 border-amber-500/35 text-amber-300 font-semibold"
                    : "bg-[#111317] border-white/[0.08] text-zinc-400 hover:text-zinc-200"
                }`}
              >
                {g}x
              </button>
            ))}
          </div>
          <input
            aria-label="Magnification gain slider"
            type="range"
            min={5}
            max={40}
            step={5}
            value={gain}
            onChange={(e) => setGain(Number(e.target.value))}
            className="w-16 accent-sky-400"
          />
          <button
            type="button"
            data-testid="btn-render-magnification"
            disabled={!runId || isLoading || nyquistBlocked}
            onClick={() => handleRender(harmonicOrder, gain)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs transition disabled:opacity-40 cursor-pointer"
          >
            {isLoading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Sparkles className="w-3.5 h-3.5" />
            )}
            Render
          </button>
        </div>
      </div>

      {/* Rendered Viewport */}
      <div className="flex-1 flex flex-col justify-center bg-[#09090b] border border-white/[0.08] rounded-lg p-3 min-h-[220px]">
        {isLoading && (
          <div className="flex flex-col items-center justify-center gap-2 py-8 text-sky-300 text-xs">
            <Loader2 className="w-6 h-6 animate-spin" />
            <span>
              Stabilizing camera motion &amp; magnifying {harmonicOrder}X mode shape ({gain}x gain)...
            </span>
          </div>
        )}

        {!isLoading && errorMsg && (
          <div className="flex items-start gap-2.5 p-3.5 bg-rose-500/10 border border-rose-500/20 rounded-lg text-rose-300 text-xs">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{errorMsg}</span>
          </div>
        )}

        {!isLoading && !errorMsg && result?.media_data_url && (
          <div className="flex flex-col gap-2.5 items-center">
            <img
              data-testid="magnifier-webp-img"
              src={result.media_data_url}
              alt={`Anchor-stabilized ${result.harmonic_order}X motion-magnified loop`}
              className="w-full max-w-[490px] rounded-md border border-white/[0.08] object-contain bg-[#111317]"
            />
            <div className="w-full flex flex-wrap items-center justify-between gap-2 text-xs text-zinc-400 pt-1">
              <span>
                Target{" "}
                <strong className="font-mono text-sky-300 tabular-nums font-medium">
                  {result.target_freq_hz.toFixed(2)} Hz ({result.harmonic_order}X)
                </strong>{" "}
                · Gain{" "}
                <strong className="font-mono text-amber-300 tabular-nums font-medium">
                  {result.gain.toFixed(0)}x
                </strong>
              </span>
              <span className="font-mono text-[11px] tabular-nums text-zinc-400">
                {result.frames_rendered} frames · {result.render_ms.toFixed(0)} ms ·{" "}
                {result.stabilized ? "Anchor-stabilized" : "Unstabilized"}
              </span>
            </div>
          </div>
        )}

        {!isLoading && !errorMsg && !result && (
          <div className="flex flex-col items-center justify-center text-center gap-2.5 py-6 px-4 text-zinc-400 text-xs">
            <Eye className="w-7 h-7 text-zinc-600" />
            {measurementRejected ? (
              <p className="max-w-sm text-amber-300/90 leading-relaxed">
                Camera-shake refusal active: optical displacement was flagged as contaminated. Click{" "}
                <strong className="text-white font-semibold">Render</strong> above if you still want to inspect the
                anchor-stabilized ROI visually.
              </p>
            ) : (
              <p className="max-w-sm leading-relaxed">
                Select <strong className="text-zinc-200">1X</strong> or{" "}
                <strong className="text-zinc-200">2X</strong> and click{" "}
                <strong className="text-sky-300">Render</strong> to preview subtle mode shapes
                side-by-side without affecting Welch PSD scoring.
              </p>
            )}
          </div>
        )}
      </div>

      <p className="text-[11px] text-zinc-500 leading-relaxed">
        Nyquist guard:{" "}
        <span className="font-mono tabular-nums text-zinc-400">
          0.43 × FPS ({maxSafeHz.toFixed(1)} Hz max)
        </span>{" "}
        · Isolated bandpass visual loop; never alters tracker or PSD math.
      </p>
    </div>
  );
};
