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
            "Motion magnification unavailable for this clip or exceeds 0.43 × FPS Nyquist guard.",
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
      className="bg-[#0D121A] border border-[rgba(255,255,255,0.1)] rounded-lg p-4 flex flex-col gap-3 h-full"
    >
      {/* Card Header + Mandatory Quarantine Badge */}
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-white/10 pb-2.5">
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded bg-[#22D3EE]/15 border border-[#22D3EE]/40 flex items-center justify-center shrink-0">
            <Eye className="w-3.5 h-3.5 text-[#22D3EE]" />
          </div>
          <div>
            <h3 className="text-xs font-bold font-display text-white tracking-wide">
              AI-GUIDED BAND-SELECTIVE MOTION MAGNIFIER
            </h3>
            <p className="text-[10px] font-mono text-slate-400">
              Anchor-stabilized Y-channel Laplacian bandpass visualization
            </p>
          </div>
        </div>

        <span
          data-testid="magnifier-quarantine-badge"
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-950/60 border border-emerald-700/70 text-emerald-300 text-[9px] font-mono font-semibold"
        >
          <ShieldCheck className="w-3 h-3 shrink-0" />
          VISUALIZATION ONLY · QUARANTINED FROM MEASUREMENT MATH
        </span>
      </div>

      {/* Controls: Harmonic Order + Gain */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 p-2.5 bg-[#131B26] border border-white/5 rounded text-xs font-mono">
        <div className="flex items-center gap-1.5">
          <span className="text-[10px] text-slate-400 uppercase mr-1">Mode Band</span>
          {[1, 2, 3].map((ord) => {
            const safe = isOrderSafe(ord);
            const active = harmonicOrder === ord;
            const hzLabel = f1Hz != null ? `${(ord * f1Hz).toFixed(1)}Hz` : "";
            return (
              <button
                key={ord}
                type="button"
                data-testid={`btn-magnify-order-${ord}x`}
                disabled={!safe || isLoading || !runId}
                title={
                  safe
                    ? `Magnify ${ord}X shaft harmonic`
                    : `${ord}X exceeds safe 0.43 × FPS (${maxSafeHz.toFixed(1)} Hz) Nyquist guard`
                }
                onClick={() => {
                  setHarmonicOrder(ord);
                  handleRender(ord, gain);
                }}
                className={`px-2 py-1 rounded border text-[11px] font-semibold transition flex items-center gap-1 ${
                  active
                    ? "bg-[#22D3EE] text-black border-[#22D3EE]"
                    : safe
                    ? "bg-[#0D121A] text-slate-200 border-white/15 hover:border-[#22D3EE]/50"
                    : "bg-[#0D121A]/50 text-slate-600 border-white/5 cursor-not-allowed"
                }`}
              >
                {!safe && <Lock className="w-2.5 h-2.5" />}
                {ord}X {hzLabel && <span className="opacity-75 text-[10px]">{hzLabel}</span>}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2">
          <span className="text-[10px] text-slate-400 uppercase">Gain</span>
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
                className={`px-1.5 py-0.5 rounded border text-[10px] tabular-nums transition ${
                  gain === g
                    ? "bg-[#F59E0B]/20 border-[#F59E0B] text-amber-300 font-bold"
                    : "bg-[#0D121A] border-white/10 text-slate-400 hover:text-white"
                }`}
              >
                {g}x
              </button>
            ))}
          </div>
          <input
            aria-label="Magnification Gain"
            type="range"
            min={5}
            max={40}
            step={5}
            value={gain}
            onChange={(e) => setGain(Number(e.target.value))}
            className="w-16 accent-[#22D3EE]"
          />
          <button
            type="button"
            data-testid="btn-render-magnification"
            disabled={!runId || isLoading || nyquistBlocked}
            onClick={() => handleRender(harmonicOrder, gain)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#22D3EE] hover:bg-[#22D3EE]/90 text-black font-semibold text-[11px] transition disabled:opacity-40"
          >
            {isLoading ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Sparkles className="w-3 h-3" />
            )}
            Render
          </button>
        </div>
      </div>

      {/* Rendered Viewport */}
      <div className="flex-1 flex flex-col justify-center bg-[#070A0F] border border-white/10 rounded p-2.5 min-h-[215px]">
        {isLoading && (
          <div className="flex flex-col items-center justify-center gap-2 py-8 text-[#22D3EE] font-mono text-xs">
            <Loader2 className="w-6 h-6 animate-spin" />
            <span>
              Stabilizing camera shake &amp; magnifying {harmonicOrder}X mode shape ({gain}x gain)...
            </span>
          </div>
        )}

        {!isLoading && errorMsg && (
          <div className="flex items-start gap-2 p-3 bg-rose-950/30 border border-rose-700/70 rounded text-rose-300 text-xs font-mono">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{errorMsg}</span>
          </div>
        )}

        {!isLoading && !errorMsg && result?.media_data_url && (
          <div className="flex flex-col gap-2 items-center">
            <img
              data-testid="magnifier-webp-img"
              src={result.media_data_url}
              alt={`Anchor-stabilized ${result.harmonic_order}X motion-magnified loop`}
              className="w-full max-w-[490px] rounded border border-white/10 object-contain bg-[#0B0F17]"
            />
            <div className="w-full flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-400 pt-1">
              <span>
                Target:{" "}
                <strong className="text-[#22D3EE] tabular-nums">
                  {result.target_freq_hz.toFixed(2)} Hz ({result.harmonic_order}X)
                </strong>{" "}
                · Gain <strong className="text-amber-300">{result.gain.toFixed(0)}x</strong>
              </span>
              <span className="tabular-nums">
                {result.frames_rendered} frames · {result.render_ms.toFixed(0)} ms ·{" "}
                {result.stabilized ? "Anchor-Stabilized" : "Unstabilized"}
              </span>
            </div>
          </div>
        )}

        {!isLoading && !errorMsg && !result && (
          <div className="flex flex-col items-center justify-center text-center gap-2 py-6 px-4 text-slate-400 font-mono text-xs">
            <Eye className="w-7 h-7 text-slate-600" />
            {measurementRejected ? (
              <p className="max-w-sm text-amber-300/90 text-[11px]">
                Camera-shake refusal active: optical displacement was flagged as CONTAMINATED. Click{" "}
                <strong className="text-white">Render</strong> above if you still want to inspect the
                anchor-stabilized ROI visually.
              </p>
            ) : (
              <p className="max-w-sm text-[11px]">
                Select <strong className="text-slate-200">1X</strong> or{" "}
                <strong className="text-slate-200">2X</strong> and click{" "}
                <strong className="text-[#22D3EE]">Render</strong> to visualize subtle sub-pixel mode
                shapes side-by-side without affecting Welch PSD math.
              </p>
            )}
          </div>
        )}
      </div>

      <p className="text-[10px] font-mono text-slate-500 leading-relaxed">
        Nyquist Safety Ceiling: 0.43 × FPS ({maxSafeHz.toFixed(1)} Hz max) ·{" "}
        {result?.quarantine_note ||
          "Zero-phase Butterworth bandpass & tanh residual saturation strictly isolated from tracker displacement & PSD scoring."}
      </p>
    </div>
  );
};
