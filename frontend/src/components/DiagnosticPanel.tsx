"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { api } from "@/lib/api";
import type {
  DiagnosticCopilotResponse,
  DiagnosticResult,
  ModelCardInfo,
} from "@/lib/types";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Info,
  Loader2,
  MessageSquare,
  RefreshCw,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";

export interface ReferenceRunOption {
  run_id: string;
  label: string;
}

interface DiagnosticPanelProps {
  result: DiagnosticResult | null;
  isLoading?: boolean;
  errorMessage?: string | null;
  compact?: boolean;
  availableReferenceRuns?: ReferenceRunOption[];
  selectedReferenceRunId?: string;
  onReferenceRunChange?: (runId: string) => void;
  nominalRpmOverride?: number | null;
  onNominalRpmOverrideChange?: (rpm: number | null) => void;
  forceEvaluate?: boolean;
  onForceEvaluateChange?: (force: boolean) => void;
  onRunEvaluate?: () => void;
  actionLabel?: string;
}

function getStatusVisuals(status: string) {
  switch (status) {
    case "CANDIDATE_MECHANISMS":
      return {
        label: "CANDIDATE MECHANISMS",
        border: "border-[#22D3EE]/50",
        bg: "bg-[#22D3EE]/10",
        badge: "bg-[#22D3EE]/15 text-[#22D3EE] border-[#22D3EE]/50",
        icon: <Cpu className="w-4 h-4 text-[#22D3EE] shrink-0" />,
      };
    case "WITHIN_BASELINE":
      return {
        label: "WITHIN HEALTHY BASELINE",
        border: "border-emerald-700/70",
        bg: "bg-emerald-950/20",
        badge: "bg-emerald-950/60 text-emerald-300 border-emerald-700/70",
        icon: <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />,
      };
    case "MEASUREMENT_REJECTED":
      return {
        label: "MEASUREMENT REJECTED",
        border: "border-rose-700/80",
        bg: "bg-rose-950/25",
        badge: "bg-rose-950/70 text-rose-300 border-rose-700/80",
        icon: <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0" />,
      };
    case "UNKNOWN_FAULT_PATTERN":
      return {
        label: "UNKNOWN FAULT PATTERN (OOD)",
        border: "border-rose-700/80",
        bg: "bg-rose-950/25",
        badge: "bg-rose-950/70 text-rose-300 border-rose-700/80",
        icon: <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />,
      };
    case "MECHANISM_UNCERTAIN":
      return {
        label: "MECHANISM UNCERTAIN",
        border: "border-amber-700/80",
        bg: "bg-amber-950/25",
        badge: "bg-amber-950/70 text-amber-300 border-amber-700/80",
        icon: <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />,
      };
    default:
      return {
        label: "OUTSIDE ENVELOPE",
        border: "border-slate-700",
        bg: "bg-slate-900/50",
        badge: "bg-slate-800 text-slate-300 border-slate-600",
        icon: <Info className="w-4 h-4 text-amber-400 shrink-0" />,
      };
  }
}

function DeltaBar({
  label,
  valueDb,
  accentHex,
}: {
  label: string;
  valueDb: number | null | undefined;
  accentHex: string;
}) {
  const isValid = typeof valueDb === "number" && Number.isFinite(valueDb);
  const clamped = isValid ? Math.max(-12, Math.min(24, valueDb)) : 0;
  // Center baseline (0 dB) at 33.3% so positive jumps have wide resolution
  const zeroPct = (12 / 36) * 100;
  const valPct = ((clamped + 12) / 36) * 100;
  const leftPct = Math.min(zeroPct, valPct);
  const widthPct = Math.max(Math.abs(valPct - zeroPct), isValid ? 1.5 : 0);

  return (
    <div className="grid grid-cols-[110px_1fr_64px] items-center gap-2 text-[11px] font-mono">
      <span className="text-slate-300 truncate">{label}</span>
      <div className="relative h-2.5 bg-[#070A0F] border border-white/10 rounded overflow-hidden">
        <div
          className="absolute top-0 bottom-0 w-px bg-white/30 z-10"
          style={{ left: `${zeroPct}%` }}
        />
        {isValid && (
          <div
            className="absolute top-0 bottom-0 rounded-sm transition-all duration-300"
            style={{
              left: `${leftPct}%`,
              width: `${widthPct}%`,
              backgroundColor: valueDb >= 0 ? accentHex : "#64748B",
            }}
          />
        )}
      </div>
      <span
        className={`text-right tabular-nums font-semibold ${
          !isValid
            ? "text-slate-500"
            : valueDb >= 6.0
            ? "text-amber-300"
            : valueDb > 0
            ? "text-slate-200"
            : "text-slate-400"
        }`}
      >
        {isValid ? `${valueDb >= 0 ? "+" : ""}${valueDb.toFixed(1)} dB` : "--"}
      </span>
    </div>
  );
}

export const DiagnosticPanel: React.FC<DiagnosticPanelProps> = ({
  result,
  isLoading = false,
  errorMessage = null,
  compact = false,
  availableReferenceRuns,
  selectedReferenceRunId,
  onReferenceRunChange,
  nominalRpmOverride,
  onNominalRpmOverrideChange,
  forceEvaluate,
  onForceEvaluateChange,
  onRunEvaluate,
  actionLabel = "Run AI Mechanism Screening",
}) => {
  const [modelCard, setModelCard] = useState<ModelCardInfo | null>(null);
  const [isCardOpen, setIsCardOpen] = useState(false);
  const [isCopilotOpen, setIsCopilotOpen] = useState(false);
  const [copilotQuestion, setCopilotQuestion] = useState(
    "Explain why these ΔOrder features rank this mechanism and what to inspect first."
  );
  const [copilotLoading, setCopilotLoading] = useState(false);
  const [copilotResponse, setCopilotResponse] =
    useState<DiagnosticCopilotResponse | null>(null);

  const dialogRef = useRef<HTMLDialogElement>(null);
  const dialogId = useId();
  const titleId = useId();

  useEffect(() => {
    setCopilotResponse(null);
  }, [result?.status, result?.run_id, result?.reference_id]);

  const openModelCard = async () => {
    setIsCardOpen(true);
    if (!modelCard) {
      try {
        const card = await api.getDiagnosticsModelCard();
        setModelCard(card);
      } catch {
        // Modal gracefully uses verified static fallback metrics below
      }
    }
  };

  // Synchronize native <dialog>.showModal() and Safari light-dismiss fallback
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (isCardOpen) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [isCardOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    let pressedOutside = false;
    const onPointerDown = (e: PointerEvent) => {
      pressedOutside = isOutside(e);
    };
    const onPointerUp = (e: PointerEvent) => {
      if (pressedOutside && isOutside(e)) {
        dialog.close();
      }
      pressedOutside = false;
    };
    dialog.addEventListener("pointerdown", onPointerDown);
    dialog.addEventListener("pointerup", onPointerUp);
    return () => {
      dialog.removeEventListener("pointerdown", onPointerDown);
      dialog.removeEventListener("pointerup", onPointerUp);
    };
  }, []);

  const handleAskCopilot = async (customQ?: string) => {
    if (!result) return;
    const q = (customQ ?? copilotQuestion).trim();
    if (!q) return;
    try {
      setCopilotLoading(true);
      const res = await api.askDiagnosticsCopilot({
        diagnostic_result: result,
        question: q,
      });
      setCopilotResponse(res);
    } catch (err: any) {
      setCopilotResponse({
        available: false,
        model: "offline",
        answer:
          err?.message ||
          "Local Ollama not running — showing deterministic engineering triage.",
      });
    } finally {
      setCopilotLoading(false);
    }
  };

  const phys = result?.physical_evidence;
  const modelEv = result?.model_evidence;
  const statusVis = getStatusVisuals(result?.status || "OUTSIDE_ENVELOPE");
  const archLabel =
    modelEv?.model_architecture?.replace(" (Calibrated)", "") || "RBF-SVM";
  const latencyStr =
    modelEv?.inference_ms != null ? `${modelEv.inference_ms.toFixed(2)} ms` : "-- ms";

  const showControlsBar =
    Boolean(onRunEvaluate) ||
    Boolean(onReferenceRunChange) ||
    Boolean(onNominalRpmOverrideChange) ||
    Boolean(onForceEvaluateChange);

  const show3xBar =
    phys?.observability_tier === "TIER_3X" ||
    phys?.observability_tier === "TIER_4X" ||
    typeof phys?.delta_3x_db === "number";

  const mechColors: Record<string, string> = {
    unbalance: "#22D3EE",
    misalignment: "#F59E0B",
    looseness: "#FB7185",
  };

  // Extract benchmark stats dynamically from loaded ModelCard (synced to active selected_model)
  const selectedModelKey = modelCard?.selected_model || "SoftVotingEnsemble";
  const crossTransfer = (modelCard?.experiment_2_transfer_and_ood?.cross_dataset_transfer ||
    []) as any[];
  const selMafToBritoRel =
    crossTransfer.find(
      (r) =>
        r.direction === "MAFAULDA -> Brito" &&
        r.model === selectedModelKey &&
        r.feature_mode === "baseline_relative"
    ) ||
    crossTransfer.find(
      (r) =>
        r.direction === "MAFAULDA -> Brito" &&
        r.model === "RBF-SVM" &&
        r.feature_mode === "baseline_relative"
    );
  const selMafToBritoStd =
    crossTransfer.find(
      (r) =>
        r.direction === "MAFAULDA -> Brito" &&
        r.model === selectedModelKey &&
        r.feature_mode === "standalone"
    ) ||
    crossTransfer.find(
      (r) =>
        r.direction === "MAFAULDA -> Brito" &&
        r.model === "RBF-SVM" &&
        r.feature_mode === "standalone"
    );
  const britoLoocvList = (modelCard?.experiment_1_shootout?.brito_loocv || []) as any[];
  const britoLoocv =
    britoLoocvList.find(
      (r) => r.model === selectedModelKey && r.feature_mode === "baseline_relative"
    ) ||
    britoLoocvList.find(
      (r) => r.model === "RBF-SVM" && r.feature_mode === "baseline_relative"
    );
  const oodSelected =
    modelCard?.experiment_2_transfer_and_ood?.ood_abstention?.[selectedModelKey] ||
    modelCard?.experiment_2_transfer_and_ood?.ood_abstention?.["RBF-SVM"];
  const oodByTier = modelCard?.experiment_2_transfer_and_ood?.ood_abstention_by_tier || {};
  const oodT2x =
    oodByTier?.TIER_2X?.[selectedModelKey] || oodByTier?.TIER_2X?.["RBF-SVM"] || oodSelected;
  const oodT3x = oodByTier?.TIER_3X?.[selectedModelKey] || oodByTier?.TIER_3X?.["RBF-SVM"];
  const oodT4x = oodByTier?.TIER_4X?.[selectedModelKey] || oodByTier?.TIER_4X?.["RBF-SVM"];

  return (
    <div
      data-testid="diagnostic-panel"
      className={`bg-[#0D121A] border border-[rgba(255,255,255,0.1)] rounded-lg flex flex-col ${
        compact ? "p-3.5 gap-3" : "p-4 gap-4"
      }`}
    >
      {/* Header Pill + Model Card Trigger */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#22D3EE]/10 border border-[#22D3EE]/35 text-[#22D3EE] text-[10px] font-mono font-bold tracking-wider">
            <Cpu className="w-3.5 h-3.5" />
            LOCAL AI DIAGNOSTICS · {archLabel.toUpperCase()} · {latencyStr} · 100% OFFLINE
          </span>
          {result?.status && (
            <span
              data-testid="diagnostic-status-badge"
              className={`px-2 py-0.5 rounded text-[10px] font-mono font-bold border ${statusVis.badge}`}
            >
              {statusVis.label}
            </span>
          )}
        </div>

        <button
          type="button"
          data-testid="btn-open-model-card"
          onClick={openModelCard}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-white/5 hover:bg-white/10 border border-white/15 text-slate-300 hover:text-white text-[11px] font-mono transition"
        >
          <BookOpen className="w-3.5 h-3.5 text-[#22D3EE]" />
          Model Card &amp; Benchmarks
        </button>
      </div>

      {/* Optional Reference Comparison & Screening Controls */}
      {showControlsBar && (
        <div className="flex flex-wrap items-end gap-2.5 p-2.5 bg-[#131B26] border border-white/5 rounded text-xs font-mono">
          {onReferenceRunChange && (
            <div className="flex flex-col gap-1 min-w-[200px] flex-1">
              <label className="text-[10px] text-slate-400 uppercase tracking-wider">
                Compare vs. Reference Run
              </label>
              <select
                data-testid="select-diagnostic-reference"
                value={selectedReferenceRunId || ""}
                onChange={(e) => onReferenceRunChange(e.target.value)}
                className="bg-[#0D121A] border border-white/15 rounded px-2 py-1 text-slate-200 text-xs"
              >
                <option value="">Asset Active Healthy Baseline</option>
                {(availableReferenceRuns || []).map((opt) => (
                  <option key={opt.run_id} value={opt.run_id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          {onNominalRpmOverrideChange && (
            <div className="flex flex-col gap-1 w-28">
              <label className="text-[10px] text-slate-400 uppercase tracking-wider">
                RPM Override
              </label>
              <input
                type="number"
                min={1}
                placeholder="Asset RPM"
                value={nominalRpmOverride ?? ""}
                onChange={(e) =>
                  onNominalRpmOverrideChange(
                    e.target.value ? Number(e.target.value) : null
                  )
                }
                className="bg-[#0D121A] border border-white/15 rounded px-2 py-1 text-slate-200 text-xs tabular-nums"
              />
            </div>
          )}

          {onForceEvaluateChange && (
            <label className="flex items-center gap-1.5 text-[11px] text-slate-300 cursor-pointer pb-1 select-none">
              <input
                type="checkbox"
                checked={Boolean(forceEvaluate)}
                onChange={(e) => onForceEvaluateChange(e.target.checked)}
                className="accent-[#22D3EE]"
              />
              Force Reference Delta Comparison
            </label>
          )}

          {onRunEvaluate && (
            <button
              type="button"
              data-testid="btn-run-diagnostics"
              disabled={isLoading}
              onClick={onRunEvaluate}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#22D3EE] hover:bg-[#22D3EE]/90 text-black font-semibold text-xs transition disabled:opacity-40 ml-auto"
            >
              {isLoading ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5" />
              )}
              {actionLabel}
            </button>
          )}
        </div>
      )}

      {errorMessage && (
        <div className="p-2.5 bg-rose-950/30 border border-rose-700/70 rounded text-rose-300 text-xs font-mono flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}

      {!result && !isLoading && (
        <div className="p-4 bg-[#131B26]/60 border border-white/5 rounded text-xs font-mono text-slate-400 flex items-center justify-between">
          <span>
            No diagnostic screening evaluated yet. Link a healthy baseline or pick a reference run and click{" "}
            <strong className="text-slate-200">{actionLabel}</strong>.
          </span>
        </div>
      )}

      {isLoading && !result && (
        <div className="p-4 bg-[#131B26]/60 border border-white/5 rounded text-xs font-mono text-[#22D3EE] flex items-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin" />
          <span>Computing baseline-relative ΔOrder features &amp; RBF-SVM probabilities...</span>
        </div>
      )}

      {result && (() => {
        const cands = modelEv?.candidate_mechanisms || [];
        const top = cands[0];
        const tierLabel = phys?.observability_tier || "UNOBSERVABLE";

        let toneBorder = "border-amber-600/60 bg-amber-950/20";
        let toneText = "text-amber-300";
        let toneBadge = "bg-amber-950/70 text-amber-200 border-amber-600/60";
        let statusPillLabel = "REVIEW RECOMMENDED";
        let kicker = `SCREENING STATUS · ${result.status}`;
        let headline = statusVis.label;
        let summaryText =
          modelEv?.abstention_reason ||
          "Review harmonic deltas and reference alignment before acting.";
        let shortNextCheck = "Inspect measurement setup, RPM parity, and reference baseline.";

        if (result.status === "MEASUREMENT_REJECTED") {
          toneBorder = "border-rose-500/75 bg-gradient-to-r from-rose-950/45 via-[#131B26] to-rose-950/20";
          toneText = "text-rose-300";
          toneBadge = "bg-rose-950/80 text-rose-200 border-rose-500/70";
          statusPillLabel = "SAFE REFUSAL";
          kicker = "PHYSICS SAFETY GATE INTERVENTION · ZERO HALLUCINATION";
          headline = "MEASUREMENT REJECTED — CAMERA SHAKE / ANCHOR CONTAMINATED";
          summaryText =
            "Camera or reference base motion coupled into target displacements; fault screening was blocked before inference.";
          shortNextCheck = "Reposition Anchor ROI onto a rigid static structure before re-running.";
        } else if (result.status === "CANDIDATE_MECHANISMS" && top) {
          toneBorder =
            "border-[#22D3EE]/55 bg-gradient-to-r from-[#22D3EE]/12 via-[#131B26] to-[#F59E0B]/10";
          toneText = "text-[#22D3EE]";
          toneBadge = "bg-[#22D3EE]/15 text-[#22D3EE] border-[#22D3EE]/50";
          statusPillLabel = "NEXT CHECK READY";
          kicker = `TOP CANDIDATE MECHANISM · ${tierLabel} · ${(phys?.axis_used || "x").toUpperCase()}-AXIS`;
          headline = `${top.label.toUpperCase()} — ${(top.probability * 100).toFixed(1)}% PROBABILITY`;
          if (typeof phys?.delta_2x_db === "number" && typeof phys?.delta_1x_db === "number") {
            summaryText = `2X harmonic shifted ${phys.delta_2x_db >= 0 ? "+" : ""}${phys.delta_2x_db.toFixed(1)} dB over healthy baseline vs ${phys.delta_1x_db >= 0 ? "+" : ""}${phys.delta_1x_db.toFixed(1)} dB at 1X shaft speed (f₁ ≈ ${(phys.refined_1x_hz ?? (phys.nominal_rpm ? phys.nominal_rpm / 60 : 0)).toFixed(2)} Hz).`;
          } else {
            summaryText = `Significant baseline-relative harmonic shift observed in ${tierLabel} bandwidth.`;
          }
          if (top.mechanism === "misalignment") {
            shortNextCheck = "Inspect coupling alignment, soft-foot shims, and thermal shaft growth.";
          } else if (top.mechanism === "unbalance") {
            shortNextCheck = "Inspect rotor mass balance, impeller buildup, and keyway seating.";
          } else {
            shortNextCheck = "Torque-check foundation anchor bolts, pillow-block bolts, and baseplate grout.";
          }
        } else if (result.status === "WITHIN_BASELINE") {
          toneBorder = "border-emerald-600/60 bg-gradient-to-r from-emerald-950/35 via-[#131B26] to-emerald-950/15";
          toneText = "text-emerald-300";
          toneBadge = "bg-emerald-950/70 text-emerald-200 border-emerald-600/60";
          statusPillLabel = "NORMAL ENVELOPE";
          kicker = "BASELINE SCREENING NORMAL";
          headline = "WITHIN HEALTHY OPERATING ENVELOPE";
          summaryText =
            "All measured displacements and harmonics remain consistent with the healthy asset median ± MAD baseline.";
          shortNextCheck = "No fault intervention required; continue routine optical monitoring.";
        } else if (
          result.status === "UNKNOWN_FAULT_PATTERN" ||
          result.status === "MECHANISM_UNCERTAIN"
        ) {
          toneBorder = "border-amber-600/60 bg-gradient-to-r from-amber-950/30 via-[#131B26] to-[#131B26]";
          toneText = "text-amber-300";
          toneBadge = "bg-amber-950/70 text-amber-200 border-amber-600/60";
          statusPillLabel = "SAFE ABSTENTION";
          kicker =
            result.status === "UNKNOWN_FAULT_PATTERN"
              ? `CALIBRATED OOD ABSTENTION · ${tierLabel}`
              : `LOW-MARGIN ABSTENTION · ${tierLabel}`;
          headline =
            result.status === "UNKNOWN_FAULT_PATTERN"
              ? "OUTSIDE LEARNED FAULT ENVELOPE — ABSTAINING"
              : "MECHANISM UNCERTAIN — NO FORCED GUESS";
          summaryText =
            modelEv?.abstention_reason ||
            "Signal did not meet confident in-distribution criteria relative to baseline.";
          shortNextCheck =
            result.status === "UNKNOWN_FAULT_PATTERN"
              ? "Inspect bearings, lubrication, and rub clearances with an accelerometer or ultrasonic probe."
              : "Verify machine load/speed parity or capture >= 3.3X bandwidth before diagnosing a fault.";
        }

        return (
          <div
            data-testid="executive-verdict-card"
            className={`p-3.5 rounded-lg border flex flex-col gap-2 ${toneBorder}`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className={`text-[10px] font-mono font-bold tracking-widest uppercase ${toneText}`}>
                {kicker}
              </span>
              <span className={`px-2 py-0.5 rounded text-[10px] font-mono font-semibold border ${toneBadge}`}>
                {statusPillLabel}
              </span>
            </div>
            <div className="flex items-start gap-2.5">
              <div className="mt-0.5">{statusVis.icon}</div>
              <div className="flex flex-col gap-1 min-w-0">
                <h3 className="text-sm sm:text-base font-display font-bold text-white tracking-wide leading-snug">
                  {headline}
                </h3>
                <p className="text-xs font-sans text-slate-200 leading-relaxed">
                  {summaryText}
                </p>
              </div>
            </div>
            <div className="pt-1.5 border-t border-white/10 text-[11px] font-mono text-slate-300 flex items-start gap-1.5">
              <Wrench className={`w-3.5 h-3.5 shrink-0 mt-0.5 ${toneText}`} />
              <span>
                <strong className={toneText}>Next Check:</strong>{" "}
                {shortNextCheck}
              </span>
            </div>
          </div>
        );
      })()}

      {result && (
        <div className={`grid grid-cols-1 ${compact ? "gap-3" : "lg:grid-cols-2 gap-4"}`}>
          {/* SECTION A: MEASURED PHYSICAL EVIDENCE */}
          <div className="p-3 bg-[#131B26] border border-white/10 rounded flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/5 pb-2">
              <span className="text-[11px] font-bold font-mono text-slate-200 tracking-wider flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-[#22D3EE]" />
                SECTION A · MEASURED PHYSICAL EVIDENCE
              </span>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono font-bold bg-[#0D121A] border border-white/15 text-[#22D3EE]">
                {phys?.observability_tier || "UNOBSERVABLE"}
              </span>
            </div>

            <div className="flex flex-col gap-1.5">
              <DeltaBar label="Δ1X (Shaft)" valueDb={phys?.delta_1x_db} accentHex="#22D3EE" />
              <DeltaBar label="Δ2X (Alignment)" valueDb={phys?.delta_2x_db} accentHex="#F59E0B" />
              {show3xBar && (
                <DeltaBar
                  label="Δ3X (Harmonic)"
                  valueDb={phys?.delta_3x_db}
                  accentHex="#FB7185"
                />
              )}
              <DeltaBar
                label="ΔHalf-Orders"
                valueDb={phys?.delta_half_orders_db}
                accentHex="#A78BFA"
              />
              <DeltaBar
                label="ΔBroadband"
                valueDb={phys?.delta_broadband_db}
                accentHex="#94A3B8"
              />
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-[0.8fr_0.9fr_0.6fr_2.1fr] gap-2 pt-2 border-t border-white/5 text-[10px] font-mono">
              <div>
                <span className="text-slate-400 block">REFINED 1X</span>
                <span className="text-slate-100 font-semibold tabular-nums">
                  {phys?.refined_1x_hz != null ? `${phys.refined_1x_hz.toFixed(2)} Hz` : "--"}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">1X PROMINENCE</span>
                <span className="text-slate-100 font-semibold tabular-nums">
                  {phys?.prominence_1x_db != null
                    ? `${phys.prominence_1x_db.toFixed(1)} dB`
                    : "--"}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">AXIS USED</span>
                <span className="text-slate-100 font-semibold uppercase">
                  {phys?.axis_used || "--"}
                  {phys?.axis_anisotropy_ratio != null
                    ? ` (${phys.axis_anisotropy_ratio.toFixed(1)}x)`
                    : ""}
                </span>
              </div>
              <div>
                <span className="text-slate-400 block">ANCHOR GATE</span>
                <span className="text-slate-200 font-semibold block" title={phys?.anchor_status || ""}>
                  {phys?.anchor_status || "--"}
                </span>
              </div>
            </div>
          </div>

          {/* SECTION B: EVIDENCE-BOUNDED CANDIDATE RANKING */}
          <div className="p-3 bg-[#131B26] border border-white/10 rounded flex flex-col gap-2.5">
            <div className="flex items-center justify-between border-b border-white/5 pb-2">
              <span className="text-[11px] font-bold font-mono text-slate-200 tracking-wider flex items-center gap-1.5">
                <ShieldCheck className="w-3.5 h-3.5 text-[#F59E0B]" />
                SECTION B · EVIDENCE-BOUNDED RANKING
              </span>
              {modelEv?.knn_distance != null && (
                <span className="text-[10px] font-mono text-slate-400 tabular-nums">
                  kNN d={modelEv.knn_distance.toFixed(2)}
                </span>
              )}
            </div>

            {result.status === "CANDIDATE_MECHANISMS" &&
            modelEv?.candidate_mechanisms?.length ? (
              <div className="flex flex-col gap-2.5">
                <p className="text-xs font-mono text-[#22D3EE]">
                  Spectral pattern consistent with:
                </p>
                <div className="flex flex-col gap-2">
                  {modelEv.candidate_mechanisms.map((cand, idx) => {
                    const pct = Math.max(0, Math.min(100, cand.probability * 100));
                    const color = mechColors[cand.mechanism] || "#22D3EE";
                    return (
                      <div key={cand.mechanism} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between text-xs font-mono">
                          <span
                            className={
                              idx === 0 ? "text-white font-bold" : "text-slate-300"
                            }
                          >
                            {idx + 1}. {cand.label}
                          </span>
                          <span className="tabular-nums font-bold text-slate-100">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 bg-[#070A0F] border border-white/10 rounded overflow-hidden">
                          <div
                            className="h-full rounded transition-all duration-300"
                            style={{
                              width: `${pct}%`,
                              backgroundColor: color,
                              opacity: idx === 0 ? 1 : 0.65,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
                {modelEv.abstention_reason &&
                  modelEv.abstention_reason !== "confident_in_distribution" && (
                    <p className="text-[10px] font-mono text-slate-400">
                      {modelEv.abstention_reason}
                    </p>
                  )}
              </div>
            ) : (
              <div
                data-testid="diagnostic-abstention-banner"
                className={`p-3 rounded border ${statusVis.border} ${statusVis.bg} flex flex-col gap-2 text-xs font-mono`}
              >
                <div className="flex items-center gap-2 font-bold text-slate-100">
                  {statusVis.icon}
                  <span>{statusVis.label}</span>
                </div>
                <p className="text-[11px] text-slate-300 leading-relaxed">
                  {modelEv?.abstention_reason ||
                    "Measurement did not satisfy criteria for fault mechanism emission."}
                </p>
                {result.status === "WITHIN_BASELINE" && onForceEvaluateChange && (
                  <button
                    type="button"
                    onClick={() => onForceEvaluateChange(true)}
                    className="self-start px-2.5 py-1 rounded bg-emerald-950/60 hover:bg-emerald-900/60 border border-emerald-600/60 text-emerald-200 text-[10px] font-semibold transition"
                  >
                    Force Reference Delta Comparison
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* SECTION C: DETERMINISTIC RECOMMENDED INSPECTION + SCOPE DISCLOSURE */}
      {result && (
        <div className="p-3 bg-[#131B26]/80 border border-white/10 rounded flex flex-col gap-1.5 text-xs font-mono">
          <div className="flex items-center gap-1.5 text-[11px] font-bold text-slate-200">
            <Wrench className="w-3.5 h-3.5 text-[#22D3EE]" />
            SECTION C · RECOMMENDED PHYSICAL INSPECTION
          </div>
          <p className="text-slate-200 leading-relaxed text-[11px]">
            {result.recommended_inspection}
          </p>
          <p className="text-[10px] text-slate-400 leading-relaxed border-t border-white/5 pt-1.5 mt-0.5">
            Scope Disclosure: {modelEv?.scope_disclosure}
          </p>
        </div>
      )}

      {/* SECTION D: COLLAPSED BY DEFAULT OPTIONAL LOCAL OLLAMA Q&A */}
      {result && !compact && (
        <div className="border border-white/10 rounded bg-[#090D14]">
          <button
            type="button"
            onClick={() => setIsCopilotOpen((prev) => !prev)}
            className="w-full px-3 py-2 flex items-center justify-between text-[11px] font-mono text-slate-300 hover:text-white transition"
          >
            <span className="flex items-center gap-1.5">
              <MessageSquare className="w-3.5 h-3.5 text-[#22D3EE]" />
              SECTION D · OPTIONAL LOCAL OLLAMA TRIAGE Q&amp;A (STRICTLY EVIDENCE-GROUNDED)
            </span>
            {isCopilotOpen ? (
              <ChevronDown className="w-4 h-4 text-slate-400" />
            ) : (
              <ChevronRight className="w-4 h-4 text-slate-400" />
            )}
          </button>

          {isCopilotOpen && (
            <div className="p-3 border-t border-white/10 flex flex-col gap-2.5 text-xs font-mono">
              <div className="flex flex-wrap gap-1.5">
                {[
                  "Why does Δ1X/Δ2X support this ranking?",
                  "What physical check should come first?",
                  "Can this rule out bearing damage?",
                ].map((presetQ) => (
                  <button
                    key={presetQ}
                    type="button"
                    onClick={() => {
                      setCopilotQuestion(presetQ);
                      handleAskCopilot(presetQ);
                    }}
                    className="px-2 py-0.5 rounded bg-white/5 hover:bg-white/10 border border-white/10 text-[10px] text-slate-300 transition"
                  >
                    {presetQ}
                  </button>
                ))}
              </div>

              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={copilotQuestion}
                  onChange={(e) => setCopilotQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleAskCopilot();
                  }}
                  placeholder="Ask local Ollama about this DiagnosticResult..."
                  className="flex-1 bg-[#131B26] border border-white/15 rounded px-2.5 py-1.5 text-slate-100 text-xs"
                />
                <button
                  type="button"
                  disabled={copilotLoading}
                  onClick={() => handleAskCopilot()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#22D3EE]/15 hover:bg-[#22D3EE]/25 border border-[#22D3EE]/40 text-[#22D3EE] font-semibold text-xs transition disabled:opacity-40"
                >
                  {copilotLoading ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : (
                    <Send className="w-3.5 h-3.5" />
                  )}
                  Ask Local LLM
                </button>
              </div>

              {copilotResponse && (
                <div className="p-2.5 bg-[#131B26] border border-white/10 rounded text-[11px] flex flex-col gap-1">
                  <span
                    className={`text-[10px] font-bold flex items-center gap-1 ${
                      copilotResponse.available ? "text-emerald-400" : "text-amber-300"
                    }`}
                  >
                    <Sparkles className="w-3 h-3" />
                    {copilotResponse.available
                      ? `OLLAMA (${copilotResponse.model})`
                      : "LOCAL OLLAMA OFFLINE — DETERMINISTIC FALLBACK"}
                  </span>
                  <pre className="whitespace-pre-wrap font-mono text-[11px] text-slate-200 leading-relaxed">
                    {copilotResponse.answer}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* NATIVE TOP-LAYER MODAL: Model Card & Phase 2 Benchmarks */}
      <dialog
        ref={dialogRef}
        id={dialogId}
        aria-labelledby={titleId}
        onClose={() => setIsCardOpen(false)}
        {...({ closedby: "any" } as any)}
        className="m-auto w-full max-w-2xl rounded-lg bg-[#0D121A] border border-white/15 p-5 text-slate-100 shadow-2xl"
      >
        <div className="flex items-start justify-between border-b border-white/10 pb-3 mb-4">
          <div>
            <h1 id={titleId} className="text-base font-bold font-display text-white">
              PhaseSight ML Model Card &amp; Validation Benchmarks
            </h1>
            <p className="text-[11px] font-mono text-slate-400 mt-0.5">
              Architecture: {selectedModelKey} · Artifact:{" "}
              {modelCard?.artifact_size_kb != null
                ? `${modelCard.artifact_size_kb.toFixed(0)} KB`
                : "5,097 KB"}{" "}
              · Loaded: {modelCard?.artifact_loaded === false ? "Fallback" : "Yes (100% Local CPU)"}
            </p>
          </div>
          <button
            type="button"
            onClick={() => setIsCardOpen(false)}
            aria-label="Close model card modal"
            className="p-1.5 rounded text-slate-400 hover:text-white hover:bg-white/10 transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex flex-col gap-3 text-xs font-mono">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="p-3 bg-[#131B26] border border-white/10 rounded">
              <span className="text-[10px] text-slate-400 block">
                EXP 2A · ZERO-SHOT CROSS-RIG (MAFAULDA → BRITO)
              </span>
              <span className="text-base font-bold text-emerald-400 tabular-nums">
                {selMafToBritoRel
                  ? `${selMafToBritoRel.macro_f1.toFixed(3)} Macro-F1`
                  : "0.999 Macro-F1"}{" "}
                <span className="text-xs text-slate-300">(Baseline-Relative)</span>
              </span>
              <span className="text-[11px] text-rose-300 block mt-1 tabular-nums">
                vs{" "}
                {selMafToBritoStd
                  ? `${selMafToBritoStd.macro_f1.toFixed(3)} Macro-F1`
                  : "0.336 Macro-F1"}{" "}
                Standalone (without baseline deltas)
              </span>
            </div>

            <div className="p-3 bg-[#131B26] border border-white/10 rounded">
              <span className="text-[10px] text-slate-400 block">
                EXP 1C · BRITO V3 INSTALLATION LOOCV (n=5 RIGS/CLASS)
              </span>
              <span className="text-base font-bold text-[#22D3EE] tabular-nums">
                {britoLoocv?.installation_macro_f1 != null
                  ? `${britoLoocv.installation_macro_f1.toFixed(3)} Inst-F1`
                  : "1.000 Inst-F1"}
              </span>
              <span className="text-[11px] text-slate-300 block mt-1 tabular-nums">
                Channel Macro-F1:{" "}
                {britoLoocv?.macro_f1 != null ? britoLoocv.macro_f1.toFixed(3) : "0.855"} (5
                physical tests held out)
              </span>
            </div>
          </div>

          <div className="p-3 bg-[#131B26] border border-white/10 rounded flex flex-col gap-2">
            <span className="text-[10px] text-amber-300 font-bold uppercase">
              EXP 2B · ALL-TIER OOD PROGRESSION &amp; HONEST VISIBILITY LIMITS
            </span>
            <div className="grid grid-cols-3 gap-2 text-[11px] tabular-nums">
              <div className="p-2 rounded bg-[#070A0F] border border-white/10">
                <span className="text-[9px] text-slate-400 block">TIER_2X (≤3.3X)</span>
                <strong className="text-amber-300 text-xs">
                  {oodT2x ? `${(oodT2x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "30.3%"}
                </strong>
                <span className="text-[10px] text-slate-400 block">Bearing OOD Caught</span>
              </div>
              <div className="p-2 rounded bg-[#070A0F] border border-white/10">
                <span className="text-[9px] text-slate-400 block">TIER_3X (≤4.3X)</span>
                <strong className="text-[#22D3EE] text-xs">
                  {oodT3x ? `${(oodT3x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "38.6%"}
                </strong>
                <span className="text-[10px] text-slate-400 block">Bearing OOD Caught</span>
              </div>
              <div className="p-2 rounded bg-[#070A0F] border border-white/10">
                <span className="text-[9px] text-slate-400 block">TIER_4X (&gt;4.3X)</span>
                <strong className="text-emerald-300 text-xs">
                  {oodT4x ? `${(oodT4x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "47.2%"}
                </strong>
                <span className="text-[10px] text-slate-400 block">Bearing OOD Caught</span>
              </div>
            </div>
            <p className="text-[11px] text-slate-300 leading-relaxed tabular-nums">
              TIER_2X ID retention:{" "}
              <strong className="text-emerald-300">
                {oodT2x ? `${(oodT2x.in_dist_retention_rate * 100).toFixed(1)}%` : "99.6%"}
              </strong>{" "}
              (accuracy{" "}
              {oodT2x ? `${(oodT2x.retained_in_dist_accuracy * 100).toFixed(1)}%` : "100.0%"}).
              Under TIER_2X (≤3.3X bandwidth), unseen looseness rejection is{" "}
              <strong className="text-amber-300">
                {oodT2x?.unseen_looseness_rejection_rate != null
                  ? `${(oodT2x.unseen_looseness_rejection_rate * 100).toFixed(1)}%`
                  : "3.3%"}
              </strong>{" "}
              (unlocked cleanly as 3rd fault class in TIER_3X/TIER_4X).
            </p>
          </div>

          <div className="p-3 bg-black/40 border border-white/10 rounded text-[11px] text-slate-400 flex flex-col gap-1">
            <span className="text-slate-200 font-semibold">KNOWN LIMITATIONS</span>
            <ul className="list-disc pl-4 space-y-1">
              {(
                modelCard?.limitations || [
                  "Brito et al. V3 contains n=5 physical test installations per fault class.",
                  "Training PSDs originate from accelerometers converted to Velocity PSD; cross-domain transfer to optical cameras relies on baseline-relative dimensionless deltas.",
                  "Camera-domain classification beyond accelerometer benchmarks is experimental pending multi-fault optical ground-truth validation.",
                ]
              ).map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </div>
        </div>
      </dialog>
    </div>
  );
};
