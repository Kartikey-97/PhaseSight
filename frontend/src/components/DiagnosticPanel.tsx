"use client";

import React, { useEffect, useId, useRef, useState } from "react";
import { api } from "@/lib/api";
import { TwoLayerDiagnosticSection } from "./TwoLayerDiagnosticSection";
import type {
  DiagnosticCopilotResponse,
  DiagnosticResult,
  MeasurementValidityV2,
  ModelCardInfo,
  TwoLayerDiagnosticResultV2,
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
  Lock,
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
  diagnosticsV2?: TwoLayerDiagnosticResultV2 | null;
  validityV2?: MeasurementValidityV2 | null;
}

function getStatusVisuals(status: string) {
  switch (status) {
    case "CANDIDATE_MECHANISMS":
      return {
        label: "Candidate Mechanisms",
        border: "border-white/[0.08]",
        bg: "bg-sky-500/[0.06]",
        badge: "bg-sky-500/10 text-sky-300 border-sky-500/20",
        icon: <Cpu className="w-4 h-4 text-sky-400 shrink-0" />,
      };
    case "WITHIN_BASELINE":
      return {
        label: "Within Healthy Baseline",
        border: "border-emerald-500/20",
        bg: "bg-emerald-500/[0.06]",
        badge: "bg-emerald-500/10 text-emerald-300 border-emerald-500/20",
        icon: <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />,
      };
    case "MEASUREMENT_REJECTED":
      return {
        label: "Measurement Rejected",
        border: "border-rose-500/25",
        bg: "bg-rose-500/[0.06]",
        badge: "bg-rose-500/10 text-rose-300 border-rose-500/20",
        icon: <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0" />,
      };
    case "UNKNOWN_FAULT_PATTERN":
      return {
        label: "Unknown Fault Pattern (OOD)",
        border: "border-rose-500/25",
        bg: "bg-rose-500/[0.06]",
        badge: "bg-rose-500/10 text-rose-300 border-rose-500/20",
        icon: <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />,
      };
    case "MECHANISM_UNCERTAIN":
      return {
        label: "Mechanism Uncertain",
        border: "border-amber-500/25",
        bg: "bg-amber-500/[0.06]",
        badge: "bg-amber-500/10 text-amber-300 border-amber-500/20",
        icon: <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />,
      };
    default:
      return {
        label: "Outside Envelope",
        border: "border-white/[0.08]",
        bg: "bg-zinc-900/60",
        badge: "bg-zinc-800/80 text-zinc-300 border-white/[0.1]",
        icon: <Info className="w-4 h-4 text-amber-400 shrink-0" />,
      };
  }
}

/** Translate internal ML / OOD tokens into plain engineering English without snake_case leaks. */
function formatPlainEnglishReason(
  rawReason: string | null | undefined,
  status: string,
  phys: DiagnosticResult["physical_evidence"] | undefined,
): string | null {
  if (!rawReason) return null;
  const low = rawReason.toLowerCase();

  if (low === "confident_in_distribution" || low.includes("accepted")) {
    return null;
  }

  if (low.includes("svm_manifold_consensus")) {
    const d2 = typeof phys?.delta_2x_db === "number" ? `${phys.delta_2x_db >= 0 ? "+" : ""}${phys.delta_2x_db.toFixed(1)} dB` : "strong surge";
    const d1 = typeof phys?.delta_1x_db === "number" ? `${phys.delta_1x_db >= 0 ? "+" : ""}${phys.delta_1x_db.toFixed(1)} dB` : "baseline 1X";
    return `2X harmonic surge (${d2}) clearly exceeds 1X shift (${d1}), confirmed across the continuous RBF-SVM decision boundary.`;
  }

  if (low.includes("no_positive_order_elevation")) {
    return "No shaft harmonics increased meaningfully above the healthy baseline; holding classification without guessing.";
  }

  if (low.includes("unconfirmed_2x_misalignment")) {
    return "1X shifted without confirming 2X misalignment growth; withholding fault assignment.";
  }

  if (low.includes("broadband_dominant") || low.includes("non_order_broadband_rise") || low.includes("flat_broadband_elevation")) {
    return "Broadband noise energy rose without localized 1X–3X tonal peaks, matching out-of-band bearing or rub activity outside optical bandwidth.";
  }

  if (low.includes("clipped_knn_ood")) {
    return "Spectral delta pattern lies outside the calibrated training envelope (OOD distance threshold exceeded); abstaining for safety.";
  }

  if (low.includes("low_prob") || low.includes("low_margin")) {
    return "Confidence margin between competing fault mechanisms is below the 60% / 18-point safety threshold; withholding a forced prediction.";
  }

  if (status === "MEASUREMENT_REJECTED") {
    return "Common-mode camera or fixture motion contaminated both target and reference regions; fault screening stopped before inference.";
  }

  // Fallback sanitizer: strip any snake_case tag prefix like "foo_bar: " or "STATUS_KEY: "
  const cleaned = rawReason.replace(/^[A-Za-z0-9_]+:\s*/g, "").trim();
  return cleaned || null;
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
  const zeroPct = (12 / 36) * 100;
  const valPct = ((clamped + 12) / 36) * 100;
  const leftPct = Math.min(zeroPct, valPct);
  const widthPct = Math.max(Math.abs(valPct - zeroPct), isValid ? 1.5 : 0);

  return (
    <div className="grid grid-cols-[118px_1fr_72px] items-center gap-3 text-xs">
      <span className="text-zinc-300 truncate font-medium">{label}</span>
      <div className="relative h-2.5 bg-[#09090b] border border-white/[0.08] rounded-full overflow-hidden">
        <div
          className="absolute top-0 bottom-0 w-px bg-white/30 z-10"
          style={{ left: `${zeroPct}%` }}
        />
        {isValid && (
          <div
            className="absolute top-0 bottom-0 rounded-full transition-all duration-300"
            style={{
              left: `${leftPct}%`,
              width: `${widthPct}%`,
              backgroundColor: valueDb >= 0 ? accentHex : "#71717a",
            }}
          />
        )}
      </div>
      <span
        className={`font-mono text-right tabular-nums font-medium ${
          !isValid
            ? "text-zinc-500"
            : valueDb >= 6.0
            ? "text-amber-300"
            : valueDb > 0
            ? "text-zinc-100"
            : "text-zinc-400"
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
  diagnosticsV2 = null,
  validityV2 = null,
}) => {
  const [modelCard, setModelCard] = useState<ModelCardInfo | null>(null);
  const [isCardOpen, setIsCardOpen] = useState(false);
  const [isCopilotOpen, setIsCopilotOpen] = useState(false);
  const [copilotQuestion, setCopilotQuestion] = useState(
    "Explain why these harmonic deltas rank this mechanism and what to inspect first."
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
        // Modal falls back cleanly to bundled benchmark telemetry
      }
    }
  };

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
    modelEv?.model_architecture?.replace(" (Calibrated)", "") || "SoftVotingEnsemble";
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
    unbalance: "#38bdf8",
    misalignment: "#f59e0b",
    looseness: "#fb7185",
  };

  // Extract benchmark stats dynamically from loaded ModelCard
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
  const qasimCard = modelCard?.experiment2c_qasim_cold?.results_by_tier || null;
  const qasim2x = qasimCard?.TIER_2X;
  const qasim4x = qasimCard?.TIER_4X;

  const oodSelected =
    modelCard?.experiment_2_transfer_and_ood?.ood_abstention?.[selectedModelKey] ||
    modelCard?.experiment_2_transfer_and_ood?.ood_abstention?.["RBF-SVM"];
  const oodByTier = modelCard?.experiment_2_transfer_and_ood?.ood_abstention_by_tier || {};
  const oodT2x =
    oodByTier?.TIER_2X?.[selectedModelKey] || oodByTier?.TIER_2X?.["RBF-SVM"] || oodSelected;
  const oodT3x = oodByTier?.TIER_3X?.[selectedModelKey] || oodByTier?.TIER_3X?.["RBF-SVM"];
  const oodT4x = oodByTier?.TIER_4X?.[selectedModelKey] || oodByTier?.TIER_4X?.["RBF-SVM"];

  const friendlyReason = formatPlainEnglishReason(
    modelEv?.abstention_reason,
    result?.status || "",
    phys,
  );

  return (
    <div
      data-testid="diagnostic-panel"
      className={`bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col ${
        compact ? "p-4 gap-4" : "p-5 lg:p-6 gap-5"
      }`}
    >
      {/* Single-Row Header */}
      <div className="flex items-center justify-between gap-3 border-b border-white/[0.08] pb-3.5">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-md bg-sky-500/15 border border-sky-400/25 flex items-center justify-center shrink-0">
            <Cpu className="w-4 h-4 text-sky-400" />
          </div>
          <div className="flex items-center gap-2.5 min-w-0 flex-wrap">
            <h2 className="text-sm font-semibold text-white whitespace-nowrap">
              {diagnosticsV2 ? "V2 Two-Layer Diagnostics" : "Local AI Diagnostics"}
            </h2>
            {!diagnosticsV2 && (
              <span className="text-[11px] text-zinc-400 font-mono tabular-nums whitespace-nowrap hidden sm:inline">
                {archLabel} · {latencyStr}
              </span>
            )}
            {!diagnosticsV2 && result?.status && (
              <span
                data-testid="diagnostic-status-badge"
                className={`px-2 py-0.5 rounded-full text-[11px] font-medium border whitespace-nowrap ${statusVis.badge}`}
              >
                {statusVis.label}
              </span>
            )}
          </div>
        </div>

        <button
          type="button"
          data-testid="btn-open-model-card"
          onClick={openModelCard}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-[#161920] hover:bg-white/[0.06] border border-white/[0.08] hover:border-white/[0.16] text-zinc-200 hover:text-white text-xs font-medium whitespace-nowrap shrink-0 transition cursor-pointer"
        >
          <BookOpen className="w-3.5 h-3.5 text-sky-400" />
          Model Card &amp; Benchmarks
        </button>
      </div>

      {diagnosticsV2 ? (
        <TwoLayerDiagnosticSection
          diagnosticsV2={diagnosticsV2}
          validityV2={validityV2}
          compact={compact}
        />
      ) : (
        <>
          {/* Reference Comparison & Screening Controls */}
          {showControlsBar && (
        <div className="flex flex-wrap items-end gap-3 p-3.5 bg-[#161920] border border-white/[0.08] rounded-lg text-xs">
          {onReferenceRunChange && (
            <div className="flex flex-col gap-1.5 min-w-[200px] flex-1">
              <label className="text-[11px] text-zinc-400 font-medium">
                Compare vs. reference run
              </label>
              <select
                data-testid="select-diagnostic-reference"
                value={selectedReferenceRunId || ""}
                onChange={(e) => onReferenceRunChange(e.target.value)}
                className="bg-[#111317] border border-white/[0.1] rounded-md px-2.5 py-1.5 text-zinc-100 text-xs"
              >
                <option value="">Asset active healthy baseline</option>
                {(availableReferenceRuns || []).map((opt) => (
                  <option key={opt.run_id} value={opt.run_id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          {onNominalRpmOverrideChange && (
            <div className="flex flex-col gap-1.5 w-28">
              <label className="text-[11px] text-zinc-400 font-medium">
                RPM override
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
                className="bg-[#111317] border border-white/[0.1] rounded-md px-2.5 py-1.5 text-zinc-100 text-xs font-mono tabular-nums"
              />
            </div>
          )}

          {onForceEvaluateChange && (
            <label className="flex items-center gap-2 text-xs text-zinc-300 cursor-pointer pb-1.5 select-none">
              <input
                type="checkbox"
                checked={Boolean(forceEvaluate)}
                onChange={(e) => onForceEvaluateChange(e.target.checked)}
                className="accent-sky-400"
              />
              Force reference delta comparison
            </label>
          )}

          {onRunEvaluate && (
            <button
              type="button"
              data-testid="btn-run-diagnostics"
              disabled={isLoading}
              onClick={onRunEvaluate}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs transition disabled:opacity-40 ml-auto cursor-pointer whitespace-nowrap"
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
        <div className="p-3 bg-rose-500/10 border border-rose-500/20 rounded-lg text-rose-300 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMessage}</span>
        </div>
      )}

      {!result && !isLoading && (
        <div className="p-5 bg-[#161920]/60 border border-white/[0.06] rounded-lg text-xs text-zinc-400 flex items-center justify-between">
          <span>
            No screening result yet. Link a healthy baseline or select a reference run, then click{" "}
            <strong className="text-zinc-200 font-medium">{actionLabel}</strong>.
          </span>
        </div>
      )}

      {isLoading && !result && (
        <div className="p-5 bg-[#161920]/60 border border-white/[0.06] rounded-lg text-xs text-sky-300 flex items-center gap-2.5">
          <Loader2 className="w-4 h-4 animate-spin shrink-0" />
          <span>Computing baseline-relative harmonic deltas &amp; ensemble probabilities...</span>
        </div>
      )}

      {/* Executive Verdict Card */}
      {result && (() => {
        const cands = modelEv?.candidate_mechanisms || [];
        const top = cands[0];
        const tierLabel = phys?.observability_tier || "UNOBSERVABLE";

        let toneSurface = "border-amber-500/20 bg-amber-500/[0.06]";
        let toneText = "text-amber-300";
        let toneBadge = "bg-amber-500/10 text-amber-300 border-amber-500/20";
        let statusPillLabel = "Review recommended";
        let metaTag = `Status · ${tierLabel}`;
        let headline = statusVis.label;
        let summaryText =
          friendlyReason || "Review harmonic deltas and reference alignment before acting.";
        let shortNextCheck = "Inspect measurement setup, RPM parity, and reference baseline.";

        if (result.status === "MEASUREMENT_REJECTED") {
          toneSurface = "border-rose-500/25 bg-rose-500/[0.06]";
          toneText = "text-rose-300";
          toneBadge = "bg-rose-500/10 text-rose-300 border-rose-500/20";
          statusPillLabel = "Safe Refusal";
          metaTag = "Physics Safety Gate";
          headline = "Measurement rejected — Camera shake detected";
          summaryText =
            "Common-mode base or camera motion coupled into target displacements; fault screening was blocked before ML inference.";
          shortNextCheck = "Reposition the anchor ROI onto a rigid stationary structure before re-running.";
        } else if (result.status === "CANDIDATE_MECHANISMS" && top) {
          toneSurface = "border-sky-500/25 bg-sky-500/[0.06]";
          toneText = "text-sky-300";
          toneBadge = "bg-sky-500/10 text-sky-300 border-sky-500/20";
          statusPillLabel = "Next Check Ready";
          metaTag = `${tierLabel} · ${(phys?.axis_used || "x").toUpperCase()}-axis`;
          headline = `${top.label} — ${(top.probability * 100).toFixed(1)}% probability`;
          if (typeof phys?.delta_2x_db === "number" && typeof phys?.delta_1x_db === "number") {
            summaryText = `2X harmonic shifted ${phys.delta_2x_db >= 0 ? "+" : ""}${phys.delta_2x_db.toFixed(1)} dB over healthy baseline vs. ${phys.delta_1x_db >= 0 ? "+" : ""}${phys.delta_1x_db.toFixed(1)} dB at 1X shaft speed (f₁ ≈ ${(phys.refined_1x_hz ?? (phys.nominal_rpm ? phys.nominal_rpm / 60 : 0)).toFixed(2)} Hz).`;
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
          toneSurface = "border-emerald-500/20 bg-emerald-500/[0.06]";
          toneText = "text-emerald-300";
          toneBadge = "bg-emerald-500/10 text-emerald-300 border-emerald-500/20";
          statusPillLabel = "Normal Envelope";
          metaTag = "Baseline Check Normal";
          headline = "Within healthy operating envelope";
          summaryText =
            "Measured displacements and harmonic orders align with the asset median ± MAD baseline.";
          shortNextCheck = "No fault intervention required; continue routine optical monitoring.";
        } else if (
          result.status === "UNKNOWN_FAULT_PATTERN" ||
          result.status === "MECHANISM_UNCERTAIN"
        ) {
          toneSurface = "border-amber-500/25 bg-amber-500/[0.06]";
          toneText = "text-amber-300";
          toneBadge = "bg-amber-500/10 text-amber-300 border-amber-500/20";
          statusPillLabel = "Safe Abstention";
          metaTag = `${tierLabel} Bandwidth`;
          headline =
            result.status === "UNKNOWN_FAULT_PATTERN"
              ? "Outside learned fault envelope — Abstaining"
              : "Mechanism uncertain — Withholding prediction";
          summaryText =
            friendlyReason ||
            "Signal did not satisfy confident in-distribution criteria relative to baseline.";
          shortNextCheck =
            result.status === "UNKNOWN_FAULT_PATTERN"
              ? "Inspect bearings, lubrication, and rub clearances with an accelerometer or ultrasonic probe."
              : "Verify machine load/speed parity or capture >= 3.3X bandwidth before diagnosing a fault.";
        }

        return (
          <div
            data-testid="executive-verdict-card"
            className={`p-4 rounded-xl border flex flex-col gap-3 ${toneSurface}`}
          >
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-start gap-2.5 min-w-0">
                <div className="mt-0.5">{statusVis.icon}</div>
                <div className="flex flex-col gap-1 min-w-0">
                  <h3 className="text-base font-semibold text-white tracking-tight leading-snug">
                    {headline}
                  </h3>
                  <p className="text-xs text-zinc-200 leading-relaxed">
                    {summaryText}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <span className="px-2 py-0.5 rounded-md bg-white/[0.05] border border-white/[0.08] text-zinc-300 text-[11px] font-mono tabular-nums whitespace-nowrap">
                  {metaTag}
                </span>
                <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-medium border whitespace-nowrap ${toneBadge}`}>
                  {statusPillLabel}
                </span>
              </div>
            </div>

            <div className="pt-2.5 border-t border-white/[0.08] text-xs text-zinc-300 flex items-center gap-2">
              <Wrench className={`w-3.5 h-3.5 shrink-0 ${toneText}`} />
              <span>
                <strong className={`${toneText} font-semibold`}>Next check:</strong>{" "}
                {shortNextCheck}
              </span>
            </div>
          </div>
        );
      })()}

      {/* Two-Column Physical Evidence + Evidence-Bounded Ranking */}
      {result && (
        <div className={`grid grid-cols-1 ${compact ? "gap-4" : "lg:grid-cols-2 gap-5"}`}>
          {/* Left Panel: Measured Physical Evidence + Spacious 2x2 Readouts */}
          <div className="p-4 bg-[#161920] border border-white/[0.08] rounded-xl flex flex-col gap-3.5">
            <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
              <h3 className="text-xs font-semibold text-zinc-100 flex items-center gap-2">
                <Activity className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                Measured physical evidence
              </h3>
              <span className="px-2 py-0.5 rounded bg-[#111317] border border-white/[0.08] text-sky-300 font-mono text-[10px] tabular-nums">
                {phys?.observability_tier || "UNOBSERVABLE"}
              </span>
            </div>

            <div className="flex flex-col gap-2">
              <DeltaBar label="Δ1X (Shaft)" valueDb={phys?.delta_1x_db} accentHex="#38bdf8" />
              <DeltaBar label="Δ2X (Alignment)" valueDb={phys?.delta_2x_db} accentHex="#f59e0b" />
              {show3xBar && (
                <DeltaBar
                  label="Δ3X (Harmonic)"
                  valueDb={phys?.delta_3x_db}
                  accentHex="#fb7185"
                />
              )}
              <DeltaBar
                label="ΔHalf-Orders"
                valueDb={phys?.delta_half_orders_db}
                accentHex="#a78bfa"
              />
              <DeltaBar
                label="ΔBroadband"
                valueDb={phys?.delta_broadband_db}
                accentHex="#71717a"
              />
            </div>

            {/* Spacious 2x2 Telemetry Grid */}
            <div className="grid grid-cols-2 gap-2.5 pt-2 border-t border-white/[0.06] text-xs">
              <div className="p-2.5 rounded-lg bg-[#111317] border border-white/[0.06]">
                <span className="text-[11px] text-zinc-400 block">Refined 1X</span>
                <span className="font-mono text-zinc-100 font-medium tabular-nums mt-0.5 block">
                  {phys?.refined_1x_hz != null ? `${phys.refined_1x_hz.toFixed(2)} Hz` : "--"}
                </span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#111317] border border-white/[0.06]">
                <span className="text-[11px] text-zinc-400 block">1X prominence</span>
                <span className="font-mono text-zinc-100 font-medium tabular-nums mt-0.5 block">
                  {phys?.prominence_1x_db != null
                    ? `${phys.prominence_1x_db.toFixed(1)} dB`
                    : "--"}
                </span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#111317] border border-white/[0.06]">
                <span className="text-[11px] text-zinc-400 block">Active axis</span>
                <span className="font-mono text-zinc-100 font-medium tabular-nums mt-0.5 block">
                  {(phys?.axis_used || "--").toUpperCase()}
                  {phys?.axis_anisotropy_ratio != null
                    ? ` (${phys.axis_anisotropy_ratio.toFixed(1)}x)`
                    : ""}
                </span>
              </div>
              <div className="p-2.5 rounded-lg bg-[#111317] border border-white/[0.06]">
                <span className="text-[11px] text-zinc-400 block">Anchor gate</span>
                <span
                  className="text-zinc-200 font-medium text-[11px] leading-snug mt-0.5 block"
                  title={phys?.anchor_status || ""}
                >
                  {phys?.anchor_status || "--"}
                </span>
              </div>
            </div>
          </div>

          {/* Right Panel: Evidence-Bounded Ranking */}
          <div className="p-4 bg-[#161920] border border-white/[0.08] rounded-xl flex flex-col gap-3.5">
            <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
              <h3 className="text-xs font-semibold text-zinc-100 flex items-center gap-2">
                <ShieldCheck className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                Evidence-bounded ranking
              </h3>
              {modelEv?.knn_distance != null && (
                <span className="text-[11px] font-mono text-zinc-400 tabular-nums">
                  kNN d={modelEv.knn_distance.toFixed(2)}
                </span>
              )}
            </div>

            {result.status === "CANDIDATE_MECHANISMS" &&
            modelEv?.candidate_mechanisms?.length ? (
              <div className="flex flex-col gap-3">
                <p className="text-xs text-zinc-400">
                  Baseline-relative harmonic pattern matches:
                </p>
                <div className="flex flex-col gap-2.5">
                  {modelEv.candidate_mechanisms.map((cand, idx) => {
                    const pct = Math.max(0, Math.min(100, cand.probability * 100));
                    const color = mechColors[cand.mechanism] || "#38bdf8";
                    return (
                      <div key={cand.mechanism} className="flex flex-col gap-1.5">
                        <div className="flex items-center justify-between text-xs">
                          <span
                            className={
                              idx === 0 ? "text-white font-semibold" : "text-zinc-300"
                            }
                          >
                            {idx + 1}. {cand.label}
                          </span>
                          <span className="font-mono tabular-nums font-semibold text-zinc-100">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 bg-[#09090b] border border-white/[0.08] rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-300"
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
                {friendlyReason && (
                  <p className="text-xs text-zinc-400 leading-relaxed pt-1 border-t border-white/[0.06]">
                    {friendlyReason}
                  </p>
                )}
              </div>
            ) : (
              <div
                data-testid="diagnostic-abstention-banner"
                className={`p-3.5 rounded-lg border ${statusVis.border} ${statusVis.bg} flex flex-col gap-2.5 text-xs`}
              >
                <div className="flex items-center gap-2 font-semibold text-zinc-100">
                  {statusVis.icon}
                  <span>{statusVis.label}</span>
                </div>
                <p className="text-zinc-300 leading-relaxed">
                  {friendlyReason ||
                    "Measurement did not satisfy criteria for fault mechanism emission."}
                </p>
                {result.status === "WITHIN_BASELINE" && onForceEvaluateChange && (
                  <button
                    type="button"
                    onClick={() => onForceEvaluateChange(true)}
                    className="self-start px-3 py-1.5 rounded-md bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-200 text-xs font-medium transition cursor-pointer"
                  >
                    Force reference delta comparison
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* Recommended Physical Inspection + Scope Disclosure */}
      {result && (
        <div className="p-4 bg-[#161920]/70 border border-white/[0.08] rounded-xl flex flex-col gap-2 text-xs">
          <h3 className="font-semibold text-zinc-100 flex items-center gap-2">
            <Wrench className="w-3.5 h-3.5 text-sky-400 shrink-0" />
            Recommended Physical Inspection
          </h3>
          <p className="text-zinc-200 leading-relaxed">
            {result.recommended_inspection}
          </p>
          <p className="text-[11px] text-zinc-400 leading-relaxed border-t border-white/[0.06] pt-2 mt-0.5">
            <span className="font-medium text-zinc-300">Scope disclosure:</span>{" "}
            {modelEv?.scope_disclosure}
          </p>
        </div>
      )}

      {/* Optional Local Ollama Triage Assistant (Collapsed by Default) */}
      {result && !compact && (
        <div className="border border-white/[0.08] rounded-xl bg-[#161920]/40 overflow-hidden">
          <button
            type="button"
            onClick={() => setIsCopilotOpen((prev) => !prev)}
            className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-medium text-zinc-300 hover:text-white transition cursor-pointer"
          >
            <span className="flex items-center gap-2">
              <MessageSquare className="w-3.5 h-3.5 text-sky-400" />
              Ask AI assistant (optional local Ollama triage)
            </span>
            {isCopilotOpen ? (
              <ChevronDown className="w-4 h-4 text-zinc-400" />
            ) : (
              <ChevronRight className="w-4 h-4 text-zinc-400" />
            )}
          </button>

          {isCopilotOpen && (
            <div className="p-4 border-t border-white/[0.08] flex flex-col gap-3 text-xs">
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
                    className="px-2.5 py-1 rounded-md bg-white/[0.04] hover:bg-white/[0.08] border border-white/[0.08] text-[11px] text-zinc-300 transition cursor-pointer"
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
                  placeholder="Ask local Ollama about this diagnostic result..."
                  className="flex-1 bg-[#111317] border border-white/[0.1] rounded-md px-3 py-1.5 text-zinc-100 text-xs"
                />
                <button
                  type="button"
                  disabled={copilotLoading}
                  onClick={() => handleAskCopilot()}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md bg-sky-500/15 hover:bg-sky-500/25 border border-sky-500/30 text-sky-300 font-medium text-xs transition disabled:opacity-40 cursor-pointer"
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
                <div className="p-3 bg-[#111317] border border-white/[0.08] rounded-lg text-xs flex flex-col gap-1.5">
                  <span
                    className={`text-[11px] font-medium flex items-center gap-1.5 ${
                      copilotResponse.available ? "text-emerald-400" : "text-amber-300"
                    }`}
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    {copilotResponse.available
                      ? `Ollama (${copilotResponse.model})`
                      : "Local Ollama offline — deterministic summary"}
                  </span>
                  <div className="whitespace-pre-wrap text-zinc-200 leading-relaxed">
                    {copilotResponse.answer}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
        </>
      )}

      {/* Native Top-Layer Modal: Model Card & Validation Benchmarks */}
      <dialog
        ref={dialogRef}
        id={dialogId}
        aria-labelledby={titleId}
        onClose={() => setIsCardOpen(false)}
        {...({ closedby: "any" } as any)}
        className="m-auto w-full max-w-3xl rounded-xl bg-[#111317] border border-white/[0.12] p-6 text-zinc-100 shadow-2xl"
      >
        <div className="flex items-start justify-between border-b border-white/[0.08] pb-3.5 mb-4">
          <div>
            <h1 id={titleId} className="text-base font-semibold text-white">
              PhaseSight ML Model Card &amp; Validation Benchmarks
            </h1>
            <p className="text-xs text-zinc-400 mt-1">
              Architecture:{" "}
              <span className="text-zinc-200 font-medium">{selectedModelKey}</span> · Artifact:{" "}
              <span className="font-mono tabular-nums text-zinc-200">
                {modelCard?.artifact_size_kb != null
                  ? `${modelCard.artifact_size_kb.toFixed(0)} KB`
                  : "5,097 KB"}
              </span>{" "}
              · Loaded:{" "}
              <span className="text-zinc-200 font-medium">
                {modelCard?.artifact_loaded === false ? "Rule fallback" : "Local CPU"}
              </span>
            </p>
          </div>
          <button
            type="button"
            onClick={() => setIsCardOpen(false)}
            aria-label="Close model card modal"
            className="p-1.5 rounded-md text-zinc-400 hover:text-white hover:bg-white/[0.08] transition cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex flex-col gap-3.5 text-xs">
          {/* Top 3 Cross-Rig & 3rd Unseen Machine Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="p-3.5 bg-[#161920] border border-white/[0.08] rounded-lg">
              <span className="text-[11px] text-zinc-400 block">
                Exp 2A · MAFAULDA → Brito
              </span>
              <span className="font-mono text-base font-semibold text-emerald-400 tabular-nums mt-1 block">
                {selMafToBritoRel
                  ? `${selMafToBritoRel.macro_f1.toFixed(3)} Macro-F1`
                  : "0.999 Macro-F1"}
              </span>
              <span className="text-[11px] text-rose-300/90 block mt-1 font-mono tabular-nums">
                vs{" "}
                {selMafToBritoStd
                  ? `${selMafToBritoStd.macro_f1.toFixed(3)}`
                  : "0.336"}{" "}
                standalone
              </span>
            </div>

            <div className="p-3.5 bg-[#161920] border border-white/[0.08] rounded-lg">
              <span className="text-[11px] text-zinc-400 block">
                Exp 1C · Brito V3 LOOCV
              </span>
              <span className="font-mono text-base font-semibold text-sky-300 tabular-nums mt-1 block">
                {britoLoocv?.installation_macro_f1 != null
                  ? `${britoLoocv.installation_macro_f1.toFixed(3)} Inst-F1`
                  : "1.000 Inst-F1"}
              </span>
              <span className="text-[11px] text-zinc-300 block mt-1 font-mono tabular-nums">
                Channel F1:{" "}
                {britoLoocv?.macro_f1 != null ? britoLoocv.macro_f1.toFixed(3) : "0.855"} (n=5 rigs)
              </span>
            </div>

            <div className="p-3.5 bg-[#161920] border border-sky-500/25 rounded-lg">
              <span className="text-[11px] text-sky-300 font-medium block">
                Exp 2C · 3rd Unseen Machine
              </span>
              <span className="font-mono text-base font-semibold text-white tabular-nums mt-1 block">
                {qasim2x?.frozen_macro_f1 != null
                  ? `${qasim2x.frozen_macro_f1.toFixed(3)} (2X) · ${(qasim4x?.frozen_macro_f1 ?? 0.987).toFixed(3)} (4X)`
                  : "0.963 (2X) · 0.987 (4X)"}
              </span>
              <span className="text-[11px] text-zinc-300 block mt-1 font-mono tabular-nums">
                Qasim 2026 · Run F1:{" "}
                {qasim2x?.acquisition_run_macro_f1 != null
                  ? qasim2x.acquisition_run_macro_f1.toFixed(3)
                  : "1.000"}{" "}
                (0 tuning)
              </span>
            </div>
          </div>

          {/* All-Tier OOD Progression */}
          <div className="p-3.5 bg-[#161920] border border-white/[0.08] rounded-lg flex flex-col gap-2.5">
            <span className="text-xs text-amber-300 font-medium">
              Exp 2B · All-tier OOD abstention &amp; bandwidth limits
            </span>
            <div className="grid grid-cols-3 gap-2.5 text-xs">
              <div className="p-2.5 rounded-md bg-[#09090b] border border-white/[0.08]">
                <span className="text-[10px] text-zinc-400 block font-mono">TIER_2X (≤3.3X)</span>
                <strong className="font-mono text-amber-300 text-sm tabular-nums block mt-0.5">
                  {oodT2x ? `${(oodT2x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "30.3%"}
                </strong>
                <span className="text-[11px] text-zinc-400 block">Bearing OOD caught</span>
              </div>
              <div className="p-2.5 rounded-md bg-[#09090b] border border-white/[0.08]">
                <span className="text-[10px] text-zinc-400 block font-mono">TIER_3X (≤4.3X)</span>
                <strong className="font-mono text-sky-300 text-sm tabular-nums block mt-0.5">
                  {oodT3x ? `${(oodT3x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "38.6%"}
                </strong>
                <span className="text-[11px] text-zinc-400 block">Bearing OOD caught</span>
              </div>
              <div className="p-2.5 rounded-md bg-[#09090b] border border-white/[0.08]">
                <span className="text-[10px] text-zinc-400 block font-mono">TIER_4X (&gt;4.3X)</span>
                <strong className="font-mono text-emerald-300 text-sm tabular-nums block mt-0.5">
                  {oodT4x ? `${(oodT4x.bearing_ood_rejection_rate * 100).toFixed(1)}%` : "47.2%"}
                </strong>
                <span className="text-[11px] text-zinc-400 block">Bearing OOD caught</span>
              </div>
            </div>
            <p className="text-xs text-zinc-300 leading-relaxed">
              <span className="font-mono">TIER_2X</span> ID retention:{" "}
              <strong className="font-mono text-emerald-300 tabular-nums font-medium">
                {oodT2x ? `${(oodT2x.in_dist_retention_rate * 100).toFixed(1)}%` : "99.6%"}
              </strong>{" "}
              (accuracy{" "}
              <span className="font-mono tabular-nums">
                {oodT2x ? `${(oodT2x.retained_in_dist_accuracy * 100).toFixed(1)}%` : "100.0%"}
              </span>
              ). At <span className="font-mono">TIER_2X</span>, unseen looseness OOD capture is{" "}
              <strong className="font-mono text-amber-300 tabular-nums font-medium">
                {oodT2x?.unseen_looseness_rejection_rate != null
                  ? `${(oodT2x.unseen_looseness_rejection_rate * 100).toFixed(1)}%`
                  : "3.3%"}
              </strong>{" "}
              before unlocking looseness cleanly in <span className="font-mono">TIER_3X/4X</span>.
            </p>
          </div>

          <div className="p-3.5 bg-[#09090b]/70 border border-white/[0.08] rounded-lg text-xs text-zinc-400 flex flex-col gap-1.5">
            <span className="text-zinc-200 font-semibold">Known limitations</span>
            <ul className="list-disc pl-4 space-y-1">
              {(
                modelCard?.limitations || [
                  "Brito et al. V3 contains n=5 physical test installations per fault class.",
                  "Training PSDs originate from accelerometers converted to Velocity PSD; cross-domain transfer relies on baseline-relative dimensionless deltas.",
                  "Bearing faults fall outside camera Nyquist limits and are guarded via OOD entropy/margin and broadband gates.",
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
