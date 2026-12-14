"use client";

import React, { useId, useState } from "react";
import type {
  MeasurementValidityV2,
  OdsResultV2,
  StoredMeshRunV2,
  TwoLayerDiagnosticResultV2,
  VirtualSensorSpecV2,
} from "@/lib/types";
import type { RepairComparisonSummary } from "@/lib/repairComparison";
import {
  Activity,
  AlertTriangle,
  BookmarkCheck,
  ChevronDown,
  Crosshair,
  Info,
  Lock,
  ShieldAlert,
  Wrench,
} from "lucide-react";
import { InfoTip } from "./InfoTip";
import {
  cleanTechnicalProse,
  humanizeGateNotice,
  humanizeIndicatorName,
  humanizeRepairOutcome,
  humanizeSensorName,
  shortSensorCode,
} from "@/lib/labels";

interface EngineerVerdictCardProps {
  diagnosticsV2: TwoLayerDiagnosticResultV2;
  validityV2?: MeasurementValidityV2 | null;
  ampStr: string;
  unit: string;
  freqStr: string;
  hotspotSensorId: string;
}

/** Verdict-first top summary card in Engineer mode (above the hero peak readout). */
export const EngineerVerdictCard: React.FC<EngineerVerdictCardProps> = ({
  diagnosticsV2,
  validityV2,
  ampStr,
  unit,
  freqStr,
  hotspotSensorId,
}) => {
  const [reasoningOpen, setReasoningOpen] = useState(false);
  const l1 = diagnosticsV2.layer1_physics;
  const l2 = diagnosticsV2.layer2_ml;
  const valSummary = (validityV2 ?? diagnosticsV2.validity_summary ?? {}) as Partial<MeasurementValidityV2>;
  const valState = valSummary.validity_state || "DEGRADED";
  const reasons = Array.isArray(valSummary.reasons) ? valSummary.reasons : [];
  const compromisedGate = reasons.find((r) => COMPROMISED_GATES.has(r));
  const isStructural =
    (diagnosticsV2.machine_type ?? l1.machine_type) === "STRUCTURAL" ||
    l2?.model_evidence?.model_architecture === "StructuralModalBypass";
  const hasBaselineContext = l2?.baseline_status === "WITHIN_BASELINE";

  let title = isStructural
    ? hasBaselineContext
      ? "Healthy Structural Response"
      : "Structural Modal Screening Complete"
    : "Synchronous 1X Vibration Signature";
  let badge = "Healthy";
  let tone: "valid" | "degraded" | "rejected" = "valid";
  let takeaway = isStructural
    ? `Peak plate deflection ${ampStr} ${unit} at ${freqStr} (${humanizeSensorName(hotspotSensorId)}).`
    : `Dominant shaft response at ${freqStr} (${ampStr} ${unit} at ${humanizeSensorName(hotspotSensorId)}). Pin a healthy baseline to track changes over time.`;

  if (valState === "REJECTED" || l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY") {
    title = "Hard AI Interlock — Measurement Rejected";
    badge = "Locked";
    tone = "rejected";
    const primaryRejectionReason =
      reasons.find(
        (r) =>
          COMPROMISED_GATES.has(r) ||
          (r !== "PIXEL_ONLY_UNCALIBRATED" &&
            r !== "PIXEL_ONLY" &&
            r !== "MODEL_ESTIMATED_UNVALIDATED"),
      ) ?? reasons[0];
    takeaway = primaryRejectionReason
      ? `${humanizeGateNotice(primaryRejectionReason)}. Correct acquisition conditions before interpreting vibration modes.`
      : "Quality gate blocked diagnostics due to unstable tracking or insufficient motion SNR.";
  } else {
    // Always lead the verdict headline with the diagnostic physics finding even when degraded
    if (l1.hypotheses.length > 0) {
      title = l1.hypotheses[0].label;
      badge = "Advisory";
      tone = "degraded";
      takeaway =
        cleanTechnicalProse(
          l1.hypotheses[0].supporting_evidence[0] ||
            l1.hypotheses[0].required_verification,
        ) || `Elevated vibration response observed at ${freqStr}.`;
    } else if (!isStructural) {
      title = "Synchronous 1X Vibration Signature";
    }
    if (compromisedGate) {
      badge = "Advisory";
      tone = "degraded";
    }
  }

  const cardSurfaceStyle =
    tone === "rejected"
      ? "border-[var(--accent-fault)]/35 border-l-[3px] border-l-[var(--accent-fault)] bg-[var(--accent-fault-dim)]"
      : tone === "degraded"
        ? "border-[var(--advisory-border)] border-l-[3px] border-l-[var(--advisory-border)] bg-[var(--advisory-bg)]"
        : "border-[var(--accent-valid)]/30 border-l-[3px] border-l-[var(--accent-valid)] bg-[var(--accent-valid-dim)]";

  const pillCls =
    tone === "rejected"
      ? "border-[var(--accent-fault)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-fault)]"
      : tone === "degraded"
        ? "border-[var(--advisory-border)]/50 bg-[var(--advisory-badge-bg)] text-[var(--advisory-badge-text)]"
        : "border-[var(--accent-valid)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-valid)]";

  const primaryHyp = l1.hypotheses[0] ?? null;

  return (
    <div
      data-testid="engineer-verdict-card"
      className={`rounded-lg border ${cardSurfaceStyle} px-3.5 py-2.5 flex flex-col gap-1.5 shrink-0`}
    >
      <div className="flex items-center justify-between gap-2">
        <span
          className={`text-[15px] font-semibold leading-snug ${
            tone === "degraded" ? "text-[var(--advisory-text)]" : "text-[var(--text-primary)]"
          }`}
        >
          {title}
        </span>
        <span className={`px-2.5 py-0.5 rounded-full border text-[12px] font-sans font-semibold shrink-0 ${pillCls}`}>
          {badge}
        </span>
      </div>
      <p
        className={`text-[14px] leading-relaxed ${
          tone === "degraded" ? "text-[var(--advisory-text)]/95" : "text-[var(--text-primary)]/95"
        }`}
      >
        {takeaway}
      </p>
      {compromisedGate && valState !== "REJECTED" && (
        <div
          data-testid="verdict-secondary-warning-chip"
          className="inline-flex items-center gap-1.5 self-start px-2 py-0.5 rounded border border-[var(--advisory-border)]/45 bg-[var(--advisory-badge-bg)] text-[12px] font-medium text-[var(--advisory-badge-text)]"
        >
          <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
          <span>{humanizeGateNotice(compromisedGate)}</span>
        </div>
      )}

      {primaryHyp && (
        <div className="pt-0.5">
          <button
            type="button"
            data-testid="btn-verdict-reasoning-toggle"
            aria-expanded={reasoningOpen}
            onClick={() => setReasoningOpen((v) => !v)}
            className="inline-flex items-center gap-1 text-[12.5px] font-sans font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer transition-colors"
          >
            <span>{reasoningOpen ? "Hide reasoning" : "Show reasoning"}</span>
            <ChevronDown
              className={`w-3.5 h-3.5 transition-transform ${reasoningOpen ? "rotate-180" : ""}`}
            />
          </button>

          {reasoningOpen && (
            <div
              data-testid="verdict-reasoning-details"
              className="mt-2 pt-2 border-t border-[var(--border-hairline)] flex flex-col gap-1.5 text-[13px] leading-relaxed"
            >
              {l1.hypotheses.map((hyp) => (
                <div key={hyp.hypothesis_id} className="flex flex-col gap-1">
                  {hyp.supporting_evidence.length > 0 && (
                    <div className="text-[var(--accent-valid)]">
                      <span className="font-semibold">Proof:</span>{" "}
                      <span className="text-[var(--text-primary)]">{hyp.supporting_evidence.join(" · ")}</span>
                    </div>
                  )}
                  {hyp.contradicting_evidence.length > 0 && (
                    <div className="text-[var(--accent-degraded)]">
                      <span className="font-semibold">Ruling out:</span>{" "}
                      <span className="text-[var(--text-primary)]">{hyp.contradicting_evidence.join(" · ")}</span>
                    </div>
                  )}
                  <div className="text-[var(--text-secondary)] flex items-start gap-1.5">
                    <Wrench className="w-3.5 h-3.5 text-[var(--accent-telemetry)] shrink-0 mt-1" />
                    <span>
                      <strong className="text-[var(--text-primary)]">Verify:</strong> {hyp.required_verification}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
};

interface StructuredDiagnosticLedgerProps {
  diagnosticsV2: TwoLayerDiagnosticResultV2;
  validityV2?: MeasurementValidityV2 | null;
  isCalibrated?: boolean;
  calibrationLabel?: string | null;
  onSaveBaseline?: () => void;
  canSaveBaseline?: boolean;
}

export const StructuredDiagnosticLedger: React.FC<StructuredDiagnosticLedgerProps> = ({
  diagnosticsV2,
  validityV2,
  isCalibrated = false,
  calibrationLabel = null,
  onSaveBaseline,
  canSaveBaseline = false,
}) => {
  const [layer, setLayer] = useState<"layer1" | "layer2">("layer1");
  const [detailsOpen, setDetailsOpen] = useState<boolean>(false);
  const [whyBaselineOpen, setWhyBaselineOpen] = useState<boolean>(false);
  const tab1Id = useId();
  const tab2Id = useId();

  const l1 = diagnosticsV2.layer1_physics;
  const l2 = diagnosticsV2.layer2_ml;
  const isStructural =
    (diagnosticsV2.machine_type ?? l1.machine_type) === "STRUCTURAL" ||
    l2?.model_evidence?.model_architecture === "StructuralModalBypass";
  const valSummary = (validityV2 ?? diagnosticsV2.validity_summary ?? {}) as Partial<MeasurementValidityV2>;
  const valState = valSummary.validity_state || "DEGRADED";
  const permitted = Array.isArray(valSummary.permitted_analyses) ? valSummary.permitted_analyses : [];
  const isLayer2Locked =
    valState === "REJECTED" ||
    (!isStructural && !permitted.includes("ML_DIAGNOSTICS")) ||
    l2?.status === "MEASUREMENT_REJECTED";

  const noticeReasons = Array.isArray(valSummary.reasons) ? valSummary.reasons : [];
  const visibleIndicators = l1.indicators.slice(0, 2);
  const secondaryIndicators = l1.indicators.slice(2);
  const effectiveCalibrated = Boolean(
    isCalibrated || (valSummary.calibration_state && valSummary.calibration_state !== "PIXEL_ONLY"),
  );
  const filteredNoticeReasons = effectiveCalibrated
    ? noticeReasons.filter((r) => r !== "PIXEL_ONLY" && r !== "PIXEL_ONLY_UNCALIBRATED")
    : noticeReasons;
  const calNote = effectiveCalibrated
    ? `Planar calibrated${calibrationLabel ? ` (${calibrationLabel})` : ""} — physical mm scale active`
    : "Uncalibrated pixel scale — run 4-point planar calibration for mm scale";
  const rawCaveats = effectiveCalibrated
    ? l1.caveats.filter((c) => !/pixel_only|uncalibrated\s*\(px\)/i.test(c))
    : l1.caveats;
  const detailItems: string[] = [
    calNote,
    ...rawCaveats.map((c) => cleanTechnicalProse(c)),
    ...(l2?.model_evidence?.scope_disclosure
      ? [cleanTechnicalProse(l2.model_evidence.scope_disclosure)]
      : []),
  ];
  const detailNoticeCount =
    filteredNoticeReasons.length > 0 ? filteredNoticeReasons.length : detailItems.length;

  const aiTabBadge = isLayer2Locked
    ? { label: "Locked", cls: "bg-[var(--accent-fault-dim)] text-[var(--accent-fault)] border-[var(--accent-fault)]/30" }
    : !isStructural &&
        (l2?.status === "BASELINE_REQUIRED" ||
          (l2?.status === "OUTSIDE_ENVELOPE" &&
            (!l2.baseline_status ||
              /no reference healthy baseline/i.test(l2.model_evidence?.abstention_reason || ""))))
      ? { label: "Pin Baseline", cls: "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] border-[var(--accent-telemetry)]/35" }
      : l2?.status === "CANDIDATE_MECHANISMS" || l2?.baseline_status === "WITHIN_BASELINE"
        ? { label: "Active", cls: "bg-[var(--accent-valid-dim)] text-[var(--accent-valid)] border-[var(--accent-valid)]/30" }
        : null;

  return (
    <div
      data-testid="two-layer-diagnostics"
      className="flex flex-col gap-2 shrink-0"
    >
      {/* Connected Sliding Layer Switcher */}
      <div
        role="tablist"
        aria-label="Diagnostic Views"
        className="relative grid grid-cols-2 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] shrink-0"
      >
        <div
          aria-hidden="true"
          className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(50%-2px)] rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] transition-transform duration-200 ease-out"
          style={{
            transform: layer === "layer1" ? "translateX(0%)" : "translateX(100%)",
          }}
        />
        <button
          id={tab1Id}
          type="button"
          role="tab"
          data-testid="tab-layer1-physics"
          aria-selected={layer === "layer1"}
          onClick={() => setLayer("layer1")}
          className={`relative z-10 px-2.5 py-1 rounded-md text-[13px] font-semibold cursor-pointer transition-colors duration-200 whitespace-nowrap ${
            layer === "layer1"
              ? "text-[var(--accent-telemetry)]"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          }`}
        >
          Physics Model
        </button>

        <button
          id={tab2Id}
          type="button"
          role="tab"
          data-testid="tab-layer2-ml"
          aria-selected={layer === "layer2"}
          onClick={() => setLayer("layer2")}
          className={`relative z-10 px-2.5 py-1 rounded-md text-[13px] font-semibold cursor-pointer flex items-center justify-center gap-1.5 transition-colors duration-200 whitespace-nowrap ${
            layer === "layer2"
              ? "text-[var(--accent-telemetry)]"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
          }`}
        >
          {isLayer2Locked && <Lock className="w-3.5 h-3.5 text-[var(--accent-fault)] shrink-0" />}
          <span>AI Diagnostics</span>
          {aiTabBadge && (
            <span
              className={`px-1.5 py-0.5 rounded text-[10.5px] font-sans font-semibold border leading-none whitespace-nowrap ${aiTabBadge.cls}`}
            >
              {aiTabBadge.label}
            </span>
          )}
        </button>
      </div>

      {/* Tight-fitting Evidence Feed (zero empty vertical stretch) */}
      <div className="flex flex-col gap-2">
        {layer === "layer1" ? (
          <div data-testid="panel-layer1-physics" className="flex flex-col gap-2">
            {/* Layer 1 Humanized Header (no duplicate Locate button — lives once in Hero Peak card) */}
            <div className="flex items-center justify-between gap-2 pb-1.5 border-b border-[var(--border-hairline)]">
              <span className="text-[13px] font-semibold text-[var(--text-primary)] flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-[var(--accent-telemetry)] shrink-0" />
                {l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY"
                  ? "Quality Gate Hold"
                  : "Diagnostic Evidence"}
              </span>
            </div>

            {l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY" ? (
              <div
                data-testid="layer1-rejected-banner"
                className="hatch-lock-surface rounded-lg border border-rose-500/40 p-3 text-[13px] flex flex-col gap-2"
              >
                <div className="flex items-center gap-1.5 font-semibold text-[var(--accent-fault)]">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  Physics Gates Withheld Fault Inference
                </div>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  Measurement validity was rejected by physical camera, anchor, or texture gates. Correct acquisition conditions before interpreting fault modes.
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 pt-1">
                    {valSummary.reasons.map((r) => (
                      <span
                        key={r}
                        className="px-2 py-0.5 rounded bg-[var(--accent-fault-dim)] border border-[var(--accent-fault)]/30 text-xs text-[var(--accent-fault)]"
                      >
                        {humanizeGateNotice(r)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <>
                {/* Top Humanized Physical Indicators */}
                {visibleIndicators.length > 0 && (
                  <div className="divide-y divide-[var(--border-hairline)]">
                    {visibleIndicators.map((ind) => (
                      <div key={ind.indicator_name} className="py-2.5 flex flex-col gap-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-sans text-[14px] font-medium text-[var(--text-primary)]">
                            {humanizeIndicatorName(ind.indicator_name)}
                          </span>
                          <span className="font-mono text-[14px] font-semibold tabular-nums text-[var(--text-primary)] shrink-0">
                            {ind.value != null
                              ? `${ind.value.toFixed(2)}${ind.uncertainty != null ? ` ±${ind.uncertainty.toFixed(2)}` : ""} ${ind.unit}`
                              : `N/A (${ind.unit})`}
                          </span>
                        </div>
                        <p className="text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed">
                          {cleanTechnicalProse(ind.interpretation)}
                        </p>
                      </div>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        ) : (
          <div data-testid="panel-layer2-ml" className="flex flex-col gap-2.5">
            {isLayer2Locked || !l2 ? (
              <div
                data-testid="layer2-ml-locked-banner"
                className="hatch-lock-surface rounded-lg border border-[var(--accent-fault)]/40 p-3 flex flex-col gap-2 text-[13.5px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-[var(--accent-fault)]">
                    <Lock className="w-4 h-4 shrink-0" />
                    <span data-testid="layer2-ml-title">Hard AI Interlock — Classifier Locked</span>
                  </div>
                  <InfoTip
                    align="right"
                    title="Hard AI Interlock"
                    body="PhaseSight locks AI fault pattern ranking whenever camera shake, roll, poor lighting, or anchor contamination violates physical metrology gates."
                  />
                </div>
                <p className="text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed">
                  Measurement quality gates withheld AI fault ranking so low-quality video never produces hallucinated faults.
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1.5">
                    {valSummary.reasons.map((r) => (
                      <span
                        key={r}
                        className="px-2 py-0.5 rounded bg-[var(--accent-fault-dim)] border border-[var(--accent-fault)]/30 text-xs text-[var(--accent-fault)]"
                      >
                        {humanizeGateNotice(r)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : isStructural ? (
              <div
                data-testid="layer2-ml-structural-bypass"
                className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 flex flex-col gap-2 text-[13.5px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[var(--accent-telemetry)]">
                    Structural Mode — Optical Physics Only
                  </span>
                  <span className="px-2 py-0.5 rounded text-xs border border-[var(--border-hairline)] text-[var(--text-muted)]">
                    Structural
                  </span>
                </div>
                <p className="text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed">
                  Structural vibration screening operates directly from optical modal physics. Rotating fault rankings require a configured machine RPM.
                </p>
                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155]">
                  <strong className="text-[var(--text-primary)]">Next step:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            ) : l2.status === "CANDIDATE_MECHANISMS" &&
              l2.model_evidence?.candidate_mechanisms?.length ? (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 flex flex-col gap-2.5 text-[13.5px]">
                <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-1.5">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[var(--text-primary)]">
                    Candidate Fault Ranking
                  </span>
                  {l2.model_evidence?.knn_distance != null && (
                    <span className="font-mono text-xs tabular-nums text-[var(--text-muted)]">
                      kNN d={l2.model_evidence.knn_distance.toFixed(2)}
                    </span>
                  )}
                </div>

                <div className="flex flex-col gap-2">
                  {l2.model_evidence.candidate_mechanisms.map((cand, i) => (
                    <div key={cand.mechanism} className="flex flex-col gap-1">
                      <div className="flex items-center justify-between text-[13.5px]">
                        <span className={i === 0 ? "font-semibold text-[var(--text-primary)]" : "text-[var(--text-secondary)]"}>
                          {i + 1}. {cand.label}
                        </span>
                        <span className="font-mono font-semibold tabular-nums">
                          {(cand.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 rounded-full bg-[var(--bg-surface-solid)] overflow-hidden">
                        <div
                          className="h-full rounded-full bg-[var(--accent-telemetry)]"
                          style={{ width: `${Math.min(100, cand.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[13px] text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">Verify:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            ) : l2.status === "BASELINE_REQUIRED" ||
              (l2.status === "OUTSIDE_ENVELOPE" &&
                (!l2.baseline_status ||
                  /no reference healthy baseline/i.test(
                    l2.model_evidence?.abstention_reason || "",
                  ))) ? (
              <div
                data-testid="layer2-ml-baseline-required"
                className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5 flex flex-col gap-2.5 text-[13.5px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[14px] text-[var(--text-primary)]">
                    Baseline Required for AI Fault Ranking
                  </span>
                  <InfoTip
                    align="right"
                    title="Baseline-Relative Screening"
                    body="Compares spectral shifts against a pinned healthy run from this exact camera mount so machine-to-machine geometry differences never trigger false alarms."
                  />
                </div>
                <p className="text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed">
                  AI fault ranking compares harmonic shifts against a healthy reference to prevent false positives across different machines.
                </p>
                {onSaveBaseline && (
                  <button
                    type="button"
                    data-testid="btn-ai-save-baseline"
                    onClick={onSaveBaseline}
                    disabled={!canSaveBaseline}
                    className="self-start inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--accent-telemetry)]/45 bg-[var(--accent-telemetry-dim)] hover:opacity-90 text-[13px] font-semibold text-[var(--accent-telemetry)] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition-opacity"
                  >
                    <BookmarkCheck className="w-4 h-4 shrink-0" />
                    <span>Save This Run as Healthy Baseline</span>
                  </button>
                )}
                <div>
                  <button
                    type="button"
                    onClick={() => setWhyBaselineOpen((o) => !o)}
                    className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[#A8B5C7] [html[data-theme=light]_&]:text-[#475569] hover:text-[var(--text-primary)] cursor-pointer transition-colors"
                  >
                    <span>Why baseline-relative?</span>
                    <ChevronDown
                      className={`w-3.5 h-3.5 transition-transform ${whyBaselineOpen ? "rotate-180" : ""}`}
                    />
                  </button>
                  {whyBaselineOpen && (
                    <p className="mt-1.5 text-[13px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed border-t border-[var(--border-hairline)] pt-1.5">
                      Evaluating delta orders relative to a pinned healthy clip generalizes cleanly across shafts, camera angles, and lighting setups without overfitting to absolute amplitude.
                    </p>
                  )}
                </div>
              </div>
            ) : (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5 flex flex-col gap-2 text-[14px]">
                <div className="flex items-center justify-between gap-2">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[14px] text-[var(--text-primary)]">
                    Pattern Confidence Below Ranking Threshold
                  </span>
                </div>
                <p className="text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] leading-relaxed">
                  {l2.status === "MECHANISM_UNCERTAIN"
                    ? "Harmonic shifts sit between multiple fault patterns without a decisive leader. Check physical order bars above or inspect under steady speed."
                    : cleanTechnicalProse(l2.model_evidence?.abstention_reason) ||
                      "Order signature lies outside the calibrated fault ranking envelope."}
                </p>
                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[14px] text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155]">
                  <strong className="text-[var(--text-primary)]">Verify:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Collapsible Methodology & Calibration Status Footer Accordion */}
      <div className="border-t border-[var(--border-hairline)] pt-2 shrink-0">
        <button
          type="button"
          data-testid="btn-metrology-details-toggle"
          aria-expanded={detailsOpen}
          onClick={() => setDetailsOpen((o) => !o)}
          className="w-full flex items-center justify-between gap-2 text-[13.5px] font-sans font-medium text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155] hover:text-[var(--text-primary)] cursor-pointer py-1"
        >
          <span className="inline-flex items-center gap-1.5">
            <Info className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
            <span>Methodology &amp; Calibration Status</span>
            <span className="font-mono text-[12px] tabular-nums text-[var(--text-muted)]">
              ({detailNoticeCount})
            </span>
          </span>
          <ChevronDown
            className={`w-4 h-4 transition-transform ${detailsOpen ? "rotate-180" : ""}`}
          />
        </button>
        {detailsOpen && (
          <div
            data-testid="metrology-details-panel"
            className="mt-1.5 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] p-3 text-[13px] leading-relaxed text-[#CBD5E1] [html[data-theme=light]_&]:text-[#475569] space-y-1.5 max-h-36 overflow-y-auto"
          >
            {secondaryIndicators.map((ind) => (
              <div key={ind.indicator_name} className="flex items-center justify-between gap-2">
                <span>• {humanizeIndicatorName(ind.indicator_name)}</span>
                <span className="font-mono tabular-nums text-[var(--text-primary)]">
                  {ind.value != null ? `${ind.value.toFixed(2)} ${ind.unit}` : "--"}
                </span>
              </div>
            ))}
            {detailItems.map((c, idx) => (
              <div key={idx}>• {c}</div>
            ))}
            {filteredNoticeReasons.length > 0 && (
              <div>• Notices: {filteredNoticeReasons.map(humanizeGateNotice).join("; ")}</div>
            )}
          </div>
        )}
      </div>

      {/* Single Concise Screening Scope Footer */}
      <div
        data-testid="diagnostic-scope-footer"
        className="pt-1.5 border-t border-[var(--border-hairline)] text-[12px] text-[var(--text-secondary)] shrink-0"
      >
        Optical vibration screening only — confirm candidate findings physically
      </div>
    </div>
  );
};

interface RepairVerificationCardProps {
  comparison: RepairComparisonSummary;
  onClearReference?: () => void;
  compact?: boolean;
}

export const RepairVerificationCard: React.FC<RepairVerificationCardProps> = ({
  comparison,
  onClearReference,
  compact = false,
}) => {
  const badgeCls =
    comparison.outcome === "REPAIR_VERIFIED"
      ? "border-emerald-500/40 bg-emerald-500/10 text-[var(--accent-valid)]"
      : comparison.outcome === "DEGRADATION_DETECTED"
        ? "border-rose-500/40 bg-rose-500/10 text-[var(--accent-fault)]"
        : "border-amber-500/40 bg-amber-500/10 text-[var(--accent-degraded)]";

  const ampChangeText =
    comparison.pctChange != null
      ? `${comparison.pctChange > 0 ? "+" : ""}${comparison.pctChange.toFixed(1)}%`
      : "--";
  const ampDetailText =
    comparison.refAmp != null && comparison.curAmp != null
      ? `${comparison.refAmp.toFixed(3)} → ${comparison.curAmp.toFixed(3)} ${comparison.unit}`
      : comparison.unit;
  const macText =
    comparison.macScore != null ? comparison.macScore.toFixed(3) : "--";
  const u95Text =
    comparison.u95Overlap == null
      ? "U95 unpaired"
      : comparison.u95Overlap
        ? `U95 Overlap${comparison.enStat != null ? ` (En=${comparison.enStat.toFixed(2)})` : ""}`
        : `Distinct > U95${comparison.enStat != null ? ` (En=${comparison.enStat.toFixed(2)})` : ""}`;
  const d1xText =
    comparison.delta1xDb != null
      ? `${comparison.delta1xDb > 0 ? "+" : ""}${comparison.delta1xDb.toFixed(1)} dB`
      : "--";
  const d2xText =
    comparison.delta2xDb != null
      ? `${comparison.delta2xDb > 0 ? "+" : ""}${comparison.delta2xDb.toFixed(1)} dB`
      : "--";

  return (
    <div
      data-testid="repair-verification-card"
      className={`surface-card rounded-lg ${compact ? "p-3" : "p-3.5"} flex flex-col gap-2.5 shrink-0 border border-[var(--border-strong)]`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[12px] font-sans font-semibold text-[var(--text-primary)]">
            Before / After Repair Verification
          </div>
          <div className="text-[12px] font-mono text-[var(--text-secondary)] break-words">
            {comparison.refLabel} → {comparison.curLabel}
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            data-testid="repair-outcome-tag"
            className={`px-2 py-0.5 rounded-full font-sans text-[11px] font-semibold border whitespace-nowrap ${badgeCls}`}
          >
            {humanizeRepairOutcome(comparison.outcome)}
          </span>
          {onClearReference && (
            <button
              type="button"
              data-testid="btn-clear-repair-ref"
              onClick={onClearReference}
              className="px-2 py-0.5 rounded border border-[var(--border-hairline)] text-[11px] font-sans text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] divide-y divide-[var(--border-hairline)] text-[12.5px]">
        <div className="px-3 py-2 flex items-baseline justify-between gap-3">
          <span className="font-sans text-[var(--text-secondary)] shrink-0">
            Amplitude Change
          </span>
          <span className="font-mono tabular-nums text-[var(--text-primary)] text-right">
            <strong className="font-semibold">{ampChangeText}</strong>{" "}
            <span className="text-[var(--text-secondary)]">({ampDetailText})</span>
          </span>
        </div>

        <div className="px-3 py-2 flex items-baseline justify-between gap-3">
          <span className="font-sans text-[var(--text-secondary)] shrink-0">
            Mode Shape Match (MAC)
          </span>
          <span className="font-mono tabular-nums text-[var(--text-primary)] text-right">
            <strong className="font-semibold">{macText}</strong>{" "}
            <span className="text-[var(--text-secondary)]">· {u95Text}</span>
          </span>
        </div>

        <div className="px-3 py-2 flex items-baseline justify-between gap-3">
          <span className="font-sans text-[var(--text-secondary)] shrink-0">
            Harmonic Shift
          </span>
          <span className="font-mono tabular-nums text-[var(--text-primary)] text-right">
            1X {d1xText} · 2X {d2xText}
          </span>
        </div>
      </div>

      <div className="text-[12.5px] text-[var(--text-secondary)] leading-relaxed">
        {cleanTechnicalProse(comparison.outcomeReason)}
      </div>
    </div>
  );
};

interface OperatorSummaryPanelProps {
  activeRun: StoredMeshRunV2 | null;
  validity: MeasurementValidityV2 | null;
  diagnosticsV2: TwoLayerDiagnosticResultV2 | null;
  activeOds: OdsResultV2 | null;
  hotspotSensorId: string;
  ampStr: string;
  u95Str: string;
  unit: string;
  freqStr: string;
  freqNum?: number | null;
  isCalibrated?: boolean;
  sensors: VirtualSensorSpecV2[];
  spotlightSensorId: string | null;
  onSpotlightSensor: (sid: string | null) => void;
  meshRuns: StoredMeshRunV2[];
  referenceRun: StoredMeshRunV2 | null;
  onSelectReferenceRun?: (run: StoredMeshRunV2 | null) => void;
  repairComparison: RepairComparisonSummary | null;
}

const COMPROMISED_GATES = new Set<string>([
  "CONTAMINATED_ANCHOR",
  "EXCESSIVE_CAMERA_SHAKE",
  "EXCESSIVE_CAMERA_ROLL",
  "PARALLAX_EXCEEDS_SNR",
  "DEGRADED_PARALLAX_UNVERIFIED",
  "NO_VALID_SENSORS",
  "INSUFFICIENT_BANDWIDTH",
]);

export const OperatorSummaryPanel: React.FC<OperatorSummaryPanelProps> = ({
  activeRun,
  validity,
  diagnosticsV2,
  activeOds,
  hotspotSensorId,
  ampStr,
  unit,
  freqStr,
  freqNum = null,
  isCalibrated = false,
  sensors,
  spotlightSensorId,
  onSpotlightSensor,
  meshRuns,
  referenceRun,
  onSelectReferenceRun,
  repairComparison,
}) => {
  const valState = validity?.validity_state ?? "STANDBY";
  const rawReasons = validity?.reasons || [];
  const reasons = isCalibrated
    ? rawReasons.filter((r) => r !== "PIXEL_ONLY" && r !== "PIXEL_ONLY_UNCALIBRATED")
    : rawReasons;
  const compromisedGate = reasons.find((r) => COMPROMISED_GATES.has(r));
  const l1Hyps = diagnosticsV2?.layer1_physics?.hypotheses || [];
  const l1Inds = diagnosticsV2?.layer1_physics?.indicators || [];
  const l2 = diagnosticsV2?.layer2_ml;
  const hasBaselineContext =
    Boolean(activeRun?.spatial_baseline_id) ||
    Boolean(referenceRun) ||
    l2?.baseline_status === "WITHIN_BASELINE";

  // Strictly gated plain-English status headline & badge (never dumps raw enum tokens in headline)
  let headline = "Ready to inspect — click Run Analysis to track vibration";
  let statusBadge = "Standby";
  let headlineTone: "valid" | "degraded" | "rejected" | "neutral" = "neutral";
  let subDetail = "Preview paused at 0.00 s with staged virtual sensors. Run Analysis to inspect.";

  if (activeRun) {
    if (valState === "REJECTED") {
      headline = "Re-Shoot Video — Quality Check Failed";
      statusBadge = "Re-Shoot";
      headlineTone = "rejected";
      const primaryRejectionReason =
        reasons.find(
          (r) =>
            COMPROMISED_GATES.has(r) ||
            (r !== "PIXEL_ONLY_UNCALIBRATED" &&
              r !== "PIXEL_ONLY" &&
              r !== "MODEL_ESTIMATED_UNVALIDATED"),
        ) ?? reasons[0];
      subDetail = primaryRejectionReason
        ? `${humanizeGateNotice(primaryRejectionReason)}. Stabilize camera or improve lighting, then run again.`
        : "Video quality check failed. Re-shoot with clearer contrast or a stable camera mount.";
    } else if (compromisedGate) {
      headline = "Re-Shoot Video — Camera or Anchor Unstable";
      statusBadge = "Unstable";
      headlineTone = "degraded";
      subDetail = `${humanizeGateNotice(compromisedGate)}. Move reference anchors onto stationary background structure.`;
    } else if (
      repairComparison?.outcome === "DEGRADATION_DETECTED" ||
      l1Hyps.length > 0 ||
      l2?.status === "CANDIDATE_MECHANISMS"
    ) {
      headline = "Inspect Machine — Vibration Change Detected";
      statusBadge = "Inspect";
      headlineTone = "degraded";
      subDetail =
        l1Hyps[0]?.label ||
        (repairComparison?.pctChange != null
          ? `Peak vibration changed ${repairComparison.pctChange > 0 ? "+" : ""}${repairComparison.pctChange.toFixed(1)}% vs baseline.`
          : "Elevated vibration pattern detected above baseline.");
    } else if (hasBaselineContext && validity != null) {
      headline = "Machine Healthy — Within Baseline";
      statusBadge = "Healthy";
      headlineTone = "valid";
      subDetail =
        repairComparison?.outcome === "REPAIR_VERIFIED"
          ? "Post-repair vibration reduction confirmed below normal operating limits."
          : "Vibration level and deflection shape match healthy baseline.";
    } else {
      headline = "Screening Complete — Pin Baseline to Confirm Health";
      statusBadge = "Screened";
      headlineTone = "neutral";
      subDetail = `Peak vibration measured at ${ampStr} ${unit}. Pin a healthy reference run to track future wear.`;
    }
  }

  const isStructural =
    (diagnosticsV2?.machine_type ?? diagnosticsV2?.layer1_physics?.machine_type) === "STRUCTURAL";
  const structModes = diagnosticsV2?.layer1_physics?.structural_modes || [];
  const p1x = l1Inds.find((i) => i.indicator_name === "order_1x_prominence_db")?.value;
  const p2x = l1Inds.find((i) => i.indicator_name === "order_2x_prominence_db")?.value;
  const freqHzNum = freqNum ?? activeOds?.frequency_hz ?? null;
  const cpmText = !isStructural && freqHzNum ? ` (${Math.round(freqHzNum * 60).toLocaleString("en-US")} CPM)` : "";
  const domOrderText = isStructural
    ? structModes.length > 0
      ? `Resonances at ${structModes
          .slice(0, 2)
          .map((m) => `${m.freq_hz.toFixed(1)} Hz`)
          .join(", ")}`
      : freqHzNum != null
        ? `Primary mode at ${freqHzNum.toFixed(1)} Hz`
        : "Structural modes measured"
    : p1x != null && p2x != null
      ? p2x > p1x + 3
        ? `2X harmonic prominent (${p2x.toFixed(1)} dB)`
        : `1X running speed dominant (${p1x.toFixed(1)} dB)`
      : freqHzNum != null
        ? `Dominant peak at ${freqHzNum.toFixed(1)} Hz`
        : "Dominant shaft motion tracked";

  const hotspotCode = shortSensorCode(hotspotSensorId);
  const hotspotSpec = sensors.find((s) => s.sensor_id === hotspotSensorId);
  const cleanHotspotLabel = hotspotSpec?.label
    ? hotspotSpec.label.replace(/^Auto\s+/i, "").replace(/\s*\(\d+px\)\s*/i, "").trim()
    : "";
  const isRedundantAutoLabel =
    !cleanHotspotLabel ||
    /^Target\s*\d+$/i.test(cleanHotspotLabel) ||
    cleanHotspotLabel.toLowerCase() === hotspotCode.toLowerCase();
  const hotspotDisplay =
    !isRedundantAutoLabel ? `Sensor ${hotspotCode} (${cleanHotspotLabel})` : `Sensor ${hotspotCode}`;

  const recommendedCheck =
    valState === "REJECTED"
      ? "Improve surface lighting or stabilize the camera tripod, then recapture video."
      : l1Hyps[0]?.required_verification ||
        (l2?.status === "CANDIDATE_MECHANISMS" ? l2.recommended_inspection : null) ||
        (isStructural
          ? `Check fastener tightness and panel support stiffness near Sensor ${hotspotCode}.`
          : `Record a healthy baseline or check shaft balance/runout if vibration near Sensor ${hotspotCode} feels elevated.`);

  const titleToneCls =
    headlineTone === "rejected"
      ? "text-[var(--accent-fault)]"
      : headlineTone === "degraded"
        ? "text-[var(--accent-degraded)]"
        : headlineTone === "valid"
          ? "text-[var(--accent-valid)]"
          : "text-[var(--text-primary)]";

  const otherRuns = meshRuns.filter((r) => !activeRun || r.run_id !== activeRun.run_id);

  return (
    <div
      data-testid="operator-summary-panel"
      className="flex-1 min-h-0 overflow-y-auto pr-1 flex flex-col gap-2.5"
    >
      {/* Pre-Repair Reference Quick Selector */}
      <div className="surface-card rounded-lg px-3 py-2 flex items-center justify-between gap-2 text-xs">
        <span className="font-mono text-xs uppercase text-[var(--text-muted)] shrink-0">
          Pre-Repair Ref
        </span>
        <select
          data-testid="select-pre-repair-ref"
          value={referenceRun?.run_id || ""}
          onChange={(e) => {
            if (!onSelectReferenceRun) return;
            const found = meshRuns.find((r) => r.run_id === e.target.value) || null;
            onSelectReferenceRun(found);
          }}
          className="flex-1 min-w-0 font-mono text-xs px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
        >
          <option value="">None (current run only)</option>
          {otherRuns.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_id} ({r.validity?.validity_state || "DEGRADED"})
            </option>
          ))}
        </select>
      </div>

      {/* Machine Status Banner */}
      <div
        data-testid="operator-status-card"
        className={`rounded-lg border p-3.5 flex flex-col gap-1.5 ${
          headlineTone === "rejected"
            ? "border-[var(--accent-fault)]/35 border-l-[3px] border-l-[var(--accent-fault)] bg-[var(--accent-fault-dim)]"
            : headlineTone === "degraded"
              ? "border-[var(--advisory-border)] border-l-[3px] border-l-[var(--advisory-border)] bg-[var(--advisory-bg)]"
              : activeRun
                ? "border-[var(--accent-valid)]/30 border-l-[3px] border-l-[var(--accent-valid)] bg-[var(--accent-valid-dim)]"
                : "surface-card border-[var(--border-hairline)] border-l-[3px] border-l-[var(--border-strong)]"
        }`}
      >
        <div className="flex items-center justify-between gap-2 text-xs font-sans text-[var(--text-secondary)]">
          <span
            className={`flex items-center gap-2 font-medium ${
              headlineTone === "degraded" ? "text-[var(--advisory-text)]" : "text-[var(--text-primary)]"
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                headlineTone === "rejected"
                  ? "bg-[var(--accent-fault)]"
                  : headlineTone === "degraded"
                    ? "bg-[var(--advisory-border)]"
                    : activeRun
                      ? "bg-[var(--accent-valid)]"
                      : "bg-slate-400"
              }`}
            />
            Machine Status
          </span>
          <span
            className={`px-2.5 py-0.5 rounded-full border text-[12px] font-semibold ${
              headlineTone === "rejected"
                ? "border-[var(--accent-fault)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-fault)]"
                : headlineTone === "degraded"
                  ? "border-[var(--advisory-border)]/50 bg-[var(--advisory-badge-bg)] text-[var(--advisory-badge-text)]"
                  : activeRun
                    ? "border-[var(--accent-valid)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-valid)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)]"
            }`}
          >
            {statusBadge}
          </span>
        </div>
        <div
          data-testid="operator-status-headline"
          className={`text-[15px] font-semibold leading-snug ${
            headlineTone === "degraded"
              ? "text-[var(--advisory-text)]"
              : activeRun && headlineTone === "neutral"
                ? "text-[var(--accent-valid)]"
                : titleToneCls
          }`}
        >
          {headline}
        </div>
        <p
          className={`text-[14px] leading-relaxed ${
            headlineTone === "degraded" ? "text-[var(--advisory-text)]/95" : "text-[#CBD5E1] [html[data-theme=light]_&]:text-[#334155]"
          }`}
        >
          {cleanTechnicalProse(subDetail)}
        </p>
      </div>

      {/* 3-Row Hairline Field Inspection Checklist */}
      {activeRun && (
        <div
          data-testid="operator-maintenance-steps"
          className="surface-card rounded-lg divide-y divide-[var(--border-hairline)] text-[14px]"
        >
          <div className="px-3.5 py-2.5 flex items-baseline justify-between gap-3">
            <span className="text-[14px] font-medium text-[#CBD5E1] [html[data-theme=light]_&]:text-[#475569] shrink-0">
              Measured Vibration
            </span>
            <span className="text-[13.5px] font-mono tabular-nums text-[var(--text-primary)] text-right">
              {ampStr} {unit} at {freqStr}
              {cpmText}
              {repairComparison?.pctChange != null
                ? ` (${repairComparison.pctChange > 0 ? "+" : ""}${repairComparison.pctChange.toFixed(1)}%)`
                : ""}
            </span>
          </div>

          <div className="px-3.5 py-2.5 flex items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[14px] font-medium text-[#CBD5E1] [html[data-theme=light]_&]:text-[#475569]">
                Strongest Motion Point
              </span>
              <span className="text-[14px] text-[var(--text-primary)] truncate">
                {hotspotDisplay} · {domOrderText}
              </span>
            </div>
            {hotspotSensorId !== "--" && (
              <button
                type="button"
                data-testid="btn-operator-spotlight"
                onClick={() =>
                  onSpotlightSensor(spotlightSensorId === hotspotSensorId ? null : hotspotSensorId)
                }
                className={`px-2.5 py-1 rounded-md border text-[12px] font-sans font-medium flex items-center gap-1.5 shrink-0 cursor-pointer transition-colors ${
                  spotlightSensorId === hotspotSensorId
                    ? "border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                    : "border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Crosshair className="w-3.5 h-3.5 text-[var(--accent-telemetry)]" />
                Locate {hotspotCode}
              </button>
            )}
          </div>

          <div className="px-3.5 py-2.5 flex flex-col gap-1">
            <span className="text-[14px] font-medium text-[#CBD5E1] [html[data-theme=light]_&]:text-[#475569]">
              Recommended Next Step
            </span>
            <p className="text-[14px] text-[var(--text-primary)] leading-relaxed">
              {cleanTechnicalProse(recommendedCheck)}
            </p>
          </div>
        </div>
      )}

      {/* Before-vs-After Repair Verification Card */}
      {repairComparison && (
        <RepairVerificationCard
          comparison={repairComparison}
          onClearReference={
            referenceRun && onSelectReferenceRun ? () => onSelectReferenceRun(null) : undefined
          }
        />
      )}
    </div>
  );
};
