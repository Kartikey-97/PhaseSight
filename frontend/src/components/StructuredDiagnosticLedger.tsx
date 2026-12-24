"use client";

import React, { useId, useState } from "react";
import type {
  MeasurementValidityV2,
  MeshSensorSummaryEntryV2,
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
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Crosshair,
  Info,
  Loader2,
  Lock,
  Play,
  Ruler,
  ShieldAlert,
  SlidersHorizontal,
  Wrench,
} from "lucide-react";
import { InfoTip } from "./InfoTip";
import {
  cleanTechnicalProse,
  humanizeAssetSlug,
  humanizeGateNotice,
  humanizeIndicatorName,
  humanizeRepairOutcome,
  humanizeSensorName,
  humanizeValidityState,
  shortSensorCode,
} from "@/lib/labels";

interface EngineerVerdictCardProps {
  diagnosticsV2: TwoLayerDiagnosticResultV2;
  validityV2?: MeasurementValidityV2 | null;
  ampStr: string;
  unit: string;
  freqStr: string;
  freqNum?: number | null;
  nominalRpm?: number | null;
  hotspotSensorId: string;
  embedded?: boolean;
  flush?: boolean;
}

/** Verdict-first top summary card in Engineer mode (above or fused with the hero peak readout). */
export const EngineerVerdictCard: React.FC<EngineerVerdictCardProps> = ({
  diagnosticsV2,
  validityV2,
  ampStr,
  unit,
  freqStr,
  freqNum = null,
  nominalRpm = null,
  hotspotSensorId,
  embedded = false,
  flush = false,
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
  const hasBaselineContext =
    l2?.status === "WITHIN_BASELINE" ||
    l2?.baseline_status === "WITHIN_BASELINE" ||
    l2?.baseline_status === "normal";

  const p1xInd = l1.indicators.find((i) => i.indicator_name === "order_1x_prominence_db")?.value;
  const p2xInd = l1.indicators.find((i) => i.indicator_name === "order_2x_prominence_db")?.value;
  const f1Nom = nominalRpm && nominalRpm > 0 ? nominalRpm / 60 : null;
  const peakAt2x = Boolean(
    !isStructural && f1Nom && freqNum && Math.abs(freqNum / f1Nom - 2.0) <= 0.2,
  );
  const mixed1x2x = Boolean(
    !isStructural &&
      p1xInd != null &&
      p2xInd != null &&
      p1xInd >= 10 &&
      p2xInd >= 10 &&
      Math.abs(p2xInd - p1xInd) <= 3.0,
  );
  const topAiCand =
    l2?.status === "CANDIDATE_MECHANISMS" && l2.model_evidence?.candidate_mechanisms?.[0]
      ? l2.model_evidence.candidate_mechanisms[0]
      : null;

  let title = isStructural
    ? hasBaselineContext
      ? "Healthy Structural Response"
      : "Structural Modal Screening Complete"
    : hasBaselineContext
      ? "Machine Healthy — Within Baseline"
      : mixed1x2x || peakAt2x
        ? "Likely Unbalance or Misalignment"
        : "Synchronous 1X Vibration Signature";
  let badge = isStructural && !hasBaselineContext ? "Screened" : "Healthy";
  let tone: "valid" | "degraded" | "rejected" = "valid";
  let takeaway = isStructural
    ? `Peak plate deflection ${ampStr} ${unit} at ${freqStr} (${humanizeSensorName(hotspotSensorId)}).`
    : hasBaselineContext
      ? `Vibration level (${ampStr} ${unit} at ${freqStr}) and deflection shape match your saved healthy baseline.`
      : mixed1x2x || peakAt2x
        ? `Matched 1X (${f1Nom ? f1Nom.toFixed(1) : "--"} Hz) and 2X (${f1Nom ? (2 * f1Nom).toFixed(1) : "--"} Hz) energy — link a healthy baseline or verify alignment and balance.`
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
    if (l1.hypotheses.length > 0) {
      const h0 = l1.hypotheses[0];
      if ((mixed1x2x || peakAt2x) && h0.hypothesis_id === "mass_unbalance") {
        title = "Likely Unbalance or Misalignment";
        badge = "Advisory";
        tone = "degraded";
        takeaway = `Both once-per-turn (1X) and twice-per-turn (2X) shaft motion are elevated around ${freqStr} — verify rotor balance and shaft alignment.`;
      } else if (h0.hypothesis_id === "mass_unbalance") {
        title = "Likely Unbalance or Shaft Runout";
        badge = "Advisory";
        tone = "degraded";
        takeaway = `The shaft oscillates strongly once per turn (${freqStr}) — classic rotor mass unbalance or mechanical runout.`;
      } else if (h0.hypothesis_id === "shaft_misalignment" || h0.hypothesis_id === "misalignment") {
        title = "Likely Shaft Misalignment";
        badge = "Advisory";
        tone = "degraded";
        takeaway = `Strong twice-per-turn (2X) vibration around ${freqStr} points to coupling or bearing misalignment.`;
      } else if (h0.hypothesis_id === "structural_looseness" || h0.hypothesis_id === "looseness") {
        title = "Possible Mechanical Looseness";
        badge = "Advisory";
        tone = "degraded";
        takeaway = `Deflection shape or harmonic pattern around ${freqStr} suggests a loose mount, bearing fit, or structural shift.`;
      } else if (h0.hypothesis_id === "mixed_1x_2x_screening") {
        title = "Likely Unbalance or Misalignment";
        badge = "Advisory";
        tone = "degraded";
        takeaway = `Both once-per-turn (1X) and twice-per-turn (2X) motion are elevated around ${freqStr} — check rotor balance and alignment.`;
      } else {
        title = h0.label;
        badge = "Advisory";
        tone = "degraded";
        takeaway =
          cleanTechnicalProse(
            h0.supporting_evidence[0] || h0.required_verification,
          ) || `Elevated vibration response observed at ${freqStr}.`;
      }
    } else if (!isStructural && (mixed1x2x || peakAt2x)) {
      badge = "Advisory";
      tone = "degraded";
    }
    if (compromisedGate) {
      badge = "Advisory";
      tone = "degraded";
    }
  }

  const aiDiffersNote =
    topAiCand &&
    valState !== "REJECTED" &&
    l1.hypotheses[0] &&
    !l1.hypotheses[0].hypothesis_id.includes(topAiCand.mechanism) &&
    topAiCand.mechanism !== "healthy"
      ? `Physics notes ${l1.hypotheses[0].label.toLowerCase()}; AI pattern prior leans ${topAiCand.label} (${(topAiCand.probability * 100).toFixed(0)}%).`
      : null;

  const accentBarCls =
    tone === "rejected"
      ? "bg-[var(--accent-fault)]"
      : tone === "degraded"
        ? "bg-[var(--advisory-border)]"
        : "bg-[var(--accent-valid)]";

  const cardSurfaceStyle =
    embedded || flush
      ? tone === "rejected"
        ? "border-b border-b-[var(--border-hairline)] bg-[var(--bg-subtle)]"
        : tone === "degraded"
          ? "border-b border-b-[var(--border-hairline)] bg-[var(--advisory-bg)]"
          : "border-b border-b-[var(--border-hairline)] bg-[var(--accent-valid-dim)]"
      : tone === "rejected"
        ? "rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
        : tone === "degraded"
          ? "rounded-lg border border-[var(--advisory-border)] bg-[var(--advisory-bg)]"
          : "rounded-lg border border-[var(--accent-valid)]/30 bg-[var(--accent-valid-dim)]";

  const pillCls =
    tone === "rejected"
      ? "border-[var(--accent-fault)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-fault)]"
      : tone === "degraded"
        ? "border-[var(--advisory-border)]/50 bg-[var(--advisory-badge-bg)] text-[var(--advisory-badge-text)]"
        : "border-[var(--accent-valid)]/40 bg-[var(--bg-surface-solid)] text-[var(--accent-valid)]";

  const primaryHyp = l1.hypotheses[0] ?? null;

  const statusDotCls =
    tone === "rejected"
      ? "bg-[var(--accent-fault)]"
      : tone === "degraded"
        ? "bg-[var(--accent-degraded)]"
        : "bg-[var(--accent-valid)]";

  return (
    <div
      data-testid="engineer-verdict-card"
      className={`relative overflow-hidden ${cardSurfaceStyle} ${flush ? "px-4 py-2.5" : "px-4 py-2.5"} flex flex-col gap-1 shrink-0`}
    >
      {(!flush || tone === "rejected") && (
        <span aria-hidden="true" className={`absolute inset-y-0 left-0 w-[3px] ${accentBarCls}`} />
      )}
      <div className="flex items-center justify-between gap-2">
        <span
          className={`inline-flex items-center gap-2 text-[15px] font-semibold tracking-[-0.015em] leading-snug ${
            tone === "degraded" ? "text-[var(--advisory-text)]" : "text-[var(--text-primary)]"
          }`}
        >
          {flush && tone !== "rejected" && (
            <span aria-hidden="true" className={`w-2 h-2 rounded-full shrink-0 ${statusDotCls}`} />
          )}
          <span>{title}</span>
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
              {aiDiffersNote && (
                <div className="text-[var(--accent-telemetry)] font-medium">
                  Cross-layer note: <span className="text-[var(--text-primary)] font-normal">{aiDiffersNote}</span>
                </div>
              )}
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
  baselineLabel?: string | null;
  onSaveBaseline?: () => void | Promise<unknown>;
  canSaveBaseline?: boolean;
  onRerunWithBaseline?: () => void;
  isRerunning?: boolean;
  onLoadBaselinedDemo?: () => void;
  onOpenCalibrate?: () => void;
  onOpenSettings?: () => void;
  preferredLayer?: "layer1" | "layer2";
  preferredLayerSeq?: number;
}

export const StructuredDiagnosticLedger: React.FC<StructuredDiagnosticLedgerProps> = ({
  diagnosticsV2,
  validityV2,
  isCalibrated = false,
  calibrationLabel = null,
  baselineLabel = null,
  onSaveBaseline,
  canSaveBaseline = false,
  onRerunWithBaseline,
  isRerunning = false,
  onLoadBaselinedDemo,
  onOpenCalibrate,
  onOpenSettings,
  preferredLayer = "layer1",
  preferredLayerSeq = 0,
}) => {
  const [layerOverride, setLayerOverride] = useState<{
    seq: number;
    val: "layer1" | "layer2";
  } | null>(null);
  const layer =
    layerOverride?.seq === preferredLayerSeq ? layerOverride.val : preferredLayer;
  const setLayer = (val: "layer1" | "layer2") =>
    setLayerOverride({ seq: preferredLayerSeq, val });
  const [detailsOpen, setDetailsOpen] = useState<boolean>(false);
  const [whyBaselineOpen, setWhyBaselineOpen] = useState<boolean>(false);
  const [savingBaseline, setSavingBaseline] = useState<boolean>(false);
  const handleSaveBaselineClick = async () => {
    if (!onSaveBaseline || savingBaseline) return;
    setSavingBaseline(true);
    try {
      await onSaveBaseline();
    } finally {
      setSavingBaseline(false);
    }
  };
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
  const blockingInterlockReasons = noticeReasons.filter(
    (r) =>
      r !== "PIXEL_ONLY_UNCALIBRATED" &&
      r !== "PIXEL_ONLY" &&
      r !== "CALIBRATION_UNVERIFIED",
  );
  const interlockReasons =
    blockingInterlockReasons.length > 0 ? blockingInterlockReasons : noticeReasons;
  const hasPixelOnlyInterlockNote =
    !effectiveCalibrated &&
    blockingInterlockReasons.length > 0 &&
    noticeReasons.some((r) => r === "PIXEL_ONLY_UNCALIBRATED" || r === "PIXEL_ONLY");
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
    : l2?.status === "CANDIDATE_MECHANISMS" || l2?.baseline_status === "WITHIN_BASELINE"
      ? { label: "Active", cls: "bg-[var(--accent-valid-dim)] text-[var(--accent-valid)] border-[var(--accent-valid)]/30" }
      : null;

  return (
    <div
      data-testid="two-layer-diagnostics"
      className="flex flex-col gap-2 shrink-0"
    >
      {/* Crisp Tactile Segmented Layer Switcher */}
      <div
        role="tablist"
        aria-label="Diagnostic Views"
        className="grid grid-cols-2 p-0.5 rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] shrink-0 gap-0.5"
      >
        <button
          id={tab1Id}
          type="button"
          role="tab"
          data-testid="tab-layer1-physics"
          aria-selected={layer === "layer1"}
          onClick={() => setLayer("layer1")}
          className={`py-1.5 px-2.5 rounded-md text-[12px] cursor-pointer transition-all duration-150 whitespace-nowrap ${
            layer === "layer1"
              ? "bg-[var(--bg-surface-solid)] text-[var(--text-primary)] font-semibold shadow-xs"
              : "text-[var(--text-muted)] hover:text-[var(--text-primary)] font-medium"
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
          className={`py-1.5 px-2.5 rounded-md text-[12px] cursor-pointer flex items-center justify-center gap-1.5 transition-all duration-150 whitespace-nowrap ${
            layer === "layer2"
              ? "bg-[var(--bg-surface-solid)] text-[var(--text-primary)] font-semibold shadow-xs"
              : "text-[var(--text-muted)] hover:text-[var(--text-primary)] font-medium"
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
                className="relative overflow-hidden hatch-lock-surface rounded-lg border border-[var(--border-hairline)] pl-4 pr-3.5 py-3.5 text-[13.5px] flex flex-col gap-2.5"
              >
                <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-[var(--accent-fault)]" />
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-[var(--text-primary)]">
                    <ShieldAlert className="w-4 h-4 text-[var(--accent-fault)] shrink-0" />
                    <span>Physics Gates Withheld Fault Inference</span>
                  </div>
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border border-[var(--accent-fault)]/35 bg-[var(--accent-fault-dim)] text-[var(--accent-fault)] shrink-0">
                    Gate Locked
                  </span>
                </div>
                <p className="text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
                  Measurement validity was rejected by physical camera, anchor, or texture gates. Correct acquisition conditions before interpreting fault modes.
                </p>
                {interlockReasons.length > 0 && (
                  <ul className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]/80 divide-y divide-[var(--border-hairline)] text-[12.5px] text-[var(--text-primary)]">
                    {interlockReasons.map((r) => (
                      <li key={r} title={r} className="px-2.5 py-1.5 flex items-center gap-2">
                        <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-fault)] shrink-0" />
                        <span>{humanizeGateNotice(r)}</span>
                      </li>
                    ))}
                  </ul>
                )}
                {hasPixelOnlyInterlockNote && (
                  <p className="text-[11.5px] text-[var(--text-muted)]">
                    Note: Measurements are uncalibrated (px) — run Calibrate for millimeter units.
                  </p>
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
                        <p className="text-[14px] text-[var(--text-secondary)] leading-relaxed">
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
            {(() => {
              const er = l2?.model_evidence?.evidence_reasoning;
              const g = er?.gates;
              const pPass = !isLayer2Locked && g?.physics_gate !== "LOCKED";
              const oodState = g?.envelope_ood_gate || (isLayer2Locked ? "LOCKED" : l2?.status === "CANDIDATE_MECHANISMS" ? "PASS" : l2?.status === "OUTSIDE_ENVELOPE" ? "PENDING" : "ABSTAINED");
              const ensState = g?.ensemble_gate || (l2?.status === "CANDIDATE_MECHANISMS" ? "ACTIVE" : "LOCKED");
              const stepDot = (state: "pass" | "fail" | "warn" | "skipped") =>
                state === "pass"
                  ? "bg-[var(--accent-valid)]"
                  : state === "fail"
                    ? "bg-[var(--accent-fault)]"
                    : state === "warn"
                      ? "bg-[var(--accent-degraded)]"
                      : "bg-[var(--text-muted)]/40";
              const stepText = (state: "pass" | "fail" | "warn" | "skipped") =>
                state === "pass"
                  ? "text-[var(--text-primary)] font-medium"
                  : state === "fail"
                    ? "text-[var(--accent-fault)] font-semibold"
                    : state === "warn"
                      ? "text-[var(--accent-degraded)] font-medium"
                      : "text-[var(--text-muted)]";
              const pState: "pass" | "fail" = pPass ? "pass" : "fail";
              const oodStepState: "pass" | "fail" | "warn" | "skipped" = !pPass
                ? "skipped"
                : oodState === "PASS"
                  ? "pass"
                  : oodState === "LOCKED"
                    ? "fail"
                    : "warn";
              const ensStepState: "pass" | "fail" | "warn" | "skipped" =
                !pPass || oodState === "LOCKED"
                  ? "skipped"
                  : ensState === "ACTIVE" || ensState === "WITHIN_BASELINE"
                    ? "pass"
                    : ensState === "ABSTAINED"
                      ? "warn"
                      : "fail";
              return (
                <div
                  data-testid="ai-responsible-gate-strip"
                  className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-1.5 text-[11px] font-mono"
                >
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <span className={`inline-flex items-center gap-1.5 ${stepText(pState)}`}>
                      <span aria-hidden="true" className={`w-1.5 h-1.5 rounded-full shrink-0 ${stepDot(pState)}`} />
                      1. Physics
                    </span>
                    <ChevronRight className="w-3 h-3 text-[var(--text-muted)] shrink-0" />
                    <span className={`inline-flex items-center gap-1.5 ${stepText(oodStepState)}`}>
                      <span aria-hidden="true" className={`w-1.5 h-1.5 rounded-full shrink-0 ${stepDot(oodStepState)}`} />
                      2. {oodState === "PENDING" ? "Baseline" : oodState === "BYPASSED" ? "Structural" : "OOD & Band"}
                    </span>
                    <ChevronRight className="w-3 h-3 text-[var(--text-muted)] shrink-0" />
                    <span className={`inline-flex items-center gap-1.5 ${stepText(ensStepState)}`}>
                      <span aria-hidden="true" className={`w-1.5 h-1.5 rounded-full shrink-0 ${stepDot(ensStepState)}`} />
                      3. {ensState === "ACTIVE" ? "Ensemble" : ensState === "WITHIN_BASELINE" ? "Nominal" : "Gated"}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5 text-[var(--text-secondary)] tabular-nums">
                    {g?.tier && <span>{g.tier.replace("_", " ")}</span>}
                    {g?.knn_distance != null && g?.knn_threshold != null && (
                      <span>· Dist {g.knn_distance.toFixed(2)}/{g.knn_threshold.toFixed(2)}</span>
                    )}
                  </div>
                </div>
              );
            })()}
            {isLayer2Locked || !l2 ? (
              <div
                data-testid="layer2-ml-locked-banner"
                className="relative overflow-hidden hatch-lock-surface rounded-lg border border-[var(--border-hairline)] pl-3.5 pr-3 py-2.5 flex flex-col gap-1.5 text-[13px]"
              >
                <span aria-hidden="true" className="absolute inset-y-0 left-0 w-[3px] bg-[var(--accent-fault)]" />
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 font-semibold text-[var(--text-primary)]">
                    <Lock className="w-3.5 h-3.5 text-[var(--accent-fault)] shrink-0" />
                    <span data-testid="layer2-ml-title">Hard AI Interlock — Classifier Locked</span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border border-[var(--border-strong)] bg-[var(--bg-surface-solid)] text-[var(--text-secondary)]">
                      Gate Locked
                    </span>
                    <InfoTip
                      align="right"
                      title="Hard AI Interlock"
                      body="PhaseSight locks AI fault pattern ranking whenever camera shake, roll, poor lighting, or anchor contamination violates physical metrology gates."
                    />
                  </div>
                </div>
                <p className="text-[13px] text-[var(--text-secondary)] leading-snug">
                  Measurement quality gates withheld AI fault ranking so low-quality video never produces hallucinated faults.
                </p>
                {interlockReasons.length > 0 && (
                  <ul className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]/80 divide-y divide-[var(--border-hairline)] text-[12px] text-[var(--text-primary)]">
                    {interlockReasons.map((r) => (
                      <li key={r} title={r} className="px-2.5 py-1 flex items-center gap-2">
                        <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent-fault)] shrink-0" />
                        <span>{humanizeGateNotice(r)}</span>
                      </li>
                    ))}
                  </ul>
                )}
                {hasPixelOnlyInterlockNote && (
                  <p className="text-[11px] text-[var(--text-muted)]">
                    Note: Measurements are uncalibrated (px) — run Calibrate for millimeter units.
                  </p>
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
                <p className="text-[14px] text-[var(--text-secondary)] leading-relaxed">
                  Structural vibration screening operates directly from optical modal physics. Rotating fault rankings require a configured machine RPM.
                </p>
                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[14px] text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">Next step:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            ) : l2.status === "CANDIDATE_MECHANISMS" &&
              l2.model_evidence?.candidate_mechanisms?.length ? (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3 flex flex-col gap-2 text-[13.5px]">
                <div className="flex items-center justify-between gap-2 border-b border-[var(--border-hairline)] pb-1">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[var(--text-primary)]">
                    Signature Similarity ({l2.model_evidence.candidate_mechanisms.length} trained fault classes)
                  </span>
                  {l2.model_evidence?.knn_distance != null && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] font-mono text-[11.5px] tabular-nums text-[var(--text-secondary)] shrink-0">
                      <span>Match distance: {l2.model_evidence.knn_distance.toFixed(2)}</span>
                      <InfoTip
                        align="right"
                        title="Nearest Training Signature Distance"
                        body="Distance to nearest training signature — lower is closer; > 2.5 triggers out-of-distribution abstention."
                      />
                    </span>
                  )}
                </div>

                {(l2.reference_id || baselineLabel || l2.baseline_status === "WITHIN_BASELINE") && (
                  <div className="text-[12px] text-[var(--text-secondary)]">
                    Deltas computed vs. saved baseline{" "}
                    <span className="font-mono text-[var(--text-primary)]">
                      {l2.reference_id || baselineLabel || "pinned"}
                    </span>
                  </div>
                )}

                <div className="flex flex-col gap-1.5">
                  {l2.model_evidence.candidate_mechanisms.map((cand, i) => {
                    const topBarCls =
                      cand.probability >= 0.7
                        ? "bg-[var(--accent-fault)]"
                        : "bg-[var(--accent-degraded)]";
                    return (
                      <div key={cand.mechanism} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between text-[13px]">
                          <span className={i === 0 ? "font-semibold text-[var(--text-primary)]" : "text-[var(--text-secondary)]"}>
                            {i + 1}. {cand.label}
                          </span>
                          <span className="font-mono font-semibold tabular-nums">
                            {(cand.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-[var(--bg-surface-solid)] overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              i === 0 ? topBarCls : "bg-slate-500/60"
                            }`}
                            style={{ width: `${Math.min(100, cand.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>

                {l2.model_evidence.evidence_reasoning && (
                  <div
                    data-testid="ai-evidence-reasoning-box"
                    className="rounded-md border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]/80 p-2 flex flex-col gap-1.5 text-[12px]"
                  >
                    {l2.model_evidence.evidence_reasoning.delta_rows?.length > 0 && (
                      <div className="flex flex-col gap-1">
                        <div className="flex items-center justify-between gap-2 text-[10.5px] uppercase tracking-wide font-semibold text-[var(--text-muted)]">
                          <span>Baseline Shifts &amp; Model Sensitivity</span>
                          <InfoTip
                            align="right"
                            title="Local Perturbation Sensitivity"
                            body="Measures how much the top fault score shifts when each measured ΔOrder band is perturbed back to baseline (0 dB). Indicates model sensitivity, not causal proof."
                          />
                        </div>
                        <table className="w-full text-left border-collapse font-mono text-[11px] tabular-nums">
                          <thead>
                            <tr className="text-[10px] text-[var(--text-muted)] border-b border-[var(--border-hairline)]">
                              <th className="py-0.5 font-medium">Band</th>
                              <th className="py-0.5 text-right font-medium">Δ vs Base</th>
                              <th className="py-0.5 text-right font-medium">Sensitivity</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-hairline)]">
                            {l2.model_evidence.evidence_reasoning.delta_rows.slice(0, 5).map((row) => {
                              const sensPts =
                                row.sensitivity_delta_prob != null
                                  ? row.sensitivity_delta_prob * 100
                                  : null;
                              return (
                                <tr key={row.feature}>
                                  <td className="py-0.5 font-sans text-[var(--text-primary)]">{row.label}</td>
                                  <td
                                    className={`py-0.5 text-right font-semibold ${
                                      row.delta_db >= 4
                                        ? "text-[var(--accent-telemetry)]"
                                        : "text-[var(--text-secondary)]"
                                    }`}
                                  >
                                    {row.delta_db >= 0 ? "+" : ""}
                                    {row.delta_db.toFixed(1)} dB
                                  </td>
                                  <td className="py-0.5 text-right text-[var(--text-secondary)]">
                                    {sensPts != null
                                      ? `${sensPts >= 0 ? "+" : ""}${sensPts.toFixed(1)} pts`
                                      : "--"}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                    <div className="pt-1 border-t border-[var(--border-hairline)] flex flex-col gap-0.5 text-[12px] leading-snug">
                      <p className="text-[var(--text-secondary)]">
                        <strong className="text-[var(--text-primary)]">Why ranked:</strong>{" "}
                        {cleanTechnicalProse(l2.model_evidence.evidence_reasoning.why_ranked)}
                      </p>
                      <p className="text-[var(--text-muted)]">
                        <strong className="text-[var(--text-secondary)]">Boundary:</strong>{" "}
                        {cleanTechnicalProse(l2.model_evidence.evidence_reasoning.what_challenges)}
                      </p>
                    </div>
                  </div>
                )}

                <div className="pt-1 border-t border-[var(--border-hairline)] text-[13px] text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">Verify:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            ) : l2.status === "WITHIN_BASELINE" ? (
              <div
                data-testid="layer2-ml-within-baseline"
                className="rounded-lg border border-emerald-500/35 bg-emerald-500/8 p-3.5 flex flex-col gap-2 text-[13.5px]"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-[var(--accent-valid)] shrink-0" />
                    <span data-testid="layer2-ml-title" className="font-semibold text-[14px] text-[var(--text-primary)]">
                      Within Healthy Baseline — Nominal
                    </span>
                  </div>
                  <span className="px-2 py-0.5 rounded-full text-[11px] font-medium border border-emerald-500/35 bg-emerald-500/10 text-[var(--accent-valid)] shrink-0">
                    No Fault Shift
                  </span>
                </div>
                {(l2.reference_id || baselineLabel) && (
                  <div className="text-[12px] text-[var(--text-secondary)]">
                    Compared against saved baseline{" "}
                    <span className="font-mono text-[var(--text-primary)]">
                      {l2.reference_id || baselineLabel}
                    </span>
                  </div>
                )}
                <p className="text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
                  Harmonic order deltas stay within the pinned healthy baseline envelope — no elevated fault signature detected.
                </p>
                {onLoadBaselinedDemo && (
                  <button
                    type="button"
                    onClick={onLoadBaselinedDemo}
                    className="self-start inline-flex items-center gap-1.5 text-[12.5px] font-medium text-[var(--accent-telemetry)] hover:underline cursor-pointer"
                  >
                    <span>Compare a fault clip (Portable Rig · Misalignment)</span>
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            ) : l2.status === "BASELINE_REQUIRED" ||
              (l2.status === "OUTSIDE_ENVELOPE" &&
                (!l2.baseline_status ||
                  /no reference healthy baseline/i.test(
                    l2.model_evidence?.abstention_reason || "",
                  ))) ? (
              baselineLabel ? (
                <div
                  data-testid="layer2-ml-baseline-saved"
                  className="rounded-lg border border-emerald-500/35 bg-emerald-500/8 p-3.5 flex flex-col gap-2.5 text-[13.5px]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2 min-w-0">
                      <CheckCircle2 className="w-4 h-4 text-[var(--accent-valid)] shrink-0" />
                      <span data-testid="layer2-ml-title" className="font-semibold text-[14px] text-[var(--text-primary)] truncate">
                        Healthy Baseline Pinned
                      </span>
                    </div>
                    <span className="font-mono text-[11.5px] text-[var(--accent-valid)] shrink-0">
                      {baselineLabel}
                    </span>
                  </div>
                  <p className="text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
                    Reference baseline saved for this machine. Re-run this clip to verify baseline match, or switch to a fault / higher-load clip to rank ΔOrder fault shifts.
                  </p>
                  <div className="flex flex-wrap items-center gap-2">
                    {onRerunWithBaseline && (
                      <button
                        type="button"
                        data-testid="btn-ai-rerun-baseline"
                        onClick={onRerunWithBaseline}
                        disabled={isRerunning}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-emerald-500/45 bg-emerald-500/15 hover:bg-emerald-500/25 text-[13px] font-semibold text-[var(--accent-valid)] cursor-pointer disabled:opacity-50 transition-colors"
                      >
                        {isRerunning ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
                        ) : (
                          <Play className="w-3.5 h-3.5 shrink-0" />
                        )}
                        <span>{isRerunning ? "Scoring..." : "Re-Run Against Baseline"}</span>
                      </button>
                    )}
                    {onLoadBaselinedDemo && (
                      <button
                        type="button"
                        onClick={onLoadBaselinedDemo}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] hover:bg-[var(--bg-subtle-hover)] text-[12.5px] font-medium text-[var(--text-primary)] cursor-pointer transition-colors"
                      >
                        <span>Load Fault Demo</span>
                        <ChevronRight className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                </div>
              ) : (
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
                <p className="text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
                  AI fault ranking compares harmonic shifts against a healthy reference to prevent false positives across different machines.
                </p>
                <div className="flex flex-wrap items-center gap-2">
                  {onSaveBaseline && (
                    <button
                      type="button"
                      data-testid="btn-ai-save-baseline"
                      onClick={handleSaveBaselineClick}
                      disabled={!canSaveBaseline || savingBaseline}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[var(--accent-telemetry)]/45 bg-[var(--accent-telemetry-dim)] hover:opacity-90 text-[13px] font-semibold text-[var(--accent-telemetry)] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition-opacity"
                    >
                      {savingBaseline ? (
                        <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                      ) : (
                        <BookmarkCheck className="w-4 h-4 shrink-0" />
                      )}
                      <span>{savingBaseline ? "Saving Baseline..." : "Save This Run as Healthy Baseline"}</span>
                    </button>
                  )}
                  {onLoadBaselinedDemo && (
                    <button
                      type="button"
                      data-testid="btn-ai-load-fault-demo"
                      onClick={onLoadBaselinedDemo}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] hover:bg-[var(--bg-subtle-hover)] text-[12.5px] font-medium text-[var(--text-primary)] cursor-pointer transition-colors"
                    >
                      <span>Try Pre-Baselined Fault Clip</span>
                      <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>
                <div>
                  <button
                    type="button"
                    onClick={() => setWhyBaselineOpen((o) => !o)}
                    className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer transition-colors"
                  >
                    <span>Why baseline-relative?</span>
                    <ChevronDown
                      className={`w-3.5 h-3.5 transition-transform ${whyBaselineOpen ? "rotate-180" : ""}`}
                    />
                  </button>
                  {whyBaselineOpen && (
                    <p className="mt-1.5 text-[13px] text-[var(--text-secondary)] leading-relaxed border-t border-[var(--border-hairline)] pt-1.5">
                      Evaluating delta orders relative to a pinned healthy clip generalizes cleanly across shafts, camera angles, and lighting setups without overfitting to absolute amplitude.
                    </p>
                  )}
                </div>
              </div>
              )
            ) : (
              <div className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-3.5 flex flex-col gap-2 text-[14px]">
                <div className="flex items-center justify-between gap-2">
                  <span data-testid="layer2-ml-title" className="font-semibold text-[14px] text-[var(--text-primary)]">
                    Pattern Confidence Below Ranking Threshold
                  </span>
                </div>
                <p className="text-[14px] text-[var(--text-secondary)] leading-relaxed">
                  {cleanTechnicalProse(l2.model_evidence?.evidence_reasoning?.why_ranked) ||
                    (l2.status === "MECHANISM_UNCERTAIN"
                      ? "Harmonic shifts sit between multiple fault patterns without a decisive leader. Check physical order bars above or inspect under steady speed."
                      : cleanTechnicalProse(l2.model_evidence?.abstention_reason) ||
                        "Order signature lies outside the calibrated fault ranking envelope.")}
                </p>
                {l2.model_evidence?.evidence_reasoning?.gates && (
                  <div className="flex flex-wrap items-center gap-1.5 text-[11.5px] font-mono text-[var(--text-secondary)] tabular-nums">
                    {l2.model_evidence.evidence_reasoning.gates.top_prob != null && (
                      <span className="px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]">
                        Top Prob {(l2.model_evidence.evidence_reasoning.gates.top_prob * 100).toFixed(0)}% (min{" "}
                        {((l2.model_evidence.evidence_reasoning.gates.min_prob ?? 0.6) * 100).toFixed(0)}%)
                      </span>
                    )}
                    {l2.model_evidence.evidence_reasoning.gates.margin != null && (
                      <span className="px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]">
                        Margin {(l2.model_evidence.evidence_reasoning.gates.margin * 100).toFixed(0)} pts (min{" "}
                        {((l2.model_evidence.evidence_reasoning.gates.min_margin ?? 0.18) * 100).toFixed(0)})
                      </span>
                    )}
                    {l2.model_evidence.evidence_reasoning.gates.knn_distance != null &&
                      l2.model_evidence.evidence_reasoning.gates.knn_threshold != null && (
                        <span className="px-2 py-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]">
                          kNN {l2.model_evidence.evidence_reasoning.gates.knn_distance.toFixed(2)} /{" "}
                          {l2.model_evidence.evidence_reasoning.gates.knn_threshold.toFixed(2)}
                        </span>
                      )}
                  </div>
                )}
                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[14px] text-[var(--text-secondary)]">
                  <strong className="text-[var(--text-primary)]">Verify:</strong> {cleanTechnicalProse(l2.recommended_inspection)}
                </div>
              </div>
            )}

            {(() => {
              const plan = diagnosticsV2.next_inspection_plan || [];
              const topAction = plan[0];
              if (!topAction) return null;
              const isDupSaveBase =
                topAction.code === "ESTABLISH_BASELINE" &&
                (l2?.status === "BASELINE_REQUIRED" ||
                  (l2?.status === "OUTSIDE_ENVELOPE" &&
                    /no reference healthy baseline/i.test(l2?.model_evidence?.abstention_reason || "")));
              const actionToShow = isDupSaveBase ? plan[1] : topAction;
              if (!actionToShow) return null;
              const prioCls =
                actionToShow.priority === "BLOCKER"
                  ? "border-[var(--border-strong)] bg-[var(--bg-surface-solid)] text-[var(--accent-fault)]"
                  : actionToShow.priority === "RECOMMENDED"
                    ? "border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] text-[var(--text-secondary)]";
              const hookLabel =
                actionToShow.ui_action === "save_baseline" && onSaveBaseline && canSaveBaseline
                  ? { label: "Save Baseline", handler: onSaveBaseline, Icon: BookmarkCheck }
                  : actionToShow.ui_action === "open_calibrate" && onOpenCalibrate
                    ? { label: "Open Calibrate", handler: onOpenCalibrate, Icon: Ruler }
                    : actionToShow.ui_action === "open_settings" && onOpenSettings
                      ? { label: "Open Settings", handler: onOpenSettings, Icon: SlidersHorizontal }
                      : null;
              return (
                <div
                  data-testid="next-inspection-action-card"
                  className="rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 flex flex-col gap-1 text-[12px]"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-[12.5px] text-[var(--text-primary)]">
                      Next Action · {actionToShow.title}
                    </span>
                    <span className={`px-1.5 py-0.5 rounded border text-[10.5px] font-semibold shrink-0 ${prioCls}`}>
                      {actionToShow.priority === "BLOCKER"
                        ? "Fix Gate"
                        : actionToShow.priority === "RECOMMENDED"
                          ? "Recommended"
                          : "Next Step"}
                    </span>
                  </div>
                  <p className="text-[12px] text-[var(--text-secondary)] leading-snug">
                    {actionToShow.detail}
                  </p>
                  <div className="flex items-center justify-between gap-2 pt-0.5">
                    <span className="text-[11px] font-medium text-[var(--accent-telemetry)]">
                      Unlocks: {actionToShow.unlocks}
                    </span>
                    {hookLabel && (
                      <button
                        type="button"
                        data-testid={`btn-next-action-${actionToShow.ui_action}`}
                        onClick={hookLabel.handler}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded border border-[var(--border-strong)] bg-[var(--bg-surface-solid)] hover:bg-[var(--bg-subtle-hover)] text-[11.5px] font-semibold text-[var(--text-primary)] cursor-pointer shrink-0 transition-colors"
                      >
                        <hookLabel.Icon className="w-3 h-3 text-[var(--accent-telemetry)]" />
                        <span>{hookLabel.label}</span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })()}
          </div>
        )}
      </div>

      {/* Visually Separated Recessed Footer Card for Methodology & Calibration Status */}
      <div className="mt-3 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] px-3 py-2 shrink-0 flex flex-col gap-1.5">
        <button
          type="button"
          data-testid="btn-metrology-details-toggle"
          aria-expanded={detailsOpen}
          onClick={() => setDetailsOpen((o) => !o)}
          className="w-full flex items-center justify-between gap-2 text-[13px] font-sans font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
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
            className="mt-1 rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] p-2.5 text-[13px] leading-relaxed text-[var(--text-secondary)] space-y-1.5 max-h-36 overflow-y-auto"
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
        <div
          data-testid="diagnostic-scope-footer"
          className="pt-1 border-t border-[var(--border-hairline)] text-[12px] text-[var(--text-secondary)]"
        >
          Optical vibration screening only — confirm candidate findings physically
        </div>
      </div>
    </div>
  );
};

interface RepairVerificationCardProps {
  comparison: RepairComparisonSummary;
  onClearReference?: () => void;
  compact?: boolean;
  operatorMode?: boolean;
}

export const RepairVerificationCard: React.FC<RepairVerificationCardProps> = ({
  comparison,
  onClearReference,
  compact = false,
  operatorMode = false,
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
          <div className={`text-[12px] ${operatorMode ? "font-sans" : "font-mono"} text-[var(--text-secondary)] break-words`}>
            {operatorMode
              ? "Pre-repair reference → Current inspection"
              : `${comparison.refLabel} → ${comparison.curLabel}`}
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
            {operatorMode ? "Motion Pattern Match" : "Mode Shape Match (MAC)"}
          </span>
          <span className="font-mono tabular-nums text-[var(--text-primary)] text-right">
            {operatorMode ? (
              <>
                <strong className="font-semibold">
                  {comparison.macScore != null ? `${Math.round(comparison.macScore * 100)}%` : "N/A"}
                </strong>{" "}
                <span className="font-sans text-[var(--text-secondary)]">
                  ·{" "}
                  {comparison.u95Overlap == null
                    ? "Pending"
                    : comparison.u95Overlap
                      ? "Within Measurement Margin"
                      : "Statistically Confirmed Change"}
                </span>
              </>
            ) : (
              <>
                <strong className="font-semibold">{macText}</strong>{" "}
                <span className="text-[var(--text-secondary)]">· {u95Text}</span>
              </>
            )}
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
        {operatorMode
          ? cleanTechnicalProse(
              comparison.outcomeReason
                .replace(/\bmesh_[0-9a-f]+\b/gi, "Reference run")
                .replace(/\bDEGRADED\b/g, "Caution")
                .replace(/\bREJECTED\b/g, "Rejected")
                .replace(/\bVALID\b/g, "Valid"),
            )
          : cleanTechnicalProse(comparison.outcomeReason)}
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
  nominalRpm?: number | null;
  isCalibrated?: boolean;
  sensors: VirtualSensorSpecV2[];
  sensorSummaries?: MeshSensorSummaryEntryV2[];
  spotlightSensorId: string | null;
  onSpotlightSensor: (sid: string | null) => void;
  onHoverSensor?: (sid: string | null) => void;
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
  "FUNDAMENTAL_ABOVE_NYQUIST",
]);

const RESHOOT_FIX_GUIDE: Record<string, string> = {
  CONTAMINATED_ANCHOR: "Move the amber reference box onto a stationary wall, floor, or heavy frame off the vibrating machine.",
  EXCESSIVE_CAMERA_SHAKE: "Mount the camera on a tripod or rigid bracket — hand-held sway exceeded stabilization limits.",
  EXCESSIVE_CAMERA_ROLL: "Level and lock the camera mount so the frame does not twist or roll during recording.",
  PARALLAX_EXCEEDS_SNR: "Position the camera squarely facing the measurement plane and confirm all targets and anchors sit at the same depth.",
  DEGRADED_PARALLAX_UNVERIFIED: "Verify the amber reference box is on the same flat plane as the machine surface.",
  TRACKING_CORRELATION_LOW: "Improve surface lighting, avoid shiny glare/spinning blades, or run AutoMesh on textured housing spots.",
  REJECTED_LOW_TEXTURE: "Point sensors at high-contrast matte markings, bolts, or stickers rather than smooth uniform paint.",
  LOW_TEXTURE_SNR: "Increase illumination or place small matte target markers on the machine housing.",
  NO_VALID_SENSORS: "Re-run AutoMesh or drag sensor boxes onto sharp, well-lit corners of the machine.",
  FUNDAMENTAL_ABOVE_NYQUIST: "Record at a higher frame rate (60–240 FPS slow-motion) so the shaft speed stays inside the usable band.",
  INSUFFICIENT_BANDWIDTH: "Use a higher frame rate or lower shutter blur so the target vibration frequency is clearly resolved.",
};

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
  nominalRpm = null,
  isCalibrated = false,
  sensors,
  sensorSummaries = [],
  spotlightSensorId,
  onSpotlightSensor,
  onHoverSensor,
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
  const isStructural =
    (diagnosticsV2?.machine_type ?? diagnosticsV2?.layer1_physics?.machine_type) === "STRUCTURAL";
  const hasBaselineContext =
    Boolean(activeRun?.spatial_baseline_id) ||
    Boolean(referenceRun) ||
    l2?.status === "WITHIN_BASELINE" ||
    l2?.baseline_status === "WITHIN_BASELINE" ||
    l2?.baseline_status === "normal";

  const structModes = diagnosticsV2?.layer1_physics?.structural_modes || [];
  const p1x = l1Inds.find((i) => i.indicator_name === "order_1x_prominence_db")?.value;
  const p2x = l1Inds.find((i) => i.indicator_name === "order_2x_prominence_db")?.value;
  const freqHzNum = freqNum ?? activeOds?.frequency_hz ?? null;
  const f1Nom = !isStructural && nominalRpm && nominalRpm > 0 ? nominalRpm / 60 : null;
  const actualOrder = f1Nom && freqHzNum ? Math.round(freqHzNum / f1Nom) : null;
  const matchedOrder =
    actualOrder != null && f1Nom != null && Math.abs(freqHzNum! / f1Nom - actualOrder) <= 0.2
      ? actualOrder
      : null;
  const mixed1x2x = Boolean(
    !isStructural &&
      p1x != null &&
      p2x != null &&
      p1x >= 10 &&
      p2x >= 10 &&
      Math.abs(p2x - p1x) <= 3.0,
  );
  const topAiCand =
    l2?.status === "CANDIDATE_MECHANISMS" && l2.model_evidence?.candidate_mechanisms?.[0]
      ? l2.model_evidence.candidate_mechanisms[0]
      : null;

  // Strictly gated plain-English technician headline & severity stage
  let headline = "Ready to inspect — click Run Analysis to track vibration";
  let statusBadge = "Standby";
  let headlineTone: "valid" | "degraded" | "rejected" | "neutral" = "neutral";
  let urgencyStage: "OK" | "Watch" | "Inspect" | "Stop" = "OK";
  let subDetail = "Preview paused at 0.00 s with staged virtual sensors. Run Analysis to inspect.";

  if (activeRun) {
    if (valState === "REJECTED") {
      headline = "Re-Shoot Video — Quality Check Failed";
      statusBadge = "Re-Shoot";
      headlineTone = "rejected";
      urgencyStage = "Stop";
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
      urgencyStage = "Inspect";
      subDetail = `${humanizeGateNotice(compromisedGate)}. Move reference anchors onto stationary background structure.`;
    } else if (
      topAiCand &&
      (topAiCand.mechanism === "misalignment" || topAiCand.mechanism === "shaft_misalignment")
    ) {
      headline = "Possible Shaft Misalignment or Unbalance";
      statusBadge = "Inspect";
      headlineTone = "degraded";
      urgencyStage = topAiCand.probability >= 0.7 ? "Inspect" : "Watch";
      subDetail = `AI pattern prior leans ${topAiCand.label} (${(topAiCand.probability * 100).toFixed(0)}%). Check coupling alignment first, then rotor balance.`;
    } else if (mixed1x2x || matchedOrder === 2) {
      headline = "Possible Shaft Misalignment or Unbalance";
      statusBadge = "Watch";
      headlineTone = "degraded";
      urgencyStage = "Watch";
      subDetail = "Both 1X and 2X shaft speeds show clear energy. Check coupling alignment and rotor balance, or link a healthy baseline.";
    } else if (
      repairComparison?.outcome === "DEGRADATION_DETECTED" ||
      l1Hyps.length > 0 ||
      l2?.status === "CANDIDATE_MECHANISMS"
    ) {
      headline =
        l1Hyps[0]?.hypothesis_id === "mass_unbalance"
          ? "Check Rotor Balance & Shaft Runout"
          : "Inspect Machine — Vibration Change Detected";
      statusBadge = "Inspect";
      headlineTone = "degraded";
      urgencyStage = "Inspect";
      subDetail =
        l1Hyps[0]?.hypothesis_id === "mass_unbalance"
          ? `Dominant 1X running-speed vibration measured at ${ampStr} ${unit}. Verify rotor cleanliness and balance trim.`
          : cleanTechnicalProse(l1Hyps[0]?.label) ||
            (repairComparison?.pctChange != null
              ? `Peak vibration changed ${repairComparison.pctChange > 0 ? "+" : ""}${repairComparison.pctChange.toFixed(1)}% vs baseline.`
              : "Elevated vibration pattern detected above baseline.");
    } else if (hasBaselineContext && validity != null) {
      headline = "Machine Healthy — Within Baseline";
      statusBadge = "Healthy";
      headlineTone = "valid";
      urgencyStage = "OK";
      subDetail =
        repairComparison?.outcome === "REPAIR_VERIFIED"
          ? "Post-repair vibration reduction confirmed below normal operating limits."
          : "Vibration level and deflection shape match healthy baseline.";
    } else {
      headline = "Screening Complete — Pin Baseline to Confirm Health";
      statusBadge = "Screened";
      headlineTone = "neutral";
      urgencyStage = "OK";
      subDetail = `Peak vibration measured at ${ampStr} ${unit}. Pin a healthy reference run to track future wear.`;
    }
  }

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
    : matchedOrder === 2 && p2x != null
      ? mixed1x2x
        ? "Elevated at both 1× and 2× running speed"
        : "Strongest at 2× running speed (alignment harmonic)"
      : matchedOrder === 1 && p1x != null
        ? mixed1x2x && p2x != null
          ? "Elevated at both 1× and 2× running speed"
          : "Strongest at running speed (1× RPM)"
        : p1x != null && p2x != null
          ? p2x > p1x + 3
            ? "Strongest at 2× running speed (alignment harmonic)"
            : mixed1x2x
              ? "Elevated at both 1× and 2× running speed"
              : "Strongest at running speed (1× RPM)"
          : freqHzNum != null
            ? `Peak at ${freqHzNum.toFixed(1)} Hz`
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

  const topBlockerAction = diagnosticsV2?.next_inspection_plan?.find(
    (a) => a.priority === "BLOCKER",
  );
  const recommendedCheck =
    valState === "REJECTED"
      ? topBlockerAction?.detail ||
        "Improve surface lighting or stabilize the camera tripod, then recapture video."
      : topAiCand &&
          (topAiCand.mechanism === "misalignment" || topAiCand.mechanism === "shaft_misalignment")
        ? "Check coupling alignment first, then inspect rotor balance and bearing clearance."
        : mixed1x2x || matchedOrder === 2
          ? `Check coupling alignment first, then rotor balance near Sensor ${hotspotCode}, or pin a healthy baseline.`
          : l1Hyps[0]?.required_verification ||
            (l2?.status === "CANDIDATE_MECHANISMS" ? l2.recommended_inspection : null) ||
            (isStructural
              ? `Check fastener tightness and panel support stiffness near Sensor ${hotspotCode}.`
              : hasBaselineContext
                ? `Continue normal operation and re-inspect on the next scheduled maintenance cycle.`
                : `Pin a healthy baseline or check shaft balance/runout if vibration near Sensor ${hotspotCode} feels elevated.`);

  const targetSummaryRows = sensorSummaries
    .filter((s) => s.spec.role === "TARGET" && s.spec.dof_mode !== "REJECTED")
    .map((s) => {
      const odsIdx = activeOds ? activeOds.sensor_ids.indexOf(s.spec.sensor_id) : -1;
      const rawOdsAmp =
        odsIdx >= 0 && activeOds && Number.isFinite(activeOds.amplitudes[odsIdx])
          ? activeOds.amplitudes[odsIdx]
          : null;
      const runAlreadyMm = (activeRun?.summary as Record<string, unknown> | undefined)?.ods_units === "mm";
      const odsAmp =
        rawOdsAmp != null
          ? unit === "mm" && !runAlreadyMm && s.spec.local_jacobian_mm_per_px
            ? rawOdsAmp *
              Math.sqrt(
                0.5 *
                  (s.spec.local_jacobian_mm_per_px[0][0] ** 2 +
                    s.spec.local_jacobian_mm_per_px[0][1] ** 2 +
                    s.spec.local_jacobian_mm_per_px[1][0] ** 2 +
                    s.spec.local_jacobian_mm_per_px[1][1] ** 2),
              )
            : rawOdsAmp
          : null;
      const rms =
        unit === "mm"
          ? Math.max(
              s.x_axis?.rms_displacement_mm ?? 0,
              s.y_axis?.rms_displacement_mm ?? 0,
            )
          : Math.max(
              s.x_axis?.rms_displacement_px ?? 0,
              s.y_axis?.rms_displacement_px ?? 0,
            );
      return {
        id: s.spec.sensor_id,
        code: shortSensorCode(s.spec.sensor_id),
        validPct: Math.round((s.valid_frame_fraction ?? 0) * 100),
        barVal: odsAmp ?? rms,
      };
    });
  const maxTargetBar = Math.max(...targetSummaryRows.map((t) => t.barVal), 1e-6);
  const overallSignalPct =
    targetSummaryRows.length > 0
      ? Math.round(
          targetSummaryRows.reduce((acc, t) => acc + t.validPct, 0) / targetSummaryRows.length,
        )
      : 100;

  const titleToneCls =
    headlineTone === "rejected"
      ? "text-[var(--accent-fault)]"
      : headlineTone === "degraded"
        ? "text-[var(--accent-degraded)]"
        : headlineTone === "valid"
          ? "text-[var(--accent-valid)]"
          : "text-[var(--text-primary)]";

  const otherRuns = meshRuns.filter(
    (r) =>
      (!activeRun || r.run_id !== activeRun.run_id) &&
      (!activeRun?.asset_id || !r.asset_id || r.asset_id === activeRun.asset_id),
  );

  const reshootChecklist = Array.from(
    new Set(
      reasons
        .map((r) => RESHOOT_FIX_GUIDE[r])
        .filter((msg): msg is string => Boolean(msg)),
    ),
  );
  if (valState === "REJECTED" && reshootChecklist.length === 0) {
    reshootChecklist.push(
      "Stabilize the camera on a tripod, brighten surface lighting, and verify reference anchors sit on a rigid wall or floor.",
    );
  }

  return (
    <div
      data-testid="operator-summary-panel"
      className="flex-1 min-h-0 overflow-y-auto pr-1 flex flex-col gap-2.5"
    >
      {/* Machine Status Banner with 4-Step Severity Bar (OK | Watch | Inspect | Stop) */}
      <div
        data-testid="operator-status-card"
        className={`relative overflow-hidden rounded-lg border pl-4 pr-3.5 py-3.5 flex flex-col gap-2 ${
          headlineTone === "rejected"
            ? "border-[var(--accent-fault)]/35 bg-[var(--accent-fault-dim)]"
            : headlineTone === "degraded"
              ? "border-[var(--advisory-border)] bg-[var(--advisory-bg)]"
              : activeRun
                ? "border-[var(--accent-valid)]/30 bg-[var(--accent-valid-dim)]"
                : "surface-card border-[var(--border-hairline)]"
        }`}
      >
        <span
          aria-hidden="true"
          className={`absolute inset-y-0 left-0 w-[3px] ${
            headlineTone === "rejected"
              ? "bg-[var(--accent-fault)]"
              : headlineTone === "degraded"
                ? "bg-[var(--advisory-border)]"
                : activeRun
                  ? "bg-[var(--accent-valid)]"
                  : "bg-[var(--border-strong)]"
          }`}
        />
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

        {/* 4-Step Visual Severity Scale */}
        <div
          data-testid="operator-severity-scale"
          className="grid grid-cols-4 gap-1 pt-0.5"
        >
          {(["OK", "Watch", "Inspect", "Stop"] as const).map((lvl) => {
            const isActive = activeRun != null && urgencyStage === lvl;
            const activeCls =
              lvl === "OK"
                ? "bg-emerald-500 text-slate-950 font-semibold border-emerald-400"
                : lvl === "Watch"
                  ? "bg-amber-400 text-slate-950 font-semibold border-amber-300"
                  : lvl === "Inspect"
                    ? "bg-orange-500 text-white font-semibold border-orange-400"
                    : "bg-rose-500 text-white font-semibold border-rose-400";
            return (
              <div
                key={lvl}
                className={`py-1 px-2 rounded border text-center text-[11.5px] font-sans transition-colors ${
                  isActive
                    ? activeCls
                    : "border-[var(--border-hairline)] bg-[var(--bg-surface-solid)]/60 text-[var(--text-muted)]"
                }`}
              >
                {lvl}
              </div>
            );
          })}
        </div>

        <p
          className={`text-[14px] leading-relaxed ${
            headlineTone === "degraded" ? "text-[var(--advisory-text)]/95" : "text-[var(--text-secondary)]"
          }`}
        >
          {cleanTechnicalProse(subDetail)}
        </p>
      </div>

      {/* Actionable Re-Shoot Checklist when REJECTED (never display corrupted telemetry) */}
      {activeRun && valState === "REJECTED" && (
        <div
          data-testid="operator-reshoot-checklist"
          className="surface-card rounded-lg p-3.5 flex flex-col gap-2"
        >
          <span className="text-[13.5px] font-semibold text-[var(--text-primary)]">
            How to Fix Your Recording
          </span>
          <ul className="space-y-1.5 text-[13.5px] text-[var(--text-secondary)] leading-relaxed">
            {reshootChecklist.map((step) => (
              <li key={step} className="flex items-start gap-2">
                <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-[var(--accent-fault)] shrink-0" />
                <span>{step}</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* 3-Row Hairline Field Inspection Checklist */}
      {activeRun && valState !== "REJECTED" && (
        <div
          data-testid="operator-maintenance-steps"
          className="surface-card rounded-lg divide-y divide-[var(--border-hairline)] text-[14px]"
        >
          <div className="px-3.5 py-2.5 flex flex-col gap-0.5">
            <div className="flex items-baseline justify-between gap-3">
              <span className="text-[14px] font-medium text-[var(--text-secondary)] shrink-0">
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
            {!isCalibrated && (
              <span className="text-[11.5px] text-[var(--text-muted)] text-right">
                Relative pixel units — run Calibrate for mm
              </span>
            )}
          </div>

          <div className="px-3.5 py-2.5 flex items-center justify-between gap-3">
            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[14px] font-medium text-[var(--text-secondary)]">
                Strongest Motion Point
              </span>
              <span className="text-[13.5px] text-[var(--text-primary)] leading-snug break-words">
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
            <span className="text-[14px] font-medium text-[var(--text-secondary)]">
              Recommended Next Step
            </span>
            <p className="text-[14px] text-[var(--text-primary)] leading-relaxed">
              {cleanTechnicalProse(recommendedCheck)}
            </p>
          </div>
        </div>
      )}

      {/* Plain-English Relative Motion Map */}
      {activeRun && valState !== "REJECTED" && targetSummaryRows.length > 0 && (
        <div
          data-testid="operator-sensor-health-card"
          className="surface-card rounded-lg p-3.5 flex flex-col gap-2 shrink-0"
        >
          <div className="flex items-start justify-between gap-2 text-[13px]">
            <div className="flex flex-col gap-0.5">
              <span className="font-semibold text-[var(--text-primary)]">
                Where the Machine Is Moving Most
              </span>
              <span className="text-[11.5px] text-[var(--text-muted)]">
                Click any point to highlight it on the video · bars compare share vs. the strongest point
              </span>
            </div>
            <span className="font-mono text-[12px] text-[var(--accent-valid)] tabular-nums shrink-0">
              {overallSignalPct}% tracked
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {targetSummaryRows.map((t) => {
              const isHot = t.id === hotspotSensorId;
              const relPct = Math.max(0, Math.min(100, Math.round((t.barVal / maxTargetBar) * 100)));
              const barPct = Math.max(6, relPct);
              return (
                <button
                  key={t.id}
                  type="button"
                  title={`${t.code}: ${t.barVal.toFixed(4)} ${unit} (${relPct}% of strongest sensor)`}
                  onClick={() => onSpotlightSensor(spotlightSensorId === t.id ? null : t.id)}
                  onMouseEnter={() => onHoverSensor?.(t.id)}
                  onMouseLeave={() => onHoverSensor?.(null)}
                  className={`p-2 rounded-md border text-left transition-colors cursor-pointer ${
                    isHot
                      ? "border-[var(--accent-telemetry)]/50 bg-[var(--accent-telemetry-dim)]"
                      : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)]"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[12px] font-mono">
                    <span className="font-semibold text-[var(--text-primary)] inline-flex items-center gap-1">
                      {t.validPct < 80 && (
                        <span
                          title={`Tracking ${t.validPct}% valid`}
                          className="w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0"
                        />
                      )}
                      {t.code}
                      {isHot ? " · Peak" : ""}
                    </span>
                    <span className="text-[11.5px] font-semibold text-[var(--text-primary)] tabular-nums">
                      {relPct}%
                    </span>
                  </div>
                  <div className="text-[11px] font-mono text-[var(--text-muted)] tabular-nums mt-0.5">
                    {t.barVal.toFixed(3)} {unit}
                  </div>
                  <div className="mt-1 h-1.5 rounded-full bg-[var(--bg-surface-solid)] overflow-hidden">
                    <div
                      className={`h-full rounded-full ${
                        isHot ? "bg-[var(--accent-telemetry)]" : "bg-slate-400/75"
                      }`}
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                </button>
              );
            })}
          </div>
          {!isCalibrated && (
            <div className="text-[11px] text-[var(--text-muted)]">
              Measured in camera pixels (px) — run Calibrate for physical millimeter (mm) readings.
            </div>
          )}
        </div>
      )}

      {/* Demoted Repair Verification (Optional) Card at Bottom (hidden during cold Standby) */}
      {activeRun && (
      <div className="surface-card rounded-lg p-3 flex flex-col gap-2.5 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[13px] font-semibold text-[var(--text-primary)]">
            Repair Verification (Optional)
          </span>
        </div>
        <div className="flex items-center justify-between gap-2 text-xs">
          <span className="text-[13px] font-sans text-[var(--text-secondary)] shrink-0">
            Compare Against Pre-Repair Run
          </span>
          <select
            data-testid="select-pre-repair-ref"
            value={referenceRun?.run_id || ""}
            onChange={(e) => {
              if (!onSelectReferenceRun) return;
              const found = meshRuns.find((r) => r.run_id === e.target.value) || null;
              onSelectReferenceRun(found);
            }}
            className="flex-1 min-w-0 font-sans text-xs px-2 py-1.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
          >
            <option value="">None (current run only)</option>
            {otherRuns.map((r) => {
              const machineLabel = humanizeAssetSlug(r.asset_id);
              const dt = r.timestamp ? new Date(r.timestamp) : null;
              const timeLabel =
                dt && !Number.isNaN(dt.getTime())
                  ? dt.toLocaleString("en-US", {
                      month: "short",
                      day: "numeric",
                      hour: "2-digit",
                      minute: "2-digit",
                      hour12: false,
                    })
                  : r.run_id;
              return (
                <option key={r.run_id} value={r.run_id}>
                  {machineLabel} — {timeLabel} · {humanizeValidityState(r.validity?.validity_state || "DEGRADED")}
                </option>
              );
            })}
          </select>
        </div>

        {repairComparison && (
          <RepairVerificationCard
            compact
            operatorMode
            comparison={repairComparison}
            onClearReference={
              referenceRun && onSelectReferenceRun ? () => onSelectReferenceRun(null) : undefined
            }
          />
        )}
      </div>
      )}
    </div>
  );
};
