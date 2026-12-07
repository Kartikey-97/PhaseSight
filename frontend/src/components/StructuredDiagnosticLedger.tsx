"use client";

import React, { useId, useState } from "react";
import type {
  DiagnosticResult,
  MeasurementValidityV2,
  OdsResultV2,
  StoredMeshRunV2,
  TwoLayerDiagnosticResultV2,
  VirtualSensorSpecV2,
} from "@/lib/types";
import type { RepairComparisonSummary } from "@/lib/repairComparison";
import { api } from "@/lib/api";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Loader2,
  Lock,
  MessageSquare,
  Send,
  ShieldAlert,
  Wrench,
} from "lucide-react";

interface StructuredDiagnosticLedgerProps {
  diagnosticsV2: TwoLayerDiagnosticResultV2;
  validityV2?: MeasurementValidityV2 | null;
  onSpotlightSensor?: (sensorId: string | null) => void;
  spotlightSensorId?: string | null;
}

export const StructuredDiagnosticLedger: React.FC<StructuredDiagnosticLedgerProps> = ({
  diagnosticsV2,
  validityV2,
  onSpotlightSensor,
  spotlightSensorId,
}) => {
  const [layer, setLayer] = useState<"layer1" | "layer2">("layer1");
  const [copilotQ, setCopilotQ] = useState<string>("");
  const [copilotA, setCopilotA] = useState<string | null>(null);
  const [copilotBusy, setCopilotBusy] = useState<boolean>(false);
  const tab1Id = useId();
  const tab2Id = useId();

  const l1 = diagnosticsV2.layer1_physics;
  const l2 = diagnosticsV2.layer2_ml;
  const valSummary = (validityV2 ?? diagnosticsV2.validity_summary ?? {}) as Partial<MeasurementValidityV2>;
  const valState = valSummary.validity_state || "DEGRADED";
  const permitted = Array.isArray(valSummary.permitted_analyses) ? valSummary.permitted_analyses : [];
  const isLayer2Locked =
    valState === "REJECTED" ||
    !permitted.includes("ML_DIAGNOSTICS") ||
    l2?.status === "MEASUREMENT_REJECTED";

  const primarySensor = l2?.primary_sensor_id || null;

  const askCopilot = async () => {
    if (!copilotQ.trim() || copilotBusy) return;
    setCopilotBusy(true);
    try {
      const fallbackDiag: DiagnosticResult = l2 ?? {
        status: "MEASUREMENT_REJECTED",
        physical_evidence: {},
        model_evidence: {
          model_architecture: "OrderRF",
          model_source: "local",
          candidate_mechanisms: [],
          abstention_label: "UNAVAILABLE",
          abstention_reason: "No Layer 2 ML result",
          inference_ms: 0,
          scope_disclosure: "",
        },
        recommended_inspection: "",
      };
      const resp = await api.askDiagnosticsCopilot({
        diagnostic_result: fallbackDiag,
        question: copilotQ.trim(),
      });
      setCopilotA(
        resp.answer || resp.deterministic_fallback || resp.detail || "Copilot did not return a response.",
      );
    } catch {
      setCopilotA("Local Ollama copilot unavailable; physics ledger evidence remains complete.");
    } finally {
      setCopilotBusy(false);
    }
  };

  return (
    <div
      data-testid="two-layer-diagnostics"
      className="flex flex-col gap-2.5 flex-1 min-h-0"
    >
      {/* Layer Switcher */}
      <div
        role="tablist"
        aria-label="Diagnostic Layers"
        className="grid grid-cols-2 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)] shrink-0"
      >
        <button
          id={tab1Id}
          type="button"
          role="tab"
          data-testid="tab-layer1-physics"
          aria-selected={layer === "layer1"}
          onClick={() => setLayer("layer1")}
          className={`px-2 py-1.5 rounded-md text-[11px] font-semibold cursor-pointer transition-colors whitespace-nowrap ${
            layer === "layer1"
              ? "bg-[var(--bg-surface-solid)] text-[var(--accent-telemetry)] border border-[var(--border-hairline)]"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
          }`}
        >
          Layer 1 · Physics (ZERO ML)
        </button>

        <button
          id={tab2Id}
          type="button"
          role="tab"
          data-testid="tab-layer2-ml"
          aria-selected={layer === "layer2"}
          onClick={() => setLayer("layer2")}
          className={`px-2 py-1.5 rounded-md text-[11px] font-semibold cursor-pointer flex items-center justify-center gap-1 transition-colors whitespace-nowrap ${
            layer === "layer2"
              ? "bg-[var(--bg-surface-solid)] text-[var(--accent-degraded)] border border-[var(--border-hairline)]"
              : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] border border-transparent"
          }`}
        >
          {isLayer2Locked && <Lock className="w-3 h-3 text-rose-500 shrink-0" />}
          <span>Layer 2 · AI Prior</span>
        </button>
      </div>

      {/* Scrollable Evidence Feed */}
      <div className="flex-1 min-h-0 overflow-y-auto pr-1 flex flex-col gap-2.5">
        {layer === "layer1" ? (
          <div data-testid="panel-layer1-physics" className="flex flex-col gap-2.5">
            {/* Layer 1 Verdict Strip */}
            <div className="flex items-center justify-between gap-2 pb-1.5 border-b border-[var(--border-hairline)] text-[11px]">
              <span className="font-mono font-semibold text-[var(--accent-telemetry)] flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 shrink-0" />
                {l1.status}
              </span>
              {primarySensor && onSpotlightSensor && (
                <button
                  type="button"
                  data-testid="btn-spotlight-fault-sensor"
                  onClick={() =>
                    onSpotlightSensor(spotlightSensorId === primarySensor ? null : primarySensor)
                  }
                  className={`flex items-center gap-1 px-2 py-0.5 rounded border text-[10px] font-mono cursor-pointer ${
                    spotlightSensorId === primarySensor
                      ? "bg-rose-500 text-white border-rose-500 font-semibold"
                      : "border-[var(--border-strong)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <Crosshair className="w-3 h-3" />
                  Spotlight {primarySensor}
                </button>
              )}
            </div>

            {l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY" ? (
              <div
                data-testid="layer1-rejected-banner"
                className="hatch-lock-surface rounded-lg border border-rose-500/40 p-3 text-xs flex flex-col gap-1.5"
              >
                <div className="flex items-center gap-1.5 font-semibold text-rose-400">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  Physics Gates Withheld Spatial Fault Inference
                </div>
                <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                  Measurement validity was rejected by physical camera/anchor/texture gates. Correct acquisition conditions before interpreting fault modes.
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1 pt-1">
                    {valSummary.reasons.map((r) => (
                      <span
                        key={r}
                        className="px-1.5 py-0.5 rounded bg-rose-950/50 border border-rose-500/30 font-mono text-[10px] text-rose-300"
                      >
                        {r}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <>
                {/* Physical Indicators Ledger Rows */}
                {l1.indicators.length > 0 && (
                  <div className="divide-y divide-[var(--border-hairline)] border-y border-[var(--border-hairline)]">
                    {l1.indicators.map((ind) => (
                      <div key={ind.indicator_name} className="py-2 flex flex-col gap-0.5">
                        <div className="flex items-center justify-between gap-2 text-[11px]">
                          <span className="font-mono font-semibold text-[var(--accent-telemetry)]">
                            {ind.indicator_name}
                          </span>
                          <span className="font-mono font-semibold tabular-nums">
                            {ind.value != null
                              ? `${ind.value.toFixed(3)}${ind.uncertainty != null ? ` ±${ind.uncertainty.toFixed(3)}` : ""} ${ind.unit}`
                              : `N/A (${ind.unit})`}
                          </span>
                        </div>
                        <p className="text-[11px] text-[var(--text-secondary)] leading-snug">
                          {ind.interpretation}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {/* Physical Fault Hypotheses */}
                {l1.hypotheses.length > 0 ? (
                  <div className="flex flex-col gap-2">
                    {l1.hypotheses.map((hyp) => (
                      <div
                        key={hyp.hypothesis_id}
                        data-testid={`layer1-hypothesis-${hyp.hypothesis_id}`}
                        className="surface-elevated rounded-lg p-2.5 flex flex-col gap-1.5 text-[11px]"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-[12px]">{hyp.label}</span>
                          <span className="px-1.5 py-0.5 rounded font-mono text-[10px] border border-[var(--accent-telemetry)]/35 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]">
                            {hyp.confidence_tier}
                          </span>
                        </div>
                        {hyp.supporting_evidence.length > 0 && (
                          <div className="text-[var(--accent-valid)] space-y-0.5">
                            <span className="font-semibold">Proof:</span>{" "}
                            <span>{hyp.supporting_evidence.join(" · ")}</span>
                          </div>
                        )}
                        {hyp.contradicting_evidence.length > 0 && (
                          <div className="text-[var(--accent-degraded)] space-y-0.5">
                            <span className="font-semibold">Ruling out / Tension:</span>{" "}
                            <span>{hyp.contradicting_evidence.join(" · ")}</span>
                          </div>
                        )}
                        <div className="pt-1 border-t border-[var(--border-hairline)] text-[var(--text-secondary)] flex items-start gap-1">
                          <Wrench className="w-3 h-3 text-[var(--accent-telemetry)] shrink-0 mt-0.5" />
                          <span>
                            <strong>Verify:</strong> {hyp.required_verification}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="surface-elevated rounded-lg p-2.5 text-[11px] text-[var(--text-secondary)] flex items-center gap-2">
                    <CheckCircle2 className="w-3.5 h-3.5 text-[var(--accent-valid)] shrink-0" />
                    <span>No elevated optical spatial fault indicators against current reference.</span>
                  </div>
                )}
              </>
            )}

            {l1.caveats.length > 0 && (
              <div className="text-[10px] text-[var(--text-muted)] space-y-0.5 pt-1">
                {l1.caveats.map((c, idx) => (
                  <div key={idx}>• {c}</div>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div data-testid="panel-layer2-ml" className="flex flex-col gap-2.5">
            <div className="px-2.5 py-1.5 rounded border border-amber-500/30 bg-amber-500/10 flex flex-col gap-0.5">
              <div
                data-testid="layer2-ml-title"
                className="text-[11px] font-semibold text-amber-400"
              >
                Candidate Fault Ranking (Accelerometer-Trained Prior)
              </div>
              <div className="text-[10px] font-mono text-[var(--text-secondary)]">
                {l2?.provenance_tag || "Baseline-relative delta-order classifier"}
                {primarySensor ? ` · Channel ${primarySensor}` : ""}
              </div>
            </div>

            {isLayer2Locked || !l2 ? (
              <div
                data-testid="layer2-ml-locked-banner"
                className="hatch-lock-surface rounded-lg border border-rose-500/40 p-3.5 flex flex-col gap-2 text-xs"
              >
                <div className="flex items-center gap-2 font-semibold text-rose-400">
                  <Lock className="w-4 h-4 shrink-0" />
                  <span>Hard AI Interlock — Fault Classifier Locked</span>
                </div>
                <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">
                  {l2?.model_evidence?.abstention_reason ||
                    "MeasurementValidity gate blocked AI fault classification (REJECTED or ML_DIAGNOSTICS excluded from permitted_analyses). Optical-to-fault predictions are withheld to eliminate hallucinated classifications."}
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {valSummary.reasons.map((r) => (
                      <span
                        key={r}
                        className="px-1.5 py-0.5 rounded bg-rose-950/50 border border-rose-500/30 font-mono text-[10px] text-rose-300"
                      >
                        {r}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="surface-elevated rounded-lg p-3 flex flex-col gap-2.5 text-xs">
                <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-1.5">
                  <span className="font-mono font-semibold text-[11px]">
                    Status: {l2.status}
                  </span>
                  {l2.model_evidence?.knn_distance != null && (
                    <span className="font-mono text-[10px] text-[var(--text-muted)]">
                      kNN d={l2.model_evidence.knn_distance.toFixed(2)}
                    </span>
                  )}
                </div>

                {l2.status === "CANDIDATE_MECHANISMS" &&
                l2.model_evidence?.candidate_mechanisms?.length ? (
                  <div className="flex flex-col gap-2">
                    {l2.model_evidence.candidate_mechanisms.map((cand, i) => (
                      <div key={cand.mechanism} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className={i === 0 ? "font-semibold" : "text-[var(--text-secondary)]"}>
                            {i + 1}. {cand.label}
                          </span>
                          <span className="font-mono font-semibold tabular-nums">
                            {(cand.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                          <div
                            className="h-full rounded-full bg-[var(--accent-telemetry)]"
                            style={{ width: `${Math.min(100, cand.probability * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="flex items-start gap-2 text-[11px] text-[var(--text-secondary)]">
                    <AlertTriangle className="w-4 h-4 text-[var(--accent-degraded)] shrink-0 mt-0.5" />
                    <span>
                      {l2.model_evidence?.abstention_reason ||
                        "Ensemble withheld fault class outside calibrated order envelope."}
                    </span>
                  </div>
                )}

                <div className="pt-1.5 border-t border-[var(--border-hairline)] text-[11px] text-[var(--text-secondary)]">
                  <strong>Recommended verification:</strong> {l2.recommended_inspection}
                </div>

                {/* Optional Offline Copilot Q&A */}
                <div className="pt-2 border-t border-[var(--border-hairline)] flex flex-col gap-1.5">
                  <div className="flex items-center gap-1.5">
                    <MessageSquare className="w-3.5 h-3.5 text-[var(--accent-telemetry)] shrink-0" />
                    <input
                      type="text"
                      value={copilotQ}
                      onChange={(e) => setCopilotQ(e.target.value)}
                      onKeyDown={(e) => e.key === "Enter" && askCopilot()}
                      placeholder="Ask local Ollama triage copilot..."
                      className="flex-1 min-w-0 bg-[var(--bg-subtle)] border border-[var(--border-hairline)] rounded px-2 py-1 text-[11px]"
                    />
                    <button
                      type="button"
                      onClick={askCopilot}
                      disabled={copilotBusy || !copilotQ.trim()}
                      className="p-1.5 rounded border border-[var(--border-hairline)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 cursor-pointer"
                    >
                      {copilotBusy ? (
                        <Loader2 className="w-3 h-3 animate-spin" />
                      ) : (
                        <Send className="w-3 h-3" />
                      )}
                    </button>
                  </div>
                  {copilotA && (
                    <div className="text-[11px] text-[var(--text-secondary)] bg-[var(--bg-subtle)] rounded p-2">
                      {copilotA}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Single Concise Screening Scope Footer */}
      <div
        data-testid="diagnostic-scope-footer"
        className="pt-1.5 border-t border-[var(--border-hairline)] text-[10px] text-[var(--text-muted)] shrink-0"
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

  return (
    <div
      data-testid="repair-verification-card"
      className={`surface-card rounded-lg ${compact ? "p-2.5" : "p-3"} flex flex-col gap-2 shrink-0 border border-[var(--border-strong)]`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="text-[10px] font-mono uppercase tracking-wider text-[var(--text-muted)]">
            Before / After Repair Verification
          </div>
          <div className="text-[11px] font-mono text-[var(--text-secondary)] truncate">
            {comparison.refLabel} -&gt; {comparison.curLabel}
          </div>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <span
            data-testid="repair-outcome-tag"
            className={`px-2 py-0.5 rounded font-mono text-[10px] font-semibold border ${badgeCls}`}
          >
            {comparison.outcome}
          </span>
          {onClearReference && (
            <button
              type="button"
              data-testid="btn-clear-repair-ref"
              onClick={onClearReference}
              className="px-1.5 py-0.5 rounded border border-[var(--border-hairline)] text-[10px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-3 gap-1.5 text-[11px] font-mono">
        <div className="surface-elevated rounded p-2">
          <div className="text-[9px] text-[var(--text-muted)] uppercase">Amplitude Delta</div>
          <div className="font-semibold tabular-nums">
            {comparison.pctChange != null
              ? `${comparison.pctChange > 0 ? "+" : ""}${comparison.pctChange.toFixed(1)}%`
              : "--"}
          </div>
          <div className="text-[9px] text-[var(--text-secondary)] truncate">
            {comparison.refAmp != null && comparison.curAmp != null
              ? `${comparison.refAmp.toFixed(3)} -> ${comparison.curAmp.toFixed(3)} ${comparison.unit}`
              : comparison.unit}
          </div>
        </div>

        <div className="surface-elevated rounded p-2">
          <div className="text-[9px] text-[var(--text-muted)] uppercase">U95 &amp; Spatial MAC</div>
          <div className="font-semibold tabular-nums">
            MAC {comparison.macScore != null ? comparison.macScore.toFixed(3) : "--"}
          </div>
          <div className="text-[9px] text-[var(--text-secondary)] truncate">
            {comparison.u95Overlap == null
              ? "U95 unpaired"
              : comparison.u95Overlap
                ? `U95 Overlap${comparison.enStat != null ? ` (En=${comparison.enStat.toFixed(2)})` : ""}`
                : `Distinct >U95${comparison.enStat != null ? ` (En=${comparison.enStat.toFixed(2)})` : ""}`}
          </div>
        </div>

        <div className="surface-elevated rounded p-2">
          <div className="text-[9px] text-[var(--text-muted)] uppercase">Harmonics (dB)</div>
          <div className="font-semibold tabular-nums truncate">
            1X:{" "}
            {comparison.delta1xDb != null
              ? `${comparison.delta1xDb > 0 ? "+" : ""}${comparison.delta1xDb.toFixed(1)}`
              : "--"}
          </div>
          <div className="text-[9px] text-[var(--text-secondary)] tabular-nums truncate">
            2X:{" "}
            {comparison.delta2xDb != null
              ? `${comparison.delta2xDb > 0 ? "+" : ""}${comparison.delta2xDb.toFixed(1)} dB`
              : "--"}
          </div>
        </div>
      </div>

      <div className="text-[10px] text-[var(--text-secondary)] leading-snug">
        {comparison.outcomeReason}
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
  u95Str,
  unit,
  freqStr,
  sensors,
  spotlightSensorId,
  onSpotlightSensor,
  meshRuns,
  referenceRun,
  onSelectReferenceRun,
  repairComparison,
}) => {
  const valState = validity?.validity_state ?? "STANDBY";
  const reasons = validity?.reasons || [];
  const compromisedGate = reasons.find((r) => COMPROMISED_GATES.has(r));
  const l1Hyps = diagnosticsV2?.layer1_physics?.hypotheses || [];
  const l1Inds = diagnosticsV2?.layer1_physics?.indicators || [];
  const l2 = diagnosticsV2?.layer2_ml;
  const hasBaselineContext =
    Boolean(activeRun?.spatial_baseline_id) ||
    Boolean(referenceRun) ||
    l2?.baseline_status === "WITHIN_BASELINE";

  // Strictly gated plain-English status headline (never reports "Machine Healthy" unbaselined or compromised)
  let headline = "Ready to Inspect — Select Clip and Run Analyze Mesh";
  let headlineTone: "valid" | "degraded" | "rejected" | "neutral" = "neutral";
  let subDetail = "Run optical tracking on static or rotary footage to evaluate structural health.";

  if (activeRun) {
    if (valState === "REJECTED") {
      headline = "Measurement Rejected — Recapture Needed";
      headlineTone = "rejected";
      subDetail = `Quality gate blocked diagnostics (${reasons.join(", ") || "low tracking quality"}). Re-shoot with clearer contrast or stable camera mount.`;
    } else if (compromisedGate) {
      headline = "Measurement Degraded — Camera or Anchor Unstable";
      headlineTone = "degraded";
      subDetail = `Anchor/depth gate (${compromisedGate}) limits absolute confidence. Stabilize background anchors or confirm co-planar geometry.`;
    } else if (
      repairComparison?.outcome === "DEGRADATION_DETECTED" ||
      l1Hyps.length > 0 ||
      l2?.status === "CANDIDATE_MECHANISMS"
    ) {
      headline = "Vibration Change Detected — Inspect Machine";
      headlineTone = "degraded";
      subDetail =
        l1Hyps[0]?.label ||
        (repairComparison?.pctChange != null
          ? `Peak vibration shifted ${repairComparison.pctChange > 0 ? "+" : ""}${repairComparison.pctChange.toFixed(1)}% vs reference.`
          : "Elevated harmonic order pattern detected above baseline.");
    } else if (hasBaselineContext && validity != null) {
      headline = "Within Healthy Baseline";
      headlineTone = "valid";
      subDetail =
        repairComparison?.outcome === "REPAIR_VERIFIED"
          ? "Post-repair vibration drop confirmed outside 95% measurement uncertainty."
          : "No significant deflection surge or spatial shape deviation against healthy reference.";
    } else {
      headline = "Screening Complete — Baseline Required to Confirm Health";
      headlineTone = "neutral";
      subDetail = `Peak response measured at ${ampStr} ${unit}. Pin a healthy reference run to track changes over time.`;
    }
  }

  const p1x = l1Inds.find((i) => i.indicator_name === "order_1x_prominence_db")?.value;
  const p2x = l1Inds.find((i) => i.indicator_name === "order_2x_prominence_db")?.value;
  const domOrderText =
    p1x != null && p2x != null
      ? p2x > p1x + 3
        ? `2X harmonic dominates (${p2x.toFixed(1)} dB vs 1X ${p1x.toFixed(1)} dB)`
        : `1X fundamental dominates (${p1x.toFixed(1)} dB)`
      : activeOds
        ? `Dominant ODS peak at ${activeOds.frequency_hz.toFixed(2)} Hz`
        : "Peak frequency tracked across active targets";

  const hotspotSpec = sensors.find((s) => s.sensor_id === hotspotSensorId);
  const hotspotDisplay = hotspotSpec?.label ? `${hotspotSensorId} (${hotspotSpec.label})` : hotspotSensorId;

  const recommendedCheck =
    valState === "REJECTED"
      ? "Improve target contrast/lighting or stabilize the static reference anchor, then recapture footage."
      : l1Hyps[0]?.required_verification ||
        l2?.recommended_inspection ||
        "Save a healthy baseline snapshot and verify fastener torque, shaft alignment, and rotor balance physically.";

  const cardToneCls =
    headlineTone === "rejected"
      ? "border-rose-500/45 bg-rose-500/10"
      : headlineTone === "degraded"
        ? "border-amber-500/45 bg-amber-500/10"
        : headlineTone === "valid"
          ? "border-emerald-500/45 bg-emerald-500/10"
          : "border-[var(--border-strong)] surface-card";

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
      <div className="surface-card rounded-lg px-2.5 py-2 flex items-center justify-between gap-2 text-[11px]">
        <span className="font-mono text-[10px] uppercase text-[var(--text-muted)] shrink-0">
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
          className="flex-1 min-w-0 font-mono text-[11px] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
        >
          <option value="">None (current run only)</option>
          {otherRuns.map((r) => (
            <option key={r.run_id} value={r.run_id}>
              {r.run_id} ({r.validity?.validity_state || "DEGRADED"})
            </option>
          ))}
        </select>
      </div>

      {/* Status Headline & Trust Check */}
      <div data-testid="operator-status-card" className={`rounded-lg border p-3 flex flex-col gap-1.5 ${cardToneCls}`}>
        <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-[var(--text-secondary)]">
          <span>OPERATOR STATUS</span>
          <span>
            {valState} · {validity?.calibration_state === "PIXEL_ONLY" ? "px (Uncalibrated)" : `${unit} Calibrated`}
          </span>
        </div>
        <div data-testid="operator-status-headline" className={`text-sm font-semibold leading-snug ${titleToneCls}`}>
          {headline}
        </div>
        <p className="text-[11px] text-[var(--text-secondary)] leading-relaxed">{subDetail}</p>
      </div>

      {/* 3-Step Maintenance Action Card */}
      {activeRun && (
        <div
          data-testid="operator-maintenance-steps"
          className="surface-card rounded-lg p-3 flex flex-col gap-2.5 text-xs"
        >
          <div className="flex flex-col gap-0.5 pb-2 border-b border-[var(--border-hairline)]">
            <span className="text-[10px] font-mono uppercase text-[var(--accent-telemetry)] font-semibold">
              1. What Changed
            </span>
            <span className="text-[11px] text-[var(--text-primary)] leading-snug">
              Peak deflection {ampStr} {u95Str ? `${u95Str} ` : ""}
              {unit} at {freqStr}. {domOrderText}
              {repairComparison?.pctChange != null
                ? ` (${repairComparison.pctChange > 0 ? "+" : ""}${repairComparison.pctChange.toFixed(1)}% vs reference).`
                : activeOds?.amplitude_ratio_vs_baseline != null
                  ? ` (${activeOds.amplitude_ratio_vs_baseline.toFixed(2)}x vs baseline).`
                  : "."}
            </span>
          </div>

          <div className="flex items-center justify-between gap-2 pb-2 border-b border-[var(--border-hairline)]">
            <div className="flex flex-col gap-0.5 min-w-0">
              <span className="text-[10px] font-mono uppercase text-[var(--accent-telemetry)] font-semibold">
                2. Where It Is Flexing
              </span>
              <span className="text-[11px] text-[var(--text-primary)] truncate">
                Hotspot sensor: <strong>{hotspotDisplay}</strong>
              </span>
            </div>
            {hotspotSensorId !== "--" && (
              <button
                type="button"
                data-testid="btn-operator-spotlight"
                onClick={() =>
                  onSpotlightSensor(spotlightSensorId === hotspotSensorId ? null : hotspotSensorId)
                }
                className={`px-2 py-1 rounded border text-[10px] font-mono flex items-center gap-1 shrink-0 cursor-pointer ${
                  spotlightSensorId === hotspotSensorId
                    ? "bg-rose-500 text-white border-rose-500 font-semibold"
                    : "border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-primary)]"
                }`}
              >
                <Crosshair className="w-3 h-3" />
                Spotlight on Machine
              </button>
            )}
          </div>

          <div className="flex flex-col gap-1">
            <span className="text-[10px] font-mono uppercase text-[var(--accent-telemetry)] font-semibold">
              3. Recommended Physical Check
            </span>
            <p className="text-[11px] text-[var(--text-primary)] leading-relaxed">{recommendedCheck}</p>
            <p className="text-[10px] text-[var(--text-muted)]">
              Optical vibration screening only — confirm candidate findings physically.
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
