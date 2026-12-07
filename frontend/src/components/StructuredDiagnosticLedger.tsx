"use client";

import React, { useId, useState } from "react";
import type {
  DiagnosticResult,
  MeasurementValidityV2,
  TwoLayerDiagnosticResultV2,
} from "@/lib/types";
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
            <div className="px-2.5 py-1.5 rounded border border-amber-500/30 bg-amber-500/10 text-[10px] font-mono text-amber-400">
              {l2?.provenance_tag || "Accelerometer-Trained Order Classifier (Prior)"}
              {primarySensor ? ` · Channel ${primarySensor}` : ""}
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
    </div>
  );
};
