"use client";

import React, { useId, useState } from "react";
import type {
  MeasurementValidityV2,
  TwoLayerDiagnosticResultV2,
} from "@/lib/types";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";

interface TwoLayerDiagnosticSectionProps {
  diagnosticsV2: TwoLayerDiagnosticResultV2;
  validityV2?: MeasurementValidityV2 | null;
  compact?: boolean;
}

function renderDeltaRow(label: string, valueDb: number | null | undefined, accentHex: string) {
  const hasVal = typeof valueDb === "number" && Number.isFinite(valueDb);
  const clamped = hasVal ? Math.max(-24, Math.min(24, valueDb as number)) : 0;
  const pct = hasVal ? Math.min(100, (Math.abs(clamped) / 24) * 100) : 0;
  return (
    <div className="flex flex-col gap-1">
      <div className="flex items-center justify-between text-xs">
        <span className="text-zinc-300 font-medium">{label}</span>
        <span className="font-mono tabular-nums font-medium text-zinc-200">
          {hasVal ? `${(valueDb as number) >= 0 ? "+" : ""}${(valueDb as number).toFixed(1)} dB` : "--"}
        </span>
      </div>
      <div className="h-1.5 bg-[#09090b] border border-white/[0.08] rounded-full overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{
            width: `${pct}%`,
            backgroundColor: hasVal && (valueDb as number) >= 0 ? accentHex : "#52525b",
            opacity: hasVal ? 0.9 : 0.3,
          }}
        />
      </div>
    </div>
  );
}

export const TwoLayerDiagnosticSection: React.FC<TwoLayerDiagnosticSectionProps> = ({
  diagnosticsV2,
  validityV2,
  compact = false,
}) => {
  const [activeTab, setActiveTab] = useState<"layer1" | "layer2">("layer1");
  const tab1Id = useId();
  const tab2Id = useId();

  const l1 = diagnosticsV2.layer1_physics;
  const l2 = diagnosticsV2.layer2_ml;
  const valSummary = (validityV2 ?? diagnosticsV2.validity_summary ?? {}) as Partial<MeasurementValidityV2>;

  const valState = valSummary.validity_state || "DEGRADED";
  const permitted = Array.isArray(valSummary.permitted_analyses)
    ? valSummary.permitted_analyses
    : [];
  const mlPermitted = permitted.includes("ML_DIAGNOSTICS");
  const isLayer2Locked =
    valState === "REJECTED" ||
    !mlPermitted ||
    l2?.status === "MEASUREMENT_REJECTED";

  const onTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft" || e.key === "Home" || e.key === "End") {
      e.preventDefault();
      setActiveTab((prev) => {
        if (e.key === "Home") return "layer1";
        if (e.key === "End") return "layer2";
        return prev === "layer1" ? "layer2" : "layer1";
      });
    }
  };

  const l1Tone =
    l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY"
      ? "border-rose-500/30 bg-rose-500/[0.06] text-rose-300"
      : l1.status === "EVIDENCE_AVAILABLE"
        ? "border-sky-500/30 bg-sky-500/[0.06] text-sky-300"
        : l1.status === "SINGLE_CHANNEL_LIMITED"
          ? "border-amber-500/30 bg-amber-500/[0.06] text-amber-300"
          : "border-emerald-500/25 bg-emerald-500/[0.06] text-emerald-300";

  return (
    <div data-testid="two-layer-diagnostics" className="flex flex-col gap-4">
      {/* Accessible Single-Row Tablist with Underline Indicator */}
      <div
        role="tablist"
        aria-label="Two-layer optical diagnostic evidence"
        onKeyDown={onTabKeyDown}
        className="flex items-center border-b border-white/[0.08] overflow-x-auto"
      >
        <button
          id={tab1Id}
          type="button"
          role="tab"
          data-testid="tab-layer1-physics"
          aria-selected={activeTab === "layer1"}
          onClick={() => setActiveTab("layer1")}
          className={`relative px-4 py-2.5 text-xs font-semibold whitespace-nowrap cursor-pointer transition ${
            activeTab === "layer1"
              ? "text-sky-300 after:content-[''] after:absolute after:inset-x-0 after:bottom-0 after:border-b-[3px] after:border-sky-400"
              : "text-zinc-400 hover:text-zinc-200"
          }`}
        >
          Layer 1: Measured Optical Spatial Physics
        </button>

        <button
          id={tab2Id}
          type="button"
          role="tab"
          data-testid="tab-layer2-ml"
          aria-selected={activeTab === "layer2"}
          onClick={() => setActiveTab("layer2")}
          className={`relative px-4 py-2.5 text-xs font-semibold whitespace-nowrap flex items-center gap-1.5 cursor-pointer transition ${
            activeTab === "layer2"
              ? "text-amber-300 after:content-[''] after:absolute after:inset-x-0 after:bottom-0 after:border-b-[3px] after:border-amber-400"
              : "text-zinc-400 hover:text-zinc-200"
          }`}
        >
          {isLayer2Locked && <Lock className="w-3 h-3 text-rose-400 shrink-0" />}
          Layer 2: Single-Channel Order ML (Accelerometer-Trained Prior)
        </button>
      </div>

      {/* TAB 1 PANEL: Layer 1 Spatial Physics */}
      <div
        role="tabpanel"
        aria-labelledby={tab1Id}
        hidden={activeTab !== "layer1"}
        tabIndex={activeTab === "layer1" ? 0 : undefined}
      >
        {activeTab === "layer1" && (
          <div data-testid="panel-layer1-physics" className="flex flex-col gap-4">
            {/* Layer 1 Provenance & Verdict Banner */}
            <div className={`p-3.5 rounded-xl border flex flex-wrap items-center justify-between gap-2 text-xs ${l1Tone}`}>
              <div className="flex items-center gap-2 font-semibold">
                <Activity className="w-4 h-4 shrink-0" />
                <span>Direct Optical Multichannel Spatial Physics · {l1.status}</span>
              </div>
              <span className="px-2 py-0.5 rounded bg-black/30 border border-white/[0.1] font-mono text-[10px]">
                Zero ML Weights
              </span>
            </div>

            {l1.status === "INSUFFICIENT_MEASUREMENT_VALIDITY" ? (
              <div
                data-testid="layer1-rejected-banner"
                className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-xs text-rose-200 flex flex-col gap-2"
              >
                <div className="flex items-center gap-2 font-semibold text-rose-300">
                  <ShieldAlert className="w-4 h-4 shrink-0" />
                  Measurement Validity Gate Rejected Fault Screening
                </div>
                <p className="text-zinc-300 leading-relaxed">
                  Physical metrology gates blocked spatial fault inference. Address the gated checks below before interpreting spatial mechanics:
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                    {valSummary.reasons.map((r) => (
                      <span key={r} className="px-2 py-0.5 rounded bg-rose-950/60 border border-rose-500/30">
                        {r}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <>
                {/* Measured Physical Indicators */}
                {l1.indicators.length > 0 && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                    {l1.indicators.map((ind) => (
                      <div
                        key={ind.indicator_name}
                        className="p-3 bg-[#161920] border border-white/[0.08] rounded-xl text-xs flex flex-col gap-1.5"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono text-sky-300 font-semibold">
                            {ind.indicator_name}
                          </span>
                          <span className="font-mono text-white font-semibold tabular-nums">
                            {ind.value != null
                              ? `${ind.value.toFixed(3)}${ind.uncertainty != null ? ` ±${ind.uncertainty.toFixed(3)}` : ""} ${ind.unit}`
                              : `N/A (${ind.unit})`}
                          </span>
                        </div>
                        <p className="text-zinc-300 leading-relaxed text-[11px]">
                          {ind.interpretation}
                        </p>
                      </div>
                    ))}
                  </div>
                )}

                {/* Physical Fault Hypotheses (Support & Contradict Transparency) */}
                {l1.hypotheses.length > 0 ? (
                  <div className="flex flex-col gap-2.5">
                    {l1.hypotheses.map((hyp) => (
                      <div
                        key={hyp.hypothesis_id}
                        data-testid={`layer1-hypothesis-${hyp.hypothesis_id}`}
                        className="p-4 rounded-xl bg-[#161920] border border-sky-500/25 flex flex-col gap-2.5 text-xs"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-semibold text-white text-sm">
                            {hyp.label}
                          </span>
                          <span
                            className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-semibold border ${
                              hyp.confidence_tier === "HIGH"
                                ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                                : hyp.confidence_tier === "MODERATE"
                                  ? "bg-sky-500/15 text-sky-300 border-sky-500/30"
                                  : "bg-amber-500/15 text-amber-300 border-amber-500/30"
                            }`}
                          >
                            {hyp.confidence_tier} CONFIDENCE
                          </span>
                        </div>

                        {hyp.supporting_evidence.length > 0 && (
                          <div className="text-[11px] text-emerald-300/90 flex flex-col gap-1">
                            <span className="font-semibold text-emerald-400">Supporting:</span>
                            <ul className="list-disc pl-4 space-y-0.5">
                              {hyp.supporting_evidence.map((s, i) => (
                                <li key={i}>{s}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        {hyp.contradicting_evidence.length > 0 && (
                          <div className="text-[11px] text-amber-300/90 flex flex-col gap-1">
                            <span className="font-semibold text-amber-400">Contradicting / Tension:</span>
                            <ul className="list-disc pl-4 space-y-0.5">
                              {hyp.contradicting_evidence.map((c, i) => (
                                <li key={i}>{c}</li>
                              ))}
                            </ul>
                          </div>
                        )}

                        <div className="pt-2 border-t border-white/[0.06] text-[11px] text-zinc-300 flex items-center gap-1.5">
                          <Wrench className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                          <span>
                            <strong>Verify physically:</strong> {hyp.required_verification}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="p-4 rounded-xl bg-[#161920] border border-white/[0.08] text-xs text-zinc-300 flex items-center gap-2">
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    <span>No elevated spatial fault hypotheses triggered relative to current optical baseline.</span>
                  </div>
                )}
              </>
            )}

            {l1.caveats.length > 0 && (
              <div className="p-3 rounded-lg bg-[#09090b]/70 border border-white/[0.08] text-[11px] text-zinc-400 flex flex-col gap-1">
                <span className="font-semibold text-zinc-300">Physical Metrology Caveats</span>
                <ul className="list-disc pl-4 space-y-0.5">
                  {l1.caveats.map((cav, idx) => (
                    <li key={idx}>{cav}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </div>

      {/* TAB 2 PANEL: Layer 2 Single-Channel Order ML (Locked unless permitted) */}
      <div
        role="tabpanel"
        aria-labelledby={tab2Id}
        hidden={activeTab !== "layer2"}
        tabIndex={activeTab === "layer2" ? 0 : undefined}
      >
        {activeTab === "layer2" && (
          <div data-testid="panel-layer2-ml" className="flex flex-col gap-4">
            {/* Explicit Domain Provenance Banner */}
            <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/25 text-[11px] text-amber-200 flex flex-wrap items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 font-medium">
                <Sparkles className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                {l2?.provenance_tag || "Accelerometer-Trained Order Classifier (Domain-Transferred Prior)"}
              </span>
              {l2?.primary_sensor_id && (
                <span className="font-mono text-zinc-200">
                  Primary Channel: {l2.primary_sensor_id}
                </span>
              )}
            </div>

            {isLayer2Locked || !l2 ? (
              <div
                data-testid="layer2-ml-locked-banner"
                className="p-5 rounded-xl bg-rose-500/10 border border-rose-500/30 flex flex-col gap-2.5 text-xs"
              >
                <div className="flex items-center gap-2 font-semibold text-rose-300 text-sm">
                  <Lock className="w-4 h-4 shrink-0" />
                  Layer 2 Order ML Locked — Abstaining
                </div>
                <p className="text-zinc-200 leading-relaxed">
                  {l2?.model_evidence?.abstention_reason ||
                    "MeasurementValidity blocked single-channel ML fault classification (validity_state=REJECTED or ML_DIAGNOSTICS absent from permitted_analyses). Fault predictions are withheld to prevent spurious classifications."}
                </p>
                {Array.isArray(valSummary.reasons) && valSummary.reasons.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 font-mono text-[10px]">
                    {valSummary.reasons.map((r) => (
                      <span
                        key={r}
                        className="px-2 py-0.5 rounded bg-rose-950/60 border border-rose-500/30 text-rose-200"
                      >
                        {r}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className={`grid grid-cols-1 ${compact ? "gap-4" : "lg:grid-cols-2 gap-4"}`}>
                {/* Physical Order Deltas fed to Ensemble */}
                <div className="p-4 bg-[#161920] border border-white/[0.08] rounded-xl flex flex-col gap-2.5">
                  <div className="flex items-center justify-between border-b border-white/[0.06] pb-2">
                    <span className="text-xs font-semibold text-white">
                      Single-Channel Order Deltas
                    </span>
                    <span className="px-2 py-0.5 rounded bg-[#09090b] font-mono text-[10px] text-sky-300">
                      {l2.physical_evidence?.observability_tier || "UNOBSERVABLE"}
                    </span>
                  </div>
                  {renderDeltaRow("Δ1X (Shaft)", l2.physical_evidence?.delta_1x_db, "#38bdf8")}
                  {renderDeltaRow("Δ2X (Alignment)", l2.physical_evidence?.delta_2x_db, "#f59e0b")}
                  {renderDeltaRow("Δ3X (Harmonic)", l2.physical_evidence?.delta_3x_db, "#fb7185")}
                  {renderDeltaRow(
                    "ΔHalf-Orders",
                    l2.physical_evidence?.delta_half_orders_db,
                    "#a78bfa",
                  )}
                  {renderDeltaRow(
                    "ΔBroadband",
                    l2.physical_evidence?.delta_broadband_db,
                    "#71717a",
                  )}
                </div>

                {/* Ensemble Candidates / Abstention */}
                <div className="p-4 bg-[#161920] border border-white/[0.08] rounded-xl flex flex-col gap-3 text-xs">
                  <div className="flex items-center justify-between border-b border-white/[0.06] pb-2">
                    <span className="font-semibold text-white flex items-center gap-1.5">
                      <ShieldCheck className="w-3.5 h-3.5 text-amber-400" />
                      Status: {l2.status}
                    </span>
                    {l2.model_evidence?.knn_distance != null && (
                      <span className="font-mono text-[10px] text-zinc-400">
                        kNN d={l2.model_evidence.knn_distance.toFixed(2)}
                      </span>
                    )}
                  </div>

                  {l2.status === "CANDIDATE_MECHANISMS" &&
                  l2.model_evidence?.candidate_mechanisms?.length ? (
                    <div className="flex flex-col gap-2">
                      {l2.model_evidence.candidate_mechanisms.map((c, idx) => (
                        <div key={c.mechanism} className="flex flex-col gap-1">
                          <div className="flex justify-between">
                            <span className={idx === 0 ? "text-white font-semibold" : "text-zinc-300"}>
                              {idx + 1}. {c.label}
                            </span>
                            <span className="font-mono font-semibold text-zinc-100 tabular-nums">
                              {(c.probability * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2 bg-[#09090b] border border-white/[0.08] rounded-full overflow-hidden">
                            <div
                              className="h-full rounded-full bg-sky-400"
                              style={{ width: `${Math.min(100, c.probability * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="p-3 rounded-lg bg-black/30 border border-white/[0.08] text-zinc-300 flex items-start gap-2">
                      <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                      <span>
                        {l2.model_evidence?.abstention_reason ||
                          "No single-channel ML fault mechanism emitted."}
                      </span>
                    </div>
                  )}

                  <p className="text-[11px] text-zinc-400 leading-relaxed border-t border-white/[0.06] pt-2">
                    <strong className="text-zinc-200">Recommended check:</strong>{" "}
                    {l2.recommended_inspection}
                  </p>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
