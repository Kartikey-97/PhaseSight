"use client";

import React, { useEffect, useMemo, useState } from "react";
import type {
  MeasurementValidityV2,
  MeshSensorSummaryEntryV2,
  OdsQueryResponseV2,
  OdsResultV2,
} from "@/lib/types";
import { Activity, Pause, Play, Radio, ShieldAlert } from "lucide-react";

interface SpatialOdsViewProps {
  previewImageBase64?: string | null;
  nativeWidth: number;
  nativeHeight: number;
  sensors: MeshSensorSummaryEntryV2[];
  odsResults: OdsResultV2[];
  activeOdsQuery?: OdsQueryResponseV2 | null;
  odsUnits?: "mm" | "px" | null;
  validity?: MeasurementValidityV2 | null;
  baselineOds?: OdsResultV2 | null;
  onQueryOds?: (freqHz: number, referenceSensorId?: string | null) => void;
  isQueryingOds?: boolean;
}

export const SpatialOdsView: React.FC<SpatialOdsViewProps> = ({
  previewImageBase64,
  nativeWidth,
  nativeHeight,
  sensors,
  odsResults,
  activeOdsQuery,
  odsUnits,
  validity,
  baselineOds,
  onQueryOds,
  isQueryingOds = false,
}) => {
  const activeOds: OdsResultV2 | null =
    activeOdsQuery?.ods ?? odsResults[0] ?? null;

  const [animateMode, setAnimateMode] = useState<boolean>(false);
  const [exaggerationGain, setExaggerationGain] = useState<number>(20);
  const [animPhaseRad, setAnimPhaseRad] = useState<number>(0);
  const [hoveredSensorId, setHoveredSensorId] = useState<string | null>(null);
  const [selectedRefSensorId, setSelectedRefSensorId] = useState<string>("");
  const effectiveRefSensorId =
    selectedRefSensorId && activeOds?.sensor_ids.includes(selectedRefSensorId)
      ? selectedRefSensorId
      : activeOds?.reference_sensor_id || "";

  // Animate discrete wireframe phase respecting prefers-reduced-motion
  useEffect(() => {
    if (!animateMode) {
      return;
    }
    const reduced =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    if (reduced) return;

    let raf = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const elapsedSec = (now - start) / 1000;
      setAnimPhaseRad((elapsedSec * Math.PI * 2) % (Math.PI * 2));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [animateMode]);

  const effectiveAnimPhaseRad = animateMode ? animPhaseRad : 0;

  const sensorById = useMemo(() => {
    const map = new Map<string, MeshSensorSummaryEntryV2>();
    for (const s of sensors) {
      map.set(s.spec.sensor_id, s);
    }
    return map;
  }, [sensors]);

  const isRejected = validity?.validity_state === "REJECTED";
  const maxAmp = useMemo(() => {
    if (!activeOds || activeOds.amplitudes.length === 0) return 1;
    const m = Math.max(...activeOds.amplitudes.filter((a) => Number.isFinite(a)), 0);
    return m > 1e-12 ? m : 1;
  }, [activeOds]);

  const arrowMaxLenPx = Math.max(36, Math.min(nativeWidth, nativeHeight) * 0.14);
  const unitSuffix = odsUnits || "px";

  // Build discrete wireframe coordinates ONLY between valid placed target sensors (no pixel interpolation)
  const wireframeNodes = useMemo(() => {
    if (!activeOds) return [];
    const nodes: Array<{
      sensor_id: string;
      x0: number;
      y0: number;
      dx: number;
      dy: number;
      amp: number;
      phaseDeg: number;
      phaseUncDeg: number | null;
      coherence: number;
      valid: boolean;
      reason: string;
    }> = [];

    activeOds.sensor_ids.forEach((sid, idx) => {
      const entry = sensorById.get(sid);
      if (!entry) return;
      const [cx, cy] = entry.spec.ref_center_px;
      const amp = activeOds.amplitudes[idx] ?? 0;
      const phaseDeg = activeOds.phases_deg[idx] ?? 0;
      const phaseUncDeg = activeOds.phase_unc_deg[idx] ?? null;
      const coh = activeOds.coherences[idx] ?? 0;
      const valid = Boolean(activeOds.valid_mask[idx]) && entry.spec.dof_mode !== "REJECTED";

      // Arrow projection angle uses relative phase; scale proportionally to normalized amplitude
      const normLen = (amp / maxAmp) * arrowMaxLenPx * (animateMode ? exaggerationGain / 20 : 1);
      const rad = (phaseDeg * Math.PI) / 180;
      const osc = animateMode ? Math.cos(effectiveAnimPhaseRad + rad) : Math.cos(rad);
      const sinComp = animateMode ? Math.sin(effectiveAnimPhaseRad + rad) : Math.sin(rad);

      let reason = "";
      if (entry.spec.dof_mode === "REJECTED") {
        reason = entry.texture_score?.classification || "Sensor REJECTED";
      } else if (!activeOds.valid_mask[idx]) {
        reason = `Masked at ${activeOds.frequency_hz.toFixed(2)} Hz (coherence γ²=${coh.toFixed(2)})`;
      } else {
        reason = `Valid · γ²=${coh.toFixed(3)}`;
      }

      nodes.push({
        sensor_id: sid,
        x0: cx,
        y0: cy,
        dx: animateMode ? osc * normLen * 0.45 : Math.cos(rad) * normLen,
        dy: animateMode ? -sinComp * normLen * 0.45 : -Math.sin(rad) * normLen,
        amp,
        phaseDeg,
        phaseUncDeg,
        coherence: coh,
        valid,
        reason,
      });
    });
    return nodes;
  }, [activeOds, sensorById, maxAmp, arrowMaxLenPx, animateMode, exaggerationGain, effectiveAnimPhaseRad]);

  const validWireNodes = wireframeNodes.filter((n) => n.valid);
  const hoveredInfo =
    wireframeNodes.find((n) => n.sensor_id === hoveredSensorId) || null;
  const hoveredRaw = hoveredSensorId ? sensorById.get(hoveredSensorId) : null;

  return (
    <div
      data-testid="spatial-ods-view"
      className="bg-[#111317] border border-white/[0.08] rounded-xl p-4 flex flex-col gap-3.5"
    >
      {/* Header + Honest Discrete-Point Label */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
        <div className="flex flex-col gap-0.5">
          <h3 className="text-xs font-semibold text-white flex items-center gap-2">
            <Radio className="w-3.5 h-3.5 text-sky-400 shrink-0" />
            Spatial Operational Deflection Shape (ODS)
          </h3>
          <span
            data-testid="ods-honesty-caption"
            className="text-[11px] font-mono text-amber-300/90"
          >
            Discrete-Point ODS Visualization (Exaggerated {animateMode ? exaggerationGain : 1}× — No Spatial Interpolation)
          </span>
        </div>

        {/* Animation & Gain Controls */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {odsResults.length > 0 && (
            <div className="flex flex-wrap items-center gap-1">
              {odsResults.map((ods) => {
                const isActive =
                  activeOds && Math.abs(ods.frequency_hz - activeOds.frequency_hz) < 0.05;
                return (
                  <button
                    key={ods.frequency_hz}
                    type="button"
                    data-testid={`ods-freq-chip-${ods.frequency_hz.toFixed(1)}`}
                    disabled={!onQueryOds || isQueryingOds}
                    onClick={() => onQueryOds?.(ods.frequency_hz, effectiveRefSensorId || null)}
                    className={`px-2 py-1 rounded font-mono text-[11px] border transition cursor-pointer ${
                      isActive
                        ? "bg-sky-500/20 text-sky-300 border-sky-400"
                        : "bg-[#161920] text-zinc-300 border-white/[0.08] hover:border-white/[0.2]"
                    }`}
                  >
                    {ods.frequency_hz.toFixed(2)} Hz
                  </button>
                );
              })}
            </div>
          )}

          {activeOds && onQueryOds && (
            <select
              aria-label="Reference sensor for ODS phase"
              value={effectiveRefSensorId}
              onChange={(e) => {
                const nextRef = e.target.value;
                setSelectedRefSensorId(nextRef);
                onQueryOds(activeOds.frequency_hz, nextRef);
              }}
              className="bg-[#161920] border border-white/[0.1] rounded px-2 py-1 font-mono text-[11px] text-zinc-200"
            >
              {activeOds.sensor_ids.map((sid) => (
                <option key={sid} value={sid}>
                  Ref: {sid}
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            data-testid="btn-toggle-ods-anim"
            disabled={!activeOds || isRejected}
            onClick={() => setAnimateMode((prev) => !prev)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded border text-[11px] font-medium cursor-pointer disabled:opacity-40 ${
              animateMode
                ? "bg-sky-500/20 text-sky-300 border-sky-500/40"
                : "bg-[#161920] text-zinc-200 border-white/[0.1] hover:bg-white/[0.06]"
            }`}
          >
            {animateMode ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {animateMode ? "Stop Wireframe" : "Animate Mode Shape"}
          </button>

          {animateMode && (
            <select
              aria-label="Exaggeration gain"
              value={exaggerationGain}
              onChange={(e) => setExaggerationGain(Number(e.target.value))}
              className="bg-[#161920] border border-white/[0.1] rounded px-1.5 py-1 font-mono text-[11px] text-amber-300"
            >
              <option value={10}>10×</option>
              <option value={20}>20×</option>
              <option value={50}>50×</option>
            </select>
          )}
        </div>
      </div>

      {/* Interactive SVG Overlay Stage */}
      <div
        style={{ aspectRatio: `${nativeWidth} / ${nativeHeight}` }}
        className="relative w-full bg-[#070A0F] border border-white/[0.08] rounded-lg overflow-hidden"
      >
        {previewImageBase64 && (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={
              previewImageBase64.startsWith("data:")
                ? previewImageBase64
                : `data:image/png;base64,${previewImageBase64}`
            }
            alt="Machine reference frame with discrete virtual sensor vectors"
            className="absolute inset-0 w-full h-full object-contain opacity-80"
          />
        )}

        <svg
          role="img"
          aria-label="Discrete point ODS phasor vectors on virtual sensors"
          viewBox={`0 0 ${nativeWidth} ${nativeHeight}`}
          className="absolute inset-0 w-full h-full"
        >
          <defs>
            <marker
              id="ods-arrow-sky"
              markerWidth="8"
              markerHeight="8"
              refX="6"
              refY="3"
              orient="auto"
            >
              <path d="M0,0 L0,6 L6,3 z" fill="#38bdf8" />
            </marker>
          </defs>

          {/* Exaggerated Discrete Structural Wireframe Skeleton (No heatmap fill!) */}
          {animateMode && validWireNodes.length >= 2 && (
            <g>
              {validWireNodes.slice(0, -1).map((n, idx) => {
                const next = validWireNodes[idx + 1];
                return (
                  <React.Fragment key={`wire-${n.sensor_id}`}>
                    {/* Equilibrium ghost segment */}
                    <line
                      x1={n.x0}
                      y1={n.y0}
                      x2={next.x0}
                      y2={next.y0}
                      stroke="rgba(161, 161, 170, 0.35)"
                      strokeWidth={Math.max(1, nativeWidth / 500)}
                      strokeDasharray="4 4"
                    />
                    {/* Animated discrete deflected skeleton line */}
                    <line
                      x1={n.x0 + n.dx}
                      y1={n.y0 + n.dy}
                      x2={next.x0 + next.dx}
                      y2={next.y0 + next.dy}
                      stroke="#38bdf8"
                      strokeOpacity={0.85}
                      strokeWidth={Math.max(2, nativeWidth / 360)}
                    />
                  </React.Fragment>
                );
              })}
            </g>
          )}

          {/* Render EVERY sensor explicitly (Targets, Anchors, and Grey Crossed-Out Rejected nodes) */}
          {sensors.map((entry) => {
            const spec = entry.spec;
            const [cx, cy] = spec.ref_center_px;
            const odsIdx = activeOds ? activeOds.sensor_ids.indexOf(spec.sensor_id) : -1;
            const node = wireframeNodes.find((n) => n.sensor_id === spec.sensor_id);
            const rBase = Math.max(6, nativeWidth / 110);

            const hasRejectedTexture =
              entry.texture_score?.classification?.startsWith("REJECTED_") === true;
            const hasZeroValidFrames = entry.valid_frame_fraction <= 0;
            const isExplicitlyRejected =
              spec.dof_mode === "REJECTED" || hasRejectedTexture || hasZeroValidFrames;

            const isNodeInvalid =
              isExplicitlyRejected ||
              (spec.role === "TARGET" &&
                (isRejected || (odsIdx >= 0 && !node?.valid)));

            if (isNodeInvalid) {
              const reasonText =
                spec.role === "STATIC_ANCHOR"
                  ? `Anchor ${spec.sensor_id} REJECTED — ${entry.texture_score?.classification || spec.dof_mode} (${(entry.valid_frame_fraction * 100).toFixed(0)}% valid frames)`
                  : node?.reason ||
                    entry.unobservable_axis_reason ||
                    entry.texture_score?.classification ||
                    "Rejected / Incoherent channel";
              const statusSuffix = isExplicitlyRejected ? "REJECTED" : "MASKED";
              return (
                <g
                  key={spec.sensor_id}
                  data-testid={`ods-node-rejected-${spec.sensor_id}`}
                  onMouseEnter={() => setHoveredSensorId(spec.sensor_id)}
                  onMouseLeave={() => setHoveredSensorId(null)}
                  className="cursor-pointer"
                >
                  <title>{reasonText}</title>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={rBase + 2}
                    fill="rgba(39, 39, 42, 0.85)"
                    stroke="#71717a"
                    strokeWidth={Math.max(1.5, nativeWidth / 420)}
                  />
                  <line
                    x1={cx - rBase}
                    y1={cy - rBase}
                    x2={cx + rBase}
                    y2={cy + rBase}
                    stroke="#a1a1aa"
                    strokeWidth={Math.max(2, nativeWidth / 380)}
                  />
                  <line
                    x1={cx - rBase}
                    y1={cy + rBase}
                    x2={cx + rBase}
                    y2={cy - rBase}
                    stroke="#a1a1aa"
                    strokeWidth={Math.max(2, nativeWidth / 380)}
                  />
                  <text
                    x={cx + rBase + 5}
                    y={cy + 3}
                    fill="#a1a1aa"
                    fontSize={Math.max(11, nativeWidth / 64)}
                    fontFamily="var(--font-mono)"
                  >
                    {spec.sensor_id} ({statusSuffix})
                  </text>
                </g>
              );
            }

            if (spec.role === "STATIC_ANCHOR") {
              const color = entry.contaminated_anchor ? "#fb7185" : "#f59e0b";
              return (
                <g
                  key={spec.sensor_id}
                  onMouseEnter={() => setHoveredSensorId(spec.sensor_id)}
                  onMouseLeave={() => setHoveredSensorId(null)}
                  className="cursor-pointer"
                >
                  <title>
                    {`Anchor ${spec.sensor_id} (${spec.plane_relation})${entry.contaminated_anchor ? " — CONTAMINATED" : ""}`}
                  </title>
                  <rect
                    x={cx - rBase}
                    y={cy - rBase}
                    width={rBase * 2}
                    height={rBase * 2}
                    fill="rgba(9, 9, 11, 0.75)"
                    stroke={color}
                    strokeWidth={Math.max(1.5, nativeWidth / 420)}
                  />
                  <text
                    x={cx + rBase + 4}
                    y={cy + 3}
                    fill={color}
                    fontSize={Math.max(11, nativeWidth / 64)}
                    fontFamily="var(--font-mono)"
                  >
                    {spec.sensor_id}
                  </text>
                </g>
              );
            }

            // Valid TARGET ODS node with phasor arrow + uncertainty arc + optional ghost baseline ring
            const dx = node?.dx ?? 0;
            const dy = node?.dy ?? 0;
            const baseIdx = baselineOds
              ? baselineOds.sensor_ids.indexOf(spec.sensor_id)
              : -1;
            const baseAmpPx =
              baseIdx >= 0 && baselineOds
                ? ((baselineOds.amplitudes[baseIdx] ?? 0) / maxAmp) * arrowMaxLenPx
                : null;

            // Phase uncertainty cone arc
            const uncDeg = node?.phaseUncDeg ?? null;
            let wedgePath: string | null = null;
            if (node && uncDeg != null && uncDeg > 0 && uncDeg < 175) {
              const radCenter = (node.phaseDeg * Math.PI) / 180;
              const uncRad = (uncDeg * Math.PI) / 180;
              const radius = Math.max(18, Math.hypot(dx, dy));
              const a1 = radCenter - uncRad;
              const a2 = radCenter + uncRad;
              const x1 = cx + Math.cos(a1) * radius;
              const y1 = cy - Math.sin(a1) * radius;
              const x2 = cx + Math.cos(a2) * radius;
              const y2 = cy - Math.sin(a2) * radius;
              const largeArc = uncDeg * 2 > 180 ? 1 : 0;
              wedgePath = `M ${cx} ${cy} L ${x1} ${y1} A ${radius} ${radius} 0 ${largeArc} 0 ${x2} ${y2} Z`;
            }

            return (
              <g
                key={spec.sensor_id}
                data-testid={`ods-node-valid-${spec.sensor_id}`}
                onMouseEnter={() => setHoveredSensorId(spec.sensor_id)}
                onMouseLeave={() => setHoveredSensorId(null)}
                className="cursor-pointer"
              >
                <title>
                  {node
                    ? `${spec.sensor_id}: ${node.amp.toFixed(4)} ${unitSuffix} ∠${node.phaseDeg.toFixed(1)}°${node.phaseUncDeg != null ? ` ±${node.phaseUncDeg.toFixed(1)}°` : ""} (γ²=${node.coherence.toFixed(2)})`
                    : spec.sensor_id}
                </title>

                {/* Baseline Ghost Ring */}
                {baseAmpPx != null && baseAmpPx > 2 && (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={baseAmpPx}
                    fill="none"
                    stroke="#10b981"
                    strokeOpacity={0.65}
                    strokeWidth={Math.max(1.2, nativeWidth / 500)}
                    strokeDasharray="4 3"
                  />
                )}

                {/* Phase Uncertainty Arc Cone */}
                {wedgePath && !animateMode && (
                  <path
                    d={wedgePath}
                    fill="rgba(56, 189, 248, 0.16)"
                    stroke="rgba(56, 189, 248, 0.4)"
                    strokeWidth={Math.max(1, nativeWidth / 600)}
                  />
                )}

                {/* Complex Phasor Arrow (or animated deflected vector) */}
                {node && (
                  <line
                    x1={cx}
                    y1={cy}
                    x2={cx + dx}
                    y2={cy + dy}
                    stroke="#38bdf8"
                    strokeWidth={Math.max(2, nativeWidth / 340)}
                    markerEnd="url(#ods-arrow-sky)"
                  />
                )}

                {/* Node Pin (displaced during animation) */}
                <circle
                  cx={animateMode ? cx + dx : cx}
                  cy={animateMode ? cy + dy : cy}
                  r={rBase}
                  fill="#09090b"
                  stroke="#38bdf8"
                  strokeWidth={Math.max(2, nativeWidth / 380)}
                />

                <text
                  x={cx + rBase + 5}
                  y={cy - 4}
                  fill="#f4f4f5"
                  fontSize={Math.max(11, nativeWidth / 60)}
                  fontFamily="var(--font-mono)"
                  fontWeight="bold"
                >
                  {spec.sensor_id}
                  {node ? ` · ${node.amp.toFixed(3)} ${unitSuffix}` : ""}
                </text>
              </g>
            );
          })}
        </svg>

        {isRejected && (
          <div className="absolute bottom-2 left-2 right-2 p-2.5 rounded-lg bg-rose-950/90 border border-rose-500/40 text-rose-200 text-xs flex items-center gap-2">
            <ShieldAlert className="w-4 h-4 text-rose-400 shrink-0" />
            <span>
              MeasurementValidity REJECTED — Quantitative ODS mode-shape vectors suppressed.
            </span>
          </div>
        )}
      </div>

      {/* Hover Tooltip Banner */}
      {hoveredRaw && (
        <div className="px-3 py-2 rounded-lg bg-[#161920] border border-white/[0.08] font-mono text-[11px] flex flex-wrap items-center justify-between gap-2 text-zinc-200">
          <span>
            <strong className="text-sky-300">{hoveredRaw.spec.sensor_id}</strong> (
            {hoveredRaw.spec.label}) · DOF: {hoveredRaw.spec.dof_mode} ·{" "}
            {hoveredRaw.spec.plane_relation}
          </span>
          <span className="text-zinc-300">
            {hoveredInfo?.reason ||
              hoveredRaw.unobservable_axis_reason ||
              hoveredRaw.spectrum_status}
          </span>
        </div>
      )}

      {/* Telemetry & Coherence Matrix Footer */}
      {activeOds && (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="p-3 rounded-lg bg-[#161920] border border-white/[0.06] flex flex-col gap-1">
            <span className="text-[11px] text-zinc-400 flex items-center gap-1.5">
              <Activity className="w-3.5 h-3.5 text-sky-400" />
              Selected ODS Snapshot
            </span>
            <span className="font-mono text-white font-semibold tabular-nums">
              f = {activeOds.frequency_hz.toFixed(2)} Hz{" "}
              {activeOds.order_multiple != null
                ? `(${activeOds.order_multiple.toFixed(2)}X)`
                : ""}
            </span>
            <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
              Ref: {activeOds.reference_sensor_id} · Units: {unitSuffix}
              {activeOdsQuery
                ? ` · Δf=${activeOdsQuery.df_hz.toFixed(2)} Hz (N_eff=${activeOdsQuery.n_segments_eff.toFixed(1)})`
                : ""}
            </span>
          </div>

          <div className="p-3 rounded-lg bg-[#161920] border border-white/[0.06] flex flex-col gap-1">
            <span className="text-[11px] text-zinc-400">
              Baseline MAC &amp; Amplitude Ratio
            </span>
            <div className="font-mono font-semibold text-white tabular-nums flex items-center gap-3">
              <span>
                MAC:{" "}
                <strong
                  className={
                    activeOds.baseline_mac == null
                      ? "text-zinc-400"
                      : activeOds.baseline_mac >= 0.85
                        ? "text-emerald-300"
                        : "text-rose-300"
                  }
                >
                  {activeOds.baseline_mac != null
                    ? activeOds.baseline_mac.toFixed(3)
                    : "No baseline"}
                </strong>
              </span>
              {activeOds.amplitude_ratio_vs_baseline != null && (
                <span className="text-amber-300">
                  Ratio: {activeOds.amplitude_ratio_vs_baseline.toFixed(2)}×
                </span>
              )}
            </div>
            <span className="text-[11px] text-zinc-500">
              {activeOds.baseline_mac != null
                ? "Co-aligned spatial baseline MAC"
                : "Link or save a SpatialBaseline for MAC trending"}
            </span>
          </div>

          {/* Discrete Pairwise Coherence Matrix */}
          {activeOdsQuery?.coherence_matrix && activeOdsQuery.coherence_matrix.length > 0 && (
            <div className="p-3 rounded-lg bg-[#161920] border border-white/[0.06] flex flex-col gap-1.5">
              <span className="text-[11px] text-zinc-400">
                Pairwise Coherence γ²({activeOds.frequency_hz.toFixed(1)} Hz)
              </span>
              <div className="flex flex-col gap-1 font-mono text-[10px] tabular-nums">
                {activeOdsQuery.coherence_matrix.slice(0, 4).map((row, ri) => (
                  <div key={ri} className="flex items-center gap-1">
                    <span className="w-8 text-zinc-400 truncate">
                      {activeOds.sensor_ids[ri] || `S${ri + 1}`}
                    </span>
                    {row.slice(0, 4).map((val, ci) => (
                      <span
                        key={ci}
                        className={`px-1.5 py-0.5 rounded text-center min-w-[36px] ${
                          val >= 0.7
                            ? "bg-emerald-500/20 text-emerald-300"
                            : "bg-zinc-800 text-zinc-400"
                        }`}
                      >
                        {val.toFixed(2)}
                      </span>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
