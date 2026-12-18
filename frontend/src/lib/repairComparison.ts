import type {
  MeshSensorSummaryEntryV2,
  OdsResultV2,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  TwoLayerDiagnosticResultV2,
  UncertaintyBudgetV2,
} from "./types";

export type RepairOutcomeTag =
  | "REPAIR_VERIFIED"
  | "DEGRADATION_DETECTED"
  | "INCONCLUSIVE_MEASUREMENT";

export interface RepairComparisonSummary {
  refLabel: string;
  curLabel: string;
  refAmp: number | null;
  refU95: number | null;
  curAmp: number | null;
  curU95: number | null;
  unit: "mm" | "px";
  pctChange: number | null;
  u95Overlap: boolean | null;
  enStat: number | null;
  macScore: number | null;
  delta1xDb: number | null;
  delta2xDb: number | null;
  outcome: RepairOutcomeTag;
  outcomeReason: string;
}

const COMPROMISED_REASONS = new Set<string>([
  "CONTAMINATED_ANCHOR",
  "EXCESSIVE_CAMERA_SHAKE",
  "EXCESSIVE_CAMERA_ROLL",
  "PARALLAX_EXCEEDS_SNR",
  "DEGRADED_PARALLAX_UNVERIFIED",
  "NO_VALID_SENSORS",
  "INSUFFICIENT_BANDWIDTH",
  "TRACKING_CORRELATION_LOW",
  "TIMESTAMP_JITTER_EXCESSIVE",
  "DROPPED_FRAMES_EXCESSIVE",
  "ROLLING_SHUTTER_UNQUANTIFIED",
]);

function extractTargetSensors(run: StoredMeshRunV2 | null): MeshSensorSummaryEntryV2[] {
  const raw = (run?.summary as Record<string, unknown> | undefined)?.sensors;
  if (!Array.isArray(raw)) return [];
  return (raw as MeshSensorSummaryEntryV2[]).filter(
    (s) => s?.spec?.role === "TARGET" && s?.spec?.dof_mode !== "REJECTED",
  );
}

function extractBudgets(run: StoredMeshRunV2 | null): Record<string, UncertaintyBudgetV2> {
  const raw = (run?.summary as Record<string, unknown> | undefined)?.uncertainty_budgets;
  if (!raw || typeof raw !== "object") return {};
  return raw as Record<string, UncertaintyBudgetV2>;
}

function getSensorMetric(
  entry: MeshSensorSummaryEntryV2 | undefined,
  budgets: Record<string, UncertaintyBudgetV2>,
  preferMm: boolean,
): { amp: number | null; u95: number | null; unit: "mm" | "px" } {
  if (!entry) return { amp: null, u95: null, unit: "px" };
  const ax =
    entry.x_axis &&
    (!entry.y_axis || entry.x_axis.rms_displacement_px >= entry.y_axis.rms_displacement_px)
      ? entry.x_axis
      : entry.y_axis;
  if (!ax) return { amp: null, u95: null, unit: "px" };

  const budget = budgets[entry.spec.sensor_id];
  if (preferMm && ax.rms_displacement_mm != null) {
    return {
      amp: Number(ax.rms_displacement_mm),
      u95: budget?.u_expanded_95_disp_mm != null ? Number(budget.u_expanded_95_disp_mm) : null,
      unit: "mm",
    };
  }
  const u95Px = budget
    ? Math.hypot(
        budget.u_tracking_px || 0,
        budget.u_ego_residual_px || 0,
        budget.u_parallax_px || 0,
      ) * (budget.k_factor || 2)
    : null;
  return {
    amp: Number(ax.rms_displacement_px),
    u95: u95Px,
    unit: "px",
  };
}

function computeComplexMac(curOds: OdsResultV2 | null, refOds: OdsResultV2 | null): number | null {
  if (!curOds || !refOds) return null;
  const refMap = new Map<string, { re: number; im: number }>();
  refOds.sensor_ids.forEach((sid, idx) => {
    if (!refOds.valid_mask[idx]) return;
    const amp = refOds.amplitudes[idx];
    const rad = ((refOds.phases_deg[idx] || 0) * Math.PI) / 180;
    refMap.set(sid, { re: amp * Math.cos(rad), im: amp * Math.sin(rad) });
  });

  let dotRe = 0;
  let dotIm = 0;
  let normCur = 0;
  let normRef = 0;
  let shared = 0;
  curOds.sensor_ids.forEach((sid, idx) => {
    if (!curOds.valid_mask[idx]) return;
    const r = refMap.get(sid);
    if (!r) return;
    const amp = curOds.amplitudes[idx];
    const rad = ((curOds.phases_deg[idx] || 0) * Math.PI) / 180;
    const c = { re: amp * Math.cos(rad), im: amp * Math.sin(rad) };
    // c * conj(r) = (c.re*r.re + c.im*r.im) + j*(c.im*r.re - c.re*r.im)
    dotRe += c.re * r.re + c.im * r.im;
    dotIm += c.im * r.re - c.re * r.im;
    normCur += c.re * c.re + c.im * c.im;
    normRef += r.re * r.re + r.im * r.im;
    shared += 1;
  });

  if (shared === 0 || normCur <= 1e-18 || normRef <= 1e-18) return null;
  return (dotRe * dotRe + dotIm * dotIm) / (normCur * normRef);
}

function extractIndicatorVal(
  diag: TwoLayerDiagnosticResultV2 | null | undefined,
  name: string,
): number | null {
  const list = diag?.layer1_physics?.indicators;
  if (!Array.isArray(list)) return null;
  const found = list.find((it) => it.indicator_name === name);
  return found?.value != null && Number.isFinite(found.value) ? Number(found.value) : null;
}

function hasCompromisedReasons(run: StoredMeshRunV2 | null): string | null {
  if (!run?.validity) return null;
  if (run.validity.validity_state === "REJECTED") {
    return `${run.run_id} validity_state is REJECTED`;
  }
  const hit = (run.validity.reasons || []).find((r) => COMPROMISED_REASONS.has(r));
  if (hit) {
    return `${run.run_id} flagged DEGRADED on ${hit}`;
  }
  return null;
}

export function computeRepairComparison(
  activeRun: StoredMeshRunV2 | null,
  activeOds: OdsResultV2 | null,
  referenceRun: StoredMeshRunV2 | null,
  linkedBaseline: StoredSpatialBaselineV2 | null,
): RepairComparisonSummary | null {
  if (!activeRun) return null;

  // Path A: Two full StoredMeshRunV2 comparison (Before Reference Run vs Current Run)
  if (referenceRun && referenceRun.run_id !== activeRun.run_id) {
    const curTargets = extractTargetSensors(activeRun);
    const refTargets = extractTargetSensors(referenceRun);
    const curBudgets = extractBudgets(activeRun);
    const refBudgets = extractBudgets(referenceRun);

    const bothCalibrated =
      activeRun.validity?.calibration_state !== "PIXEL_ONLY" &&
      referenceRun.validity?.calibration_state !== "PIXEL_ONLY" &&
      curTargets.some((t) => t.x_axis?.rms_displacement_mm != null || t.y_axis?.rms_displacement_mm != null) &&
      refTargets.some((t) => t.x_axis?.rms_displacement_mm != null || t.y_axis?.rms_displacement_mm != null);

    // Pick strongest current target sensor & matching ID from reference (fallback strongest reference target)
    let curHotspot = curTargets[0];
    let maxVal = -1;
    for (const t of curTargets) {
      const m = getSensorMetric(t, curBudgets, bothCalibrated);
      if ((m.amp ?? -1) > maxVal) {
        maxVal = m.amp ?? -1;
        curHotspot = t;
      }
    }
    const matchedRef =
      (curHotspot && refTargets.find((r) => r.spec.sensor_id === curHotspot.spec.sensor_id)) ||
      refTargets.reduce<MeshSensorSummaryEntryV2 | undefined>((best, cand) => {
        const mb = getSensorMetric(best, refBudgets, bothCalibrated).amp ?? -1;
        const mc = getSensorMetric(cand, refBudgets, bothCalibrated).amp ?? -1;
        return mc > mb ? cand : best;
      }, undefined);

    let curM = getSensorMetric(curHotspot, curBudgets, bothCalibrated);
    let refM = getSensorMetric(matchedRef, refBudgets, bothCalibrated);
    if (curM.unit !== refM.unit) {
      curM = getSensorMetric(curHotspot, curBudgets, false);
      refM = getSensorMetric(matchedRef, refBudgets, false);
    }

    const pctChange =
      curM.amp != null && refM.amp != null && refM.amp > 1e-12
        ? ((curM.amp - refM.amp) / refM.amp) * 100
        : null;

    let enStat: number | null = null;
    let u95Overlap: boolean | null = null;
    if (
      curM.amp != null &&
      refM.amp != null &&
      curM.u95 != null &&
      refM.u95 != null &&
      (curM.u95 > 0 || refM.u95 > 0)
    ) {
      const denom = Math.hypot(curM.u95, refM.u95);
      enStat = denom > 1e-12 ? Math.abs(curM.amp - refM.amp) / denom : null;
      u95Overlap = enStat != null ? enStat <= 1.0 : Math.abs(curM.amp - refM.amp) <= curM.u95 + refM.u95;
    }

    const refOdsCandidates = referenceRun.ods_results || [];
    const closestRefOds =
      activeOds && refOdsCandidates.length > 0
        ? refOdsCandidates.reduce((best, cand) =>
            Math.abs(cand.frequency_hz - activeOds.frequency_hz) <
            Math.abs(best.frequency_hz - activeOds.frequency_hz)
              ? cand
              : best,
          )
        : (refOdsCandidates[0] ?? null);
    const matchedRefOds =
      activeOds &&
      closestRefOds &&
      Math.abs(closestRefOds.frequency_hz - activeOds.frequency_hz) <= 2.0
        ? closestRefOds
        : !activeOds
          ? closestRefOds
          : null;
    const macScore = computeComplexMac(activeOds, matchedRefOds);

    const p1Cur = extractIndicatorVal(activeRun.diagnostics_v2, "order_1x_prominence_db");
    const p1Ref = extractIndicatorVal(referenceRun.diagnostics_v2, "order_1x_prominence_db");
    const p2Cur = extractIndicatorVal(activeRun.diagnostics_v2, "order_2x_prominence_db");
    const p2Ref = extractIndicatorVal(referenceRun.diagnostics_v2, "order_2x_prominence_db");

    const delta1xDb = p1Cur != null && p1Ref != null ? p1Cur - p1Ref : null;
    const delta2xDb = p2Cur != null && p2Ref != null ? p2Cur - p2Ref : null;

    const badCur = hasCompromisedReasons(activeRun);
    const badRef = hasCompromisedReasons(referenceRun);
    let outcome: RepairOutcomeTag = "INCONCLUSIVE_MEASUREMENT";
    let outcomeReason = "Change lies within normal repeatability bounds.";

    if (badCur || badRef) {
      outcome = "INCONCLUSIVE_MEASUREMENT";
      outcomeReason = badCur || badRef || "Compromised measurement validity gate.";
    } else if (u95Overlap === true) {
      outcome = "INCONCLUSIVE_MEASUREMENT";
      outcomeReason = "Pre- and post-repair 95% U95 confidence intervals overlap (not statistically distinct).";
    } else if (pctChange != null && pctChange <= -15.0) {
      outcome = "REPAIR_VERIFIED";
      outcomeReason = `Peak vibration dropped ${Math.abs(pctChange).toFixed(1)}% beyond 95% U95 uncertainty.`;
    } else if (pctChange != null && pctChange >= 20.0) {
      outcome = "DEGRADATION_DETECTED";
      outcomeReason = `Peak vibration surged +${pctChange.toFixed(1)}% beyond 95% U95 uncertainty.`;
    }

    return {
      refLabel: referenceRun.run_id,
      curLabel: activeRun.run_id,
      refAmp: refM.amp,
      refU95: refM.u95,
      curAmp: curM.amp,
      curU95: curM.u95,
      unit: curM.unit,
      pctChange,
      u95Overlap,
      enStat,
      macScore,
      delta1xDb,
      delta2xDb,
      outcome,
      outcomeReason,
    };
  }

  // Path B: Linked SpatialBaseline on activeRun (when no separate referenceRun was chosen)
  if (linkedBaseline && activeOds?.amplitude_ratio_vs_baseline != null) {
    const ratio = Number(activeOds.amplitude_ratio_vs_baseline);
    const pctChange = Number.isFinite(ratio) ? (ratio - 1.0) * 100 : null;
    const macScore = activeOds.baseline_mac != null ? Number(activeOds.baseline_mac) : null;
    const phys = activeRun.diagnostics_v2?.layer2_ml?.physical_evidence;
    const delta1xDb = phys?.delta_1x_db != null ? Number(phys.delta_1x_db) : null;
    const delta2xDb = phys?.delta_2x_db != null ? Number(phys.delta_2x_db) : null;

    const curTargets = extractTargetSensors(activeRun);
    const curBudgets = extractBudgets(activeRun);
    const preferMm = activeRun.validity?.calibration_state !== "PIXEL_ONLY";
    let curHotspot = curTargets[0];
    let bestAmp = -1;
    for (const t of curTargets) {
      const m = getSensorMetric(t, curBudgets, preferMm);
      if ((m.amp ?? -1) > bestAmp) {
        bestAmp = m.amp ?? -1;
        curHotspot = t;
      }
    }
    const curM = getSensorMetric(curHotspot, curBudgets, preferMm);
    const estRefAmp = curM.amp != null && ratio > 1e-6 ? curM.amp / ratio : null;
    const withinCurU95 =
      curM.u95 != null &&
      curM.amp != null &&
      estRefAmp != null &&
      Math.abs(curM.amp - estRefAmp) <= curM.u95;

    const badCur = hasCompromisedReasons(activeRun);
    let outcome: RepairOutcomeTag = "INCONCLUSIVE_MEASUREMENT";
    let outcomeReason = "Consistent with SpatialBaseline within repeatability bounds.";
    if (badCur) {
      outcome = "INCONCLUSIVE_MEASUREMENT";
      outcomeReason = badCur;
    } else if (withinCurU95) {
      outcome = "INCONCLUSIVE_MEASUREMENT";
      outcomeReason = "Amplitude shift lies within the current measurement's 95% U95 confidence interval.";
    } else if (pctChange != null && pctChange <= -15.0) {
      outcome = "REPAIR_VERIFIED";
      outcomeReason = `Structural ODS response decreased ${Math.abs(pctChange).toFixed(1)}% vs SpatialBaseline.`;
    } else if (pctChange != null && pctChange >= 20.0) {
      outcome = "DEGRADATION_DETECTED";
      outcomeReason = `Structural ODS response surged +${pctChange.toFixed(1)}% vs SpatialBaseline.`;
    }

    return {
      refLabel: linkedBaseline.spatial_baseline.baseline_id,
      curLabel: activeRun.run_id,
      refAmp: estRefAmp,
      refU95: null,
      curAmp: curM.amp,
      curU95: curM.u95,
      unit: curM.unit,
      pctChange,
      u95Overlap: curM.u95 != null ? withinCurU95 : null,
      enStat: null,
      macScore,
      delta1xDb,
      delta2xDb,
      outcome,
      outcomeReason,
    };
  }

  return null;
}
