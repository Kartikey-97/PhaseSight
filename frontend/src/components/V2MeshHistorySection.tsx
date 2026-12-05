"use client";

import React, { useCallback, useEffect, useId, useMemo, useState } from "react";
import type {
  OdsQueryResponseV2,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
} from "@/lib/types";
import {
  api,
  buildFocusedChannelTelemetry,
  downloadMeshAuditBundle,
  fetchMeshDisplacementsFromBundle,
} from "@/lib/api";
import type { ParsedMeshDisplacements } from "@/lib/meshBundle";
import { UncertaintyBadge } from "./UncertaintyBadge";
import { SpatialOdsView } from "./SpatialOdsView";
import { MeshChannelTable } from "./MeshChannelTable";
import { OscilloscopeCanvas } from "./OscilloscopeCanvas";
import { SpectrumPlot } from "./SpectrumPlot";
import { DiagnosticPanel } from "./DiagnosticPanel";
import {
  BookmarkCheck,
  ChevronRight,
  Compass,
  Download,
  FileText,
  RefreshCw,
  X,
} from "lucide-react";

interface V2MeshHistorySectionProps {
  assetId?: string | null;
  assetName?: string | null;
  nominalRpm?: number | null;
}

export const V2MeshHistorySection: React.FC<V2MeshHistorySectionProps> = ({
  assetId,
  assetName,
  nominalRpm = null,
}) => {
  const tableCaptionId = useId();
  const [scopeAll, setScopeAll] = useState<boolean>(!assetId);
  const [meshRuns, setMeshRuns] = useState<StoredMeshRunV2[]>([]);
  const [spatialBaselines, setSpatialBaselines] = useState<StoredSpatialBaselineV2[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [inspectedRun, setInspectedRun] = useState<StoredMeshRunV2 | null>(null);
  const [activeOdsQuery, setActiveOdsQuery] = useState<OdsQueryResponseV2 | null>(null);
  const [isQueryingOds, setIsQueryingOds] = useState<boolean>(false);
  const [parsedBundle, setParsedBundle] = useState<ParsedMeshDisplacements | null>(null);
  const [focusedSensorId, setFocusedSensorId] = useState<string>("T1");

  const loadData = useCallback(async () => {
    try {
      setLoading(true);
      const filterAid = !scopeAll && assetId ? assetId : undefined;
      const [runsRes, sbRes] = await Promise.all([
        api.listMeshRuns({ asset_id: filterAid, limit: 100 }),
        api.listSpatialBaselines(filterAid),
      ]);
      setMeshRuns(runsRes);
      setSpatialBaselines(sbRes);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load V2 mesh runs");
    } finally {
      setLoading(false);
    }
  }, [assetId, scopeAll]);

  useEffect(() => {
    let cancelled = false;
    const filterAid = !scopeAll && assetId ? assetId : undefined;
    Promise.all([
      api.listMeshRuns({ asset_id: filterAid, limit: 100 }),
      api.listSpatialBaselines(filterAid),
    ])
      .then(([runsRes, sbRes]) => {
        if (!cancelled) {
          setMeshRuns(runsRes);
          setSpatialBaselines(sbRes);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : "Failed to load V2 mesh runs");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [assetId, scopeAll]);

  const handleInspectRun = async (runId: string) => {
    try {
      setErrorMsg(null);
      setActiveOdsQuery(null);
      setParsedBundle(null);
      const detail = await api.getMeshRun(runId);
      setInspectedRun(detail);
      const firstTgt =
        detail.summary?.target_sensor_ids?.[0] ||
        detail.summary?.sensors?.[0]?.spec?.sensor_id ||
        "T1";
      setFocusedSensorId(firstTgt);

      if (detail.ods_results?.length && detail.validity?.validity_state !== "REJECTED") {
        api
          .getMeshOds(detail.run_id, { freq_hz: detail.ods_results[0].frequency_hz })
          .then(setActiveOdsQuery)
          .catch(() => {});
      }

      fetchMeshDisplacementsFromBundle(detail.run_id)
        .then((parsed) => {
          if (parsed) setParsedBundle(parsed);
        })
        .catch(() => {});
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load mesh run details");
    }
  };

  const handleQueryOds = useCallback(
    async (freqHz: number, referenceSensorId?: string | null) => {
      if (!inspectedRun) return;
      try {
        setIsQueryingOds(true);
        const res = await api.getMeshOds(inspectedRun.run_id, {
          freq_hz: freqHz,
          reference_sensor_id: referenceSensorId || undefined,
        });
        setActiveOdsQuery(res);
      } catch (err: unknown) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to query ODS frequency slice");
      } finally {
        setIsQueryingOds(false);
      }
    },
    [inspectedRun],
  );

  const focusedSummary = useMemo(
    () =>
      inspectedRun?.summary?.sensors?.find((s) => s.spec.sensor_id === focusedSensorId) ??
      inspectedRun?.summary?.sensors?.[0] ??
      null,
    [inspectedRun, focusedSensorId],
  );

  const {
    samples: focusedSamples,
    xMetrics: focusedSpectrumX,
    yMetrics: focusedSpectrumY,
  } = useMemo(
    () =>
      buildFocusedChannelTelemetry(
        parsedBundle,
        focusedSummary,
        inspectedRun?.summary?.fps_used || 0,
        256,
      ),
    [parsedBundle, focusedSummary, inspectedRun],
  );

  const clickablePeaks = useMemo(() => {
    if (!inspectedRun) return [];
    return (inspectedRun.ods_results || []).map((o) => ({
      freqHz: o.frequency_hz,
      label: o.order_multiple != null ? `${o.order_multiple.toFixed(1)}X` : "ODS Peak",
    }));
  }, [inspectedRun]);

  return (
    <section
      data-testid="v2-mesh-history-section"
      className="flex flex-col gap-4 mt-2"
    >
      <div className="p-4 bg-[#111317] border border-white/[0.08] rounded-xl flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-3">
          <div className="flex items-center gap-2">
            <Compass className="w-4 h-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-white">
              V2 Virtual Sensor Mesh Runs &amp; Spatial Baselines
            </h3>
            <span className="px-2 py-0.5 rounded-full bg-sky-500/10 border border-sky-500/20 text-sky-300 font-mono text-[10px]">
              {meshRuns.length} Runs · {spatialBaselines.length} Baselines
            </span>
          </div>

          <div className="flex items-center gap-2 text-xs">
            <button
              type="button"
              onClick={() => setScopeAll((prev) => !prev)}
              className="px-2.5 py-1 rounded bg-[#161920] border border-white/[0.1] text-zinc-300 hover:text-white font-mono text-[11px] cursor-pointer"
            >
              {scopeAll
                ? "Showing: All Assets"
                : `Showing: ${assetName || assetId || "Selected"}`}
            </button>
            <button
              type="button"
              onClick={loadData}
              disabled={loading}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#161920] border border-white/[0.1] text-zinc-300 hover:text-white text-[11px] cursor-pointer"
            >
              <RefreshCw className={`w-3 h-3 ${loading ? "animate-spin" : ""}`} />
              Refresh
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="p-2.5 rounded bg-rose-500/10 border border-rose-500/25 text-rose-300 text-xs">
            {errorMsg}
          </div>
        )}

        {/* Persisted Spatial Baselines Strip */}
        {spatialBaselines.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span className="text-zinc-400 flex items-center gap-1">
              <BookmarkCheck className="w-3.5 h-3.5 text-emerald-400" />
              SpatialBaselines:
            </span>
            {spatialBaselines.map((sb) => (
              <span
                key={sb.baseline_id}
                className="px-2 py-1 rounded bg-emerald-500/10 border border-emerald-500/25 text-emerald-300"
              >
                {sb.baseline_id} ({sb.spatial_baseline.sensor_ids.length} ch · MAC ≥{" "}
                {sb.spatial_baseline.mac_alert_threshold.toFixed(2)})
              </span>
            ))}
          </div>
        )}

        {/* Mesh Runs Table */}
        <div
          tabIndex={0}
          role="region"
          aria-labelledby={tableCaptionId}
          className="overflow-x-auto max-h-72 overflow-y-auto"
        >
          <table className="w-full text-left font-mono text-xs border-collapse">
            <caption id={tableCaptionId} className="sr-only">
              Saved V2 virtual sensor mesh inspection runs with validity, calibration, baseline MAC, and audit ZIP download.
            </caption>
            <thead>
              <tr className="text-zinc-400 border-b border-white/[0.08] text-[10px] uppercase tracking-wider sticky top-0 bg-[#111317]">
                <th scope="col" className="py-2 px-2">Run ID</th>
                <th scope="col" className="py-2 px-2">Sensors</th>
                <th scope="col" className="py-2 px-2">Validity</th>
                <th scope="col" className="py-2 px-2">Calibration</th>
                <th scope="col" className="py-2 px-2">Top ODS / MAC</th>
                <th scope="col" className="py-2 px-2">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.05]">
              {meshRuns.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-zinc-500 font-sans">
                    No V2 virtual sensor mesh runs recorded yet. Switch to{" "}
                    <strong className="text-zinc-300">Virtual Sensor Mesh (V2)</strong> in Offline Inspection to run one.
                  </td>
                </tr>
              ) : (
                meshRuns.map((run) => {
                  const valState = run.validity?.validity_state || "DEGRADED";
                  const calState = run.validity?.calibration_state || "PIXEL_ONLY";
                  const topOds = run.ods_results?.[0];
                  return (
                    <tr
                      key={run.run_id}
                      data-testid={`v2-mesh-run-row-${run.run_id}`}
                      onClick={() => handleInspectRun(run.run_id)}
                      className="hover:bg-white/[0.04] cursor-pointer text-[11px]"
                    >
                      <th scope="row" className="py-2 px-2 text-white font-semibold">
                        {run.run_id}
                      </th>
                      <td className="py-2 px-2 text-zinc-300 tabular-nums">
                        {run.sensor_count} ({run.summary?.target_sensor_ids?.length ?? "--"} Tgt)
                      </td>
                      <td className="py-2 px-2">
                        <span
                          className={`px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                            valState === "VALID"
                              ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                              : valState === "DEGRADED"
                                ? "bg-amber-500/10 text-amber-300 border-amber-500/25"
                                : "bg-rose-500/10 text-rose-300 border-rose-500/25"
                          }`}
                        >
                          {valState}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-sky-300">{calState}</td>
                      <td className="py-2 px-2 text-zinc-200 tabular-nums">
                        {topOds ? `${topOds.frequency_hz.toFixed(2)} Hz` : "--"}
                        {topOds?.baseline_mac != null
                          ? ` · MAC ${topOds.baseline_mac.toFixed(3)}`
                          : ""}
                      </td>
                      <td className="py-2 px-2">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            data-testid={`btn-history-zip-${run.run_id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              downloadMeshAuditBundle(run.run_id).catch((err) =>
                                setErrorMsg(err?.message || "ZIP export failed"),
                              );
                            }}
                            title="Download V2 Audit Bundle (.zip)"
                            className="inline-flex items-center gap-1 px-2 py-1 rounded bg-[#161920] hover:bg-white/[0.08] border border-white/[0.1] text-zinc-200 cursor-pointer"
                          >
                            <Download className="w-3 h-3 text-sky-400" />
                            .zip
                          </button>
                          <ChevronRight className="w-3.5 h-3.5 text-zinc-400" />
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* V2 Mesh Detail Inspector Drawer */}
      {inspectedRun && (
        <div
          data-testid="v2-mesh-history-drawer"
          className="p-5 bg-[#0D121A] border border-white/[0.12] rounded-xl flex flex-col gap-4"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.08] pb-3">
            <div className="flex items-center gap-2 font-mono">
              <FileText className="w-4 h-4 text-sky-400" />
              <span className="font-bold text-white text-sm">
                V2 MESH INSPECTOR: {inspectedRun.run_id}
              </span>
              <span className="text-xs text-zinc-400">
                ({inspectedRun.summary.frames_analysed} frames ·{" "}
                {inspectedRun.summary.fps_used.toFixed(1)} FPS)
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => downloadMeshAuditBundle(inspectedRun.run_id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#161920] hover:bg-white/[0.08] border border-white/[0.12] text-zinc-200 font-mono text-xs cursor-pointer"
              >
                <Download className="w-3.5 h-3.5 text-sky-400" />
                Download Audit Bundle (.zip)
              </button>
              <button
                type="button"
                aria-label="Close V2 mesh inspector"
                onClick={() => setInspectedRun(null)}
                className="p-1 rounded text-zinc-400 hover:text-white cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
          </div>

          <UncertaintyBadge
            validity={inspectedRun.validity}
            calibration={inspectedRun.summary.calibration}
          />

          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            <div className="xl:col-span-7">
              <SpatialOdsView
                nativeWidth={inspectedRun.summary.acquisition_metadata?.width || 1280}
                nativeHeight={inspectedRun.summary.acquisition_metadata?.height || 720}
                sensors={inspectedRun.summary.sensors}
                odsResults={inspectedRun.ods_results}
                activeOdsQuery={activeOdsQuery}
                odsUnits={inspectedRun.summary.ods_units}
                validity={inspectedRun.validity}
                onQueryOds={handleQueryOds}
                isQueryingOds={isQueryingOds}
              />
            </div>

            <div className="xl:col-span-5 flex flex-col gap-3">
              <OscilloscopeCanvas
                samples={focusedSamples}
                maxSamples={focusedSamples.length}
                isStatic={true}
                resetKey={`${inspectedRun.run_id}_${focusedSensorId}`}
                correlationResponse={focusedSummary?.mean_valid_zncc ?? null}
                height={180}
              />
              <SpectrumPlot
                xMetrics={focusedSpectrumX}
                yMetrics={focusedSpectrumY}
                nominalRpm={nominalRpm}
                selectedFreqHz={
                  activeOdsQuery?.ods?.frequency_hz ??
                  inspectedRun.ods_results?.[0]?.frequency_hz ??
                  null
                }
                onFrequencySelect={(f) => handleQueryOds(f)}
                clickablePeaks={clickablePeaks}
                height={190}
              />
            </div>
          </div>

          <MeshChannelTable
            sensors={inspectedRun.summary.sensors}
            uncertaintyBudgets={inspectedRun.summary.uncertainty_budgets}
            calibrationLevel={inspectedRun.summary.calibration?.level ?? "PIXEL_ONLY"}
            selectedSensorId={focusedSensorId}
            onSelectSensor={setFocusedSensorId}
          />

          <DiagnosticPanel
            result={null}
            diagnosticsV2={inspectedRun.diagnostics_v2}
            validityV2={inspectedRun.validity}
          />
        </div>
      )}
    </section>
  );
};
