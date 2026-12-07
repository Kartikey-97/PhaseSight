"use client";

import React, { useMemo, useState } from "react";
import type {
  Asset,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  ValidityStateV2,
} from "@/lib/types";
import { downloadMeshAuditBundle } from "@/lib/api";
import {
  BookmarkCheck,
  Database,
  Download,
  ExternalLink,
  Search,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";

interface AssetsWorkspaceProps {
  assets: Asset[];
  activeAsset: Asset | null;
  onSelectActiveAsset: (asset: Asset | null) => void;
  meshRuns: StoredMeshRunV2[];
  spatialBaselines: StoredSpatialBaselineV2[];
  referenceRunId?: string | null;
  onRefresh: () => void;
  onOpenRunInInspect: (run: StoredMeshRunV2) => void;
  onCompareAsReference?: (run: StoredMeshRunV2) => void;
}

export const AssetsWorkspace: React.FC<AssetsWorkspaceProps> = ({
  assets,
  activeAsset,
  onSelectActiveAsset,
  meshRuns,
  spatialBaselines,
  referenceRunId,
  onRefresh,
  onOpenRunInInspect,
  onCompareAsReference,
}) => {
  const [filterState, setFilterState] = useState<"ALL" | ValidityStateV2>("ALL");
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [drawerRun, setDrawerRun] = useState<StoredMeshRunV2 | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const filteredRuns = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return meshRuns.filter((run) => {
      const val = run.validity?.validity_state || "DEGRADED";
      if (filterState !== "ALL" && val !== filterState) return false;
      if (q) {
        const hay = `${run.run_id} ${run.asset_id || ""} ${run.calibration_id || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [meshRuns, filterState, searchQuery]);

  const handleDownloadZip = async (runId: string) => {
    setDownloadingId(runId);
    try {
      await downloadMeshAuditBundle(runId);
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div
      data-testid="assets-workspace"
      className="flex-1 min-h-0 flex overflow-hidden"
    >
      {/* Left Main Ledger */}
      <div className="flex-1 min-w-0 flex flex-col p-3 gap-2.5 overflow-hidden">
        {/* Top Filter & Asset Ribbon */}
        <div className="surface-card rounded-lg px-3 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5 font-semibold pr-2 border-r border-[var(--border-hairline)]">
              <Database className="w-4 h-4 text-[var(--accent-telemetry)]" />
              <span>Audit History ({filteredRuns.length})</span>
            </div>

            <div className="flex items-center p-0.5 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
              {(["ALL", "VALID", "DEGRADED", "REJECTED"] as const).map((st) => (
                <button
                  key={st}
                  type="button"
                  onClick={() => setFilterState(st)}
                  className={`px-2 py-0.5 rounded text-[11px] font-mono cursor-pointer ${
                    filterState === st
                      ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {st === "ALL" ? "All Runs" : st}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter Run ID or Asset..."
                className="pl-7 pr-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-mono text-[11px] w-48"
              />
            </div>
          </div>

          <div className="flex items-center gap-2">
            <select
              data-testid="select-active-asset"
              value={activeAsset?.asset_id || ""}
              onChange={(e) => {
                const found = assets.find((a) => a.asset_id === e.target.value) || null;
                onSelectActiveAsset(found);
              }}
              className="font-mono text-[11px] px-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
            >
              <option value="">All Assets</option>
              {assets.map((a) => (
                <option key={a.asset_id} value={a.asset_id}>
                  {a.name} ({a.asset_id})
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={onRefresh}
              className="px-2.5 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[11px] cursor-pointer"
            >
              Refresh
            </button>
          </div>
        </div>

        {/* Runs Ledger Table */}
        <div className="surface-card rounded-lg flex-1 min-h-0 flex flex-col overflow-hidden">
          <div className="flex-1 overflow-auto">
            <table
              data-testid="assets-run-ledger"
              className="w-full text-left border-collapse font-mono text-xs"
            >
              <thead>
                <tr className="text-[10px] uppercase tracking-wider text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                  <th className="py-2 px-3">Run ID</th>
                  <th className="py-2 px-3">Asset &amp; Cal</th>
                  <th className="py-2 px-3">Sensors</th>
                  <th className="py-2 px-3">Peak Freq</th>
                  <th className="py-2 px-3">Trust State</th>
                  <th className="py-2 px-3 text-right">Audit ZIP</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {filteredRuns.map((run) => {
                  const val = run.validity?.validity_state || "DEGRADED";
                  const peakFreq = run.ods_results?.[0]?.frequency_hz;
                  const targetCnt = run.ods_results?.[0]?.sensor_ids?.length ?? 0;
                  const selected = drawerRun?.run_id === run.run_id;
                  return (
                    <tr
                      key={run.run_id}
                      data-testid={`v2-mesh-run-row-${run.run_id}`}
                      onClick={() => setDrawerRun(run)}
                      className={`cursor-pointer ${
                        selected
                          ? "bg-[var(--accent-telemetry-dim)]"
                          : "hover:bg-[var(--bg-subtle)]"
                      }`}
                    >
                      <td className="py-2 px-3 font-semibold">{run.run_id}</td>
                      <td className="py-2 px-3 text-[11px] text-[var(--text-secondary)]">
                        <div>{run.asset_id || "quick_bench"}</div>
                        <div className="text-[10px] text-[var(--text-muted)]">
                          {run.calibration_id || "PIXEL_ONLY"}
                        </div>
                      </td>
                      <td className="py-2 px-3 tabular-nums">{targetCnt} targets</td>
                      <td className="py-2 px-3 tabular-nums">
                        {peakFreq != null ? `${peakFreq.toFixed(2)} Hz` : "--"}
                      </td>
                      <td className="py-2 px-3">
                        <span
                          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[10px] font-semibold border ${
                            val === "VALID"
                              ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-400"
                              : val === "DEGRADED"
                                ? "border-amber-500/35 bg-amber-500/10 text-amber-400"
                                : "border-rose-500/35 bg-rose-500/10 text-rose-400"
                          }`}
                        >
                          {val === "VALID" ? (
                            <ShieldCheck className="w-3 h-3" />
                          ) : (
                            <ShieldAlert className="w-3 h-3" />
                          )}
                          {val}
                        </span>
                      </td>
                      <td className="py-2 px-3 text-right">
                        <div className="inline-flex items-center justify-end gap-1.5">
                          {onCompareAsReference && (
                            <button
                              type="button"
                              data-testid={`btn-row-ref-${run.run_id}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                onCompareAsReference(run);
                              }}
                              className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-[11px] cursor-pointer ${
                                referenceRunId === run.run_id
                                  ? "border-[var(--accent-valid)] bg-[var(--accent-valid-dim)] text-[var(--accent-valid)] font-semibold"
                                  : "border-[var(--border-hairline)] hover:bg-[var(--bg-subtle-hover)]"
                              }`}
                            >
                              {referenceRunId === run.run_id ? "Ref Pinned" : "Pre-Repair Ref"}
                            </button>
                          )}
                          <button
                            type="button"
                            data-testid={`btn-history-zip-${run.run_id}`}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDownloadZip(run.run_id);
                            }}
                            className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[var(--border-hairline)] hover:bg-[var(--bg-subtle-hover)] text-[11px] cursor-pointer"
                          >
                            <Download className="w-3 h-3" />
                            {downloadingId === run.run_id ? "..." : ".zip"}
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
                {filteredRuns.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-8 text-center text-[var(--text-muted)]">
                      No persisted mesh runs match filter. Run Inspect or Live snapshot to record runs.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>

          {/* Registered SpatialBaselines Footer */}
          {spatialBaselines.length > 0 && (
            <div className="px-3 py-2 border-t border-[var(--border-hairline)] flex flex-wrap items-center gap-2 text-[11px] font-mono shrink-0">
              <span className="flex items-center gap-1 text-[var(--accent-valid)] font-semibold">
                <BookmarkCheck className="w-3.5 h-3.5" />
                SpatialBaselines ({spatialBaselines.length}):
              </span>
              {spatialBaselines.slice(0, 4).map((sb) => (
                <span
                  key={sb.spatial_baseline.baseline_id}
                  className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[10px]"
                >
                  {sb.spatial_baseline.baseline_id} ({sb.spatial_baseline.asset_id})
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Right Provenance & Audit Inspector Drawer */}
      {drawerRun && (
        <aside
          data-testid="v2-mesh-history-drawer"
          className="w-[380px] shrink-0 border-l border-[var(--border-hairline)] surface-card p-3 flex flex-col gap-3 overflow-y-auto text-xs"
        >
          <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-2">
            <div>
              <h3 className="font-mono font-semibold text-sm">{drawerRun.run_id}</h3>
              <span className="text-[10px] font-mono text-[var(--text-muted)]">
                {drawerRun.timestamp}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setDrawerRun(null)}
              className="p-1 rounded hover:bg-[var(--bg-subtle-hover)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="surface-elevated rounded-lg p-2.5 font-mono text-[11px] space-y-1">
            <div>
              Validity:{" "}
              <strong>{drawerRun.validity?.validity_state || "DEGRADED"}</strong>
            </div>
            <div>
              Coverage:{" "}
              <span className="text-[var(--accent-degraded)]">
                {drawerRun.validity?.uncertainty_state || "MODEL_ESTIMATED_LAB_UNVALIDATED"}
              </span>
            </div>
            <div>Calibration: {drawerRun.calibration_id || "PIXEL_ONLY"}</div>
            <div>Baseline Ref: {drawerRun.spatial_baseline_id || "None"}</div>
          </div>

          {drawerRun.validity?.reasons?.length ? (
            <div className="flex flex-col gap-1">
              <span className="text-[10px] font-mono uppercase text-[var(--text-muted)]">
                Triggered Gate Reasons
              </span>
              <div className="flex flex-wrap gap-1 font-mono text-[10px]">
                {drawerRun.validity.reasons.map((r) => (
                  <span
                    key={r}
                    className="px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)]"
                  >
                    {r}
                  </span>
                ))}
              </div>
            </div>
          ) : null}

          {drawerRun.diagnostics_v2 && (
            <div className="surface-elevated rounded-lg p-2.5 space-y-1">
              <div className="text-[10px] font-mono uppercase text-[var(--text-muted)]">
                Two-Layer Diagnostic Summary
              </div>
              <div className="font-semibold">
                Layer 1: {drawerRun.diagnostics_v2.layer1_physics.status}
              </div>
              <div className="text-[11px] text-[var(--text-secondary)]">
                Layer 2: {drawerRun.diagnostics_v2.layer2_ml?.status || "ABSENT"}
              </div>
            </div>
          )}

          <div className="mt-auto flex flex-col gap-2 pt-2 border-t border-[var(--border-hairline)]">
            <button
              type="button"
              data-testid="btn-open-drawer-in-inspect"
              onClick={() => onOpenRunInInspect(drawerRun)}
              className="w-full py-2 px-3 rounded-lg bg-[var(--accent-telemetry)] text-slate-950 font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              Open Run in Inspect
            </button>

            {onCompareAsReference && (
              <button
                type="button"
                data-testid="btn-compare-as-reference"
                onClick={() => onCompareAsReference(drawerRun)}
                className="w-full py-2 px-3 rounded-lg border border-[var(--accent-telemetry)]/50 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] hover:opacity-90 font-semibold text-xs flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <BookmarkCheck className="w-3.5 h-3.5" />
                Compare as Pre-Repair Reference
              </button>
            )}

            <button
              type="button"
              onClick={() => handleDownloadZip(drawerRun.run_id)}
              className="w-full py-2 px-3 rounded-lg border border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] font-medium text-xs flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download Audit Bundle (.zip)
            </button>
          </div>
        </aside>
      )}
    </div>
  );
};
