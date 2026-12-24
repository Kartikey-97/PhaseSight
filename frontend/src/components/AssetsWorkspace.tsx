"use client";

import React, { useMemo, useState } from "react";
import type {
  Asset,
  Preset,
  StoredMeshRunV2,
  StoredSpatialBaselineV2,
  ValidityStateV2,
} from "@/lib/types";
import { api, downloadMeshAuditBundle } from "@/lib/api";
import {
  BookmarkCheck,
  ChevronDown,
  Database,
  Download,
  ExternalLink,
  Search,
  ShieldAlert,
  ShieldCheck,
  Trash2,
  X,
} from "lucide-react";
import {
  humanizeAssetSlug,
  humanizeGateNotice,
  humanizeMlStatus,
  humanizePhysicsStatus,
  humanizeValidityState,
  pluralize,
} from "@/lib/labels";

interface AssetsWorkspaceProps {
  assets: Asset[];
  presets?: Preset[];
  activeAsset: Asset | null;
  onSelectActiveAsset: (asset: Asset | null) => void;
  meshRuns: StoredMeshRunV2[];
  spatialBaselines: StoredSpatialBaselineV2[];
  referenceRunId?: string | null;
  onRefresh: () => void;
  onOpenRunInInspect: (run: StoredMeshRunV2) => void;
  onCompareAsReference?: (run: StoredMeshRunV2) => void;
  trustSlot?: React.ReactNode;
}

const VIDEO_FILENAME_LABELS: Array<[RegExp, string]> = [
  [/1000rpm|kang_1000rpm/i, "Steel Rotor — 1,000 RPM"],
  [/2000rpm/i, "Steel Rotor — 2,000 RPM"],
  [/3000rpm/i, "Steel Rotor — 3,000 RPM"],
  [/4s-unb1|kang_4s|rampup/i, "Steel Rotor — Transient Run-Up"],
  [/ladisk_plate/i, "2D Structural Plate (1,000 FPS)"],
  [/baseline\.mp4$/i, "Portable Rig — Healthy Baseline"],
  [/changed\.mp4$/i, "Portable Rig — Faulted State"],
  [/camera_only\.mp4$/i, "Portable Rig — Camera Shake"],
];

function getRunTargetCount(run: StoredMeshRunV2): number {
  const sum = run.summary as unknown as Record<string, unknown> | undefined;
  const targetIds = sum?.target_sensor_ids;
  if (Array.isArray(targetIds)) return targetIds.length;
  const rawSensors = sum?.sensors;
  if (Array.isArray(rawSensors)) {
    return rawSensors.filter((s) => (s as { spec?: { role?: string } })?.spec?.role === "TARGET").length;
  }
  return run.ods_results?.[0]?.sensor_ids?.length ?? 0;
}

function formatRunTitle(run: StoredMeshRunV2, assets: Asset[], presets: Preset[]): string {
  const sum = run.summary as unknown as Record<string, unknown> | undefined;
  const acq = sum?.acquisition_metadata as Record<string, unknown> | undefined;
  const camId = String(acq?.camera_id || "");
  if (camId.toLowerCase().includes("webcam") || run.video_path?.toLowerCase().includes("webcam")) {
    return "Live Webcam Mesh Stream";
  }
  const vPath = run.video_path || "";
  for (const p of presets) {
    const base = p.rel_path.split(/[\\/]/).pop() || "";
    if (base && vPath.includes(base)) {
      return p.label;
    }
  }
  for (const [rx, label] of VIDEO_FILENAME_LABELS) {
    if (rx.test(vPath)) return label;
  }
  const assetMatch = assets.find((a) => a.asset_id === run.asset_id);
  if (assetMatch?.name && !/^quick[ _]?bench$/i.test(assetMatch.name)) {
    return assetMatch.name;
  }
  const fileBase = vPath.split(/[\\/]/).pop()?.replace(/\.[^.]+$/, "");
  if (fileBase) return fileBase;
  return run.run_id;
}

function formatRelativeTime(iso: string): string {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return iso;
  const diffSec = Math.max(0, Math.round((Date.now() - ts) / 1000));
  if (diffSec < 60) return `${diffSec}s ago`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  const d = new Date(ts);
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
}

function formatFriendlyAssetName(
  run: StoredMeshRunV2,
  assets: Asset[],
  runTitle: string,
): string {
  const aid = (run.asset_id || "").toLowerCase();
  const vPath = (run.video_path || "").toLowerCase();
  if (aid.includes("ladisk") || vPath.includes("ladisk") || runTitle.startsWith("2D Structural")) {
    return "2D Aluminum Plate Fixture";
  }
  if (
    aid.includes("steel_rotor") ||
    vPath.includes("rotor") ||
    vPath.includes("kang_") ||
    runTitle.startsWith("Steel Rotor")
  ) {
    return "Steel Rotor Test Rig";
  }
  const assetMatch = assets.find((a) => a.asset_id === run.asset_id);
  if (
    assetMatch?.name &&
    !/^(quick[ _]?bench|default_asset|ad-hoc)$/i.test(assetMatch.name)
  ) {
    return assetMatch.name;
  }
  if (aid.includes("portable") || vPath.includes("portable")) {
    return "Portable Rotor Bench (510 RPM)";
  }
  if (aid.includes("webcam") || vPath.includes("webcam")) {
    return "Live Webcam Bench";
  }
  return "Optical Bench Fixture";
}

type HistoryGroupMode = "day" | "week" | "month" | "flat";

function getHistoryGroupMeta(iso: string, mode: "day" | "week" | "month"): { key: string; label: string } {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return { key: "other", label: "Earlier" };
  const d = new Date(ts);
  const now = new Date();
  const startOfDay = (dt: Date) => new Date(dt.getFullYear(), dt.getMonth(), dt.getDate()).getTime();
  const dayMs = 86400000;
  const diffDays = Math.round((startOfDay(now) - startOfDay(d)) / dayMs);

  if (mode === "day") {
    const key = `${d.getFullYear()}-${d.getMonth() + 1}-${d.getDate()}`;
    const shortDate = d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
    if (diffDays === 0) return { key, label: `Today · ${shortDate}` };
    if (diffDays === 1) return { key, label: `Yesterday · ${shortDate}` };
    return {
      key,
      label: d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" }),
    };
  }
  if (mode === "week") {
    const dayOfWeek = (d.getDay() + 6) % 7; // Mon=0
    const monday = new Date(d.getFullYear(), d.getMonth(), d.getDate() - dayOfWeek);
    const key = `${monday.getFullYear()}-W${monday.getMonth() + 1}-${monday.getDate()}`;
    const nowMonDay = (now.getDay() + 6) % 7;
    const nowMonday = new Date(now.getFullYear(), now.getMonth(), now.getDate() - nowMonDay);
    const weekDiff = Math.round((nowMonday.getTime() - monday.getTime()) / (7 * dayMs));
    const monStr = monday.toLocaleDateString("en-US", { month: "short", day: "numeric" });
    if (weekDiff === 0) return { key, label: `This Week · ${monStr}` };
    if (weekDiff === 1) return { key, label: `Last Week · ${monStr}` };
    return { key, label: `Week of ${monStr}` };
  }
  const key = `${d.getFullYear()}-${d.getMonth() + 1}`;
  return {
    key,
    label: d.toLocaleDateString("en-US", { month: "long", year: "numeric" }),
  };
}

export const AssetsWorkspace: React.FC<AssetsWorkspaceProps> = ({
  assets,
  presets = [],
  onSelectActiveAsset,
  meshRuns,
  spatialBaselines,
  referenceRunId,
  onRefresh,
  onOpenRunInInspect,
  onCompareAsReference,
  trustSlot,
}) => {
  const [filterState, setFilterState] = useState<"ALL" | ValidityStateV2>("ALL");
  const [filterAssetId, setFilterAssetId] = useState<string>("");
  const [groupBy, setGroupBy] = useState<HistoryGroupMode>("day");
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [showEmptyRuns, setShowEmptyRuns] = useState<boolean>(false);
  const [clearing, setClearing] = useState<boolean>(false);
  const [confirmClearArmed, setConfirmClearArmed] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [drawerRunState, setDrawerRun] = useState<StoredMeshRunV2 | null>(null);
  const drawerRun = useMemo(
    () => (drawerRunState ? meshRuns.find((r) => r.run_id === drawerRunState.run_id) ?? null : null),
    [drawerRunState, meshRuns],
  );
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const emptyRunsCount = useMemo(
    () => meshRuns.filter((run) => getRunTargetCount(run) === 0).length,
    [meshRuns],
  );

  const filteredRuns = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return meshRuns.filter((run) => {
      if (!showEmptyRuns && getRunTargetCount(run) === 0) return false;
      if (filterAssetId && run.asset_id !== filterAssetId) return false;
      const val = run.validity?.validity_state || "DEGRADED";
      if (filterState !== "ALL" && val !== filterState) return false;
      if (q) {
        const title = formatRunTitle(run, assets, presets);
        const hay = `${title} ${run.run_id} ${run.asset_id || ""} ${run.calibration_id || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [meshRuns, filterAssetId, filterState, searchQuery, showEmptyRuns, assets, presets]);

  const groupedRuns = useMemo(() => {
    if (groupBy === "flat") {
      return [{ key: "flat", label: "", runs: filteredRuns }];
    }
    const groups: Array<{ key: string; label: string; runs: StoredMeshRunV2[] }> = [];
    const byKey = new Map<string, { key: string; label: string; runs: StoredMeshRunV2[] }>();
    for (const run of filteredRuns) {
      const meta = getHistoryGroupMeta(run.timestamp, groupBy);
      let g = byKey.get(meta.key);
      if (!g) {
        g = { key: meta.key, label: meta.label, runs: [] };
        byKey.set(meta.key, g);
        groups.push(g);
      }
      g.runs.push(run);
    }
    return groups;
  }, [filteredRuns, groupBy]);

  const handleClearHistory = async () => {
    if (!confirmClearArmed) {
      setConfirmClearArmed(true);
      setTimeout(() => setConfirmClearArmed(false), 4000);
      return;
    }
    setConfirmClearArmed(false);
    setClearing(true);
    setActionError(null);
    try {
      await api.clearMeshRuns({
        asset_id: filterAssetId || undefined,
        preserve_pinned_baselines: true,
      });
      setDrawerRun(null);
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to clear history");
    } finally {
      setClearing(false);
    }
  };

  const handleDownloadZip = async (runId: string) => {
    setDownloadingId(runId);
    setActionError(null);
    try {
      await downloadMeshAuditBundle(runId);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "Failed to download audit bundle");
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
      <div className="flex-1 min-w-0 flex flex-col overflow-hidden">
        {/* Flat Unboxed Hairline Filter & Asset Bar */}
        <div className="min-h-[46px] border-b border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 shrink-0 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5 font-semibold pr-2 border-r border-[var(--border-hairline)]">
              <Database className="w-4 h-4 text-[var(--accent-telemetry)]" />
              <span>Audit History ({filteredRuns.length})</span>
            </div>

            {(() => {
              const states = ["ALL", "VALID", "DEGRADED", "REJECTED"] as const;
              const sIdx = Math.max(0, states.indexOf(filterState));
              return (
                <div className="relative grid grid-cols-4 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]">
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(25%-1px)] rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] transition-transform duration-200 ease-out"
                    style={{ transform: `translateX(${sIdx * 100}%)` }}
                  />
                  {states.map((st) => (
                    <button
                      key={st}
                      type="button"
                      onClick={() => setFilterState(st)}
                      className={`relative z-10 px-2 py-0.5 rounded text-[11px] font-sans font-medium whitespace-nowrap cursor-pointer transition-colors ${
                        filterState === st
                          ? "text-[var(--accent-telemetry)] font-semibold"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {st === "ALL" ? "All Runs" : st === "VALID" ? "Valid" : st === "DEGRADED" ? "Degraded" : "Rejected"}
                    </button>
                  ))}
                </div>
              );
            })()}

            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[var(--text-muted)] absolute left-2 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter runs or machines..."
                className="pl-7 pr-2 py-1 rounded border border-[var(--border-hairline)] bg-[var(--bg-subtle)] font-sans text-[12px] w-40 xl:w-48"
              />
            </div>

            {emptyRunsCount > 0 && (
              <button
                type="button"
                data-testid="btn-toggle-empty-runs"
                onClick={() => setShowEmptyRuns((v) => !v)}
                className={`px-2 py-1 rounded border text-[11px] font-mono cursor-pointer ${
                  showEmptyRuns
                    ? "border-[var(--accent-telemetry)] bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)]"
                    : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                }`}
              >
                {showEmptyRuns ? `Hide 0-Target (${emptyRunsCount})` : `Show 0-Target (${emptyRunsCount})`}
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {(() => {
              const modes = ["day", "week", "month", "flat"] as const;
              const mIdx = Math.max(0, modes.indexOf(groupBy));
              return (
                <div
                  role="group"
                  aria-label="Group runs by timeframe"
                  className="relative grid grid-cols-4 p-0.5 rounded-lg border border-[var(--border-hairline)] bg-[var(--bg-subtle)]"
                >
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0.5 bottom-0.5 left-0.5 w-[calc(25%-1px)] rounded-md bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] transition-transform duration-200 ease-out"
                    style={{ transform: `translateX(${mIdx * 100}%)` }}
                  />
                  {modes.map((gm) => (
                    <button
                      key={gm}
                      type="button"
                      data-testid={`btn-group-${gm}`}
                      onClick={() => setGroupBy(gm)}
                      className={`relative z-10 px-2 py-0.5 rounded text-[11px] font-sans capitalize cursor-pointer transition-colors ${
                        groupBy === gm
                          ? "text-[var(--accent-telemetry)] font-semibold"
                          : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      }`}
                    >
                      {gm}
                    </button>
                  ))}
                </div>
              );
            })()}

            <select
              data-testid="select-active-asset"
              value={filterAssetId}
              onChange={(e) => {
                const nextId = e.target.value;
                setFilterAssetId(nextId);
                if (nextId) {
                  const found = assets.find((a) => a.asset_id === nextId) || null;
                  if (found) onSelectActiveAsset(found);
                }
              }}
              className="h-8 font-sans text-[12px] px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] cursor-pointer transition-colors"
            >
              <option value="">All Assets</option>
              {assets.map((a) => (
                <option key={a.asset_id} value={a.asset_id}>
                  {a.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={onRefresh}
              className="h-8 px-2.5 rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:border-[var(--border-strong)] hover:bg-[var(--bg-subtle-hover)] text-[12px] font-medium cursor-pointer transition-colors"
            >
              Refresh
            </button>

            <button
              type="button"
              data-testid="btn-clear-mesh-history"
              onClick={handleClearHistory}
              disabled={clearing || meshRuns.length === 0}
              title={
                confirmClearArmed
                  ? "Click again to confirm deleting non-pinned runs in this browser workspace"
                  : "Delete non-pinned inspection runs from this browser workspace"
              }
              className={`h-8 inline-flex items-center gap-1 px-2.5 rounded-md border text-[12px] font-medium cursor-pointer disabled:opacity-45 transition-colors ${
                confirmClearArmed
                  ? "border-red-500 bg-red-500/25 text-red-200"
                  : "border-red-500/35 bg-red-500/10 text-red-400 hover:bg-red-500/20"
              }`}
            >
              <Trash2 className="w-3 h-3" />
              <span>
                {clearing ? "Clearing..." : confirmClearArmed ? "Confirm Clear" : "Clear History"}
              </span>
            </button>
            {actionError && (
              <span className="text-[11px] font-mono text-red-400 truncate max-w-[200px]" title={actionError}>
                {actionError}
              </span>
            )}
            {trustSlot}
          </div>
        </div>

        {/* Runs Ledger Table */}
        <div className="p-3 pb-4 flex-1 min-h-0 flex flex-col overflow-hidden">
        <div className="surface-card rounded-lg flex-1 min-h-0 flex flex-col overflow-hidden">
          <div className="flex-1 overflow-auto">
            <table
              data-testid="assets-run-ledger"
              className="w-full text-left border-collapse font-mono text-xs"
            >
              <thead>
                <tr className="text-[11px] font-sans font-semibold uppercase tracking-wider text-[var(--text-muted)] border-b border-[var(--border-hairline)] sticky top-0 bg-[var(--bg-surface-solid)]">
                  <th className="py-2 px-3">Inspection</th>
                  <th className="py-2 px-3">Asset &amp; Calibration</th>
                  <th className="py-2 px-3">Sensors</th>
                  <th className="py-2 px-3">Peak Freq</th>
                  <th className="py-2 px-3">Trust State</th>
                  <th className="py-2 px-3 text-right">Audit ZIP</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-hairline)]">
                {groupedRuns.map((grp) => {
                  const isCollapsed = groupBy !== "flat" && Boolean(collapsedGroups[grp.key]);
                  return (
                    <React.Fragment key={grp.key}>
                      {groupBy !== "flat" && (
                        <tr
                          data-testid={`asset-group-header-${grp.key}`}
                          onClick={() =>
                            setCollapsedGroups((prev) => ({ ...prev, [grp.key]: !prev[grp.key] }))
                          }
                          className="bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] cursor-pointer"
                        >
                          <td colSpan={6} className="py-1.5 px-3 font-sans text-[12px] font-semibold text-[var(--text-primary)]">
                            <div className="flex items-center justify-between">
                              <span className="inline-flex items-center gap-1.5">
                                <ChevronDown
                                  className={`w-3.5 h-3.5 text-[var(--text-secondary)] transition-transform ${
                                    isCollapsed ? "-rotate-90" : ""
                                  }`}
                                />
                                <span>{grp.label}</span>
                              </span>
                              <span className="font-mono text-[11px] font-normal text-[var(--text-secondary)]">
                                {grp.runs.length} {grp.runs.length === 1 ? "run" : "runs"}
                              </span>
                            </div>
                          </td>
                        </tr>
                      )}
                      {!isCollapsed &&
                        grp.runs.map((run) => {
                          const val = run.validity?.validity_state || "DEGRADED";
                          const peakFreq = run.ods_results?.[0]?.frequency_hz;
                          const targetCnt = getRunTargetCount(run);
                          const selected = drawerRun?.run_id === run.run_id;
                          const title = formatRunTitle(run, assets, presets);
                          const relTime = formatRelativeTime(run.timestamp);
                          const friendlyAsset = formatFriendlyAssetName(run, assets, title);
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
                              <td className="py-2 px-3">
                                <div className="font-sans font-semibold text-[13px] text-[var(--text-primary)]">
                                  {title}
                                </div>
                                <div className="text-[11px] font-mono text-[var(--text-secondary)]">
                                  {relTime} · {run.run_id}
                                </div>
                              </td>
                              <td className="py-2 px-3 text-[12px] text-[var(--text-primary)]">
                                <div>{friendlyAsset}</div>
                                <div className="text-[11px] text-[var(--text-secondary)]">
                                  {run.calibration_id || "Uncalibrated (px)"}
                                </div>
                              </td>
                              <td className="py-2 px-3 tabular-nums whitespace-nowrap">{pluralize(targetCnt, "target")}</td>
                              <td className="py-2 px-3 tabular-nums whitespace-nowrap">
                                {peakFreq != null ? `${peakFreq.toFixed(2)} Hz` : "--"}
                              </td>
                              <td className="py-2 px-3 whitespace-nowrap">
                                <span
                                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-semibold border ${
                                    val === "VALID"
                                      ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-400"
                                      : val === "DEGRADED"
                                        ? "border-amber-500/35 bg-amber-500/10 text-amber-400"
                                        : "border-red-500/35 bg-red-500/10 text-red-400"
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
                                      title="Compare as Pre-Repair Reference"
                                      className={`inline-flex items-center gap-1 px-2 py-1 rounded border text-[11px] whitespace-nowrap cursor-pointer ${
                                        referenceRunId === run.run_id
                                          ? "border-[var(--accent-valid)] bg-[var(--accent-valid-dim)] text-[var(--accent-valid)] font-semibold"
                                          : "border-[var(--border-hairline)] hover:bg-[var(--bg-subtle-hover)]"
                                      }`}
                                    >
                                      {referenceRunId === run.run_id ? "Ref Pinned" : "Compare"}
                                    </button>
                                  )}
                                  <button
                                    type="button"
                                    data-testid={`btn-history-zip-${run.run_id}`}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      handleDownloadZip(run.run_id);
                                    }}
                                    className="inline-flex items-center gap-1 px-2 py-1 rounded border border-[var(--border-hairline)] hover:bg-[var(--bg-subtle-hover)] text-[11px] whitespace-nowrap cursor-pointer"
                                  >
                                    <Download className="w-3 h-3" />
                                    {downloadingId === run.run_id ? "..." : ".zip"}
                                  </button>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                    </React.Fragment>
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

          {/* Registered Saved Baselines Footer */}
          {spatialBaselines.length > 0 && (
            <div
              data-testid="assets-spatial-baselines-footer"
              className="px-3 py-2.5 border-t border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] flex flex-wrap items-center gap-2 text-[11.5px] font-sans shrink-0"
            >
              <span className="flex items-center gap-1 text-[var(--accent-valid)] font-semibold">
                <BookmarkCheck className="w-3.5 h-3.5" />
                Saved Baselines ({spatialBaselines.length}):
              </span>
              {spatialBaselines.slice(0, 4).map((sb) => {
                const matchedAsset = assets.find((a) => a.asset_id === sb.spatial_baseline.asset_id);
                const cleanName = matchedAsset?.name || humanizeAssetSlug(sb.spatial_baseline.asset_id);
                return (
                  <span
                    key={sb.spatial_baseline.baseline_id}
                    title={`${sb.spatial_baseline.baseline_id} (${sb.spatial_baseline.asset_id})`}
                    className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] text-[11px] text-[var(--text-primary)]"
                  >
                    {cleanName}
                  </span>
                );
              })}
              {spatialBaselines.length > 4 && (
                <span className="text-[11px] text-[var(--text-muted)]">
                  +{spatialBaselines.length - 4} more
                </span>
              )}
            </div>
          )}
        </div>
        </div>
      </div>

      {/* Right Provenance & Audit Inspector Drawer */}
      {drawerRun && (
        <aside
          data-testid="v2-mesh-history-drawer"
          className="w-[380px] shrink-0 border-l border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] p-4 flex flex-col gap-3 overflow-y-auto text-xs"
        >
          <div className="flex items-center justify-between border-b border-[var(--border-hairline)] pb-2.5">
            <div className="min-w-0">
              <h3 className="font-mono font-semibold text-[13.5px] text-[var(--text-primary)] truncate">
                {drawerRun.run_id}
              </h3>
              <span className="text-[11px] font-sans text-[var(--text-muted)]">
                {(() => {
                  const d = new Date(drawerRun.timestamp);
                  return Number.isNaN(d.getTime())
                    ? drawerRun.timestamp
                    : d.toLocaleString("en-US", {
                        month: "short",
                        day: "numeric",
                        year: "numeric",
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                        hour12: false,
                      });
                })()}
              </span>
            </div>
            <button
              type="button"
              onClick={() => setDrawerRun(null)}
              className="p-1 rounded-md hover:bg-[var(--bg-subtle-hover)] cursor-pointer transition-colors"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="surface-elevated rounded-lg p-2.5 font-mono text-[11px] space-y-1">
            <div>
              Validity:{" "}
              <strong>{humanizeValidityState(drawerRun.validity?.validity_state || "DEGRADED")}</strong>
            </div>
            <div>
              Coverage:{" "}
              <span className="text-[var(--accent-degraded)]">
                {drawerRun.validity?.uncertainty_state === "MODEL_ESTIMATED_UNVALIDATED"
                  ? "Model-Estimated Bounds"
                  : drawerRun.validity?.uncertainty_state === "EMPIRICALLY_VALIDATED"
                    ? "Empirically Validated"
                    : "Estimated Bounds"}
              </span>
            </div>
            <div>Calibration: {drawerRun.calibration_id || "Uncalibrated (px)"}</div>
            <div>Baseline Ref: {drawerRun.spatial_baseline_id || "None"}</div>
          </div>

          {drawerRun.validity?.reasons?.length ? (
            <div className="flex flex-col gap-1">
              <span className="text-[10px] font-mono uppercase text-[var(--text-muted)]">
                Triggered Gate Notices
              </span>
              <div className="flex flex-wrap gap-1 font-sans text-[11px]">
                {drawerRun.validity.reasons.map((r) => (
                  <span
                    key={r}
                    title={r}
                    className="px-2 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)]"
                  >
                    {humanizeGateNotice(r)}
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
                Layer 1: {humanizePhysicsStatus(drawerRun.diagnostics_v2.layer1_physics.status)}
              </div>
              <div className="text-[11px] text-[var(--text-secondary)]">
                Layer 2: {humanizeMlStatus(drawerRun.diagnostics_v2.layer2_ml?.status || "ABSENT")}
              </div>
            </div>
          )}

          <div className="mt-auto flex flex-col gap-2 pt-3 border-t border-[var(--border-hairline)]">
            <button
              type="button"
              data-testid="btn-open-drawer-in-inspect"
              onClick={() => onOpenRunInInspect(drawerRun)}
              className="btn-primary-cta h-9 w-full px-3 rounded-md font-semibold text-[12.5px] flex items-center justify-center gap-1.5 cursor-pointer"
            >
              <ExternalLink className="w-3.5 h-3.5" />
              Open Run in Inspect
            </button>

            {onCompareAsReference && (
              <button
                type="button"
                data-testid="btn-compare-as-reference"
                onClick={() => onCompareAsReference(drawerRun)}
                className="h-9 w-full px-3 rounded-md border border-[var(--accent-telemetry)]/45 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] hover:brightness-110 font-medium text-[12.5px] flex items-center justify-center gap-1.5 cursor-pointer transition-all"
              >
                <BookmarkCheck className="w-3.5 h-3.5" />
                Compare as Pre-Repair Reference
              </button>
            )}

            <button
              type="button"
              onClick={() => handleDownloadZip(drawerRun.run_id)}
              className="h-9 w-full px-3 rounded-md border border-[var(--border-strong)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] font-medium text-[12.5px] flex items-center justify-center gap-1.5 cursor-pointer transition-colors"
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
