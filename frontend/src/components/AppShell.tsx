"use client";

import React, { useState, useEffect } from "react";
import Link from "next/link";
import type { Asset, HealthStatus } from "@/lib/types";
import { api } from "@/lib/api";
import {
  Activity,
  Film,
  Database,
  Plus,
  Gauge,
  Loader2,
} from "lucide-react";

interface AppShellProps {
  currentTab: "live" | "batch" | "assets";
  onTabChange: (tab: "live" | "batch" | "assets") => void;
  assets: Asset[];
  activeAsset: Asset | null;
  onSelectActiveAsset: (asset: Asset | null) => void;
  onRefreshAssets: () => void;
  isV2Mode?: boolean;
  children: React.ReactNode;
}

const IS_HOSTED_DEMO = process.env.NEXT_PUBLIC_DEMO_MODE === "true";

export const AppShell: React.FC<AppShellProps> = ({
  currentTab,
  onTabChange,
  assets,
  activeAsset,
  onSelectActiveAsset,
  onRefreshAssets,
  isV2Mode = false,
  children,
}) => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [waitingTooLong, setWaitingTooLong] = useState<boolean>(false);
  const [showNewAssetModal, setShowNewAssetModal] = useState<boolean>(false);
  const [newAssetName, setNewAssetName] = useState<string>("");

  // Poll backend health smoothly (faster 3s cadence while waking up on hosted free tier)
  useEffect(() => {
    let cancel = false;
    const wakeTimer = setTimeout(() => {
      if (!cancel) setWaitingTooLong(true);
    }, 2000);

    const check = async () => {
      try {
        const h = await api.getHealth();
        if (!cancel) {
          setHealth(h);
          setWaitingTooLong(false);
        }
      } catch {
        if (!cancel) setHealth(null);
      }
    };
    check();
    const interval = setInterval(check, IS_HOSTED_DEMO ? 3000 : 5000);
    return () => {
      cancel = true;
      clearTimeout(wakeTimer);
      clearInterval(interval);
    };
  }, []);

  const handleCreateAsset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newAssetName.trim()) return;
    try {
      const created = await api.createAsset({
        name: newAssetName.trim(),
        default_target_roi: { x: 360, y: 110, width: 160, height: 160 },
        default_anchor_roi: { x: 60, y: 100, width: 160, height: 160 },
      });
      setShowNewAssetModal(false);
      setNewAssetName("");
      onRefreshAssets();
      onSelectActiveAsset(created);
    } catch (err) {
      console.error("Failed to create asset:", err);
    }
  };

  const isWakingHosted = !health && (IS_HOSTED_DEMO || !waitingTooLong);

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-100 flex flex-col">
      {/* Clean SaaS Header Bar */}
      <header className="h-14 bg-[#111317] border-b border-white/[0.08] px-4 lg:px-6 flex items-center justify-between gap-3 sticky top-0 z-40">
        {/* Brand & Subtitle */}
        <div className="flex items-center gap-3 shrink-0">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-md bg-sky-500/15 border border-sky-400/30 flex items-center justify-center shrink-0">
              <Activity className="w-4 h-4 text-sky-400" />
            </div>
            <span className="font-sans font-semibold text-base tracking-tight text-white whitespace-nowrap">
              PhaseSight
            </span>
          </div>

          <span className="hidden 2xl:inline-block h-4 w-px bg-white/[0.1]" />

          <span className="hidden 2xl:inline-block text-xs text-zinc-400 whitespace-nowrap">
            {isV2Mode ? "Multi-Sensor Optical Metrology" : "Optical Vibration Screening"}
          </span>
        </div>

        {/* Navigation Tabs */}
        <nav
          aria-label="Primary workspace navigation"
          className="flex items-center gap-1 bg-[#161920] border border-white/[0.08] rounded-lg p-1 text-xs font-sans shrink-0"
        >
          <button
            type="button"
            onClick={() => onTabChange("live")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md transition whitespace-nowrap shrink-0 cursor-pointer ${
              currentTab === "live"
                ? "bg-sky-500 text-slate-950 font-semibold"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.04]"
            }`}
          >
            <Activity className="w-3.5 h-3.5 shrink-0" />
            Live Monitor
          </button>
          <button
            type="button"
            onClick={() => onTabChange("batch")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md transition whitespace-nowrap shrink-0 cursor-pointer ${
              currentTab === "batch"
                ? "bg-sky-500 text-slate-950 font-semibold"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.04]"
            }`}
          >
            <Film className="w-3.5 h-3.5 shrink-0" />
            Batch Inspect
          </button>
          <button
            type="button"
            onClick={() => onTabChange("assets")}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md transition whitespace-nowrap shrink-0 cursor-pointer ${
              currentTab === "assets"
                ? "bg-sky-500 text-slate-950 font-semibold"
                : "text-zinc-400 hover:text-zinc-100 hover:bg-white/[0.04]"
            }`}
          >
            <Database className="w-3.5 h-3.5 shrink-0" />
            Assets &amp; History
          </button>
          <Link
            href="/target"
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-md text-zinc-400 hover:text-sky-300 hover:bg-white/[0.04] transition whitespace-nowrap shrink-0"
            title="Open Optical Bench Test Target (for camera & tracking verification)"
          >
            <Gauge className="w-3.5 h-3.5 text-sky-400 shrink-0" />
            <span className="hidden sm:inline">Optical Target</span>
          </Link>
        </nav>

        {/* Right Controls: Asset selector & Engine status */}
        <div className="flex items-center gap-2.5 shrink-0">
          {/* Active Asset Selector */}
          <div className="flex items-center gap-1.5 bg-[#161920] border border-white/[0.08] rounded-md px-2.5 py-1.5 text-xs font-sans whitespace-nowrap shrink-0">
            <span className="text-zinc-400 text-[11px]">Asset</span>
            <select
              aria-label="Active machine asset"
              data-testid="select-active-asset"
              value={activeAsset?.asset_id || ""}
              onChange={(e) => {
                const found = assets.find((a) => a.asset_id === e.target.value) || null;
                onSelectActiveAsset(found);
              }}
              className="bg-transparent text-zinc-100 outline-none cursor-pointer max-w-[140px] truncate font-medium"
            >
              <option value="" className="bg-[#161920]">
                None selected
              </option>
              {assets.map((a) => (
                <option key={a.asset_id} value={a.asset_id} className="bg-[#161920]">
                  {a.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => setShowNewAssetModal(true)}
              aria-label="Register new machine asset"
              className="text-zinc-400 hover:text-sky-400 ml-0.5 shrink-0 cursor-pointer"
              title="Register new asset"
            >
              <Plus className="w-3.5 h-3.5" />
            </button>
          </div>

          {/* Engine Status Pill (calm cold-start pill on hosted demo mode) */}
          {health?.status === "ok" ? (
            <div
              className="flex items-center gap-2 px-2.5 py-1.5 bg-[#161920] border border-white/[0.08] rounded-md text-xs font-sans whitespace-nowrap shrink-0"
              title={`Python ${health.python_version} · OpenCV ${health.versions.cv2} · FastAPI ${health.versions.fastapi}`}
            >
              <span className="w-2 h-2 rounded-full bg-emerald-400 shrink-0" />
              <span className="text-zinc-200 hidden sm:inline whitespace-nowrap">
                Engine Online
              </span>
              {health.active_session_id && (
                <span className="px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 border border-sky-500/20 text-[10px] font-medium shrink-0">
                  Busy
                </span>
              )}
            </div>
          ) : isWakingHosted ? (
            <div
              data-testid="engine-waking-pill"
              className="flex items-center gap-2 px-2.5 py-1.5 bg-amber-500/10 border border-amber-500/20 rounded-md text-xs font-sans text-amber-300 whitespace-nowrap shrink-0"
              title="Free-tier backend container is waking from idle; automatically retrying every 3s"
            >
              <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" />
              <span className="hidden md:inline">
                Waking hosted analysis engine (~30s on free tier)...
              </span>
              <span className="md:hidden">Waking engine...</span>
            </div>
          ) : (
            <div className="flex items-center gap-2 px-2.5 py-1.5 bg-rose-500/10 border border-rose-500/20 rounded-md text-xs font-sans text-rose-300 whitespace-nowrap shrink-0">
              <span className="w-2 h-2 rounded-full bg-rose-400 shrink-0" />
              <span className="hidden sm:inline">Engine Offline</span>
            </div>
          )}
        </div>
      </header>

      {/* Subtle Instrumentation Metadata Strip */}
      <div
        data-testid="app-header-subtitle"
        className="w-full bg-[#111317]/60 border-b border-white/[0.05] px-4 lg:px-6 py-1.5 flex items-center justify-between text-xs font-sans text-zinc-400"
      >
        <div className="flex items-center gap-2">
          <span className="w-1.5 h-1.5 rounded-full bg-sky-400 shrink-0" />
          <span>
            {isV2Mode
              ? "Calibrated multi-point optical metrology · IC-GN DIC · Hermitian CSD/ODS"
              : "Relative pixel displacement screening"}
          </span>
        </div>
        <div className="hidden sm:flex items-center gap-3 text-[11px] text-zinc-400">
          <span>
            {isV2Mode
              ? "Planar Homography · GUM Covariance Uncertainty · Local CPU"
              : "Guizar-Sicairos ZNCC · Welch PSD · Local CPU"}
          </span>
        </div>
      </div>

      {/* Main Content Area */}
      <main className="flex-1 p-5 lg:p-6 max-w-[1600px] w-full mx-auto">
        {children}
      </main>

      {/* Register Asset Modal */}
      {showNewAssetModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
          <form
            onSubmit={handleCreateAsset}
            className="w-full max-w-sm bg-[#111317] border border-white/[0.12] rounded-xl p-6 flex flex-col gap-4 text-zinc-100 shadow-2xl"
          >
            <h2 className="text-base font-semibold text-white">
              Register new machine asset
            </h2>

            <div className="flex flex-col gap-1.5 text-xs">
              <label htmlFor="new-asset-name" className="text-zinc-400 font-medium">
                Asset name
              </label>
              <input
                id="new-asset-name"
                type="text"
                required
                placeholder="e.g. Blower Fan B-12"
                value={newAssetName}
                onChange={(e) => setNewAssetName(e.target.value)}
                className="w-full bg-[#161920] border border-white/[0.12] rounded-lg px-3 py-2 text-white text-sm"
              />
            </div>

            <div className="flex justify-end gap-2 pt-3 border-t border-white/[0.08]">
              <button
                type="button"
                onClick={() => setShowNewAssetModal(false)}
                className="px-3.5 py-2 rounded-lg text-xs font-medium text-zinc-300 hover:bg-white/[0.06] transition cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold rounded-lg text-xs transition cursor-pointer"
              >
                Create Asset
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
};
