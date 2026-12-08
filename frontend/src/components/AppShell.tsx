"use client";

import React, { useEffect, useRef, useState } from "react";
import type { HealthStatus, ValidityStateV2 } from "@/lib/types";
import { api } from "@/lib/api";
import {
  Activity,
  BookmarkCheck,
  ChevronDown,
  Compass,
  Crosshair,
  Database,
  Download,
  FlaskConical,
  Loader2,
  Play,
  Radio,
  Ruler,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  SunMedium,
  Moon,
  X,
} from "lucide-react";

export type WorkspaceTab = "inspect" | "runup" | "live" | "disturbance" | "assets";
export type GuidedDemoStep = 1 | 2 | 3 | 4;

export interface TrustAnnunciator {
  state: ValidityStateV2 | "STANDBY";
  label: string;
  reasons?: string[];
  coverage?: string;
  detail?: string;
}

export const GUIDED_DEMO_STEPS: ReadonlyArray<{
  step: GuidedDemoStep;
  label: string;
  takeaway: string;
  tab: WorkspaceTab;
}> = [
  {
    step: 1,
    label: "1 AutoMesh & VibeField",
    takeaway:
      "Multi-point IC-GN mesh, static anchor confirmation, and bounded Convex-Hull VibeField ODS.",
    tab: "inspect",
  },
  {
    step: 2,
    label: "2 Transient Run-Up",
    takeaway:
      "Time-localized STFT Campbell spectrogram revealing resonance crossings across the speed sweep.",
    tab: "runup",
  },
  {
    step: 3,
    label: "3 Evidence Diagnosis",
    takeaway:
      "Direct optical spatial physics separated transparently from accelerometer-trained ML priors.",
    tab: "inspect",
  },
  {
    step: 4,
    label: "4 Break the Measurement",
    takeaway:
      "Injected camera shake & blur cross the physics gate threshold, locking fault prediction cleanly.",
    tab: "disturbance",
  },
];

interface AppShellProps {
  currentTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  theme: "dark" | "light";
  onToggleTheme: () => void;
  trustAnnunciator: TrustAnnunciator;
  guidedDemoActive: boolean;
  guidedDemoStep: GuidedDemoStep;
  guidedDemoBusy?: boolean;
  onToggleGuidedDemo: () => void;
  onSelectDemoStep: (step: GuidedDemoStep) => void;
  onAutoMesh: () => void;
  onSaveBaseline: () => void;
  onOpenCalibrate: () => void;
  onExportBundle: () => void;
  canSaveBaseline: boolean;
  canExportBundle: boolean;
  isAutoMeshing?: boolean;
  calibrationLabel?: string;
  children: React.ReactNode;
}

const NAV_ITEMS: ReadonlyArray<{
  id: WorkspaceTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "inspect", label: "Inspect", icon: Crosshair },
  { id: "runup", label: "Run-up", icon: Activity },
  { id: "live", label: "Live", icon: Radio },
  { id: "disturbance", label: "Disturbance", icon: FlaskConical },
  { id: "assets", label: "Assets", icon: Database },
];

export const AppShell: React.FC<AppShellProps> = ({
  currentTab,
  onTabChange,
  theme,
  onToggleTheme,
  trustAnnunciator,
  guidedDemoActive,
  guidedDemoStep,
  guidedDemoBusy = false,
  onToggleGuidedDemo,
  onSelectDemoStep,
  onAutoMesh,
  onSaveBaseline,
  onOpenCalibrate,
  onExportBundle,
  canSaveBaseline,
  canExportBundle,
  isAutoMeshing = false,
  calibrationLabel,
  children,
}) => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [engineEverReady, setEngineEverReady] = useState<boolean>(false);
  const [trustPopoverOpen, setTrustPopoverOpen] = useState<boolean>(false);
  const trustWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!trustPopoverOpen) return;
    const onDown = (e: MouseEvent) => {
      if (trustWrapRef.current && !trustWrapRef.current.contains(e.target as Node)) {
        setTrustPopoverOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setTrustPopoverOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [trustPopoverOpen]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const poll = async () => {
      try {
        const h = await api.getHealth();
        if (!cancelled) {
          setHealth(h);
          setEngineEverReady(true);
          timer = setTimeout(poll, 8000);
        }
      } catch {
        if (!cancelled) {
          setHealth(null);
          timer = setTimeout(poll, 2500);
        }
      }
    };
    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);

  const trustStyles =
    trustAnnunciator.state === "VALID"
      ? "text-emerald-400 border-emerald-500/30 bg-emerald-500/10"
      : trustAnnunciator.state === "DEGRADED"
        ? "text-amber-400 border-amber-500/35 bg-amber-500/10"
        : trustAnnunciator.state === "REJECTED"
          ? "text-rose-400 border-rose-500/35 bg-rose-500/10 hatch-rejected-surface"
          : "text-[var(--text-secondary)] border-[var(--border-hairline)] bg-[var(--bg-subtle)]";

  const currentStepMeta =
    GUIDED_DEMO_STEPS.find((s) => s.step === guidedDemoStep) ?? GUIDED_DEMO_STEPS[0];

  return (
    <div className="h-[100dvh] w-full overflow-hidden flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* 48px Frosted-Glass Single-Row Top Command Bar */}
      <header
        data-testid="top-command-bar"
        className="h-12 shrink-0 glass-bar border-b px-3 lg:px-4 flex items-center justify-between gap-2 z-40"
      >
        {/* Left: Brand Identity & Primary Segmented Workspaces */}
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="flex items-center gap-2 shrink-0 pr-1">
            <svg
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <circle
                cx="12"
                cy="12"
                r="9.25"
                stroke="#38BDF8"
                strokeWidth="1.4"
                strokeOpacity="0.85"
              />
              <circle
                cx="12"
                cy="12"
                r="4.25"
                stroke="#F59E0B"
                strokeWidth="1.2"
                strokeDasharray="2 2"
              />
              <path
                d="M12 1.5V5M12 19V22.5M1.5 12H5M19 12H22.5"
                stroke="#38BDF8"
                strokeWidth="1.4"
                strokeLinecap="round"
              />
              <path
                d="M7.5 12C9 9.5 10.5 14.5 12 12C13.5 9.5 15 14.5 16.5 12"
                stroke="#10B981"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
            <div className="flex items-baseline gap-1.5">
              <span className="text-[13px] font-semibold tracking-tight whitespace-nowrap">
                PhaseSight
              </span>
              <span
                className={`hidden xl:inline-block w-1.5 h-1.5 rounded-full ${
                  health ? "bg-emerald-500" : "bg-amber-500"
                }`}
                title={health ? `Engine Ready · ${health.architecture}` : "Connecting to engine"}
              />
            </div>
          </div>

          <nav
            aria-label="Primary Workspaces"
            className="segmented-track flex items-center gap-0.5 p-0.5 rounded-lg shrink-0"
          >
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-testid={`nav-tab-${item.id}`}
                  aria-current={active ? "page" : undefined}
                  onClick={() => onTabChange(item.id)}
                  className={`flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium whitespace-nowrap cursor-pointer transition-all ${
                    active
                      ? "segmented-pill-active font-semibold"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <button
            type="button"
            data-testid="btn-guided-demo-toggle"
            aria-pressed={guidedDemoActive}
            onClick={onToggleGuidedDemo}
            className={`flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer border transition-colors ${
              guidedDemoActive
                ? "bg-[var(--accent-telemetry)] text-slate-950 border-transparent font-semibold"
                : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Play className="w-3 h-3 shrink-0" />
            <span>Guided Demo</span>
          </button>
        </div>

        {/* Center/Right: Never-Truncated Measurement Trust Annunciator + Reason Popover */}
        <div className="flex items-center gap-1.5 min-w-0 shrink-0">
          <div ref={trustWrapRef} className="relative shrink-0">
            <button
              type="button"
              data-testid="trust-annunciator-pill"
              aria-expanded={trustPopoverOpen}
              onClick={() => setTrustPopoverOpen((o) => !o)}
              title={trustAnnunciator.detail || trustAnnunciator.label}
              className={`flex items-center gap-1 px-2.5 py-1 rounded-full border text-[11px] font-mono font-semibold whitespace-nowrap cursor-pointer transition-opacity hover:opacity-90 ${trustStyles}`}
            >
              {trustAnnunciator.state === "VALID" ? (
                <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
              ) : trustAnnunciator.state === "STANDBY" ? (
                <Compass className="w-3.5 h-3.5 shrink-0" />
              ) : (
                <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
              )}
              <span>{trustAnnunciator.label}</span>
              {(trustAnnunciator.reasons?.length ?? 0) > 0 && (
                <ChevronDown className="w-3 h-3 opacity-70 shrink-0" />
              )}
            </button>

            {trustPopoverOpen && (
              <div
                data-testid="trust-reasons-popover"
                className={`absolute right-0 top-9 z-50 w-80 rounded-xl p-3 text-xs shadow-2xl border ${
                  theme === "light" ? "glass-pill-light" : "glass-pill"
                }`}
              >
                <div className="flex items-center justify-between pb-1.5 mb-2 border-b border-[var(--border-hairline)]">
                  <span className="font-mono font-semibold text-[11px]">
                    Measurement Trust · {trustAnnunciator.state}
                  </span>
                  <button
                    type="button"
                    onClick={() => setTrustPopoverOpen(false)}
                    className="p-0.5 rounded opacity-70 hover:opacity-100 cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
                {trustAnnunciator.coverage && (
                  <div className="font-mono text-[10px] opacity-80 mb-2">
                    Coverage: {trustAnnunciator.coverage}
                  </div>
                )}
                {trustAnnunciator.reasons && trustAnnunciator.reasons.length > 0 ? (
                  <div className="flex flex-col gap-1">
                    <span className="text-[10px] font-mono uppercase opacity-70">
                      Canonical Gate Notices
                    </span>
                    <div className="flex flex-wrap gap-1">
                      {trustAnnunciator.reasons.map((r) => (
                        <span
                          key={r}
                          className="px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] border border-[var(--border-hairline)] font-mono text-[10px]"
                        >
                          {r}
                        </span>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="text-[11px] opacity-80">
                    All acquisition, ego-motion, parallax, and coherence gates satisfied.
                  </div>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            data-testid="btn-topbar-automesh"
            onClick={onAutoMesh}
            disabled={isAutoMeshing}
            title="Propose adaptive 21/31/45 virtual sensor mesh via structure tensor & CRLB"
            className="flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-50 transition-colors"
          >
            <Sparkles className="w-3.5 h-3.5 text-[var(--accent-telemetry)] shrink-0" />
            <span>{isAutoMeshing ? "Meshing..." : "AutoMesh"}</span>
          </button>

          <button
            type="button"
            data-testid="btn-topbar-baseline"
            onClick={onSaveBaseline}
            disabled={!canSaveBaseline}
            title="Register current measured ODS mesh as healthy SpatialBaseline"
            className="flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            <BookmarkCheck className="w-3.5 h-3.5 text-[var(--accent-valid)] shrink-0" />
            <span>Baseline</span>
          </button>

          <button
            type="button"
            data-testid="btn-topbar-calibrate"
            onClick={onOpenCalibrate}
            title={
              calibrationLabel
                ? `Active calibration: ${calibrationLabel}`
                : "Open 4-point planar homography calibration modal"
            }
            className="flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] transition-colors"
          >
            <Ruler className="w-3.5 h-3.5 text-[var(--accent-degraded)] shrink-0" />
            <span>Calibrate</span>
          </button>

          <button
            type="button"
            data-testid="btn-topbar-export"
            onClick={onExportBundle}
            disabled={!canExportBundle}
            title="Download reproducible audit ZIP (manifest.json + displacements.csv)"
            className="flex items-center gap-1 px-2 py-1 rounded-md text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span>Export</span>
          </button>

          <button
            type="button"
            data-testid="btn-theme-toggle"
            aria-label={
              theme === "dark" ? "Switch to Spatial Alabaster light theme" : "Switch to Spatial Obsidian dark theme"
            }
            onClick={onToggleTheme}
            title={
              theme === "dark" ? "Spatial Obsidian (Dark) — Switch to Alabaster" : "Spatial Alabaster (Light) — Switch to Obsidian"
            }
            className="w-7 h-7 flex items-center justify-center rounded-md shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] transition-colors"
          >
            {theme === "dark" ? (
              <SunMedium className="w-3.5 h-3.5 text-amber-400" />
            ) : (
              <Moon className="w-3.5 h-3.5 text-slate-700" />
            )}
          </button>
        </div>
      </header>

      {/* Non-intrusive cold-start wake-up banner while FastAPI backend warms up */}
      {health === null && (
        <div
          role="status"
          data-testid="engine-wakeup-banner"
          className="h-7 shrink-0 border-b border-amber-500/30 bg-amber-500/10 px-3 lg:px-4 flex items-center justify-between gap-2 text-[11px] font-mono text-amber-300 z-30"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Loader2 className="w-3 h-3 animate-spin shrink-0 text-amber-400" />
            <span className="truncate">
              Connecting to analysis engine...
              {engineEverReady
                ? " Re-establishing telemetry link."
                : " Initial cold container wake-up can take 15–30 s."}
            </span>
          </div>
          <span className="hidden sm:inline text-[10px] opacity-80 shrink-0">
            Polling /api/v1/health
          </span>
        </div>
      )}

      {/* Optional 36px Guided Demo Ribbon */}
      {guidedDemoActive && (
        <div
          data-testid="guided-demo-ribbon"
          className="h-9 shrink-0 glass-bar border-b px-3 lg:px-4 flex items-center justify-between gap-2 text-xs z-30"
        >
          <div className="flex items-center gap-1 shrink-0">
            {GUIDED_DEMO_STEPS.map((item) => {
              const isCurrent = guidedDemoStep === item.step;
              return (
                <button
                  key={item.step}
                  type="button"
                  data-testid={`guided-demo-step-${item.step}`}
                  disabled={guidedDemoBusy}
                  onClick={() => onSelectDemoStep(item.step)}
                  className={`px-2 py-0.5 rounded text-[11px] font-medium whitespace-nowrap cursor-pointer border transition-colors ${
                    isCurrent
                      ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] border-[var(--accent-telemetry)]/40 font-semibold"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)]"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2 min-w-0">
            <span className="text-[11px] text-[var(--text-secondary)] truncate">
              {guidedDemoBusy ? "Loading live metrology demonstration..." : currentStepMeta.takeaway}
            </span>
            <button
              type="button"
              data-testid="btn-exit-guided-demo"
              onClick={onToggleGuidedDemo}
              title="Close Guided Demo ribbon"
              className="p-1 rounded hover:bg-[var(--bg-subtle-hover)] text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Bounded Viewport */}
      <main className="flex-1 min-h-0 flex flex-col overflow-hidden">{children}</main>
    </div>
  );
};
