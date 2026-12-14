"use client";

import React, { useEffect, useRef, useState } from "react";
import type { HealthStatus, ValidityStateV2 } from "@/lib/types";
import { api } from "@/lib/api";
import {
  Activity,
  ChevronDown,
  Compass,
  Crosshair,
  Database,
  Download,
  FlaskConical,
  Loader2,
  Play,
  Radio,
  ShieldAlert,
  ShieldCheck,
  SunMedium,
  Moon,
  X,
} from "lucide-react";
import { cleanTechnicalProse, humanizeGateNotice } from "@/lib/labels";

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
      "2D Structural Plate (1,000 FPS) AutoMesh, calibrated planar scale, and bounded Convex-Hull VibeField ODS.",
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
  onExportBundle: () => void;
  canExportBundle: boolean;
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
  onExportBundle,
  canExportBundle,
  children,
}) => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [engineEverReady, setEngineEverReady] = useState<boolean>(false);
  const [trustPopoverOpen, setTrustPopoverOpen] = useState<boolean>(false);
  const trustWrapRef = useRef<HTMLDivElement | null>(null);
  const navRef = useRef<HTMLElement | null>(null);
  const navBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const [navSlider, setNavSlider] = useState<{ left: number; width: number }>({ left: 0, width: 0 });

  useEffect(() => {
    const updateSlider = () => {
      const activeEl = navBtnRefs.current[currentTab];
      if (!activeEl) return;
      setNavSlider({
        left: activeEl.offsetLeft,
        width: activeEl.offsetWidth,
      });
    };
    updateSlider();
    window.addEventListener("resize", updateSlider);
    return () => window.removeEventListener("resize", updateSlider);
  }, [currentTab]);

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
      ? "text-[var(--accent-valid)] border-[var(--accent-valid)]/30 bg-[var(--accent-valid-dim)]"
      : trustAnnunciator.state === "DEGRADED"
        ? "text-[var(--accent-degraded)] border-[var(--accent-degraded)]/35 bg-[var(--accent-degraded-dim)]"
        : trustAnnunciator.state === "REJECTED"
          ? "text-[var(--accent-fault)] border-[var(--accent-fault)]/35 bg-[var(--accent-fault-dim)] hatch-rejected-surface"
          : "text-[var(--text-secondary)] border-[var(--border-hairline)] bg-[var(--bg-subtle)]";

  const currentStepMeta =
    GUIDED_DEMO_STEPS.find((s) => s.step === guidedDemoStep) ?? GUIDED_DEMO_STEPS[0];

  return (
    <div className="h-[100dvh] w-full overflow-hidden flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* 56px Frosted-Glass Single-Row Top Command Bar */}
      <header
        data-testid="top-command-bar"
        className="h-14 shrink-0 glass-bar border-b px-4 flex items-center justify-between gap-3 z-40"
      >
        {/* Left: Brand Identity */}
        <div className="flex items-center gap-2 shrink-0">
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            aria-hidden="true"
            className="shrink-0"
          >
            <circle
              cx="12"
              cy="12"
              r="9.25"
              stroke="var(--accent-telemetry)"
              strokeWidth="1.4"
              strokeOpacity="0.85"
            />
            <circle
              cx="12"
              cy="12"
              r="4.25"
              stroke="currentColor"
              strokeOpacity="0.35"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
            <path
              d="M12 1.5V5M12 19V22.5M1.5 12H5M19 12H22.5"
              stroke="var(--accent-telemetry)"
              strokeWidth="1.4"
              strokeLinecap="round"
            />
            <path
              d="M7.5 12C9 9.5 10.5 14.5 12 12C13.5 9.5 15 14.5 16.5 12"
              stroke="currentColor"
              strokeOpacity="0.85"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
          </svg>
          <div className="flex items-center gap-1.5">
            <span className="text-[16px] font-semibold tracking-tight whitespace-nowrap">
              PhaseSight
            </span>
            <span
              className={`hidden xl:inline-block w-2 h-2 rounded-full ${
                health ? "bg-emerald-500" : "bg-amber-500"
              }`}
              title={health ? `Engine Ready · ${health.architecture}` : "Connecting to engine"}
            />
          </div>
        </div>

        {/* Center: Connected Folder-Style Workspace Navigation with Smooth Sliding Indicator */}
        <nav
          ref={navRef}
          aria-label="Primary Workspaces"
          className="relative self-end flex items-end gap-1 pt-2 shrink-0"
        >
          {navSlider.width > 0 && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute top-2 bottom-0 left-0 rounded-t-lg bg-[var(--bg-canvas)] border-x border-t border-[var(--border-hairline)] shadow-[inset_0_2px_0_0_var(--accent-telemetry)] transition-all duration-200 ease-out z-0"
              style={{
                width: `${navSlider.width}px`,
                transform: `translateX(${navSlider.left}px)`,
                marginBottom: "-1px",
              }}
            />
          )}
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = currentTab === item.id;
            return (
              <button
                key={item.id}
                ref={(el) => {
                  navBtnRefs.current[item.id] = el;
                }}
                type="button"
                data-testid={`nav-tab-${item.id}`}
                aria-current={active ? "page" : undefined}
                onClick={() => onTabChange(item.id)}
                className={`relative z-10 h-[42px] flex items-center gap-1.5 px-3.5 rounded-t-lg text-[13.5px] whitespace-nowrap cursor-pointer transition-colors duration-200 ${
                  active
                    ? "-mb-px font-semibold text-[var(--accent-telemetry)] border-b border-[var(--bg-canvas)]"
                    : "mb-1 rounded-lg font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
                }`}
              >
                <Icon className="w-[15px] h-[15px] shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right: Guided Demo + Compact Trust Pill + Export + Theme Toggle */}
        <div className="flex items-center gap-2 min-w-0 shrink-0">
          <button
            type="button"
            data-testid="btn-guided-demo-toggle"
            aria-pressed={guidedDemoActive}
            onClick={onToggleGuidedDemo}
            className={`h-9 flex items-center gap-1.5 px-3 rounded-lg text-[13px] font-medium whitespace-nowrap shrink-0 cursor-pointer border transition-colors ${
              guidedDemoActive
                ? "border-[var(--accent-telemetry)]/50 bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                : "border-[var(--border-hairline)] bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Play className="w-3.5 h-3.5 shrink-0" />
            <span>Guided Demo</span>
          </button>

          <div ref={trustWrapRef} className="relative shrink-0">
            <button
              type="button"
              data-testid="trust-annunciator-pill"
              aria-expanded={trustPopoverOpen}
              onClick={() => setTrustPopoverOpen((o) => !o)}
              title={trustAnnunciator.detail || trustAnnunciator.label}
              className={`h-8 flex items-center gap-1.5 px-3 rounded-full border text-[12.5px] font-mono font-semibold whitespace-nowrap cursor-pointer transition-opacity hover:opacity-90 ${trustStyles}`}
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
                <ChevronDown className="w-3.5 h-3.5 opacity-70 shrink-0" />
              )}
            </button>

            {trustPopoverOpen && (
              <div
                data-testid="trust-reasons-popover"
                className="solid-popover absolute right-0 top-10 z-[999] w-[420px] rounded-xl p-4 text-[13px]"
              >
                <div className="flex items-center justify-between pb-2.5 mb-2.5 border-b border-[var(--border-hairline)]">
                  <span className="font-sans font-semibold text-[14px] text-[var(--text-primary)]">
                    Measurement Trust · {trustAnnunciator.state}
                  </span>
                  <button
                    type="button"
                    onClick={() => setTrustPopoverOpen(false)}
                    className="p-0.5 rounded opacity-70 hover:opacity-100 cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {trustAnnunciator.coverage && (
                  <div className="font-sans text-[13px] text-[var(--text-secondary)] mb-3">
                    <span className="font-medium text-[var(--text-primary)]">Coverage:</span>{" "}
                    {cleanTechnicalProse(trustAnnunciator.coverage)}
                  </div>
                )}
                {trustAnnunciator.reasons && trustAnnunciator.reasons.length > 0 ? (
                  <div className="flex flex-col gap-2">
                    <span className="text-[12px] font-sans font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                      Gate Notices
                    </span>
                    <div className="flex flex-col gap-2">
                      {trustAnnunciator.reasons.map((r) => (
                        <div
                          key={r}
                          className="rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] p-2.5 flex flex-col gap-1"
                        >
                          <span className="self-start px-2 py-0.5 rounded bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] font-mono text-[12px] font-medium text-[var(--text-primary)]">
                            {r}
                          </span>
                          <span className="text-[13px] text-[var(--text-secondary)] leading-snug">
                            {humanizeGateNotice(r)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                    All acquisition, ego-motion, parallax, and coherence gates satisfied.
                  </div>
                )}
              </div>
            )}
          </div>

          <button
            type="button"
            data-testid="btn-topbar-export"
            onClick={onExportBundle}
            disabled={!canExportBundle}
            title="Download reproducible audit ZIP (manifest.json + displacements.csv)"
            className="h-9 flex items-center gap-1.5 px-3 rounded-lg text-[13px] font-medium whitespace-nowrap shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
          >
            <Download className="w-3.5 h-3.5 shrink-0" />
            <span>Export</span>
          </button>

          <button
            type="button"
            data-testid="btn-theme-toggle"
            aria-label={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
            onClick={onToggleTheme}
            title={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
            className="w-9 h-9 flex items-center justify-center rounded-lg shrink-0 cursor-pointer border border-[var(--border-hairline)] bg-[var(--bg-subtle)] hover:bg-[var(--bg-subtle-hover)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] transition-colors"
          >
            {theme === "dark" ? (
              <SunMedium className="w-4 h-4" />
            ) : (
              <Moon className="w-4 h-4" />
            )}
          </button>
        </div>
      </header>

      {/* Non-intrusive cold-start wake-up banner while FastAPI backend warms up */}
      {health === null && (
        <div
          role="status"
          data-testid="engine-wakeup-banner"
          className="h-8 shrink-0 border-b border-amber-500/30 bg-amber-500/10 px-4 flex items-center justify-between gap-2 text-xs font-mono text-amber-300 z-30"
        >
          <div className="flex items-center gap-2 min-w-0">
            <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0 text-amber-400" />
            <span className="truncate">
              Connecting to analysis engine...
              {engineEverReady
                ? " Re-establishing telemetry link."
                : " Initial cold container wake-up can take 15–30 s."}
            </span>
          </div>
          <span className="hidden sm:inline text-xs opacity-80 shrink-0">
            Polling /api/v1/health
          </span>
        </div>
      )}

      {/* Optional 40px Guided Demo Ribbon */}
      {guidedDemoActive && (
        <div
          data-testid="guided-demo-ribbon"
          className="h-10 shrink-0 glass-bar border-b px-4 flex items-center justify-between gap-3 text-xs z-30"
        >
          <div className="flex items-center gap-1.5 shrink-0">
            {GUIDED_DEMO_STEPS.map((item) => {
              const isCurrent = guidedDemoStep === item.step;
              return (
                <button
                  key={item.step}
                  type="button"
                  data-testid={`guided-demo-step-${item.step}`}
                  disabled={guidedDemoBusy}
                  onClick={() => onSelectDemoStep(item.step)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium whitespace-nowrap cursor-pointer border transition-colors ${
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
            <span className="text-xs text-[var(--text-secondary)] truncate">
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
