"use client";

import React, { useEffect, useRef, useState } from "react";
import type { HealthStatus, ValidityStateV2 } from "@/lib/types";
import { api } from "@/lib/api";
import {
  Activity,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Command,
  Compass,
  Crosshair,
  Database,
  Download,
  FlaskConical,
  Loader2,
  Play,
  Radio,
  Search,
  ShieldAlert,
  ShieldCheck,
  SunMedium,
  Moon,
  X,
} from "lucide-react";
import {
  cleanTechnicalProse,
  humanizeGateNotice,
  humanizeGateTitle,
  humanizeValidityState,
} from "@/lib/labels";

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
  trustAnnunciator?: TrustAnnunciator;
  guidedDemoActive: boolean;
  guidedDemoStep: GuidedDemoStep;
  guidedDemoBusy?: boolean;
  onToggleGuidedDemo: () => void;
  onSelectDemoStep: (step: GuidedDemoStep) => void;
  onExportBundle: () => void;
  canExportBundle: boolean;
  presets?: Array<{ preset_id: string; label: string; exists: boolean }>;
  usingPrecomputedDemo?: boolean;
  onSelectPreset?: (presetId: string) => void;
  onEngineReady?: () => void;
  children: React.ReactNode;
}

export const TrustAnnunciatorPill: React.FC<{
  annunciator: TrustAnnunciator;
  compact?: boolean;
}> = ({ annunciator, compact = false }) => {
  const [open, setOpen] = useState<boolean>(false);
  const [popoverPos, setPopoverPos] = useState<{
    top: number;
    right: number;
    maxWidth: number;
    maxHeight: number;
  } | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);

  const updatePos = React.useCallback(() => {
    const btn = btnRef.current;
    if (!btn || typeof window === "undefined") return;
    const rect = btn.getBoundingClientRect();
    setPopoverPos({
      top: Math.min(rect.bottom + 8, window.innerHeight - 200),
      right: Math.max(12, window.innerWidth - rect.right),
      maxWidth: Math.min(410, window.innerWidth - 24),
      maxHeight: Math.max(180, window.innerHeight - rect.bottom - 24),
    });
  }, []);

  useEffect(() => {
    if (!open) return;
    updatePos();
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        btnRef.current?.blur();
      }
    };
    const onRelayout = () => updatePos();
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", onRelayout);
    window.addEventListener("scroll", onRelayout, true);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", onRelayout);
      window.removeEventListener("scroll", onRelayout, true);
    };
  }, [open, updatePos]);

  const trustStyles =
    annunciator.state === "VALID"
      ? "text-[var(--accent-valid)] border-[var(--accent-valid)]/30 bg-[var(--accent-valid-dim)]"
      : annunciator.state === "DEGRADED"
        ? "text-[var(--accent-degraded)] border-[var(--accent-degraded)]/35 bg-[var(--accent-degraded-dim)]"
        : annunciator.state === "REJECTED"
          ? "text-[var(--accent-fault)] border-[var(--accent-fault)]/35 bg-[var(--accent-fault-dim)] hatch-rejected-surface"
          : "text-[var(--text-secondary)] border-[var(--border-hairline)] bg-[var(--bg-subtle)]";

  const shortText =
    annunciator.state === "VALID"
      ? "Valid"
      : annunciator.state === "DEGRADED"
        ? "Caution"
        : annunciator.state === "REJECTED"
          ? "Locked"
          : "Standby";

  return (
    <div ref={wrapRef} className="relative shrink-0">
      <button
        ref={btnRef}
        type="button"
        data-testid="trust-annunciator-pill"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        title={annunciator.detail || annunciator.label}
        className={`h-7 flex items-center gap-1.5 px-2.5 rounded-full border text-[11.5px] font-mono font-semibold whitespace-nowrap cursor-pointer transition-opacity hover:opacity-90 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-current/35 ${trustStyles}`}
      >
        {annunciator.state === "VALID" ? (
          <ShieldCheck className="w-3.5 h-3.5 shrink-0" />
        ) : annunciator.state === "STANDBY" ? (
          <Compass className="w-3.5 h-3.5 shrink-0" />
        ) : (
          <ShieldAlert className="w-3.5 h-3.5 shrink-0" />
        )}
        <span>
          {compact ? (
            shortText
          ) : annunciator.state === "VALID" && annunciator.label.includes("· Uncalibrated") ? (
            <>
              <span>Signal Valid</span>
              <span className="mx-1 opacity-55">·</span>
              <span className="text-[var(--accent-degraded)]">Uncalibrated</span>
            </>
          ) : (
            annunciator.label
          )}
        </span>
        {(annunciator.reasons?.length ?? 0) > 0 && (
          <ChevronDown className="w-3.5 h-3.5 opacity-70 shrink-0" />
        )}
      </button>

      {open && (
        <div
          data-testid="trust-reasons-popover"
          style={
            popoverPos
              ? {
                  position: "fixed",
                  top: `${popoverPos.top}px`,
                  right: `${popoverPos.right}px`,
                  width: `${popoverPos.maxWidth}px`,
                  maxHeight: `${popoverPos.maxHeight}px`,
                }
              : undefined
          }
          className="solid-popover fixed z-[1100] rounded-xl p-4 text-[13px] overflow-y-auto"
        >
          <div className="flex items-center justify-between pb-2.5 mb-2.5 border-b border-[var(--border-hairline)]">
            <span className="font-sans font-semibold text-[14px] text-[var(--text-primary)]">
              Measurement Trust · {humanizeValidityState(annunciator.state)}
            </span>
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                btnRef.current?.blur();
              }}
              className="p-0.5 rounded opacity-70 hover:opacity-100 cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          {annunciator.coverage && (
            <div className="font-sans text-[13px] text-[var(--text-secondary)] mb-3">
              <span className="font-medium text-[var(--text-primary)]">Coverage:</span>{" "}
              {cleanTechnicalProse(annunciator.coverage)}
            </div>
          )}
          {annunciator.reasons && annunciator.reasons.length > 0 ? (
            <div className="flex flex-col gap-2">
              <span className="text-[12px] font-sans font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                Gate Notices
              </span>
              <div className="flex flex-col gap-2">
                {annunciator.reasons.map((r) => (
                  <div
                    key={r}
                    title={r}
                    className="rounded-lg bg-[var(--bg-subtle)] border border-[var(--border-hairline)] p-2.5 flex flex-col gap-1"
                  >
                    <span className="self-start px-2 py-0.5 rounded bg-[var(--bg-surface-solid)] border border-[var(--border-hairline)] font-sans text-[12px] font-semibold text-[var(--text-primary)]">
                      {humanizeGateTitle(r)}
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
  );
};

const NAV_ITEMS: ReadonlyArray<{
  id: WorkspaceTab;
  label: string;
  shortLabel: string;
  title: string;
  shortcut: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "inspect", label: "Inspect", shortLabel: "Inspect", title: "Inspect", shortcut: "1", icon: Crosshair },
  { id: "runup", label: "Run-up", shortLabel: "Run-up", title: "Transient Run-up", shortcut: "2", icon: Activity },
  { id: "live", label: "Live", shortLabel: "Live", title: "Live Monitor", shortcut: "3", icon: Radio },
  { id: "disturbance", label: "Disturbance", shortLabel: "Disturbance", title: "Disturbance Lab", shortcut: "4", icon: FlaskConical },
  { id: "assets", label: "Assets", shortLabel: "Assets", title: "Assets & Audit", shortcut: "5", icon: Database },
];

export const AppShell: React.FC<AppShellProps> = ({
  currentTab,
  onTabChange,
  theme,
  onToggleTheme,
  guidedDemoActive,
  guidedDemoStep,
  guidedDemoBusy = false,
  onToggleGuidedDemo,
  onSelectDemoStep,
  onExportBundle,
  canExportBundle,
  presets = [],
  usingPrecomputedDemo = false,
  onSelectPreset,
  onEngineReady,
  children,
}) => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [engineEverReady, setEngineEverReady] = useState<boolean>(false);
  const onEngineReadyRef = useRef(onEngineReady);
  useEffect(() => {
    onEngineReadyRef.current = onEngineReady;
  }, [onEngineReady]);
  const wasReadyRef = useRef<boolean>(false);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [paletteQuery, setPaletteQuery] = useState<string>("");
  const [paletteCursor, setPaletteCursor] = useState<number>(0);
  const paletteInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      // Do not hijack shortcuts while a native modal <dialog open> (e.g. CalibrationModal) is open
      if (typeof document !== "undefined" && document.querySelector("dialog[open]")) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const isEditable = Boolean(
        target &&
          (target.tagName === "INPUT" ||
            target.tagName === "TEXTAREA" ||
            target.tagName === "SELECT" ||
            target.isContentEditable),
      );
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((open) => {
          const next = !open;
          if (next) {
            setPaletteQuery("");
            setPaletteCursor(0);
          }
          return next;
        });
        return;
      }
      if (e.key === "Escape" && paletteOpen) {
        setPaletteOpen(false);
        return;
      }
      if (!isEditable && !e.metaKey && !e.ctrlKey && !e.altKey && !paletteOpen) {
        const hit = NAV_ITEMS.find((item) => item.shortcut === e.key);
        if (hit) {
          onTabChange(hit.id);
        }
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, [onTabChange, paletteOpen]);

  useEffect(() => {
    if (paletteOpen) {
      const t = setTimeout(() => paletteInputRef.current?.focus(), 10);
      return () => clearTimeout(t);
    }
  }, [paletteOpen]);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const poll = async () => {
      try {
        const h = await api.getHealth();
        if (!cancelled) {
          setHealth(h);
          setEngineEverReady(true);
          if (!wasReadyRef.current) {
            wasReadyRef.current = true;
            onEngineReadyRef.current?.();
          }
          timer = setTimeout(poll, 8000);
        }
      } catch {
        if (!cancelled) {
          wasReadyRef.current = false;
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

  const currentStepMeta =
    GUIDED_DEMO_STEPS.find((s) => s.step === guidedDemoStep) ?? GUIDED_DEMO_STEPS[0];

  const paletteActions = React.useMemo(() => {
    const items: Array<{
      id: string;
      group: string;
      label: string;
      hint?: string;
      run: () => void;
    }> = [];
    for (const nav of NAV_ITEMS) {
      items.push({
        id: `tab:${nav.id}`,
        group: "Workspaces",
        label: `Switch to ${nav.title}`,
        hint: nav.shortcut,
        run: () => onTabChange(nav.id),
      });
    }
    if (onSelectPreset) {
      for (const p of presets.filter((pr) => pr.exists)) {
        items.push({
          id: `preset:${p.preset_id}`,
          group: "Hardware Benchmarks",
          label: p.label,
          hint: "Inspect",
          run: () => onSelectPreset(p.preset_id),
        });
      }
    }
    items.push({
      id: "action:demo",
      group: "Workflows",
      label: guidedDemoActive ? "Close Guided Demo" : "Launch Guided Demo",
      run: onToggleGuidedDemo,
    });
    items.push({
      id: "action:theme",
      group: "Appearance",
      label: theme === "dark" ? "Switch to Ceramic Light Mode" : "Switch to Carbon Dark Mode",
      run: onToggleTheme,
    });
    const q = paletteQuery.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (it) =>
        it.label.toLowerCase().includes(q) ||
        it.group.toLowerCase().includes(q) ||
        (it.hint && it.hint.toLowerCase().includes(q)),
    );
  }, [presets, onSelectPreset, onTabChange, guidedDemoActive, onToggleGuidedDemo, theme, onToggleTheme, paletteQuery]);

  return (
    <div className="h-[100dvh] w-full overflow-hidden flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      {/* Main Shell Body: 72px Left Carbon Workspace Rail + Full-Height Workspace Content */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <nav
          aria-label="Primary Workspaces"
          data-testid="workspace-rail"
          className="w-[72px] shrink-0 border-r border-[var(--border-hairline)] bg-[var(--bg-surface-solid)] flex flex-col items-center pb-2 px-1 z-30"
        >
          {/* Compact Optical Reticle Brand Mark */}
          <button
            type="button"
            data-testid="rail-brand-logo"
            title="PhaseSight — Optical Vibration Metrology"
            aria-label="PhaseSight"
            onClick={() => onTabChange("inspect")}
            className="h-[45px] w-full flex items-center justify-center border-b border-[var(--border-hairline)] mb-1.5 shrink-0 cursor-pointer hover:bg-[var(--bg-subtle-hover)]/60 transition-colors"
          >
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
                strokeOpacity="0.92"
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
                strokeOpacity="0.88"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          </button>
          <div className="w-full flex flex-col items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = currentTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-testid={`nav-tab-${item.id}`}
                  aria-current={active ? "page" : undefined}
                  title={`${item.title} (${item.shortcut})`}
                  onClick={() => onTabChange(item.id)}
                  className={`relative w-full py-2 px-1 rounded-lg flex flex-col items-center justify-center gap-1 cursor-pointer transition-all ${
                    active
                      ? "bg-[var(--bg-elevated-solid)] text-[var(--text-primary)] font-semibold shadow-[inset_0_1px_0_rgba(255,255,255,0.06),0_1px_2px_rgba(0,0,0,0.28)] [html[data-theme=light]_&]:bg-white [html[data-theme=light]_&]:shadow-[0_1px_3px_rgba(12,12,14,0.10),0_0_0_1px_rgba(12,12,14,0.06)]"
                      : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] font-medium"
                  }`}
                >
                  {active && (
                    <span
                      aria-hidden="true"
                      className="absolute left-0 top-1.5 bottom-1.5 w-[2.5px] rounded-r bg-[var(--accent-telemetry)]"
                    />
                  )}
                  <Icon
                    className={`w-[17px] h-[17px] shrink-0 ${
                      active ? "text-[var(--accent-telemetry)]" : ""
                    }`}
                  />
                  <span className="text-[10px] leading-tight tracking-tight whitespace-nowrap">
                    {item.shortLabel}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Bottom Utility Dock: ⌘K · Guided Demo · Export · Theme */}
          <div className="mt-auto w-full pt-2 border-t border-[var(--border-hairline)] flex flex-col items-center gap-1">
            <button
              type="button"
              data-testid="btn-command-palette"
              onClick={() => {
                setPaletteQuery("");
                setPaletteCursor(0);
                setPaletteOpen(true);
              }}
              title="Quick Command Palette (⌘K)"
              className="w-full py-1.5 px-1 rounded-lg flex flex-col items-center justify-center gap-0.5 cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] font-medium transition-colors"
            >
              <Command className="w-3.5 h-3.5 shrink-0" />
              <span className="font-mono text-[9.5px] leading-tight tracking-tight">⌘K</span>
            </button>

            <button
              type="button"
              data-testid="btn-guided-demo-toggle"
              aria-pressed={guidedDemoActive}
              onClick={onToggleGuidedDemo}
              title="Toggle 4-step Guided Demo walkthrough"
              className={`relative w-full py-1.5 px-1 rounded-lg flex flex-col items-center justify-center gap-1 cursor-pointer transition-colors ${
                guidedDemoActive
                  ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-semibold"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] font-medium"
              }`}
            >
              <Play className="w-4 h-4 shrink-0" />
              <span className="text-[10px] leading-[1.15] tracking-tight text-center">
                Guided
                <br />
                Demo
              </span>
            </button>

            <button
              type="button"
              data-testid="btn-topbar-export"
              onClick={onExportBundle}
              disabled={!canExportBundle}
              title={
                canExportBundle
                  ? "Download reproducible audit ZIP (manifest.json + displacements.csv)"
                  : "Run an analysis in Inspect to enable audit ZIP export"
              }
              className="w-full py-1.5 px-1 rounded-lg flex flex-col items-center justify-center gap-1 cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-35 disabled:cursor-not-allowed font-medium transition-colors"
            >
              <Download className="w-4 h-4 shrink-0" />
              <span className="text-[10px] leading-tight tracking-tight">Export</span>
            </button>

            <button
              type="button"
              data-testid="btn-theme-toggle"
              aria-label={theme === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode"}
              onClick={onToggleTheme}
              title={theme === "dark" ? "Switch to Ceramic Light Mode" : "Switch to Carbon Dark Mode"}
              className="w-full py-1.5 px-1 rounded-lg flex flex-col items-center justify-center gap-1 cursor-pointer text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] font-medium transition-colors"
            >
              {theme === "dark" ? (
                <SunMedium className="w-4 h-4 shrink-0" />
              ) : (
                <Moon className="w-4 h-4 shrink-0" />
              )}
              <span className="text-[10px] leading-tight tracking-tight">Theme</span>
            </button>
          </div>
        </nav>

        <div className="flex-1 min-w-0 min-h-0 flex flex-col overflow-hidden">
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
                  {usingPrecomputedDemo
                    ? "Instant demo preview active · Waking live analysis engine (15–30 s)..."
                    : `Connecting to analysis engine...${
                        engineEverReady
                          ? " Re-establishing telemetry link."
                          : " Initial cold container wake-up can take 15–30 s."
                      }`}
                </span>
              </div>
              <span className="hidden sm:inline text-xs opacity-80 shrink-0">
                Polling /api/v1/health
              </span>
            </div>
          )}

          {/* Optional 38px Guided Demo Ribbon */}
          {guidedDemoActive && (
            <div
              data-testid="guided-demo-ribbon"
              className="h-[38px] shrink-0 glass-bar border-b px-3.5 flex items-center justify-between gap-3 text-xs z-30"
            >
              <div className="flex items-center gap-1.5 shrink-0">
                <div className="inline-flex items-center rounded-md border border-[var(--border-hairline)] bg-[var(--bg-subtle)] p-0.5 mr-0.5">
                  <button
                    type="button"
                    data-testid="guided-demo-prev"
                    disabled={guidedDemoStep <= 1}
                    onClick={() =>
                      onSelectDemoStep(Math.max(1, guidedDemoStep - 1) as GuidedDemoStep)
                    }
                    title="Previous step"
                    className="h-6 w-6 inline-flex items-center justify-center rounded text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  >
                    <ChevronLeft className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    data-testid="guided-demo-next"
                    disabled={guidedDemoStep >= 4}
                    onClick={() =>
                      onSelectDemoStep(Math.min(4, guidedDemoStep + 1) as GuidedDemoStep)
                    }
                    title="Next step"
                    className="h-6 w-6 inline-flex items-center justify-center rounded text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer transition-colors"
                  >
                    <ChevronRight className="w-3.5 h-3.5" />
                  </button>
                </div>

                {GUIDED_DEMO_STEPS.map((item) => {
                  const isCurrent = guidedDemoStep === item.step;
                  return (
                    <button
                      key={item.step}
                      type="button"
                      data-testid={`guided-demo-step-${item.step}`}
                      onClick={() => onSelectDemoStep(item.step)}
                      className={`px-2.5 py-1 rounded-md text-xs font-medium whitespace-nowrap cursor-pointer border inline-flex items-center gap-1.5 transition-colors ${
                        isCurrent
                          ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] border-[var(--accent-telemetry)]/40 font-semibold"
                          : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)]"
                      }`}
                    >
                      {isCurrent && guidedDemoBusy && (
                        <Loader2 className="w-3 h-3 animate-spin shrink-0" />
                      )}
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="flex items-center gap-2 min-w-0">
                <span className="text-xs text-[var(--text-secondary)] truncate">
                  {guidedDemoBusy
                    ? `Running Step ${guidedDemoStep} — click any step to jump...`
                    : currentStepMeta.takeaway}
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
      </div>

      {/* ⌘K Quick Command & Preset Palette */}
      {paletteOpen && (
        <div
          data-testid="command-palette-dialog"
          role="dialog"
          aria-label="Quick Command Palette"
          onClick={() => setPaletteOpen(false)}
          className="fixed inset-0 z-[1000] bg-black/55 backdrop-blur-xs flex items-start justify-center pt-[14vh] px-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="solid-popover w-full max-w-[460px] rounded-xl overflow-hidden flex flex-col"
          >
            <div className="flex items-center gap-2 px-3.5 py-2.5 border-b border-[var(--border-hairline)]">
              <Search className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
              <input
                ref={paletteInputRef}
                type="text"
                value={paletteQuery}
                onChange={(e) => {
                  setPaletteQuery(e.target.value);
                  setPaletteCursor(0);
                }}
                onKeyDown={(e) => {
                  if (e.key === "ArrowDown") {
                    e.preventDefault();
                    setPaletteCursor((c) => Math.min(Math.max(0, paletteActions.length - 1), c + 1));
                  } else if (e.key === "ArrowUp") {
                    e.preventDefault();
                    setPaletteCursor((c) => Math.max(0, c - 1));
                  } else if (e.key === "Enter" && paletteActions[paletteCursor]) {
                    e.preventDefault();
                    paletteActions[paletteCursor].run();
                    setPaletteOpen(false);
                  } else if (e.key === "Escape") {
                    setPaletteOpen(false);
                  }
                }}
                placeholder="Jump to workspace, preset, or action..."
                className="flex-1 bg-transparent text-[13px] text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setPaletteOpen(false)}
                className="text-[11px] font-mono text-[var(--text-muted)] hover:text-[var(--text-primary)] px-1.5 py-0.5 rounded border border-[var(--border-hairline)] cursor-pointer"
              >
                ESC
              </button>
            </div>
            <div className="max-h-[352px] overflow-y-auto py-1.5">
              {paletteActions.length === 0 ? (
                <div className="px-4 py-6 text-center text-xs text-[var(--text-muted)]">
                  No matching commands
                </div>
              ) : (
                paletteActions.map((act, idx) => (
                  <button
                    key={act.id}
                    type="button"
                    onMouseEnter={() => setPaletteCursor(idx)}
                    onClick={() => {
                      act.run();
                      setPaletteOpen(false);
                    }}
                    className={`w-full px-3.5 py-2 flex items-center justify-between gap-3 text-left text-[12.5px] cursor-pointer transition-colors ${
                      idx === paletteCursor
                        ? "bg-[var(--accent-telemetry-dim)] text-[var(--accent-telemetry)] font-medium"
                        : "text-[var(--text-primary)] hover:bg-[var(--bg-subtle-hover)]"
                    }`}
                  >
                    <span className="truncate">{act.label}</span>
                    <span className="font-mono text-[10.5px] text-[var(--text-muted)] shrink-0">
                      {act.hint || act.group}
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
