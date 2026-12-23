"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { HelpCircle } from "lucide-react";

interface InfoTipProps {
  title?: string;
  body: string;
  testId?: string;
  align?: "left" | "right";
}

/** Subtle plain-English hover/click micro-guide icon rendered via fixed portal so overflow-hidden bars never clip it. */
export const InfoTip: React.FC<InfoTipProps> = ({
  title,
  body,
  testId,
  align = "left",
}) => {
  const [open, setOpen] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number; placeAbove: boolean } | null>(null);
  const wrapRef = useRef<HTMLSpanElement | null>(null);
  const btnRef = useRef<HTMLButtonElement | null>(null);

  const updatePos = useCallback(() => {
    const btn = btnRef.current;
    if (!btn || typeof window === "undefined") return;
    const rect = btn.getBoundingClientRect();
    const tipWidth = 264;
    const estHeight = 110;
    const placeAbove = rect.bottom + estHeight + 16 > window.innerHeight && rect.top > estHeight + 16;
    const rawLeft = align === "right" ? rect.right - tipWidth : rect.left;
    const left = Math.max(12, Math.min(window.innerWidth - tipWidth - 12, rawLeft));
    const top = placeAbove ? rect.top - 8 : rect.bottom + 8;
    setPos({ top, left, placeAbove });
  }, [align]);

  useEffect(() => {
    if (!open) return;
    updatePos();
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
        setPinned(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        setPinned(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updatePos);
    window.addEventListener("scroll", updatePos, true);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updatePos);
      window.removeEventListener("scroll", updatePos, true);
    };
  }, [open, updatePos]);

  const tooltipNode =
    open && pos && typeof document !== "undefined"
      ? createPortal(
          <span
            role="tooltip"
            data-testid={testId ? `${testId}-popover` : "infotip-popover"}
            style={{
              top: `${pos.top}px`,
              left: `${pos.left}px`,
              transform: pos.placeAbove ? "translateY(-100%)" : undefined,
            }}
            className="solid-popover fixed w-[264px] rounded-lg p-2.5 z-[1400] text-[12px] font-sans font-normal normal-case tracking-normal leading-relaxed text-[var(--text-secondary)] pointer-events-none"
          >
            {title && (
              <span className="block font-semibold text-[var(--text-primary)] mb-0.5">
                {title}
              </span>
            )}
            <span className="block">{body}</span>
          </span>,
          document.body,
        )
      : null;

  return (
    <span
      ref={wrapRef}
      className="relative inline-flex items-center"
      onMouseEnter={() => {
        setOpen(true);
        updatePos();
      }}
      onMouseLeave={() => {
        if (!pinned) setOpen(false);
      }}
    >
      <button
        ref={btnRef}
        type="button"
        data-testid={testId}
        aria-label={title ? `Help: ${title}` : "More information"}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setPinned((prev) => {
            const next = !prev;
            setOpen(next);
            if (next) updatePos();
            return next;
          });
        }}
        className="inline-flex items-center justify-center w-4 h-4 rounded-full text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent-telemetry)]"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {tooltipNode}
    </span>
  );
};
