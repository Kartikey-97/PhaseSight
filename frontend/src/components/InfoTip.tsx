"use client";

import React, { useEffect, useRef, useState } from "react";
import { HelpCircle } from "lucide-react";

interface InfoTipProps {
  title?: string;
  body: string;
  testId?: string;
  align?: "left" | "right";
}

/** Subtle plain-English hover/click micro-guide icon for technical headers. */
export const InfoTip: React.FC<InfoTipProps> = ({
  title,
  body,
  testId,
  align = "left",
}) => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [open]);

  return (
    <span
      ref={wrapRef}
      className="relative inline-flex items-center"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        data-testid={testId}
        aria-label={title ? `Help: ${title}` : "More information"}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        className="inline-flex items-center justify-center w-4 h-4 rounded-full text-[var(--text-muted)] hover:text-[var(--text-primary)] cursor-pointer transition-colors focus:outline-none focus-visible:ring-1 focus-visible:ring-[var(--accent-telemetry)]"
      >
        <HelpCircle className="w-3.5 h-3.5" />
      </button>
      {open && (
        <span
          role="tooltip"
          className={`solid-popover absolute top-full mt-1.5 w-64 rounded-lg p-2.5 z-[999] text-[12px] font-sans font-normal normal-case tracking-normal leading-relaxed text-[var(--text-secondary)] pointer-events-none ${
            align === "right" ? "right-0" : "left-0"
          }`}
        >
          {title && (
            <span className="block font-semibold text-[var(--text-primary)] mb-0.5">
              {title}
            </span>
          )}
          <span className="block">{body}</span>
        </span>
      )}
    </span>
  );
};
