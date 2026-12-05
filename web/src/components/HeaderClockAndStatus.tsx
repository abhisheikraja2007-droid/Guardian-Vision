"use client";

import { useEffect, useRef, useState } from "react";
import { useLiveClock } from "@/hooks/useLiveClock";
import type { AuthenticatedOperator } from "@/lib/auth";
import type { AlertLevel } from "@/lib/incidents";
import type { EngineStatus } from "@/lib/metricsAdapter";

interface HeaderClockAndStatusProps {
  sectionTitle: string;
  engineStatus: EngineStatus;
  serviceHealthLabel: string;
  lastHealthCheckAt: string | null;
  lastLatencyMs: number | null;
  sessionStartedAt: string | null;
  activeAlertLevel: AlertLevel;
  alertTriggerCount: number;
  operator: AuthenticatedOperator;
  onLogout: () => void;
}

export function HeaderClockAndStatus({
  sectionTitle,
  engineStatus,
  serviceHealthLabel,
  lastHealthCheckAt,
  lastLatencyMs,
  sessionStartedAt,
  activeAlertLevel,
  alertTriggerCount,
  operator,
  onLogout,
}: HeaderClockAndStatusProps) {
  const clock = useLiveClock();
  const [popoverOpen, setPopoverOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!popoverOpen) return;
    const handlePointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setPopoverOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPopoverOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [popoverOpen]);

  const engineDotClass =
    engineStatus === "Online"
      ? "bg-[var(--gv-online)]"
      : engineStatus === "Standby"
        ? "bg-[var(--gv-amber)]"
        : engineStatus === "Warming Up"
          ? "bg-[var(--gv-amber-bright)] animate-pulse"
          : "bg-[var(--gv-critical)]";

  const alertBadgeClass =
    activeAlertLevel === "Critical"
      ? "border-[var(--gv-critical)]/50 bg-[var(--gv-critical)]/15 text-red-300"
      : activeAlertLevel === "Elevated"
        ? "border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)] text-[var(--gv-amber-bright)]"
        : "border-[var(--gv-border)] bg-[var(--gv-surface)] text-neutral-300";

  return (
    <header className="sticky top-0 z-30 border-b border-[var(--gv-border)] bg-[var(--gv-background)]/95 backdrop-blur-md">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 lg:px-8">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-[0.2em] text-[var(--gv-amber)]">
            Guardian Vision · Operations Console
          </p>
          <h1 className="truncate text-lg font-semibold tracking-tight text-neutral-100">
            {sectionTitle}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            className="hidden sm:flex items-center gap-3 rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-1.5 text-xs text-neutral-300"
            aria-label="Live operational clocks"
          >
            <span className="font-mono text-neutral-400">{clock.utcDate}</span>
            <span className="h-3 w-px bg-white/10" />
            <span className="font-mono">
              <span className="text-[var(--gv-amber)]">UTC</span> {clock.utcTime}
            </span>
            <span className="h-3 w-px bg-white/10" />
            <span className="font-mono">
              <span className="text-[var(--gv-amber-bright)]">IST</span> {clock.istTime}
            </span>
          </div>

          <div
            className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium ${alertBadgeClass}`}
          >
            <span>Alerts</span>
            <span className="rounded bg-black/50 px-1.5 py-0.5 font-mono text-[11px]">
              {alertTriggerCount}
            </span>
          </div>

          <div ref={containerRef} className="relative">
            <button
              ref={triggerRef}
              type="button"
              aria-expanded={popoverOpen}
              aria-controls="engine-health-popover"
              onClick={() => setPopoverOpen((prev) => !prev)}
              className="flex items-center gap-2 rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-1.5 text-xs font-medium text-neutral-200 transition hover:border-[var(--gv-amber)]/60"
            >
              <span className={`h-2 w-2 rounded-full ${engineDotClass}`} />
              <span>Engine: {engineStatus}</span>
              <span className="text-[10px] text-neutral-400" aria-hidden="true">
                {popoverOpen ? "▴" : "▾"}
              </span>
            </button>

            {popoverOpen && (
              <div
                id="engine-health-popover"
                role="dialog"
                aria-label="Engine health details"
                className="absolute right-0 mt-2 w-72 rounded-xl border border-[var(--gv-border)] bg-[var(--gv-surface-elevated)] p-4 text-xs shadow-2xl"
              >
                <div className="mb-3 flex items-center justify-between border-b border-[var(--gv-border)] pb-2">
                  <span className="font-semibold uppercase tracking-widest text-[var(--gv-amber)]">
                    Engine Health
                  </span>
                  <span className="font-mono text-[11px] text-neutral-400">{engineStatus}</span>
                </div>

                <dl className="space-y-2">
                  <div className="flex justify-between gap-2">
                    <dt className="text-neutral-400">Service Status</dt>
                    <dd className="font-medium text-neutral-100">{serviceHealthLabel}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-neutral-400">Last Latency</dt>
                    <dd className="font-mono text-neutral-100">
                      {lastLatencyMs !== null ? `${lastLatencyMs} ms` : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-neutral-400">Last Health Check</dt>
                    <dd className="font-mono text-neutral-100">
                      {lastHealthCheckAt ? new Date(lastHealthCheckAt).toLocaleTimeString() : "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-neutral-400">Operator</dt>
                    <dd className="truncate font-medium text-neutral-100">{operator.name}</dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-neutral-400">Session Started</dt>
                    <dd className="font-mono text-neutral-100">
                      {sessionStartedAt ? new Date(sessionStartedAt).toLocaleTimeString() : "—"}
                    </dd>
                  </div>
                </dl>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2.5 rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-1.5 text-xs">
            <div className="text-right leading-tight">
              <p className="font-medium text-neutral-100">{operator.name}</p>
              <p className="text-[11px] text-neutral-400">{operator.email}</p>
            </div>
            <button
              type="button"
              onClick={onLogout}
              className="rounded-md border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-2.5 py-1 text-xs font-medium text-neutral-300 transition hover:border-[var(--gv-amber)]/60 hover:text-[var(--gv-amber)]"
            >
              Sign out
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
