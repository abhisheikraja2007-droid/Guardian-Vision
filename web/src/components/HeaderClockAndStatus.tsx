"use client";

import { useLiveClock } from "@/hooks/useLiveClock";
import { AuthenticatedOperator } from "@/lib/auth";
import { AlertLevel } from "@/lib/incidents";
import { EngineStatus } from "@/lib/metricsAdapter";

interface HeaderClockAndStatusProps {
  sectionTitle: string;
  engineStatus: EngineStatus;
  activeAlertLevel: AlertLevel;
  alertTriggerCount: number;
  operator: AuthenticatedOperator;
  onLogout: () => void;
}

export function HeaderClockAndStatus({
  sectionTitle,
  engineStatus,
  activeAlertLevel,
  alertTriggerCount,
  operator,
  onLogout,
}: HeaderClockAndStatusProps) {
  const clock = useLiveClock();

  const engineDotClass =
    engineStatus === "Online"
      ? "bg-teal-400"
      : engineStatus === "Standby"
        ? "bg-cyan-400"
        : engineStatus === "Warming Up"
          ? "bg-yellow-400 animate-pulse"
          : "bg-red-400";

  const alertBadgeClass =
    activeAlertLevel === "Critical"
      ? "border-red-500/40 bg-red-500/15 text-red-300"
      : activeAlertLevel === "Elevated"
        ? "border-yellow-500/40 bg-yellow-500/15 text-yellow-300"
        : "border-slate-700 bg-slate-900/80 text-slate-300";

  return (
    <header className="sticky top-0 z-20 border-b border-slate-800/90 bg-[#0B0F17]/95 backdrop-blur-md">
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 lg:px-8">
        <div className="min-w-0">
          <p className="text-[11px] font-semibold uppercase tracking-[0.2em] text-cyan-400">
            Guardian Vision · Operations Console
          </p>
          <h1 className="truncate text-lg font-semibold tracking-tight text-slate-100">
            {sectionTitle}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div
            className="hidden sm:flex items-center gap-3 rounded-lg border border-slate-800 bg-[#111827] px-3 py-1.5 text-xs text-slate-300"
            aria-label="Live operational clocks"
          >
            <span className="font-mono text-slate-400">{clock.utcDate}</span>
            <span className="h-3 w-px bg-slate-700" />
            <span className="font-mono">
              <span className="text-cyan-400">UTC</span> {clock.utcTime}
            </span>
            <span className="h-3 w-px bg-slate-700" />
            <span className="font-mono">
              <span className="text-teal-400">IST</span> {clock.istTime}
            </span>
          </div>

          <div
            className={`flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium ${alertBadgeClass}`}
          >
            <span>Alerts</span>
            <span className="rounded bg-slate-950/70 px-1.5 py-0.5 font-mono text-[11px]">
              {alertTriggerCount}
            </span>
          </div>

          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#111827] px-3 py-1.5 text-xs font-medium text-slate-200">
            <span className={`h-2 w-2 rounded-full ${engineDotClass}`} />
            <span>Engine: {engineStatus}</span>
          </div>

          <div className="flex items-center gap-2.5 rounded-lg border border-slate-800 bg-[#111827] px-3 py-1.5 text-xs">
            <div className="text-right leading-tight">
              <p className="font-medium text-slate-100">{operator.name}</p>
              <p className="text-[11px] text-slate-400">{operator.email}</p>
            </div>
            <button
              type="button"
              onClick={onLogout}
              className="rounded-md border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-cyan-500/50 hover:text-cyan-300"
            >
              Sign out
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
