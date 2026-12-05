"use client";

import type { MonitoringMode } from "@/lib/incidents";

interface MonitoringModeSelectorProps {
  mode: MonitoringMode;
  onChange: (mode: MonitoringMode) => void;
  disabled?: boolean;
}

const MODES: Array<{ id: MonitoringMode; label: string; subtitle: string }> = [
  { id: "single_frame", label: "Single Frame", subtitle: "Inspect still image" },
  { id: "video_upload", label: "Video Upload", subtitle: "Analyze MP4 stream" },
  { id: "live_camera", label: "Live Camera", subtitle: "Real-time webcam feed" },
];

export function MonitoringModeSelector({
  mode,
  onChange,
  disabled = false,
}: MonitoringModeSelectorProps) {
  return (
    <div
      className="grid grid-cols-1 gap-2 sm:grid-cols-3"
      role="tablist"
      aria-label="Monitoring input mode"
    >
      {MODES.map((item) => {
        const active = mode === item.id;
        return (
          <button
            key={item.id}
            type="button"
            role="tab"
            aria-selected={active}
            disabled={disabled}
            onClick={() => onChange(item.id)}
            className={`flex flex-col items-start rounded-xl border px-4 py-3 text-left transition ${
              active
                ? "border-[var(--gv-amber)]/70 bg-[var(--gv-amber-glow)] text-neutral-100 shadow-[0_0_20px_-10px_rgba(217,155,102,0.45)]"
                : "border-[var(--gv-border)] bg-[var(--gv-background-secondary)] text-neutral-300 hover:border-[var(--gv-amber)]/40 hover:bg-[var(--gv-surface-elevated)]"
            } disabled:cursor-not-allowed disabled:opacity-60`}
          >
            <span className={`text-sm font-semibold ${active ? "text-[var(--gv-amber-bright)]" : ""}`}>
              {item.label}
            </span>
            <span className="text-xs text-neutral-400">{item.subtitle}</span>
          </button>
        );
      })}
    </div>
  );
}
