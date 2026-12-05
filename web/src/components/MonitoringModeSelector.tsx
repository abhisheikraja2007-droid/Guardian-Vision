"use client";

import { MonitoringMode } from "@/lib/incidents";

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
                ? "border-cyan-500/70 bg-cyan-500/10 text-slate-100 shadow-[0_0_20px_-8px_rgba(6,182,212,0.5)]"
                : "border-slate-800 bg-[#111827]/90 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
            } disabled:cursor-not-allowed disabled:opacity-60`}
          >
            <span className="text-sm font-semibold">{item.label}</span>
            <span className="text-xs text-slate-400">{item.subtitle}</span>
          </button>
        );
      })}
    </div>
  );
}
