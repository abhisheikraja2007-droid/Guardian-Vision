"use client";

import { AlertEvaluation, ThresholdConfig, ThresholdValidation } from "@/lib/alertLogic";

interface ThresholdConfigurationProps {
  config: ThresholdConfig;
  validation: ThresholdValidation;
  evaluation: AlertEvaluation;
  isMuted: boolean;
  onChange: (next: ThresholdConfig) => void;
  onToggleMute: () => void;
}

function parseInputNumber(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) return null;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

export function ThresholdConfiguration({
  config,
  validation,
  evaluation,
  isMuted,
  onChange,
  onToggleMute,
}: ThresholdConfigurationProps) {
  const statusPillClass =
    evaluation.level === "Critical"
      ? "border-red-500/50 bg-red-500/15 text-red-300"
      : evaluation.level === "Elevated"
        ? "border-yellow-500/50 bg-yellow-500/15 text-yellow-300"
        : evaluation.level === "Normal"
          ? "border-teal-500/50 bg-teal-500/15 text-teal-300"
          : "border-slate-700 bg-slate-900 text-slate-400";

  return (
    <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">Alert Thresholds</h2>
          <p className="text-xs text-slate-400">
            Configure operator crowd-count thresholds (Elevated must be below Critical).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <span className={`rounded-full border px-2.5 py-1 text-xs font-medium ${statusPillClass}`}>
            Alert State: {evaluation.level}
          </span>
          <button
            type="button"
            onClick={onToggleMute}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              isMuted
                ? "border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-600"
                : "border-cyan-500/50 bg-cyan-500/15 text-cyan-300"
            }`}
          >
            {isMuted ? "Audio Muted" : "Audio Armed"}
          </button>
        </div>
      </div>

      <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="block space-y-1 text-xs">
          <span className="font-medium text-yellow-300">Elevated Threshold (count)</span>
          <input
            type="number"
            min={1}
            step={1}
            placeholder="Unset"
            value={config.elevatedThreshold ?? ""}
            onChange={(e) =>
              onChange({
                ...config,
                elevatedThreshold: parseInputNumber(e.target.value),
              })
            }
            className="w-full rounded-lg border border-slate-700 bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
          />
        </label>

        <label className="block space-y-1 text-xs">
          <span className="font-medium text-red-300">Critical Threshold (count)</span>
          <input
            type="number"
            min={1}
            step={1}
            placeholder="Unset"
            value={config.criticalThreshold ?? ""}
            onChange={(e) =>
              onChange({
                ...config,
                criticalThreshold: parseInputNumber(e.target.value),
              })
            }
            className="w-full rounded-lg border border-slate-700 bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
          />
        </label>
      </div>

      {!validation.valid && validation.error ? (
        <p className="mt-2 text-xs text-red-400" role="alert">
          {validation.error}
        </p>
      ) : (
        <p className="mt-2 text-xs text-slate-400">{evaluation.reason}</p>
      )}
    </div>
  );
}
