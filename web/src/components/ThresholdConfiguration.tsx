"use client";

import { useState } from "react";
import { AlertEvaluation, ThresholdConfig, ThresholdValidation } from "@/lib/alertLogic";

interface ThresholdConfigurationProps {
  config: ThresholdConfig;
  validation: ThresholdValidation;
  evaluation: AlertEvaluation;
  isMuted: boolean;
  samplingIntervalMs: number;
  onChange: (next: ThresholdConfig) => void;
  onToggleMute: () => void;
  onSamplingIntervalChange: (ms: number) => void;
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
  samplingIntervalMs,
  onChange,
  onToggleMute,
  onSamplingIntervalChange,
}: ThresholdConfigurationProps) {
  const [expanded, setExpanded] = useState(false);

  const statusPillClass =
    evaluation.level === "Critical"
      ? "border-(--gv-critical)/50 bg-(--gv-critical)/15 text-red-300"
      : evaluation.level === "Elevated"
        ? "border-(--gv-amber)/60 bg-(--gv-amber-glow) text-(--gv-amber-bright)"
        : evaluation.level === "Normal"
          ? "border-(--gv-online)/50 bg-(--gv-online)/15 text-emerald-300"
          : "border-(--gv-border) bg-(--gv-background-secondary) text-neutral-400";

  return (
    <div className="rounded-2xl border border-(--gv-border) bg-(--gv-surface) p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="flex items-center gap-2.5 text-left"
        >
          <span className="text-xs font-mono text-(--gv-amber)">
            {expanded ? "▾" : "▸"}
          </span>
          <div>
            <h2 className="text-sm font-semibold text-neutral-100">
              Alert Thresholds &amp; Sampling Controls
            </h2>
            <p className="text-xs text-neutral-400">
              {config.elevatedThreshold !== null || config.criticalThreshold !== null
                ? `Elevated: ${config.elevatedThreshold ?? "Unset"} · Critical: ${config.criticalThreshold ?? "Unset"} · Sampling: ${samplingIntervalMs} ms`
                : "Configure operator crowd thresholds to activate local alerting."}
            </p>
          </div>
        </button>

        <div className="flex items-center gap-2">
          <span className={`rounded-full border px-2.5 py-1 text-xs font-medium ${statusPillClass}`}>
            Threshold Alert: {evaluation.level}
          </span>
          <button
            type="button"
            onClick={onToggleMute}
            className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              isMuted
                ? "border-(--gv-border) bg-(--gv-background-secondary) text-neutral-300 hover:border-(--gv-amber)/50"
                : "border-(--gv-amber)/60 bg-(--gv-amber-glow) text-(--gv-amber-bright)"
            }`}
          >
            {isMuted ? "Audio Muted" : "Audio Armed"}
          </button>
        </div>
      </div>

      {expanded && (
        <div className="mt-4 space-y-3 border-t border-(--gv-border) pt-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <label className="block space-y-1 text-xs">
              <span className="font-medium text-(--gv-amber)">Elevated Threshold (count)</span>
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
                className="w-full rounded-lg border border-(--gv-border) bg-(--gv-background-secondary) px-3 py-2 text-sm text-neutral-100 placeholder:text-neutral-600 focus:border-(--gv-amber) focus:outline-none"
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
                className="w-full rounded-lg border border-(--gv-border) bg-(--gv-background-secondary) px-3 py-2 text-sm text-neutral-100 placeholder:text-neutral-600 focus:border-(--gv-amber) focus:outline-none"
              />
            </label>

            <label className="block space-y-1 text-xs">
              <span className="font-medium text-neutral-300">
                Video / Camera Interval ({samplingIntervalMs} ms)
              </span>
              <div className="flex h-[38px] items-center gap-2 rounded-lg border border-(--gv-border) bg-(--gv-background-secondary) px-3">
                <input
                  type="range"
                  min={500}
                  max={1000}
                  step={100}
                  value={samplingIntervalMs}
                  onChange={(e) => onSamplingIntervalChange(Number(e.target.value))}
                  className="h-1.5 w-full accent-[#d99b66]"
                />
              </div>
            </label>
          </div>

          {!validation.valid && validation.error ? (
            <p className="text-xs text-(--gv-critical)" role="alert">
              {validation.error}
            </p>
          ) : (
            <p className="text-xs text-neutral-400">{evaluation.reason}</p>
          )}
        </div>
      )}
    </div>
  );
}
