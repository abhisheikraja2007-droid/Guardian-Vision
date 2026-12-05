"use client";

import { useState } from "react";
import { ROIOverlay, ROISummaryBar } from "@/components/ROISelector";
import { NormalizedROI } from "@/lib/incidents";

export type HeatmapViewMode = "original" | "overlay" | "side_by_side";

interface HeatmapViewerProps {
  originalSrc: string | null;
  heatmapBase64: string | null;
  roi: NormalizedROI | null;
  onRoiChange: (roi: NormalizedROI | null) => void;
  roiInteractive?: boolean;
  emptyLabel?: string;
}

export function HeatmapViewer({
  originalSrc,
  heatmapBase64,
  roi,
  onRoiChange,
  roiInteractive = true,
  emptyLabel = "Select or capture a frame to visualize crowd density.",
}: HeatmapViewerProps) {
  const [viewMode, setViewMode] = useState<HeatmapViewMode>("overlay");
  const [opacity, setOpacity] = useState<number>(80);
  const [naturalSize, setNaturalSize] = useState<{ width: number; height: number }>({
    width: 1024,
    height: 576,
  });

  const heatmapSrc = heatmapBase64 ? `data:image/png;base64,${heatmapBase64}` : null;

  const handleImageLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const img = e.currentTarget;
    if (img.naturalWidth > 0 && img.naturalHeight > 0) {
      setNaturalSize({ width: img.naturalWidth, height: img.naturalHeight });
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-1 text-xs">
          {(
            [
              { id: "original", label: "Original" },
              { id: "overlay", label: "Heatmap Overlay" },
              { id: "side_by_side", label: "Side-by-Side" },
            ] as const
          ).map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => setViewMode(item.id)}
              className={`rounded-md px-3 py-1.5 font-medium transition ${
                viewMode === item.id
                  ? "bg-[var(--gv-amber-glow)] text-[var(--gv-amber-bright)]"
                  : "text-neutral-400 hover:text-neutral-200"
              }`}
            >
              {item.label}
            </button>
          ))}
        </div>

        {viewMode === "overlay" && heatmapSrc && (
          <label className="flex items-center gap-2.5 text-xs text-neutral-300">
            <span>Heatmap Opacity</span>
            <input
              type="range"
              min={0}
              max={100}
              value={opacity}
              onChange={(e) => setOpacity(Number(e.target.value))}
              className="h-1.5 w-28 accent-[#d99b66]"
            />
            <span className="w-9 text-right font-mono text-[var(--gv-amber-bright)]">{opacity}%</span>
          </label>
        )}
      </div>

      {!originalSrc && !heatmapSrc ? (
        <div className="flex min-h-[280px] items-center justify-center rounded-xl border border-dashed border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-6 text-center text-sm text-neutral-400">
          {emptyLabel}
        </div>
      ) : viewMode === "side_by_side" ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div className="space-y-1.5">
            <p className="text-[11px] font-medium uppercase tracking-wider text-neutral-400">
              Source Frame
            </p>
            <div className="relative overflow-hidden rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)]">
              {originalSrc ? (
                <>
                  <img
                    src={originalSrc}
                    alt="Source frame"
                    onLoad={handleImageLoad}
                    className="block h-auto w-full select-none object-contain"
                  />
                  <ROIOverlay roi={roi} onChange={onRoiChange} enabled={roiInteractive} />
                </>
              ) : (
                <div className="flex min-h-[220px] items-center justify-center text-xs text-neutral-500">
                  No source frame
                </div>
              )}
            </div>
          </div>

          <div className="space-y-1.5">
            <p className="text-[11px] font-medium uppercase tracking-wider text-[var(--gv-amber)]">
              Density Heatmap
            </p>
            <div className="relative overflow-hidden rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)]">
              {heatmapSrc ? (
                <>
                  <img
                    src={heatmapSrc}
                    alt="Crowd density heatmap"
                    className="block h-auto w-full select-none object-contain"
                  />
                  <ROIOverlay roi={roi} onChange={onRoiChange} enabled={false} />
                </>
              ) : (
                <div className="flex min-h-[220px] items-center justify-center text-xs text-neutral-500">
                  Awaiting analysis heatmap
                </div>
              )}
            </div>
          </div>
        </div>
      ) : (
        <div className="relative overflow-hidden rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)]">
          {originalSrc && (
            <img
              src={originalSrc}
              alt="Monitored crowd frame"
              onLoad={handleImageLoad}
              className="block h-auto w-full select-none object-contain"
            />
          )}
          {viewMode === "overlay" && heatmapSrc && (
            <img
              src={heatmapSrc}
              alt="Crowd density overlay"
              style={{ opacity: originalSrc ? opacity / 100 : 1 }}
              className={`${
                originalSrc ? "pointer-events-none absolute inset-0 h-full w-full object-contain" : "block h-auto w-full object-contain"
              } select-none`}
            />
          )}
          {originalSrc && (
            <ROIOverlay roi={roi} onChange={onRoiChange} enabled={roiInteractive} />
          )}
        </div>
      )}

      {(originalSrc || heatmapSrc) && roiInteractive && (
        <ROISummaryBar
          roi={roi}
          naturalWidth={naturalSize.width}
          naturalHeight={naturalSize.height}
          hasInferenceResult={Boolean(heatmapSrc)}
          onClear={() => onRoiChange(null)}
        />
      )}
    </div>
  );
}
