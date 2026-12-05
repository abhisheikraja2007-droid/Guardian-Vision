"use client";

import { useCallback, useRef, useState } from "react";
import { NormalizedROI } from "@/lib/incidents";
import {
  buildNormalizedROI,
  clamp01,
  moveNormalizedROI,
  resizeNormalizedROI,
  roiToPixelRect,
} from "@/lib/roiLogic";

interface ROIOverlayProps {
  roi: NormalizedROI | null;
  onChange: (roi: NormalizedROI | null) => void;
  enabled: boolean;
}

type DragState =
  | { type: "create"; startX: number; startY: number }
  | { type: "move"; startX: number; startY: number; initial: NormalizedROI }
  | { type: "resize"; corner: "nw" | "ne" | "sw" | "se"; initial: NormalizedROI };

export function ROIOverlay({ roi, onChange, enabled }: ROIOverlayProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [drag, setDrag] = useState<DragState | null>(null);

  const toNormalizedPoint = useCallback((clientX: number, clientY: number) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) {
      return { x: 0, y: 0 };
    }
    return {
      x: clamp01((clientX - rect.left) / rect.width),
      y: clamp01((clientY - rect.top) / rect.height),
    };
  }, []);

  const handlePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!enabled) return;
      e.preventDefault();
      e.currentTarget.setPointerCapture(e.pointerId);
      const pt = toNormalizedPoint(e.clientX, e.clientY);
      setDrag({ type: "create", startX: pt.x, startY: pt.y });
    },
    [enabled, toNormalizedPoint],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (!drag) return;
      const pt = toNormalizedPoint(e.clientX, e.clientY);
      if (drag.type === "create") {
        const next = buildNormalizedROI(drag.startX, drag.startY, pt.x, pt.y, 0.02);
        onChange(next);
      } else if (drag.type === "move") {
        onChange(moveNormalizedROI(drag.initial, pt.x - drag.startX, pt.y - drag.startY));
      } else if (drag.type === "resize") {
        onChange(resizeNormalizedROI(drag.initial, drag.corner, pt.x, pt.y));
      }
    },
    [drag, onChange, toNormalizedPoint],
  );

  const handlePointerUp = useCallback(() => {
    setDrag(null);
  }, []);

  if (!enabled) return null;

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      className="absolute inset-0 z-10 cursor-crosshair touch-none select-none"
      aria-label="Region of interest selection canvas"
    >
      {roi && (
        <div
          onPointerDown={(e) => {
            e.stopPropagation();
            e.currentTarget.parentElement?.setPointerCapture(e.pointerId);
            const pt = toNormalizedPoint(e.clientX, e.clientY);
            setDrag({ type: "move", startX: pt.x, startY: pt.y, initial: roi });
          }}
          style={{
            left: `${roi.xMin * 100}%`,
            top: `${roi.yMin * 100}%`,
            width: `${(roi.xMax - roi.xMin) * 100}%`,
            height: `${(roi.yMax - roi.yMin) * 100}%`,
          }}
          className="absolute cursor-move border-2 border-cyan-400 bg-cyan-400/15 shadow-[0_0_0_1px_rgba(11,15,23,0.8)]"
        >
          {(["nw", "ne", "sw", "se"] as const).map((corner) => {
            const posClass =
              corner === "nw"
                ? "-left-1.5 -top-1.5 cursor-nwse-resize"
                : corner === "ne"
                  ? "-right-1.5 -top-1.5 cursor-nesw-resize"
                  : corner === "sw"
                    ? "-left-1.5 -bottom-1.5 cursor-nesw-resize"
                    : "-right-1.5 -bottom-1.5 cursor-nwse-resize";
            return (
              <span
                key={corner}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  containerRef.current?.setPointerCapture(e.pointerId);
                  setDrag({ type: "resize", corner, initial: roi });
                }}
                className={`absolute h-3 w-3 rounded-sm border border-slate-950 bg-cyan-300 ${posClass}`}
              />
            );
          })}
        </div>
      )}
    </div>
  );
}

interface ROISummaryBarProps {
  roi: NormalizedROI | null;
  naturalWidth: number;
  naturalHeight: number;
  hasInferenceResult: boolean;
  onClear: () => void;
}

export function ROISummaryBar({
  roi,
  naturalWidth,
  naturalHeight,
  hasInferenceResult,
  onClear,
}: ROISummaryBarProps) {
  if (!roi) {
    return (
      <div className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#0B0F17] px-3.5 py-2.5 text-xs text-slate-400">
        <span>Drag across the frame to define a Region of Interest (ROI).</span>
      </div>
    );
  }

  const pixel = roiToPixelRect(roi, naturalWidth || 1024, naturalHeight || 576);

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-cyan-500/30 bg-[#0B0F17] px-3.5 py-2.5 text-xs">
      <div className="flex flex-wrap items-center gap-3 text-slate-300">
        <span className="font-semibold text-cyan-300">ROI Selected</span>
        <span className="font-mono text-slate-400">
          {pixel.width}×{pixel.height}px ({pixel.areaPct}% frame)
        </span>
        <span className="text-slate-400">
          {hasInferenceResult
            ? "ROI analysis unavailable for this inference response."
            : "Run analysis to inspect frame telemetry."}
        </span>
      </div>
      <button
        type="button"
        onClick={onClear}
        className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-300 transition hover:border-red-500/50 hover:text-red-300"
      >
        Clear ROI
      </button>
    </div>
  );
}
