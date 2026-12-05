import type { NormalizedROI } from "@/lib/incidents";

export interface PixelROI {
  x: number;
  y: number;
  width: number;
  height: number;
  areaPct: number;
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

export function buildNormalizedROI(
  startX: number,
  startY: number,
  endX: number,
  endY: number,
  minSpan = 0.02,
): NormalizedROI | null {
  const xMin = clamp01(Math.min(startX, endX));
  const yMin = clamp01(Math.min(startY, endY));
  const xMax = clamp01(Math.max(startX, endX));
  const yMax = clamp01(Math.max(startY, endY));
  if (xMax - xMin < minSpan || yMax - yMin < minSpan) {
    return null;
  }
  return {
    xMin: Math.round(xMin * 10000) / 10000,
    yMin: Math.round(yMin * 10000) / 10000,
    xMax: Math.round(xMax * 10000) / 10000,
    yMax: Math.round(yMax * 10000) / 10000,
  };
}

export function moveNormalizedROI(
  roi: NormalizedROI,
  deltaX: number,
  deltaY: number,
): NormalizedROI {
  const width = roi.xMax - roi.xMin;
  const height = roi.yMax - roi.yMin;
  const xMin = Math.min(1 - width, Math.max(0, roi.xMin + deltaX));
  const yMin = Math.min(1 - height, Math.max(0, roi.yMin + deltaY));
  return {
    xMin: Math.round(xMin * 10000) / 10000,
    yMin: Math.round(yMin * 10000) / 10000,
    xMax: Math.round((xMin + width) * 10000) / 10000,
    yMax: Math.round((yMin + height) * 10000) / 10000,
  };
}

export function resizeNormalizedROI(
  roi: NormalizedROI,
  corner: "nw" | "ne" | "sw" | "se",
  targetX: number,
  targetY: number,
  minSpan = 0.03,
): NormalizedROI {
  const x = clamp01(targetX);
  const y = clamp01(targetY);
  let { xMin, yMin, xMax, yMax } = roi;
  if (corner === "nw") {
    xMin = Math.min(x, xMax - minSpan);
    yMin = Math.min(y, yMax - minSpan);
  } else if (corner === "ne") {
    xMax = Math.max(x, xMin + minSpan);
    yMin = Math.min(y, yMax - minSpan);
  } else if (corner === "sw") {
    xMin = Math.min(x, xMax - minSpan);
    yMax = Math.max(y, yMin + minSpan);
  } else {
    xMax = Math.max(x, xMin + minSpan);
    yMax = Math.max(y, yMin + minSpan);
  }
  return {
    xMin: Math.round(xMin * 10000) / 10000,
    yMin: Math.round(yMin * 10000) / 10000,
    xMax: Math.round(xMax * 10000) / 10000,
    yMax: Math.round(yMax * 10000) / 10000,
  };
}

export function roiToPixelRect(
  roi: NormalizedROI,
  naturalWidth: number,
  naturalHeight: number,
): PixelROI {
  const w = Math.max(1, naturalWidth);
  const h = Math.max(1, naturalHeight);
  const x = Math.round(roi.xMin * w);
  const y = Math.round(roi.yMin * h);
  const width = Math.max(1, Math.round((roi.xMax - roi.xMin) * w));
  const height = Math.max(1, Math.round((roi.yMax - roi.yMin) * h));
  const areaPct = Math.round((roi.xMax - roi.xMin) * (roi.yMax - roi.yMin) * 1000) / 10;
  return { x, y, width, height, areaPct };
}
