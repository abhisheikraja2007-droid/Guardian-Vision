import type { MonitoringMode } from "@/lib/incidents";

export const MAX_SESSION_HISTORY = 24;

export interface SessionFrameRecord {
  id: string;
  timestamp: string;
  count: number | null;
  peakDensity: number | null;
  riskLevel: string | null;
  latencyMs: number | null;
  mode: MonitoringMode;
  thumbnailUrl: string | null;
  heatmapBase64: string | null;
}

export interface SessionSummaryStats {
  totalFrames: number;
  latestCount: number | null;
  peakCount: number | null;
  averageCount: number | null;
  latestLatencyMs: number | null;
}

export function appendSessionRecord(
  records: SessionFrameRecord[],
  record: SessionFrameRecord,
  maxItems = MAX_SESSION_HISTORY,
): SessionFrameRecord[] {
  return [...records, record].slice(-maxItems);
}

export function computeSessionSummary(records: SessionFrameRecord[]): SessionSummaryStats {
  const totalFrames = records.length;
  if (totalFrames === 0) {
    return {
      totalFrames: 0,
      latestCount: null,
      peakCount: null,
      averageCount: null,
      latestLatencyMs: null,
    };
  }
  const latest = records[records.length - 1];
  const validCounts = records
    .map((r) => r.count)
    .filter((c): c is number => typeof c === "number" && Number.isFinite(c));

  const peakCount = validCounts.length > 0 ? Math.max(...validCounts) : null;
  const averageCount =
    validCounts.length > 0
      ? Math.round((validCounts.reduce((acc, n) => acc + n, 0) / validCounts.length) * 100) / 100
      : null;

  return {
    totalFrames,
    latestCount: latest.count,
    peakCount,
    averageCount,
    latestLatencyMs: latest.latencyMs,
  };
}

export async function createCompactThumbnail(sourceUrl: string, maxWidth = 240): Promise<string | null> {
  if (typeof window === "undefined" || !sourceUrl) return null;
  try {
    const img = new Image();
    img.crossOrigin = "anonymous";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("Thumbnail load failed"));
      img.src = sourceUrl;
    });
    if (!img.naturalWidth || !img.naturalHeight) return null;
    const scale = Math.min(1, maxWidth / img.naturalWidth);
    const width = Math.max(1, Math.round(img.naturalWidth * scale));
    const height = Math.max(1, Math.round(img.naturalHeight * scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(img, 0, 0, width, height);
    return canvas.toDataURL("image/jpeg", 0.72);
  } catch {
    return null;
  }
}
