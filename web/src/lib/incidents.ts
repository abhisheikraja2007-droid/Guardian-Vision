export type MonitoringMode = "single_frame" | "video_upload" | "live_camera";

export type AlertLevel = "Normal" | "Elevated" | "Critical" | "Unavailable";

export interface NormalizedROI {
  xMin: number;
  yMin: number;
  xMax: number;
  yMax: number;
}

export interface IncidentRecord {
  id: string;
  createdAt: string;
  mode: MonitoringMode;
  count: number;
  threshold: number;
  level: Extract<AlertLevel, "Elevated" | "Critical">;
  notes: string;
  roi: NormalizedROI | null;
  operatorName: string;
  operatorEmail: string;
}

export interface CreateIncidentInput {
  mode: MonitoringMode;
  count: number;
  threshold: number;
  level: Extract<AlertLevel, "Elevated" | "Critical">;
  notes: string;
  roi: NormalizedROI | null;
}

const VALID_MODES = new Set<MonitoringMode>(["single_frame", "video_upload", "live_camera"]);
const VALID_LEVELS = new Set<Extract<AlertLevel, "Elevated" | "Critical">>(["Elevated", "Critical"]);

function isNormalizedROI(value: unknown): value is NormalizedROI {
  if (!value || typeof value !== "object") return false;
  const r = value as Record<string, unknown>;
  return (
    typeof r.xMin === "number" &&
    typeof r.yMin === "number" &&
    typeof r.xMax === "number" &&
    typeof r.yMax === "number" &&
    Number.isFinite(r.xMin) &&
    Number.isFinite(r.yMin) &&
    Number.isFinite(r.xMax) &&
    Number.isFinite(r.yMax) &&
    r.xMin >= 0 &&
    r.yMin >= 0 &&
    r.xMax <= 1 &&
    r.yMax <= 1 &&
    r.xMax > r.xMin &&
    r.yMax > r.yMin
  );
}

export function validateIncidentPayload(
  body: unknown,
): { ok: true; data: CreateIncidentInput } | { ok: false; error: string } {
  if (!body || typeof body !== "object") {
    return { ok: false, error: "Invalid request payload." };
  }
  const raw = body as Record<string, unknown>;
  if (typeof raw.mode !== "string" || !VALID_MODES.has(raw.mode as MonitoringMode)) {
    return { ok: false, error: "Invalid monitoring mode." };
  }
  if (typeof raw.level !== "string" || !VALID_LEVELS.has(raw.level as "Elevated" | "Critical")) {
    return { ok: false, error: "Alert level must be Elevated or Critical." };
  }
  if (typeof raw.count !== "number" || !Number.isFinite(raw.count) || raw.count < 0) {
    return { ok: false, error: "Crowd count must be a non-negative number." };
  }
  if (typeof raw.threshold !== "number" || !Number.isFinite(raw.threshold) || raw.threshold < 0) {
    return { ok: false, error: "Threshold must be a non-negative number." };
  }
  const notes = typeof raw.notes === "string" ? raw.notes.trim().slice(0, 1000) : "";
  if (raw.roi !== undefined && raw.roi !== null && !isNormalizedROI(raw.roi)) {
    return { ok: false, error: "Invalid ROI coordinates." };
  }
  return {
    ok: true,
    data: {
      mode: raw.mode as MonitoringMode,
      count: Math.round(raw.count * 100) / 100,
      threshold: Math.round(raw.threshold * 100) / 100,
      level: raw.level as "Elevated" | "Critical",
      notes,
      roi: (raw.roi ?? null) as NormalizedROI | null,
    },
  };
}
