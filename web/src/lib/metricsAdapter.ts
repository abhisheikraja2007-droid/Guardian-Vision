export interface BackendPredictResponse {
  predicted_count?: number;
  density_max?: number;
  scale_mean?: number;
  latency_ms?: number;
  providers?: string[];
  heatmap_png_base64?: string;
  risk_level?: string;
}

export type SafetyStatus = "Normal" | "Elevated" | "Critical" | "Standby" | "Analyzing" | "Assessment unavailable";
export type EngineStatus = "Online" | "Warming Up" | "Standby" | "Unavailable";

export interface OperationalMetrics {
  crowdCount: number | null;
  peakDensity: number | null;
  densityUnit: string | null;
  safetyStatus: SafetyStatus;
  engineStatus: EngineStatus;
  latencyMs: number | null;
  latencyLabel: "Inference time" | "Response time" | null;
  analyzedAt: string | null;
}

export const INITIAL_OPERATIONAL_METRICS: OperationalMetrics = {
  crowdCount: null,
  peakDensity: null,
  densityUnit: null,
  safetyStatus: "Standby",
  engineStatus: "Standby",
  latencyMs: null,
  latencyLabel: null,
  analyzedAt: null,
};

export function mapPredictToOperationalMetrics(
  raw: BackendPredictResponse,
  httpElapsedMs?: number,
): OperationalMetrics {
  const crowdCount =
    typeof raw.predicted_count === "number" && Number.isFinite(raw.predicted_count)
      ? raw.predicted_count
      : null;

  const peakDensity =
    typeof raw.density_max === "number" && Number.isFinite(raw.density_max)
      ? raw.density_max
      : null;

  // Backend returns uncalibrated pixel-level density; never mislabel as people/m^2
  const densityUnit = peakDensity !== null ? "pixel density (uncalibrated)" : null;

  let safetyStatus: SafetyStatus = "Assessment unavailable";
  if (raw.risk_level === "Normal" || raw.risk_level === "Elevated" || raw.risk_level === "Critical") {
    safetyStatus = raw.risk_level;
  }

  const hasBackendLatency = typeof raw.latency_ms === "number" && Number.isFinite(raw.latency_ms);
  const latencyMs = hasBackendLatency
    ? raw.latency_ms!
    : typeof httpElapsedMs === "number" && Number.isFinite(httpElapsedMs)
    ? Math.round(httpElapsedMs)
    : null;
  const latencyLabel = hasBackendLatency ? "Inference time" : latencyMs !== null ? "Response time" : null;

  return {
    crowdCount,
    peakDensity,
    densityUnit,
    safetyStatus,
    engineStatus: "Online",
    latencyMs,
    latencyLabel,
    analyzedAt: new Date().toISOString(),
  };
}
