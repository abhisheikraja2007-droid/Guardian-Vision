import type { AlertLevel, MonitoringMode } from "@/lib/incidents";

export interface ThresholdConfig {
  elevatedThreshold: number | null;
  criticalThreshold: number | null;
}

export interface ThresholdValidation {
  valid: boolean;
  error: string | null;
}

export interface AlertEvaluation {
  level: AlertLevel;
  activeThreshold: number | null;
  reason: string;
}

export interface ActiveAlertSnapshot {
  level: Extract<AlertLevel, "Elevated" | "Critical">;
  count: number;
  threshold: number;
  mode: MonitoringMode;
  triggeredAt: string;
}

export function validateThresholds(config: ThresholdConfig): ThresholdValidation {
  const { elevatedThreshold, criticalThreshold } = config;
  if (elevatedThreshold !== null && (!Number.isFinite(elevatedThreshold) || elevatedThreshold <= 0)) {
    return { valid: false, error: "Elevated threshold must be greater than zero." };
  }
  if (criticalThreshold !== null && (!Number.isFinite(criticalThreshold) || criticalThreshold <= 0)) {
    return { valid: false, error: "Critical threshold must be greater than zero." };
  }
  if (elevatedThreshold !== null && criticalThreshold !== null && elevatedThreshold >= criticalThreshold) {
    return { valid: false, error: "Elevated threshold must be strictly lower than Critical threshold." };
  }
  return { valid: true, error: null };
}

export function evaluateAlertLevel(
  crowdCount: number | null,
  config: ThresholdConfig,
): AlertEvaluation {
  const validation = validateThresholds(config);
  if (!validation.valid) {
    return { level: "Unavailable", activeThreshold: null, reason: validation.error ?? "Invalid threshold configuration." };
  }
  if (config.elevatedThreshold === null && config.criticalThreshold === null) {
    return { level: "Unavailable", activeThreshold: null, reason: "Configure thresholds to enable alerts." };
  }
  if (crowdCount === null || !Number.isFinite(crowdCount)) {
    return { level: "Unavailable", activeThreshold: null, reason: "Awaiting valid crowd count." };
  }
  if (config.criticalThreshold !== null && crowdCount >= config.criticalThreshold) {
    return {
      level: "Critical",
      activeThreshold: config.criticalThreshold,
      reason: `Crowd count (${crowdCount}) reached Critical threshold (${config.criticalThreshold}).`,
    };
  }
  if (config.elevatedThreshold !== null && crowdCount >= config.elevatedThreshold) {
    return {
      level: "Elevated",
      activeThreshold: config.elevatedThreshold,
      reason: `Crowd count (${crowdCount}) reached Elevated threshold (${config.elevatedThreshold}).`,
    };
  }
  return {
    level: "Normal",
    activeThreshold: config.elevatedThreshold ?? config.criticalThreshold,
    reason: "Crowd count is below configured alert thresholds.",
  };
}

export function shouldTriggerAudioChime(
  prevLevel: AlertLevel,
  nextLevel: AlertLevel,
  isMuted: boolean,
  hasUserInteracted: boolean,
): boolean {
  if (isMuted || !hasUserInteracted) return false;
  if (nextLevel !== "Elevated" && nextLevel !== "Critical") return false;
  if (prevLevel === nextLevel) return false;
  if (prevLevel === "Critical" && nextLevel === "Elevated") return false;
  return true;
}

export function playOperatorAlertChime(level: "Elevated" | "Critical"): void {
  if (typeof window === "undefined") return;
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return;
  try {
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(level === "Critical" ? 880 : 660, ctx.currentTime);
    gain.gain.setValueAtTime(0.001, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.08, ctx.currentTime + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.3);
    osc.onended = () => {
      void ctx.close();
    };
  } catch {
  }
}
