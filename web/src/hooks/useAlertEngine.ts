"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ActiveAlertSnapshot,
  evaluateAlertLevel,
  playOperatorAlertChime,
  shouldTriggerAudioChime,
  ThresholdConfig,
  validateThresholds,
} from "@/lib/alertLogic";
import type { AlertLevel, MonitoringMode } from "@/lib/incidents";

const STORAGE_KEY = "gv_operator_alert_settings_v1";

interface PersistedSettings {
  elevatedThreshold: number | null;
  criticalThreshold: number | null;
  isMuted: boolean;
}

export function useAlertEngine(crowdCount: number | null, mode: MonitoringMode) {
  const [config, setConfig] = useState<ThresholdConfig>({
    elevatedThreshold: null,
    criticalThreshold: null,
  });
  const [isMuted, setIsMuted] = useState(true);
  const [hasUserInteracted, setHasUserInteracted] = useState(false);
  const [activeAlert, setActiveAlert] = useState<ActiveAlertSnapshot | null>(null);
  const [alertTriggerCount, setAlertTriggerCount] = useState(0);

  const prevLevelRef = useRef<AlertLevel>("Unavailable");

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as Partial<PersistedSettings>;
      const nextConfig: ThresholdConfig = {
        elevatedThreshold:
          typeof parsed.elevatedThreshold === "number" ? parsed.elevatedThreshold : null,
        criticalThreshold:
          typeof parsed.criticalThreshold === "number" ? parsed.criticalThreshold : null,
      };
      if (validateThresholds(nextConfig).valid) {
        setConfig(nextConfig);
      }
      if (typeof parsed.isMuted === "boolean") {
        setIsMuted(parsed.isMuted);
      }
    } catch {
    }
  }, []);

  const persistSettings = useCallback((nextConfig: ThresholdConfig, nextMuted: boolean) => {
    try {
      const payload: PersistedSettings = {
        elevatedThreshold: nextConfig.elevatedThreshold,
        criticalThreshold: nextConfig.criticalThreshold,
        isMuted: nextMuted,
      };
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
    }
  }, []);

  const validation = useMemo(() => validateThresholds(config), [config]);
  const evaluation = useMemo(() => evaluateAlertLevel(crowdCount, config), [crowdCount, config]);

  useEffect(() => {
    const prevLevel = prevLevelRef.current;
    const nextLevel = evaluation.level;

    if (nextLevel === "Elevated" || nextLevel === "Critical") {
      if (crowdCount !== null && evaluation.activeThreshold !== null) {
        setActiveAlert({
          level: nextLevel,
          count: crowdCount,
          threshold: evaluation.activeThreshold,
          mode,
          triggeredAt: new Date().toISOString(),
        });
      }
      if (prevLevel !== nextLevel && (nextLevel === "Critical" || prevLevel !== "Critical")) {
        setAlertTriggerCount((c) => c + 1);
      }
      if (shouldTriggerAudioChime(prevLevel, nextLevel, isMuted, hasUserInteracted)) {
        playOperatorAlertChime(nextLevel);
      }
    } else {
      setActiveAlert(null);
    }

    prevLevelRef.current = nextLevel;
  }, [crowdCount, evaluation.activeThreshold, evaluation.level, hasUserInteracted, isMuted, mode]);

  const updateThresholds = useCallback(
    (next: ThresholdConfig) => {
      setHasUserInteracted(true);
      setConfig(next);
      if (validateThresholds(next).valid) {
        persistSettings(next, isMuted);
      }
    },
    [isMuted, persistSettings],
  );

  const toggleMute = useCallback(() => {
    setHasUserInteracted(true);
    setIsMuted((prev) => {
      const nextMuted = !prev;
      if (validateThresholds(config).valid) {
        persistSettings(config, nextMuted);
      }
      return nextMuted;
    });
  }, [config, persistSettings]);

  const dismissBanner = useCallback(() => {
    setActiveAlert(null);
  }, []);

  return {
    config,
    validation,
    evaluation,
    isMuted,
    activeAlert,
    alertTriggerCount,
    updateThresholds,
    toggleMute,
    dismissBanner,
  };
}
