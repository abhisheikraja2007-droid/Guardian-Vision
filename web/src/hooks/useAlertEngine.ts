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
import { AlertLevel, MonitoringMode } from "@/lib/incidents";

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

  const updateThresholds = useCallback((next: ThresholdConfig) => {
    setHasUserInteracted(true);
    setConfig(next);
  }, []);

  const toggleMute = useCallback(() => {
    setHasUserInteracted(true);
    setIsMuted((prev) => !prev);
  }, []);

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
