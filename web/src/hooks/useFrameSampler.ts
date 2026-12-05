"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export interface FrameSamplerStats {
  isSampling: boolean;
  isInFlight: boolean;
  framesAnalyzed: number;
  droppedFrames: number;
}

interface UseFrameSamplerOptions {
  intervalMs: number;
  onCaptureFrame: () => Promise<Blob | null>;
  onInferenceBlob: (blob: Blob, requestId: number) => Promise<void>;
}

export function useFrameSampler({
  intervalMs,
  onCaptureFrame,
  onInferenceBlob,
}: UseFrameSamplerOptions) {
  const [stats, setStats] = useState<FrameSamplerStats>({
    isSampling: false,
    isInFlight: false,
    framesAnalyzed: 0,
    droppedFrames: 0,
  });

  const timerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const samplingRef = useRef(false);
  const requestIdRef = useRef(0);
  const captureRef = useRef(onCaptureFrame);
  const inferRef = useRef(onInferenceBlob);

  captureRef.current = onCaptureFrame;
  inferRef.current = onInferenceBlob;

  const stop = useCallback(() => {
    samplingRef.current = false;
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setStats((prev) => ({ ...prev, isSampling: false }));
  }, []);

  const resetCounters = useCallback(() => {
    setStats((prev) => ({
      ...prev,
      framesAnalyzed: 0,
      droppedFrames: 0,
    }));
  }, []);

  const tick = useCallback(async () => {
    if (!samplingRef.current) return;
    if (inFlightRef.current) {
      setStats((prev) => ({ ...prev, droppedFrames: prev.droppedFrames + 1 }));
      return;
    }
    const blob = await captureRef.current();
    if (!blob || !samplingRef.current) return;

    inFlightRef.current = true;
    const reqId = ++requestIdRef.current;
    setStats((prev) => ({ ...prev, isInFlight: true }));
    try {
      await inferRef.current(blob, reqId);
      setStats((prev) => ({ ...prev, framesAnalyzed: prev.framesAnalyzed + 1 }));
    } finally {
      inFlightRef.current = false;
      setStats((prev) => ({ ...prev, isInFlight: false }));
    }
  }, []);

  const start = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    samplingRef.current = true;
    setStats((prev) => ({ ...prev, isSampling: true }));
    void tick();
    const clamped = Math.min(1000, Math.max(500, intervalMs));
    timerRef.current = window.setInterval(() => {
      void tick();
    }, clamped);
  }, [intervalMs, tick]);

  useEffect(() => {
    if (!samplingRef.current) return;
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
    }
    const clamped = Math.min(1000, Math.max(500, intervalMs));
    timerRef.current = window.setInterval(() => {
      void tick();
    }, clamped);
    return () => {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [intervalMs, tick]);

  useEffect(() => {
    return () => {
      samplingRef.current = false;
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, []);

  return {
    stats,
    currentRequestIdRef: requestIdRef,
    start,
    stop,
    resetCounters,
  };
}
