"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useFrameSampler } from "@/hooks/useFrameSampler";

interface LiveCameraAnalyzerProps {
  active: boolean;
  intervalMs: number;
  onIntervalChange: (ms: number) => void;
  onInferFrame: (blob: Blob, previewUrl: string, requestId: number) => Promise<void>;
  onResetTelemetry: () => void;
}

export function LiveCameraAnalyzer({
  active,
  intervalMs,
  onIntervalChange,
  onInferFrame,
  onResetTelemetry,
}: LiveCameraAnalyzerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const latestPreviewRef = useRef<string>("");

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const captureCameraFrame = useCallback(async (): Promise<{ blob: Blob; previewUrl: string } | null> => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return null;
    const width = video.videoWidth;
    const height = video.videoHeight;
    if (!width || !height) return null;

    const canvas = canvasRef.current ?? document.createElement("canvas");
    canvasRef.current = canvas;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, width, height);

    const previewUrl = canvas.toDataURL("image/jpeg", 0.8);
    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), "image/jpeg", 0.85),
    );
    if (!blob) return null;
    return { blob, previewUrl };
  }, []);

  const sampler = useFrameSampler({
    intervalMs,
    onCaptureFrame: async () => {
      const captured = await captureCameraFrame();
      if (!captured) return null;
      latestPreviewRef.current = captured.previewUrl;
      return captured.blob;
    },
    onInferenceBlob: async (blob, requestId) => {
      await onInferFrame(blob, latestPreviewRef.current, requestId);
    },
  });

  const stopCamera = useCallback(() => {
    sampler.stop();
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
  }, [sampler]);

  useEffect(() => {
    if (!active) {
      stopCamera();
    }
  }, [active, stopCamera]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const handleStartCamera = async () => {
    setCameraError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access is unavailable in this browser or non-HTTPS context.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      onResetTelemetry();
      sampler.resetCounters();
      setCameraActive(true);
      sampler.start();
    } catch (err) {
      const name = (err as DOMException | undefined)?.name;
      if (name === "NotAllowedError" || name === "PermissionDeniedError") {
        setCameraError("Camera permission was denied. Allow camera access in browser settings and retry.");
      } else if (name === "NotFoundError" || name === "DevicesNotFoundError") {
        setCameraError("No camera device was detected on this workstation.");
      } else {
        setCameraError(err instanceof Error ? err.message : "Failed to initialize live camera.");
      }
      stopCamera();
    }
  };

  return (
    <div className="space-y-4 rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-neutral-100">Live Camera Feed</h3>
          <p className="text-xs text-neutral-400">
            Camera stream starts only on explicit operator command and releases hardware on stop.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {!cameraActive ? (
            <button
              type="button"
              onClick={() => void handleStartCamera()}
              className="rounded-lg bg-[var(--gv-amber)] px-3.5 py-2 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)]"
            >
              Start Camera
            </button>
          ) : (
            <>
              {sampler.stats.isSampling ? (
                <button
                  type="button"
                  onClick={() => sampler.stop()}
                  className="rounded-lg border border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)] px-3.5 py-1.5 text-xs font-semibold text-[var(--gv-amber-bright)] transition"
                >
                  Pause Analysis
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => sampler.start()}
                  className="rounded-lg bg-[var(--gv-amber)] px-3.5 py-1.5 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)]"
                >
                  Resume Analysis
                </button>
              )}
              <button
                type="button"
                onClick={stopCamera}
                className="rounded-lg border border-[var(--gv-critical)]/50 bg-[var(--gv-critical)]/15 px-3 py-1.5 text-xs font-semibold text-red-300 transition hover:bg-[var(--gv-critical)]/25"
              >
                Stop Camera
              </button>
            </>
          )}
        </div>
      </div>

      {cameraError && (
        <p className="rounded-lg border border-[var(--gv-critical)]/40 bg-[var(--gv-critical)]/10 px-3 py-2 text-xs text-red-300" role="alert">
          {cameraError}
        </p>
      )}

      <video
        ref={videoRef}
        playsInline
        muted
        className={`max-h-64 w-full rounded-lg border border-[var(--gv-border)] bg-black object-contain ${
          cameraActive ? "block" : "hidden"
        }`}
      />

      {cameraActive && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="flex items-center gap-2 text-xs text-neutral-300">
              <span>Sampling Interval</span>
              <input
                type="range"
                min={500}
                max={1000}
                step={100}
                value={intervalMs}
                onChange={(e) => onIntervalChange(Number(e.target.value))}
                className="h-1.5 w-24 accent-[#d99b66]"
              />
              <span className="w-14 text-right font-mono text-[var(--gv-amber-bright)]">{intervalMs} ms</span>
            </label>

            <div className="flex flex-wrap gap-4 text-xs text-neutral-400">
              <span>
                Frames Analyzed: <strong className="font-mono text-neutral-200">{sampler.stats.framesAnalyzed}</strong>
              </span>
              <span>
                Skipped (Busy): <strong className="font-mono text-neutral-200">{sampler.stats.droppedFrames}</strong>
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
