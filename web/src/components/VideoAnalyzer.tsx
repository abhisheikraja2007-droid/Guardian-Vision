"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { useFrameSampler } from "@/hooks/useFrameSampler";

interface VideoAnalyzerProps {
  active: boolean;
  intervalMs: number;
  onIntervalChange: (ms: number) => void;
  onInferFrame: (blob: Blob, previewUrl: string, requestId: number) => Promise<void>;
  onResetTelemetry: () => void;
}

function formatSeconds(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const mins = Math.floor(sec / 60);
  const rem = Math.floor(sec % 60);
  return `${mins}:${rem.toString().padStart(2, "0")}`;
}

export function VideoAnalyzer({
  active,
  intervalMs,
  onIntervalChange,
  onInferFrame,
  onResetTelemetry,
}: VideoAnalyzerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);

  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [duration, setDuration] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);

  const captureVideoFrame = useCallback(async (): Promise<{ blob: Blob; previewUrl: string } | null> => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || video.paused || video.ended) {
      return null;
    }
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

  const latestPreviewRef = useRef<string>("");

  const sampler = useFrameSampler({
    intervalMs,
    onCaptureFrame: async () => {
      const captured = await captureVideoFrame();
      if (!captured) return null;
      latestPreviewRef.current = captured.previewUrl;
      return captured.blob;
    },
    onInferenceBlob: async (blob, requestId) => {
      await onInferFrame(blob, latestPreviewRef.current, requestId);
    },
  });

  const stopPlayback = useCallback(() => {
    sampler.stop();
    const video = videoRef.current;
    if (video) {
      video.pause();
    }
  }, [sampler]);

  useEffect(() => {
    if (!active) {
      stopPlayback();
    }
  }, [active, stopPlayback]);

  useEffect(() => {
    return () => {
      sampler.stop();
      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
        objectUrlRef.current = null;
      }
    };
  }, [sampler]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    setFileError(null);
    if (!file) return;

    const isMp4 = file.type === "video/mp4" || file.name.toLowerCase().endsWith(".mp4");
    if (!isMp4) {
      setFileError("Unsupported video format. Please select an MP4 (.mp4) video file.");
      return;
    }

    stopPlayback();
    sampler.resetCounters();
    onResetTelemetry();

    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
    }
    const nextUrl = URL.createObjectURL(file);
    objectUrlRef.current = nextUrl;
    setVideoUrl(nextUrl);
    setFileName(file.name);
    setDuration(0);
    setCurrentTime(0);
  };

  const handleStart = async () => {
    const video = videoRef.current;
    if (!video || !videoUrl) return;
    setFileError(null);
    try {
      await video.play();
      sampler.start();
    } catch (err) {
      setFileError(err instanceof Error ? err.message : "Unable to play selected video.");
    }
  };

  const handlePause = () => {
    stopPlayback();
  };

  const handleStop = () => {
    stopPlayback();
    const video = videoRef.current;
    if (video) {
      video.currentTime = 0;
      setCurrentTime(0);
    }
  };

  const progressPct = duration > 0 ? Math.min(100, Math.round((currentTime / duration) * 100)) : 0;

  return (
    <div className="space-y-4 rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-neutral-100">Video Upload Analysis (.mp4)</h3>
          <p className="text-xs text-neutral-400">
            Extracts video frames sequentially with single-request backpressure.
          </p>
        </div>

        <label className="cursor-pointer rounded-lg border border-[var(--gv-amber)]/50 bg-[var(--gv-amber-glow)] px-3.5 py-2 text-xs font-semibold text-[var(--gv-amber-bright)] transition hover:bg-[var(--gv-amber)]/20">
          <span>{fileName ? "Change MP4" : "Select MP4 Video"}</span>
          <input
            type="file"
            accept="video/mp4,.mp4"
            onChange={handleFileChange}
            className="hidden"
          />
        </label>
      </div>

      {fileError && (
        <p className="rounded-lg border border-[var(--gv-critical)]/40 bg-[var(--gv-critical)]/10 px-3 py-2 text-xs text-red-300" role="alert">
          {fileError}
        </p>
      )}

      {videoUrl && (
        <div className="space-y-3">
          <video
            ref={videoRef}
            src={videoUrl}
            playsInline
            muted
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime || 0)}
            onEnded={() => sampler.stop()}
            className="max-h-64 w-full rounded-lg border border-[var(--gv-border)] bg-black object-contain"
          />

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs text-neutral-400">
              <span className="truncate">{fileName}</span>
              <span className="font-mono">
                {formatSeconds(currentTime)} / {formatSeconds(duration)} ({progressPct}%)
              </span>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full bg-[var(--gv-amber)] transition-all"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              {!sampler.stats.isSampling ? (
                <button
                  type="button"
                  onClick={() => void handleStart()}
                  className="rounded-lg bg-[var(--gv-amber)] px-3.5 py-1.5 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)]"
                >
                  Start Analysis
                </button>
              ) : (
                <button
                  type="button"
                  onClick={handlePause}
                  className="rounded-lg border border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)] px-3.5 py-1.5 text-xs font-semibold text-[var(--gv-amber-bright)] transition"
                >
                  Pause
                </button>
              )}
              <button
                type="button"
                onClick={handleStop}
                className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-1.5 text-xs font-medium text-neutral-300 hover:border-[var(--gv-amber)]/50"
              >
                Stop
              </button>
            </div>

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
          </div>

          <div className="flex flex-wrap gap-4 border-t border-[var(--gv-border)] pt-2.5 text-xs text-neutral-400">
            <span>
              Frames Analyzed: <strong className="font-mono text-neutral-200">{sampler.stats.framesAnalyzed}</strong>
            </span>
            <span>
              Skipped (Busy): <strong className="font-mono text-neutral-200">{sampler.stats.droppedFrames}</strong>
            </span>
            <span>
              Pipeline:{" "}
              <strong className={sampler.stats.isInFlight ? "text-[var(--gv-amber-bright)]" : "text-neutral-300"}>
                {sampler.stats.isInFlight ? "Analyzing frame..." : sampler.stats.isSampling ? "Active" : "Idle"}
              </strong>
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
