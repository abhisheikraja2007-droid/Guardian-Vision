"use client";

import { useState } from "react";
import { ActiveAlertSnapshot } from "@/lib/alertLogic";
import { MonitoringMode, NormalizedROI } from "@/lib/incidents";

interface LiveAlertBannerProps {
  alert: ActiveAlertSnapshot | null;
  roi: NormalizedROI | null;
  onDismiss: () => void;
  onLogIncident: (notes: string) => Promise<void>;
}

const MODE_LABELS: Record<MonitoringMode, string> = {
  single_frame: "Single Frame",
  video_upload: "Video Upload",
  live_camera: "Live Camera",
};

export function LiveAlertBanner({
  alert,
  roi,
  onDismiss,
  onLogIncident,
}: LiveAlertBannerProps) {
  const [modalOpen, setModalOpen] = useState(false);
  const [notes, setNotes] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);

  if (!alert) return null;

  const isCritical = alert.level === "Critical";

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setSubmitError(null);
    try {
      await onLogIncident(notes);
      setNotes("");
      setModalOpen(false);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to save incident.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <>
      <div
        role="status"
        className={`flex flex-wrap items-center justify-between gap-3 rounded-xl border px-4 py-3 ${
          isCritical
            ? "border-[var(--gv-critical)]/60 bg-[var(--gv-critical)]/10 text-red-100"
            : "border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)] text-neutral-100"
        }`}
      >
        <div className="space-y-0.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`rounded px-2 py-0.5 font-semibold uppercase tracking-wide ${
                isCritical
                  ? "bg-[var(--gv-critical)] text-white"
                  : "bg-[var(--gv-amber)] text-[#1a120b]"
              }`}
            >
              {alert.level} Alert
            </span>
            <span className="font-mono text-neutral-300">
              {new Date(alert.triggeredAt).toLocaleTimeString()}
            </span>
            <span className="text-neutral-300">Mode: {MODE_LABELS[alert.mode]}</span>
          </div>
          <p className="text-sm font-medium">
            Observed count <span className="font-mono">{alert.count}</span> exceeded{" "}
            {alert.level.toLowerCase()} threshold (<span className="font-mono">{alert.threshold}</span>).
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setModalOpen(true)}
            className="rounded-lg bg-[var(--gv-amber)] px-3.5 py-1.5 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)]"
          >
            Log Incident
          </button>
          <button
            type="button"
            onClick={onDismiss}
            className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-1.5 text-xs font-medium text-neutral-300 transition hover:border-[var(--gv-amber)]/50"
          >
            Dismiss
          </button>
        </div>
      </div>

      {modalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Log crowd safety incident"
        >
          <form
            onSubmit={handleSubmit}
            className="w-full max-w-md space-y-4 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-neutral-100">Log Safety Incident</h3>
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="text-xs text-neutral-400 hover:text-neutral-200"
              >
                Cancel
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2 rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-3 text-xs">
              <div>
                <span className="text-neutral-400">Level</span>
                <p className="font-semibold text-neutral-100">{alert.level}</p>
              </div>
              <div>
                <span className="text-neutral-400">Input Mode</span>
                <p className="font-semibold text-neutral-100">{MODE_LABELS[alert.mode]}</p>
              </div>
              <div>
                <span className="text-neutral-400">Crowd Count</span>
                <p className="font-mono text-[var(--gv-amber-bright)]">{alert.count}</p>
              </div>
              <div>
                <span className="text-neutral-400">Threshold</span>
                <p className="font-mono text-neutral-200">{alert.threshold}</p>
              </div>
              {roi && (
                <div className="col-span-2">
                  <span className="text-neutral-400">Normalized ROI</span>
                  <p className="font-mono text-[11px] text-neutral-300">
                    ({roi.xMin}, {roi.yMin}) → ({roi.xMax}, {roi.yMax})
                  </p>
                </div>
              )}
            </div>

            <label className="block space-y-1.5 text-xs">
              <span className="font-medium text-neutral-300">Operator Notes</span>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Describe crowd congestion location, gate status, or dispatch action..."
                className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-sm text-neutral-100 placeholder:text-neutral-600 focus:border-[var(--gv-amber)] focus:outline-none"
              />
            </label>

            {submitError && (
              <p className="text-xs text-[var(--gv-critical)]" role="alert">
                {submitError}
              </p>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface-elevated)] px-3.5 py-2 text-xs font-medium text-neutral-300 hover:border-[var(--gv-amber)]/50"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="rounded-lg bg-[var(--gv-amber)] px-4 py-2 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)] disabled:opacity-60"
              >
                {submitting ? "Saving..." : "Save Incident"}
              </button>
            </div>
          </form>
        </div>
      )}
    </>
  );
}
