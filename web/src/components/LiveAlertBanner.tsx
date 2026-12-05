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
            ? "border-red-500/60 bg-red-950/40 text-red-100"
            : "border-yellow-500/60 bg-yellow-950/35 text-yellow-100"
        }`}
      >
        <div className="space-y-0.5 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            <span
              className={`rounded px-2 py-0.5 font-semibold uppercase tracking-wide ${
                isCritical ? "bg-red-500 text-slate-950" : "bg-yellow-400 text-slate-950"
              }`}
            >
              {alert.level} Alert
            </span>
            <span className="font-mono text-slate-300">
              {new Date(alert.triggeredAt).toLocaleTimeString()}
            </span>
            <span className="text-slate-300">Mode: {MODE_LABELS[alert.mode]}</span>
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
            className="rounded-lg bg-cyan-500 px-3.5 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400"
          >
            Log Incident
          </button>
          <button
            type="button"
            onClick={onDismiss}
            className="rounded-lg border border-slate-700 bg-slate-900/80 px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-slate-500"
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
            className="w-full max-w-md space-y-4 rounded-2xl border border-slate-700 bg-[#111827] p-5 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-slate-100">Log Safety Incident</h3>
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="text-xs text-slate-400 hover:text-slate-200"
              >
                Cancel
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2 rounded-lg border border-slate-800 bg-[#0B0F17] p-3 text-xs">
              <div>
                <span className="text-slate-400">Level</span>
                <p className="font-semibold text-slate-100">{alert.level}</p>
              </div>
              <div>
                <span className="text-slate-400">Input Mode</span>
                <p className="font-semibold text-slate-100">{MODE_LABELS[alert.mode]}</p>
              </div>
              <div>
                <span className="text-slate-400">Crowd Count</span>
                <p className="font-mono text-cyan-300">{alert.count}</p>
              </div>
              <div>
                <span className="text-slate-400">Threshold</span>
                <p className="font-mono text-slate-200">{alert.threshold}</p>
              </div>
              {roi && (
                <div className="col-span-2">
                  <span className="text-slate-400">Normalized ROI</span>
                  <p className="font-mono text-[11px] text-slate-300">
                    ({roi.xMin}, {roi.yMin}) → ({roi.xMax}, {roi.yMax})
                  </p>
                </div>
              )}
            </div>

            <label className="block space-y-1.5 text-xs">
              <span className="font-medium text-slate-300">Operator Notes</span>
              <textarea
                rows={3}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Describe crowd congestion location, gate status, or dispatch action..."
                className="w-full rounded-lg border border-slate-700 bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
              />
            </label>

            {submitError && (
              <p className="text-xs text-red-400" role="alert">
                {submitError}
              </p>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setModalOpen(false)}
                className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-medium text-slate-300 hover:border-slate-600"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60"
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
