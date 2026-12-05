"use client";

import { useState } from "react";
import { buildCsvFilename, formatIncidentsCsv } from "@/lib/csvExport";
import type { IncidentRecord, MonitoringMode } from "@/lib/incidents";
import type { SopAuditEvent, SopChecklistItem } from "@/lib/sop";

interface IncidentsAndProtocolsProps {
  incidents: IncidentRecord[];
  incidentNotice: string | null;
  sopItems: SopChecklistItem[];
  sopAuditLog: SopAuditEvent[];
  currentBackendRiskLevel: string | null;
  onLogManualIncident: (input: {
    mode: MonitoringMode;
    count: number;
    threshold: number;
    level: "Elevated" | "Critical";
    notes: string;
  }) => Promise<void>;
  onToggleSopItem: (itemId: string, checked: boolean, note: string) => Promise<void>;
}

const MODE_LABELS: Record<MonitoringMode, string> = {
  single_frame: "Single Frame",
  video_upload: "Video Upload",
  live_camera: "Live Camera",
};

export function IncidentsAndProtocols({
  incidents,
  incidentNotice,
  sopItems,
  sopAuditLog,
  currentBackendRiskLevel,
  onLogManualIncident,
  onToggleSopItem,
}: IncidentsAndProtocolsProps) {
  const [selectedIncident, setSelectedIncident] = useState<IncidentRecord | null>(null);
  const [manualModalOpen, setManualModalOpen] = useState(false);
  const [manualLevel, setManualLevel] = useState<"Elevated" | "Critical">("Elevated");
  const [manualMode, setManualMode] = useState<MonitoringMode>("single_frame");
  const [manualCount, setManualCount] = useState("");
  const [manualThreshold, setManualThreshold] = useState("");
  const [manualNotes, setManualNotes] = useState("");
  const [manualError, setManualError] = useState<string | null>(null);
  const [manualSaving, setManualSaving] = useState(false);

  const [sopNotes, setSopNotes] = useState<Record<string, string>>({});
  const [sopBusyId, setSopBusyId] = useState<string | null>(null);
  const [sopError, setSopError] = useState<string | null>(null);

  const normalizedRisk =
    currentBackendRiskLevel === "Elevated" || currentBackendRiskLevel === "Critical"
      ? currentBackendRiskLevel
      : null;

  const handleExportCsv = () => {
    if (incidents.length === 0) return;
    const csv = formatIncidentsCsv(incidents);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = buildCsvFilename();
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleManualSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setManualError(null);
    const countNum = Number(manualCount);
    const thresholdNum = manualThreshold.trim() ? Number(manualThreshold) : countNum;
    if (!Number.isFinite(countNum) || countNum < 0) {
      setManualError("Enter a valid non-negative crowd count.");
      return;
    }
    if (!Number.isFinite(thresholdNum) || thresholdNum < 0) {
      setManualError("Enter a valid non-negative threshold.");
      return;
    }
    setManualSaving(true);
    try {
      await onLogManualIncident({
        mode: manualMode,
        count: countNum,
        threshold: thresholdNum,
        level: manualLevel,
        notes: manualNotes,
      });
      setManualCount("");
      setManualThreshold("");
      setManualNotes("");
      setManualModalOpen(false);
    } catch (err) {
      setManualError(err instanceof Error ? err.message : "Failed to persist incident.");
    } finally {
      setManualSaving(false);
    }
  };

  const handleChecklistToggle = async (item: SopChecklistItem) => {
    setSopError(null);
    setSopBusyId(item.id);
    try {
      const note = sopNotes[item.id] ?? item.note ?? "";
      await onToggleSopItem(item.id, !item.checked, note);
    } catch (err) {
      setSopError(err instanceof Error ? err.message : "Failed to update protocol status.");
    } finally {
      setSopBusyId(null);
    }
  };

  const elevatedItems = sopItems.filter((item) => item.tier === "Elevated");
  const criticalItems = sopItems.filter((item) => item.tier === "Critical");

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
      <section className="flex flex-col space-y-4 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--gv-border)] pb-4">
          <div>
            <h2 className="text-base font-semibold text-neutral-100">Incident Ledger</h2>
            <p className="text-xs text-neutral-400">
              {incidentNotice ?? "Server-verified operational incidents."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setManualModalOpen(true)}
              className="rounded-lg bg-[var(--gv-amber)] px-3 py-1.5 text-xs font-semibold text-[#1a120b] transition hover:bg-[var(--gv-amber-bright)]"
            >
              Log Manual Incident
            </button>
            <button
              type="button"
              disabled={incidents.length === 0}
              onClick={handleExportCsv}
              className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface-elevated)] px-3 py-1.5 text-xs font-medium text-neutral-200 transition hover:border-[var(--gv-amber)]/60 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Export CSV
            </button>
          </div>
        </div>

        {incidents.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-8 text-center text-xs text-neutral-500">
            No incidents recorded yet. Use Log Manual Incident or trigger an alert in Live Monitor.
          </div>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-[var(--gv-border)]">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="bg-[var(--gv-background-secondary)] text-[11px] uppercase tracking-wider text-neutral-400">
                <tr>
                  <th className="px-3 py-2.5">Timestamp</th>
                  <th className="px-3 py-2.5">Risk</th>
                  <th className="px-3 py-2.5">Count</th>
                  <th className="px-3 py-2.5">Mode</th>
                  <th className="px-3 py-2.5">Operator</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/5 bg-[var(--gv-surface)]">
                {incidents.map((item) => {
                  const selected = selectedIncident?.id === item.id;
                  return (
                    <tr
                      key={item.id}
                      onClick={() => setSelectedIncident(selected ? null : item)}
                      className={`cursor-pointer transition ${
                        selected
                          ? "bg-[var(--gv-amber-glow)]"
                          : "hover:bg-[var(--gv-surface-elevated)]"
                      }`}
                    >
                      <td className="whitespace-nowrap px-3 py-2.5 font-mono text-neutral-300">
                        {new Date(item.createdAt).toLocaleString()}
                      </td>
                      <td className="px-3 py-2.5">
                        <span
                          className={`rounded px-2 py-0.5 font-semibold uppercase ${
                            item.level === "Critical"
                              ? "bg-[var(--gv-critical)]/20 text-red-300"
                              : "bg-[var(--gv-amber)]/20 text-[var(--gv-amber-bright)]"
                          }`}
                        >
                          {item.level}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 font-mono text-neutral-100">{item.count}</td>
                      <td className="px-3 py-2.5 text-neutral-300">{MODE_LABELS[item.mode]}</td>
                      <td className="truncate px-3 py-2.5 text-neutral-300">{item.operatorName}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {selectedIncident && (
          <div className="space-y-2 rounded-xl border border-[var(--gv-amber)]/40 bg-[var(--gv-background-secondary)] p-4 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold uppercase tracking-wider text-[var(--gv-amber)]">
                Incident Detail · {selectedIncident.id.slice(0, 8)}
              </span>
              <button
                type="button"
                onClick={() => setSelectedIncident(null)}
                className="text-neutral-400 hover:text-neutral-200"
              >
                Close
              </button>
            </div>
            <p className="text-neutral-300">
              <strong>Operator:</strong> {selectedIncident.operatorName} ({selectedIncident.operatorEmail})
            </p>
            <p className="text-neutral-300">
              <strong>Count / Threshold:</strong>{" "}
              <span className="font-mono">
                {selectedIncident.count} / {selectedIncident.threshold}
              </span>
            </p>
            {selectedIncident.roi && (
              <p className="font-mono text-[11px] text-neutral-400">
                ROI: ({selectedIncident.roi.xMin}, {selectedIncident.roi.yMin}) → (
                {selectedIncident.roi.xMax}, {selectedIncident.roi.yMax})
              </p>
            )}
            <p className="text-neutral-200">
              <strong>Notes:</strong> {selectedIncident.notes || "No operator notes attached."}
            </p>
          </div>
        )}
      </section>

      <section className="flex flex-col space-y-4 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--gv-border)] pb-4">
          <div>
            <h2 className="text-base font-semibold text-neutral-100">Response Protocol Checklist</h2>
            <p className="text-xs text-neutral-400">
              Configurable human-led action items. All interventions remain authorized operator decisions.
            </p>
          </div>
          <span
            className={`rounded-full border px-2.5 py-1 text-[11px] font-medium ${
              normalizedRisk === "Critical"
                ? "border-[var(--gv-critical)]/60 bg-[var(--gv-critical)]/15 text-red-300"
                : normalizedRisk === "Elevated"
                  ? "border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)] text-[var(--gv-amber-bright)]"
                  : "border-[var(--gv-border)] bg-[var(--gv-background-secondary)] text-neutral-400"
            }`}
          >
            {normalizedRisk ? `Active Risk: ${normalizedRisk}` : "Awaiting valid risk assessment"}
          </span>
        </div>

        {sopError && (
          <p className="rounded-lg border border-[var(--gv-critical)]/40 bg-[var(--gv-critical)]/10 px-3 py-2 text-xs text-red-300" role="alert">
            {sopError}
          </p>
        )}

        <div className="space-y-4">
          <ProtocolTierGroup
            title="Elevated Protocol"
            highlighted={normalizedRisk === "Elevated"}
            tierTone="amber"
            items={elevatedItems}
            notes={sopNotes}
            busyId={sopBusyId}
            onNoteChange={(id, val) => setSopNotes((prev) => ({ ...prev, [id]: val }))}
            onToggle={(item) => void handleChecklistToggle(item)}
          />

          <ProtocolTierGroup
            title="Critical Protocol"
            highlighted={normalizedRisk === "Critical"}
            tierTone="red"
            items={criticalItems}
            notes={sopNotes}
            busyId={sopBusyId}
            onNoteChange={(id, val) => setSopNotes((prev) => ({ ...prev, [id]: val }))}
            onToggle={(item) => void handleChecklistToggle(item)}
          />
        </div>

        {sopAuditLog.length > 0 && (
          <div className="rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-3 text-[11px]">
            <p className="mb-1.5 font-semibold uppercase tracking-wider text-neutral-400">
              Recent Protocol Audit Events
            </p>
            <ul className="space-y-1 text-neutral-400">
              {sopAuditLog.slice(0, 4).map((ev) => (
                <li key={ev.id} className="truncate font-mono">
                  [{new Date(ev.timestamp).toLocaleTimeString()}] {ev.operatorName} {ev.action}{" "}
                  {ev.itemId}
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      {manualModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-label="Log manual incident"
        >
          <form
            onSubmit={handleManualSubmit}
            className="w-full max-w-md space-y-4 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold text-neutral-100">Log Manual Incident</h3>
              <button
                type="button"
                onClick={() => setManualModalOpen(false)}
                className="text-xs text-neutral-400 hover:text-neutral-200"
              >
                Cancel
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="space-y-1">
                <span className="font-medium text-neutral-300">Risk Level</span>
                <select
                  value={manualLevel}
                  onChange={(e) => setManualLevel(e.target.value as "Elevated" | "Critical")}
                  className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-neutral-100"
                >
                  <option value="Elevated">Elevated</option>
                  <option value="Critical">Critical</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-neutral-300">Source Mode</span>
                <select
                  value={manualMode}
                  onChange={(e) => setManualMode(e.target.value as MonitoringMode)}
                  className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-neutral-100"
                >
                  <option value="single_frame">Single Frame</option>
                  <option value="video_upload">Video Upload</option>
                  <option value="live_camera">Live Camera</option>
                </select>
              </label>

              <label className="space-y-1">
                <span className="font-medium text-neutral-300">Crowd Count</span>
                <input
                  type="number"
                  min={0}
                  step="any"
                  required
                  value={manualCount}
                  onChange={(e) => setManualCount(e.target.value)}
                  className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-neutral-100"
                />
              </label>

              <label className="space-y-1">
                <span className="font-medium text-neutral-300">Threshold</span>
                <input
                  type="number"
                  min={0}
                  step="any"
                  placeholder="Optional"
                  value={manualThreshold}
                  onChange={(e) => setManualThreshold(e.target.value)}
                  className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-neutral-100"
                />
              </label>
            </div>

            <label className="block space-y-1 text-xs">
              <span className="font-medium text-neutral-300">Operator Notes</span>
              <textarea
                rows={3}
                value={manualNotes}
                onChange={(e) => setManualNotes(e.target.value)}
                placeholder="Describe sector conditions and dispatch action..."
                className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2 text-sm text-neutral-100"
              />
            </label>

            {manualError && (
              <p className="text-xs text-[var(--gv-critical)]" role="alert">
                {manualError}
              </p>
            )}

            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setManualModalOpen(false)}
                className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface-elevated)] px-3.5 py-2 text-xs text-neutral-300"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={manualSaving}
                className="rounded-lg bg-[var(--gv-amber)] px-4 py-2 text-xs font-semibold text-[#1a120b] hover:bg-[var(--gv-amber-bright)] disabled:opacity-60"
              >
                {manualSaving ? "Saving..." : "Save Incident"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

function ProtocolTierGroup({
  title,
  highlighted,
  tierTone,
  items,
  notes,
  busyId,
  onNoteChange,
  onToggle,
}: {
  title: string;
  highlighted: boolean;
  tierTone: "amber" | "red";
  items: SopChecklistItem[];
  notes: Record<string, string>;
  busyId: string | null;
  onNoteChange: (id: string, val: string) => void;
  onToggle: (item: SopChecklistItem) => void;
}) {
  const borderClass = highlighted
    ? tierTone === "red"
      ? "border-[var(--gv-critical)]/60 bg-[var(--gv-critical)]/5"
      : "border-[var(--gv-amber)]/60 bg-[var(--gv-amber-glow)]/50"
    : "border-[var(--gv-border)] bg-[var(--gv-background-secondary)]";

  return (
    <div className={`space-y-2.5 rounded-xl border p-3.5 ${borderClass}`}>
      <h3
        className={`text-xs font-semibold uppercase tracking-wider ${
          tierTone === "red" ? "text-red-300" : "text-[var(--gv-amber)]"
        }`}
      >
        {title}
      </h3>
      <div className="space-y-2.5">
        {items.map((item) => (
          <div
            key={item.id}
            className="space-y-1.5 rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] p-2.5 text-xs"
          >
            <label className="flex cursor-pointer items-start gap-2.5">
              <input
                type="checkbox"
                checked={item.checked}
                disabled={busyId === item.id}
                onChange={() => onToggle(item)}
                className="mt-0.5 h-4 w-4 accent-[#d99b66]"
              />
              <span className={item.checked ? "text-neutral-400 line-through" : "text-neutral-200"}>
                {item.label}
              </span>
            </label>

            <div className="flex flex-wrap items-center gap-2 pl-6">
              <input
                type="text"
                value={notes[item.id] ?? item.note ?? ""}
                onChange={(e) => onNoteChange(item.id, e.target.value)}
                placeholder="Optional completion note..."
                className="min-w-[160px] flex-1 rounded border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-2 py-1 text-[11px] text-neutral-200 placeholder:text-neutral-600"
              />
              {item.updatedAt && item.operatorName && (
                <span className="font-mono text-[10px] text-neutral-400">
                  {item.checked ? "Completed" : "Reopened"} by {item.operatorName} at{" "}
                  {new Date(item.updatedAt).toLocaleTimeString()}
                </span>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
