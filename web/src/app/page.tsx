"use client";

import { ChangeEvent, useCallback, useEffect, useRef, useState } from "react";
import { HeaderClockAndStatus } from "@/components/HeaderClockAndStatus";
import { HeatmapViewer } from "@/components/HeatmapViewer";
import { IncidentsAndProtocols } from "@/components/IncidentsAndProtocols";
import { LiveAlertBanner } from "@/components/LiveAlertBanner";
import { LiveCameraAnalyzer } from "@/components/LiveCameraAnalyzer";
import { LiveSessionAnalytics } from "@/components/LiveSessionAnalytics";
import LoginView from "@/components/LoginView";
import { MonitoringModeSelector } from "@/components/MonitoringModeSelector";
import { ThresholdConfiguration } from "@/components/ThresholdConfiguration";
import { VideoAnalyzer } from "@/components/VideoAnalyzer";
import { useAlertEngine } from "@/hooks/useAlertEngine";
import type { AuthenticatedOperator } from "@/lib/auth";
import type { IncidentRecord, MonitoringMode, NormalizedROI } from "@/lib/incidents";
import {
  BackendPredictResponse,
  INITIAL_OPERATIONAL_METRICS,
  mapPredictToOperationalMetrics,
  OperationalMetrics,
} from "@/lib/metricsAdapter";
import {
  appendSessionRecord,
  createCompactThumbnail,
  SessionFrameRecord,
} from "@/lib/sessionAnalytics";
import type { SopAuditEvent, SopChecklistItem } from "@/lib/sop";

type WorkspaceTab = "monitor" | "incidents";

const WORKSPACE_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: "monitor", label: "Live Monitor" },
  { id: "incidents", label: "Incidents & Protocols" },
];

export default function GuardianVisionApp() {
  const [user, setUser] = useState<AuthenticatedOperator | null>(null);
  const [sessionStartedAt, setSessionStartedAt] = useState<string | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [tab, setTab] = useState<WorkspaceTab>("monitor");
  const [mode, setMode] = useState<MonitoringMode>("single_frame");
  const [samplingIntervalMs, setSamplingIntervalMs] = useState<number>(1000);
  const [metrics, setMetrics] = useState<OperationalMetrics>(INITIAL_OPERATIONAL_METRICS);
  const [backendRiskLevel, setBackendRiskLevel] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [heatmapB64, setHeatmapB64] = useState<string | null>(null);
  const [roi, setRoi] = useState<NormalizedROI | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const [serviceHealthLabel, setServiceHealthLabel] = useState<string>("Checking...");
  const [lastHealthCheckAt, setLastHealthCheckAt] = useState<string | null>(null);

  const [sessionRecords, setSessionRecords] = useState<SessionFrameRecord[]>([]);
  const [selectedFrameId, setSelectedFrameId] = useState<string | null>(null);

  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);
  const [incidentNotice, setIncidentNotice] = useState<string | null>(null);
  const [sopItems, setSopItems] = useState<SopChecklistItem[]>([]);
  const [sopAuditLog, setSopAuditLog] = useState<SopAuditEvent[]>([]);

  const requestIdRef = useRef(0);
  const singleFrameObjectUrlRef = useRef<string | null>(null);

  const alertEngine = useAlertEngine(metrics.crowdCount, mode);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const legacyTab = params.get("tab") || window.location.hash.replace(/^#/, "");
    if (legacyTab === "incidents" || legacyTab === "protocol") {
      setTab("incidents");
    } else if (legacyTab === "analytics" || legacyTab === "status" || legacyTab === "monitor") {
      setTab("monitor");
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch("/api/auth/session")
      .then(async (res) => {
        if (!res.ok) return null;
        const data = (await res.json()) as {
          authenticated?: boolean;
          user?: AuthenticatedOperator | null;
          sessionStartedAt?: string | null;
        };
        return data.authenticated && data.user
          ? { user: data.user, sessionStartedAt: data.sessionStartedAt ?? null }
          : null;
      })
      .then((session) => {
        if (active) {
          setUser(session?.user ?? null);
          setSessionStartedAt(session?.sessionStartedAt ?? null);
          setAuthChecked(true);
        }
      })
      .catch(() => {
        if (active) {
          setUser(null);
          setSessionStartedAt(null);
          setAuthChecked(true);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!user) return;
    let active = true;

    const pollHealth = () => {
      fetch("/api/health")
        .then(async (r) => {
          const payload = r.ok
            ? ((await r.json()) as { status?: string; model_loaded?: boolean })
            : null;
          return { ok: r.ok, payload };
        })
        .then(({ ok, payload }) => {
          if (!active) return;
          setLastHealthCheckAt(new Date().toISOString());
          if (!ok || !payload) {
            setServiceHealthLabel("Unavailable");
            setMetrics((prev) => ({ ...prev, engineStatus: "Unavailable" }));
            return;
          }
          setServiceHealthLabel(payload.model_loaded ? "Ready" : "Warming Up");
          setMetrics((prev) => {
            if (prev.analyzedAt !== null && prev.engineStatus === "Online") {
              return prev;
            }
            return {
              ...prev,
              engineStatus: payload.model_loaded ? "Standby" : "Warming Up",
            };
          });
        })
        .catch(() => {
          if (!active) return;
          setLastHealthCheckAt(new Date().toISOString());
          setServiceHealthLabel("Unavailable");
          setMetrics((prev) => ({ ...prev, engineStatus: "Unavailable" }));
        });
    };

    pollHealth();
    const healthTimer = window.setInterval(pollHealth, 30000);

    fetch("/api/incidents")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { incidents?: IncidentRecord[]; storageNotice?: string } | null) => {
        if (!active || !d) return;
        if (Array.isArray(d.incidents)) {
          setIncidents(d.incidents);
        }
        if (d.storageNotice) {
          setIncidentNotice(d.storageNotice);
        }
      })
      .catch(() => {});

    fetch("/api/sop")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { items?: SopChecklistItem[]; auditLog?: SopAuditEvent[] } | null) => {
        if (!active || !d) return;
        if (Array.isArray(d.items)) {
          setSopItems(d.items);
        }
        if (Array.isArray(d.auditLog)) {
          setSopAuditLog(d.auditLog);
        }
      })
      .catch(() => {});

    return () => {
      active = false;
      window.clearInterval(healthTimer);
    };
  }, [user]);

  useEffect(() => {
    return () => {
      if (singleFrameObjectUrlRef.current) {
        URL.revokeObjectURL(singleFrameObjectUrlRef.current);
        singleFrameObjectUrlRef.current = null;
      }
    };
  }, []);

  const clearAnalysisState = useCallback(() => {
    requestIdRef.current += 1;
    if (singleFrameObjectUrlRef.current) {
      URL.revokeObjectURL(singleFrameObjectUrlRef.current);
      singleFrameObjectUrlRef.current = null;
    }
    setPreviewUrl(null);
    setHeatmapB64(null);
    setBackendRiskLevel(null);
    setSelectedFrameId(null);
    setError(null);
    setLoading(false);
    setMetrics((prev) => ({
      ...INITIAL_OPERATIONAL_METRICS,
      engineStatus: prev.engineStatus === "Unavailable" ? "Unavailable" : "Standby",
    }));
  }, []);

  async function handleSignOut() {
    try {
      await fetch("/api/auth/logout", { method: "POST" });
    } finally {
      clearAnalysisState();
      setRoi(null);
      setMode("single_frame");
      setSessionRecords([]);
      setIncidents([]);
      setSopItems([]);
      setSopAuditLog([]);
      setTab("monitor");
      setSessionStartedAt(null);
      setUser(null);
    }
  }

  const handleModeChange = (nextMode: MonitoringMode) => {
    if (nextMode === mode) return;
    clearAnalysisState();
    setMode(nextMode);
  };

  const runInferenceBlob = useCallback(
    async (
      fileOrBlob: Blob,
      nextPreviewUrl: string,
      externalReqId?: number,
      activeMode: MonitoringMode = mode,
    ) => {
      const reqId = externalReqId ?? ++requestIdRef.current;
      if (externalReqId !== undefined) {
        requestIdRef.current = externalReqId;
      }
      setPreviewUrl(nextPreviewUrl);
      setError(null);
      setLoading(true);
      setMetrics((prev) => ({
        ...prev,
        safetyStatus: "Analyzing",
        engineStatus: prev.engineStatus === "Online" ? "Online" : "Warming Up",
      }));

      const t0 = performance.now();
      try {
        const form = new FormData();
        form.append("image", fileOrBlob, "frame.jpg");
        const res = await fetch("/api/predict", {
          method: "POST",
          body: form,
        });
        const elapsed = performance.now() - t0;
        if (reqId !== requestIdRef.current) return;

        if (!res.ok) {
          throw new Error("Inference service returned an error.");
        }
        const data = (await res.json()) as BackendPredictResponse;
        if (reqId !== requestIdRef.current) return;

        const mapped = mapPredictToOperationalMetrics(data, elapsed);
        setMetrics(mapped);
        setBackendRiskLevel(typeof data.risk_level === "string" ? data.risk_level : null);
        const heatmap = data.heatmap_png_base64 || null;
        setHeatmapB64(heatmap);

        const compactThumb = await createCompactThumbnail(nextPreviewUrl);
        if (reqId !== requestIdRef.current) return;

        const recordId = `frame-${Date.now()}-${reqId}`;
        const nextRecord: SessionFrameRecord = {
          id: recordId,
          timestamp: mapped.analyzedAt ?? new Date().toISOString(),
          count: mapped.crowdCount,
          peakDensity: mapped.peakDensity,
          riskLevel: typeof data.risk_level === "string" ? data.risk_level : null,
          latencyMs: mapped.latencyMs,
          mode: activeMode,
          thumbnailUrl: compactThumb,
          heatmapBase64: heatmap,
        };
        setSessionRecords((prev) => appendSessionRecord(prev, nextRecord));
        setSelectedFrameId(recordId);
      } catch {
        if (reqId !== requestIdRef.current) return;
        setHeatmapB64(null);
        setBackendRiskLevel(null);
        setError("Analysis could not be completed. Verify the inference service is reachable.");
        setMetrics({
          crowdCount: null,
          peakDensity: null,
          densityUnit: null,
          safetyStatus: "Assessment unavailable",
          engineStatus: "Unavailable",
          latencyMs: null,
          latencyLabel: null,
          analyzedAt: null,
        });
      } finally {
        if (reqId === requestIdRef.current) {
          setLoading(false);
        }
      }
    },
    [mode],
  );

  async function handleSingleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    if (singleFrameObjectUrlRef.current) {
      URL.revokeObjectURL(singleFrameObjectUrlRef.current);
    }
    const nextUrl = URL.createObjectURL(file);
    singleFrameObjectUrlRef.current = nextUrl;
    setHeatmapB64(null);
    await runInferenceBlob(file, nextUrl, undefined, "single_frame");
  }

  const handleSelectSessionFrame = (record: SessionFrameRecord) => {
    setSelectedFrameId(record.id);
    setPreviewUrl(record.thumbnailUrl);
    setHeatmapB64(record.heatmapBase64);
    setBackendRiskLevel(record.riskLevel);
    setMetrics({
      crowdCount: record.count,
      peakDensity: record.peakDensity,
      densityUnit: record.peakDensity !== null ? "peak density" : null,
      safetyStatus:
        record.riskLevel === "Normal" ||
        record.riskLevel === "Elevated" ||
        record.riskLevel === "Critical"
          ? record.riskLevel
          : "Assessment unavailable",
      engineStatus: "Online",
      latencyMs: record.latencyMs,
      latencyLabel: record.latencyMs !== null ? "Inference time" : null,
      analyzedAt: record.timestamp,
    });
  };

  const persistIncident = async (payload: {
    mode: MonitoringMode;
    count: number;
    threshold: number;
    level: "Elevated" | "Critical";
    notes: string;
    roi: NormalizedROI | null;
  }) => {
    const res = await fetch("/api/incidents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = (await res.json()) as {
      incident?: IncidentRecord;
      storageNotice?: string;
      error?: string;
    };
    if (!res.ok || !data.incident) {
      throw new Error(data.error || "Unable to persist incident.");
    }
    setIncidents((prev) => [data.incident!, ...prev]);
    if (data.storageNotice) {
      setIncidentNotice(data.storageNotice);
    }
  };

  const handleLogAlertIncident = async (notes: string) => {
    const activeAlert = alertEngine.activeAlert;
    if (!activeAlert) return;
    await persistIncident({
      mode: activeAlert.mode,
      count: activeAlert.count,
      threshold: activeAlert.threshold,
      level: activeAlert.level,
      notes,
      roi,
    });
  };

  const handleLogManualIncident = async (input: {
    mode: MonitoringMode;
    count: number;
    threshold: number;
    level: "Elevated" | "Critical";
    notes: string;
  }) => {
    await persistIncident({ ...input, roi: null });
  };

  const handleToggleSopItem = async (itemId: string, checked: boolean, note: string) => {
    const res = await fetch("/api/sop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ itemId, checked, note }),
    });
    const data = (await res.json()) as {
      items?: SopChecklistItem[];
      auditLog?: SopAuditEvent[];
      error?: string;
    };
    if (!res.ok || !Array.isArray(data.items)) {
      throw new Error(data.error || "Unable to update protocol checklist.");
    }
    setSopItems(data.items);
    if (Array.isArray(data.auditLog)) {
      setSopAuditLog(data.auditLog);
    }
  };

  const activeSectionTitle =
    WORKSPACE_ITEMS.find((item) => item.id === tab)?.label ?? "Live Monitor";

  return (
    <div className="flex min-h-screen flex-col bg-[var(--gv-background)] text-neutral-100">
      {!user ? (
        <header className="flex items-center justify-between border-b border-[var(--gv-border)] bg-[var(--gv-background)] px-6 py-4 lg:px-10">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-[var(--gv-amber-bright)] to-[#b46a3d] shadow-[0_0_16px_rgba(217,155,102,0.3)]">
              <span className="text-sm font-black text-[#1a120b]">GV</span>
            </div>
            <span className="text-lg font-semibold uppercase tracking-widest text-neutral-100">
              Guardian <span className="text-[var(--gv-amber)]">Vision</span>
            </span>
          </div>
          <span className="rounded-full border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3.5 py-1.5 text-xs font-medium uppercase tracking-wider text-neutral-400">
            Auth Required
          </span>
        </header>
      ) : (
        <HeaderClockAndStatus
          sectionTitle={activeSectionTitle}
          engineStatus={metrics.engineStatus}
          serviceHealthLabel={serviceHealthLabel}
          lastHealthCheckAt={lastHealthCheckAt}
          lastLatencyMs={metrics.latencyMs}
          sessionStartedAt={sessionStartedAt}
          activeAlertLevel={alertEngine.evaluation.level}
          alertTriggerCount={alertEngine.alertTriggerCount}
          operator={user}
          onLogout={() => void handleSignOut()}
        />
      )}

      {!authChecked ? (
        <main className="flex flex-1 items-center justify-center p-8 text-xs uppercase tracking-widest text-neutral-400">
          Verifying operator session...
        </main>
      ) : !user ? (
        <LoginView
          onSuccess={(authed) => {
            setUser(authed);
            setSessionStartedAt(new Date().toISOString());
          }}
        />
      ) : (
        <div className="flex flex-1 flex-col lg:flex-row">
          <aside className="hidden w-64 shrink-0 flex-col justify-between border-r border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-5 lg:flex">
            <div className="space-y-6">
              <div className="border-b border-[var(--gv-border)] pb-5">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-[var(--gv-amber-bright)] to-[#b46a3d] text-xs font-black text-[#1a120b]">
                    GV
                  </div>
                  <div>
                    <p className="text-sm font-bold uppercase tracking-wider text-neutral-100">
                      Guardian <span className="text-[var(--gv-amber)]">Vision</span>
                    </p>
                    <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-[var(--gv-amber)]">
                      Crowd Safety
                    </p>
                  </div>
                </div>
              </div>

              <nav className="flex flex-col gap-1.5" aria-label="Sidebar navigation">
                <p className="mb-1 px-3 text-[10px] font-bold uppercase tracking-widest text-neutral-500">
                  Workspaces
                </p>
                {WORKSPACE_ITEMS.map((item) => {
                  const isActive = tab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setTab(item.id)}
                      className={`flex items-center justify-between rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
                        isActive
                          ? "border-l-2 border-[var(--gv-amber)] bg-[var(--gv-amber-glow)] text-[var(--gv-amber-bright)]"
                          : "text-neutral-400 hover:bg-[var(--gv-surface)] hover:text-neutral-100"
                      }`}
                    >
                      <span>{item.label}</span>
                      {item.id === "incidents" && incidents.length > 0 && (
                        <span className="rounded bg-black/50 px-1.5 py-0.5 font-mono text-[11px] text-neutral-300">
                          {incidents.length}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            <div className="space-y-3 border-t border-[var(--gv-border)] pt-4 text-xs text-neutral-400">
              <div>
                <p className="font-medium text-neutral-200">{user.name}</p>
                {user.role && <p className="text-[11px] uppercase tracking-wider">{user.role}</p>}
              </div>
              <button
                type="button"
                onClick={() => void handleSignOut()}
                className="w-full rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface)] px-3 py-2 text-left text-xs font-medium text-neutral-300 transition hover:border-[var(--gv-amber)]/60 hover:text-[var(--gv-amber)]"
              >
                Sign Out
              </button>
            </div>
          </aside>

          <nav
            className="flex gap-1.5 overflow-x-auto border-b border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-4 py-2.5 lg:hidden"
            aria-label="Mobile navigation"
          >
            {WORKSPACE_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-medium ${
                  tab === item.id
                    ? "bg-[var(--gv-amber-glow)] text-[var(--gv-amber-bright)] border border-[var(--gv-amber)]/40"
                    : "bg-[var(--gv-surface)] text-neutral-400"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>

          <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 p-5 lg:p-8">
            <section className="grid grid-cols-2 gap-4 md:grid-cols-4" aria-label="Operational KPIs">
              <KpiCard
                label="Estimated Crowd Count"
                value={metrics.crowdCount !== null ? `${metrics.crowdCount}` : "—"}
                sub={metrics.crowdCount !== null ? "people" : "Awaiting frame"}
              />
              <KpiCard
                label="Peak Zone Density"
                value={metrics.peakDensity !== null ? `${metrics.peakDensity}` : "—"}
                sub={metrics.densityUnit ?? "Awaiting analysis"}
              />
              <KpiCard
                label="Safety Status"
                value={metrics.safetyStatus}
                sub={metrics.analyzedAt ? "From latest frame" : "No active assessment"}
                tone={
                  metrics.safetyStatus === "Normal"
                    ? "online"
                    : metrics.safetyStatus === "Elevated"
                      ? "amber"
                      : metrics.safetyStatus === "Critical"
                        ? "critical"
                        : "neutral"
                }
              />
              <KpiCard
                label="Engine Status"
                value={metrics.engineStatus}
                sub={
                  metrics.latencyMs !== null && metrics.latencyLabel
                    ? `${metrics.latencyLabel}: ${metrics.latencyMs} ms`
                    : "Awaiting request"
                }
                tone={
                  metrics.engineStatus === "Online"
                    ? "online"
                    : metrics.engineStatus === "Warming Up" || metrics.engineStatus === "Standby"
                      ? "amber"
                      : metrics.engineStatus === "Unavailable"
                        ? "critical"
                        : "neutral"
                }
              />
            </section>

            <LiveAlertBanner
              alert={alertEngine.activeAlert}
              roi={roi}
              onDismiss={alertEngine.dismissBanner}
              onLogIncident={handleLogAlertIncident}
            />

            {tab === "monitor" && (
              <div className="space-y-6">
                <section className="space-y-4 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5">
                  <div>
                    <h2 className="text-base font-semibold text-neutral-100">
                      Monitoring Input Workspace
                    </h2>
                    <p className="text-xs text-neutral-400">
                      Switch between still-frame inspection, MP4 stream sampling, or live workstation camera.
                    </p>
                  </div>

                  <MonitoringModeSelector mode={mode} onChange={handleModeChange} />

                  {mode === "single_frame" && (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-4">
                      <div>
                        <p className="text-sm font-medium text-neutral-200">Single Frame Upload</p>
                        <p className="text-xs text-neutral-400">
                          Supports standard image formats accepted by the inference service.
                        </p>
                      </div>
                      <label
                        className={`rounded-lg bg-[var(--gv-amber)] px-4 py-2 text-xs font-semibold text-[#1a120b] transition ${
                          loading
                            ? "cursor-not-allowed opacity-60"
                            : "cursor-pointer hover:bg-[var(--gv-amber-bright)]"
                        }`}
                      >
                        {loading ? "Analyzing Frame..." : "Upload Image Frame"}
                        <input
                          type="file"
                          accept="image/*"
                          onChange={handleSingleFileChange}
                          disabled={loading}
                          className="hidden"
                        />
                      </label>
                    </div>
                  )}

                  {mode === "video_upload" && (
                    <VideoAnalyzer
                      active={mode === "video_upload" && tab === "monitor"}
                      intervalMs={samplingIntervalMs}
                      onIntervalChange={setSamplingIntervalMs}
                      onInferFrame={(blob, nextPreview, reqId) =>
                        runInferenceBlob(blob, nextPreview, reqId, "video_upload")
                      }
                      onResetTelemetry={clearAnalysisState}
                    />
                  )}

                  {mode === "live_camera" && (
                    <LiveCameraAnalyzer
                      active={mode === "live_camera" && tab === "monitor"}
                      intervalMs={samplingIntervalMs}
                      onIntervalChange={setSamplingIntervalMs}
                      onInferFrame={(blob, nextPreview, reqId) =>
                        runInferenceBlob(blob, nextPreview, reqId, "live_camera")
                      }
                      onResetTelemetry={clearAnalysisState}
                    />
                  )}

                  {error && (
                    <div
                      role="alert"
                      className="rounded-xl border border-[var(--gv-critical)]/40 bg-[var(--gv-critical)]/10 p-3 text-xs text-red-300"
                    >
                      {error}
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5">
                  <HeatmapViewer
                    originalSrc={previewUrl}
                    heatmapBase64={heatmapB64}
                    roi={roi}
                    onRoiChange={setRoi}
                    roiInteractive
                  />
                </section>

                <ThresholdConfiguration
                  config={alertEngine.config}
                  validation={alertEngine.validation}
                  evaluation={alertEngine.evaluation}
                  isMuted={alertEngine.isMuted}
                  samplingIntervalMs={samplingIntervalMs}
                  onChange={alertEngine.updateThresholds}
                  onToggleMute={alertEngine.toggleMute}
                  onSamplingIntervalChange={setSamplingIntervalMs}
                />

                <LiveSessionAnalytics
                  records={sessionRecords}
                  selectedFrameId={selectedFrameId}
                  onSelectFrame={handleSelectSessionFrame}
                  onClearSession={() => {
                    setSessionRecords([]);
                    setSelectedFrameId(null);
                  }}
                  loading={loading}
                  error={error}
                />
              </div>
            )}

            {tab === "incidents" && (
              <IncidentsAndProtocols
                incidents={incidents}
                incidentNotice={incidentNotice}
                sopItems={sopItems}
                sopAuditLog={sopAuditLog}
                currentBackendRiskLevel={backendRiskLevel}
                onLogManualIncident={handleLogManualIncident}
                onToggleSopItem={handleToggleSopItem}
              />
            )}
          </main>
        </div>
      )}
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  tone = "neutral",
}: {
  label: string;
  value: string;
  sub: string;
  tone?: "neutral" | "online" | "amber" | "critical";
}) {
  const valueColor =
    tone === "online"
      ? "text-[var(--gv-online)]"
      : tone === "amber"
        ? "text-[var(--gv-amber-bright)]"
        : tone === "critical"
          ? "text-[var(--gv-critical)]"
          : "text-neutral-100";
  return (
    <div className="rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-4">
      <p className="text-[11px] uppercase tracking-widest text-neutral-400">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${valueColor}`}>{value}</p>
      <p className="mt-1 text-xs text-neutral-500">{sub}</p>
    </div>
  );
}
