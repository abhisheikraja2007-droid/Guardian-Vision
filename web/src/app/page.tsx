"use client";

import { ChangeEvent, useCallback, useEffect, useRef, useState } from "react";
import { HeaderClockAndStatus } from "@/components/HeaderClockAndStatus";
import { HeatmapViewer } from "@/components/HeatmapViewer";
import { LiveAlertBanner } from "@/components/LiveAlertBanner";
import { LiveCameraAnalyzer } from "@/components/LiveCameraAnalyzer";
import LoginView from "@/components/LoginView";
import { MonitoringModeSelector } from "@/components/MonitoringModeSelector";
import { ThresholdConfiguration } from "@/components/ThresholdConfiguration";
import { VideoAnalyzer } from "@/components/VideoAnalyzer";
import { useAlertEngine } from "@/hooks/useAlertEngine";
import type { AuthenticatedOperator } from "@/lib/auth";
import { IncidentRecord, MonitoringMode, NormalizedROI } from "@/lib/incidents";
import {
  BackendPredictResponse,
  INITIAL_OPERATIONAL_METRICS,
  mapPredictToOperationalMetrics,
  OperationalMetrics,
} from "@/lib/metricsAdapter";

type NavTab = "monitor" | "incidents" | "protocol" | "analytics" | "status";

const NAV_ITEMS: Array<{ id: NavTab; label: string; alert?: boolean }> = [
  { id: "monitor", label: "Live Monitor" },
  { id: "incidents", label: "Incident Ledger" },
  { id: "protocol", label: "Response Protocol", alert: true },
  { id: "analytics", label: "Threat Analytics" },
  { id: "status", label: "System Status" },
];

export default function GuardianVisionApp() {
  const [user, setUser] = useState<AuthenticatedOperator | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [tab, setTab] = useState<NavTab>("monitor");
  const [mode, setMode] = useState<MonitoringMode>("single_frame");
  const [metrics, setMetrics] = useState<OperationalMetrics>(INITIAL_OPERATIONAL_METRICS);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [heatmapB64, setHeatmapB64] = useState<string | null>(null);
  const [roi, setRoi] = useState<NormalizedROI | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);
  const [incidentNotice, setIncidentNotice] = useState<string | null>(null);

  const requestIdRef = useRef(0);
  const singleFrameObjectUrlRef = useRef<string | null>(null);

  const alertEngine = useAlertEngine(metrics.crowdCount, mode);

  useEffect(() => {
    let active = true;
    fetch("/api/auth/session")
      .then(async (res) => {
        if (!res.ok) return null;
        const data = (await res.json()) as {
          authenticated?: boolean;
          user?: AuthenticatedOperator | null;
        };
        return data.authenticated && data.user ? data.user : null;
      })
      .then((u) => {
        if (active) {
          setUser(u);
          setAuthChecked(true);
        }
      })
      .catch(() => {
        if (active) {
          setUser(null);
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

    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { status?: string; model_loaded?: boolean } | null) => {
        if (!active) return;
        setMetrics((prev) => {
          if (prev.analyzedAt !== null) return prev;
          if (!d) return { ...prev, engineStatus: "Unavailable" };
          return {
            ...prev,
            engineStatus: d.model_loaded ? "Standby" : "Warming Up",
          };
        });
      })
      .catch(() => {
        if (active) {
          setMetrics((prev) =>
            prev.analyzedAt === null ? { ...prev, engineStatus: "Unavailable" } : prev,
          );
        }
      });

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

    return () => {
      active = false;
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
      setIncidents([]);
      setTab("monitor");
      setUser(null);
    }
  }

  const handleModeChange = (nextMode: MonitoringMode) => {
    if (nextMode === mode) return;
    clearAnalysisState();
    setMode(nextMode);
  };

  const runInferenceBlob = useCallback(
    async (fileOrBlob: Blob, nextPreviewUrl: string, externalReqId?: number) => {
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

        setMetrics(mapPredictToOperationalMetrics(data, elapsed));
        setHeatmapB64(data.heatmap_png_base64 || null);
      } catch {
        if (reqId !== requestIdRef.current) return;
        setHeatmapB64(null);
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
    [],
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
    await runInferenceBlob(file, nextUrl);
  }

  const handleLogIncident = async (notes: string) => {
    const activeAlert = alertEngine.activeAlert;
    if (!activeAlert) return;

    const res = await fetch("/api/incidents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode: activeAlert.mode,
        count: activeAlert.count,
        threshold: activeAlert.threshold,
        level: activeAlert.level,
        notes,
        roi,
      }),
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

  const activeSectionTitle =
    NAV_ITEMS.find((item) => item.id === tab)?.label ?? "Live Monitor";

  return (
    <div className="flex min-h-screen flex-col bg-[#0B0F17] text-slate-100">
      {!user ? (
        <header className="flex items-center justify-between border-b border-slate-800/80 bg-[#0B0F17] px-6 py-4 lg:px-10">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-teal-500 shadow-[0_0_16px_rgba(6,182,212,0.35)]">
              <span className="text-sm font-black text-slate-950">GV</span>
            </div>
            <span className="text-lg font-semibold uppercase tracking-widest text-slate-100">
              Guardian <span className="text-cyan-400">Vision</span>
            </span>
          </div>
          <span className="rounded-full border border-slate-800 bg-[#111827] px-3.5 py-1.5 text-xs font-medium uppercase tracking-wider text-slate-400">
            Auth Required
          </span>
        </header>
      ) : (
        <HeaderClockAndStatus
          sectionTitle={activeSectionTitle}
          engineStatus={metrics.engineStatus}
          activeAlertLevel={alertEngine.evaluation.level}
          alertTriggerCount={alertEngine.alertTriggerCount}
          operator={user}
          onLogout={() => void handleSignOut()}
        />
      )}

      {!authChecked ? (
        <main className="flex flex-1 items-center justify-center p-8 text-xs uppercase tracking-widest text-slate-400">
          Verifying operator session...
        </main>
      ) : !user ? (
        <LoginView onSuccess={(authed) => setUser(authed)} />
      ) : (
        <div className="flex flex-1 flex-col lg:flex-row">
          <aside className="hidden w-64 shrink-0 flex-col justify-between border-r border-slate-800/80 bg-[#080C13] p-5 lg:flex">
            <div className="space-y-6">
              <div className="border-b border-slate-800/80 pb-5">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400 to-teal-500 text-xs font-black text-slate-950">
                    GV
                  </div>
                  <div>
                    <p className="text-sm font-bold uppercase tracking-wider text-slate-100">
                      Guardian <span className="text-cyan-400">Vision</span>
                    </p>
                    <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-teal-400">
                      Crowd Safety
                    </p>
                  </div>
                </div>
              </div>

              <nav className="flex flex-col gap-1.5" aria-label="Sidebar navigation">
                <p className="mb-1 px-3 text-[10px] font-bold uppercase tracking-widest text-slate-500">
                  Navigation
                </p>
                {NAV_ITEMS.map((item) => {
                  const isActive = tab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setTab(item.id)}
                      className={`flex items-center justify-between rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
                        isActive
                          ? item.alert
                            ? "border-l-2 border-red-400 bg-red-500/10 text-red-300"
                            : "border-l-2 border-cyan-400 bg-cyan-500/10 text-cyan-300"
                          : "text-slate-400 hover:bg-slate-900 hover:text-slate-100"
                      }`}
                    >
                      <span>{item.label}</span>
                      {item.id === "incidents" && incidents.length > 0 && (
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                          {incidents.length}
                        </span>
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            <div className="border-t border-slate-800/80 pt-4 text-xs text-slate-500">
              <p className="font-medium text-slate-300">{user.name}</p>
              {user.role && <p className="uppercase tracking-wider">{user.role}</p>}
            </div>
          </aside>

          <nav
            className="flex gap-1.5 overflow-x-auto border-b border-slate-800 bg-[#080C13] px-4 py-2.5 lg:hidden"
            aria-label="Mobile navigation"
          >
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`shrink-0 rounded-lg px-3 py-1.5 text-xs font-medium ${
                  tab === item.id
                    ? "bg-cyan-500/20 text-cyan-300"
                    : "bg-slate-900 text-slate-400"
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
                    ? "teal"
                    : metrics.safetyStatus === "Elevated"
                      ? "yellow"
                      : metrics.safetyStatus === "Critical"
                        ? "red"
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
                    ? "teal"
                    : metrics.engineStatus === "Warming Up"
                      ? "yellow"
                      : metrics.engineStatus === "Unavailable"
                        ? "red"
                        : "neutral"
                }
              />
            </section>

            <LiveAlertBanner
              alert={alertEngine.activeAlert}
              roi={roi}
              onDismiss={alertEngine.dismissBanner}
              onLogIncident={handleLogIncident}
            />

            {tab === "monitor" && (
              <div className="space-y-6">
                <section className="space-y-4 rounded-2xl border border-slate-800 bg-[#111827]/75 p-5">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <h2 className="text-base font-semibold text-slate-100">
                        Monitoring Input Workspace
                      </h2>
                      <p className="text-xs text-slate-400">
                        Switch between still-frame inspection, MP4 stream sampling, or live workstation camera.
                      </p>
                    </div>
                  </div>

                  <MonitoringModeSelector mode={mode} onChange={handleModeChange} />

                  {mode === "single_frame" && (
                    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-[#0B0F17] p-4">
                      <div>
                        <p className="text-sm font-medium text-slate-200">Single Frame Upload</p>
                        <p className="text-xs text-slate-400">
                          Supports standard image formats accepted by the inference service.
                        </p>
                      </div>
                      <label
                        className={`rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 transition ${
                          loading ? "cursor-not-allowed opacity-60" : "cursor-pointer hover:bg-cyan-400"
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
                      onInferFrame={(blob, nextPreview, reqId) =>
                        runInferenceBlob(blob, nextPreview, reqId)
                      }
                      onResetTelemetry={clearAnalysisState}
                    />
                  )}

                  {mode === "live_camera" && (
                    <LiveCameraAnalyzer
                      active={mode === "live_camera" && tab === "monitor"}
                      onInferFrame={(blob, nextPreview, reqId) =>
                        runInferenceBlob(blob, nextPreview, reqId)
                      }
                      onResetTelemetry={clearAnalysisState}
                    />
                  )}

                  {error && (
                    <div
                      role="alert"
                      className="rounded-xl border border-red-500/40 bg-red-950/40 p-3 text-xs text-red-300"
                    >
                      {error}
                    </div>
                  )}
                </section>

                <section className="rounded-2xl border border-slate-800 bg-[#111827]/75 p-5">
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
                  onChange={alertEngine.updateThresholds}
                  onToggleMute={alertEngine.toggleMute}
                />
              </div>
            )}

            {tab === "incidents" && (
              <section className="space-y-4 rounded-2xl border border-slate-800 bg-[#111827]/75 p-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-lg font-semibold text-slate-100">Incident Ledger</h2>
                    {incidentNotice && (
                      <p className="text-xs text-slate-400">{incidentNotice}</p>
                    )}
                  </div>
                  <span className="rounded-full border border-slate-700 bg-slate-900 px-3 py-1 font-mono text-xs text-slate-300">
                    {incidents.length} logged
                  </span>
                </div>

                {incidents.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-slate-800 bg-[#0B0F17] p-8 text-center text-xs text-slate-400">
                    No incidents logged yet. Trigger an Elevated or Critical alert in Live Monitor and click Log Incident.
                  </div>
                ) : (
                  <div className="space-y-3">
                    {incidents.map((item) => (
                      <article
                        key={item.id}
                        className="rounded-xl border border-slate-800 bg-[#0B0F17] p-4 text-xs"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span
                              className={`rounded px-2 py-0.5 font-semibold uppercase ${
                                item.level === "Critical"
                                  ? "bg-red-500/20 text-red-300"
                                  : "bg-yellow-500/20 text-yellow-300"
                              }`}
                            >
                              {item.level}
                            </span>
                            <span className="font-mono text-slate-300">
                              Count {item.count} / Threshold {item.threshold}
                            </span>
                          </div>
                          <span className="font-mono text-slate-500">
                            {new Date(item.createdAt).toLocaleString()}
                          </span>
                        </div>
                        {item.notes && <p className="mt-2 text-slate-200">{item.notes}</p>}
                        <p className="mt-2 text-slate-500">
                          Operator: {item.operatorName} ({item.operatorEmail}) · Mode: {item.mode}
                        </p>
                      </article>
                    ))}
                  </div>
                )}
              </section>
            )}

            {tab === "protocol" && (
              <section className="space-y-4 rounded-2xl border border-red-500/25 bg-[#111827]/75 p-6">
                <h2 className="text-lg font-semibold text-red-300">
                  Response Protocol · Crowd Safety Guidance
                </h2>
                <div className="space-y-3 text-xs leading-relaxed text-slate-300">
                  <p>
                    <strong>1. Elevated Occupancy:</strong> Monitor bottleneck entryways and open secondary egress routes when crowd count rises rapidly across consecutive frames.
                  </p>
                  <p>
                    <strong>2. High Density Zones:</strong> Dispatch stewards to high-concentration regions highlighted in the density overlay to prevent compression buildup.
                  </p>
                  <p>
                    <strong>3. Assessment Availability:</strong> Automated risk tiering requires calibrated zone thresholds; when unavailable, operators should configure alert thresholds or inspect the density overlay directly.
                  </p>
                </div>
              </section>
            )}

            {tab === "analytics" && (
              <section className="space-y-4 rounded-2xl border border-slate-800 bg-[#111827]/75 p-6">
                <h2 className="text-lg font-semibold text-slate-100">
                  Threat Analytics · <span className="text-cyan-400">Latest Frame Telemetry</span>
                </h2>
                <div className="grid gap-4 text-xs text-slate-300 md:grid-cols-2">
                  <div className="space-y-1.5 rounded-xl border border-slate-800 bg-[#0B0F17] p-4">
                    <p className="font-semibold uppercase tracking-widest text-cyan-400">
                      Estimated Count
                    </p>
                    <p>
                      {metrics.crowdCount !== null
                        ? `${metrics.crowdCount} people`
                        : "No frame analyzed yet."}
                    </p>
                  </div>
                  <div className="space-y-1.5 rounded-xl border border-slate-800 bg-[#0B0F17] p-4">
                    <p className="font-semibold uppercase tracking-widest text-cyan-400">
                      Peak Zone Density
                    </p>
                    <p>
                      {metrics.peakDensity !== null
                        ? `${metrics.peakDensity} (${metrics.densityUnit})`
                        : "Awaiting analysis."}
                    </p>
                  </div>
                </div>
              </section>
            )}

            {tab === "status" && (
              <section className="space-y-4 rounded-2xl border border-slate-800 bg-[#111827]/75 p-6">
                <h2 className="text-lg font-semibold text-slate-100">
                  System Status · <span className="text-cyan-400">Service Health</span>
                </h2>
                <div className="space-y-2 text-xs text-slate-300">
                  <p>
                    <strong>Engine Status:</strong> {metrics.engineStatus}
                  </p>
                  <p>
                    <strong>Last Latency:</strong>{" "}
                    {metrics.latencyMs !== null && metrics.latencyLabel
                      ? `${metrics.latencyLabel}: ${metrics.latencyMs} ms`
                      : "No completed requests yet."}
                  </p>
                  <p>
                    <strong>Operator Session:</strong> Signed in as {user.name || "Operator"} ({user.email})
                  </p>
                </div>
              </section>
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
  tone?: "neutral" | "teal" | "yellow" | "red";
}) {
  const valueColor =
    tone === "teal"
      ? "text-teal-400"
      : tone === "yellow"
        ? "text-yellow-400"
        : tone === "red"
          ? "text-red-400"
          : "text-slate-100";
  return (
    <div className="rounded-2xl border border-slate-800 bg-[#111827] p-4">
      <p className="text-[11px] uppercase tracking-widest text-slate-400">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${valueColor}`}>{value}</p>
      <p className="mt-1 text-xs text-slate-500">{sub}</p>
    </div>
  );
}
