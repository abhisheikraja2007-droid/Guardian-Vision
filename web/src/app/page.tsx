"use client";

import { ChangeEvent, useEffect, useRef, useState } from "react";
import LoginView from "@/components/LoginView";
import type { AuthenticatedOperator } from "@/lib/auth";
import {
  BackendPredictResponse,
  INITIAL_OPERATIONAL_METRICS,
  mapPredictToOperationalMetrics,
  OperationalMetrics,
} from "@/lib/metricsAdapter";

type NavTab = "monitor" | "protocol" | "analytics" | "status";

export default function GuardianVisionApp() {
  const [user, setUser] = useState<AuthenticatedOperator | null>(null);
  const [authChecked, setAuthChecked] = useState(false);

  const [tab, setTab] = useState<NavTab>("monitor");
  const [metrics, setMetrics] = useState<OperationalMetrics>(INITIAL_OPERATIONAL_METRICS);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [heatmapB64, setHeatmapB64] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const requestIdRef = useRef(0);

  useEffect(() => {
    let active = true;
    fetch("/api/auth/session")
      .then(async (res) => {
        if (!res.ok) return null;
        const data = (await res.json()) as { authenticated?: boolean; user?: AuthenticatedOperator | null };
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
          setMetrics((prev) => (prev.analyzedAt === null ? { ...prev, engineStatus: "Unavailable" } : prev));
        }
      });
    return () => {
      active = false;
    };
  }, [user]);

  async function handleSignOut() {
    try {
      await fetch("/api/auth/logout", { method: "POST" });
    } finally {
      requestIdRef.current += 1;
      setUser(null);
      setPreviewUrl(null);
      setHeatmapB64(null);
      setError(null);
      setMetrics(INITIAL_OPERATIONAL_METRICS);
      setTab("monitor");
    }
  }

  async function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;

    const reqId = ++requestIdRef.current;
    setPreviewUrl(URL.createObjectURL(file));
    setHeatmapB64(null);
    setError(null);
    setLoading(true);
    setMetrics({
      crowdCount: null,
      peakDensity: null,
      densityUnit: null,
      safetyStatus: "Analyzing",
      engineStatus: "Warming Up",
      latencyMs: null,
      latencyLabel: null,
      analyzedAt: null,
    });

    const t0 = performance.now();
    try {
      const form = new FormData();
      form.append("image", file);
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
  }

  const navItems: { id: NavTab; label: string; alert?: boolean }[] = [
    { id: "monitor", label: "Live Monitor" },
    { id: "protocol", label: "Response Protocol", alert: true },
    { id: "analytics", label: "Threat Analytics" },
    { id: "status", label: "System Status" },
  ];

  const headerPillDot =
    metrics.engineStatus === "Online"
      ? "bg-emerald-400"
      : metrics.engineStatus === "Warming Up"
      ? "bg-amber-400"
      : metrics.engineStatus === "Unavailable"
      ? "bg-red-400"
      : "bg-gray-400";

  return (
    <div className="min-h-screen bg-[#050505] text-white flex flex-col">
      <header className="flex justify-between items-center py-4 px-6 lg:px-12 border-b border-white/5 bg-[#050505]">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-[#e99b63] to-[#b46a3d] flex items-center justify-center shadow-[0_0_15px_rgba(233,155,99,0.3)]">
            <span className="text-black font-black text-sm">GV</span>
          </div>
          <span className="text-xl md:text-2xl font-semibold tracking-widest uppercase">
            GUARDIAN<span className="text-[#e99b63]">VISION</span>
          </span>
        </div>

        {user && (
          <nav className="hidden md:flex items-center gap-8" aria-label="Primary navigation">
            {navItems.map((item) => (
              <button
                key={item.id}
                type="button"
                onClick={() => setTab(item.id)}
                className={`text-xs tracking-widest uppercase transition-colors cursor-pointer ${
                  tab === item.id ? "text-[#e99b63] font-semibold" : "text-gray-400 hover:text-[#e99b63]"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        )}

        <div className="flex items-center gap-2 border border-white/10 bg-white/5 backdrop-blur-sm px-4 py-2 rounded-full">
          <span className={`h-2 w-2 rounded-full ${headerPillDot}`} />
          <span className="text-xs tracking-widest text-gray-300 font-medium uppercase">
            {user ? metrics.engineStatus : "Auth Required"}
          </span>
        </div>
      </header>

      {!authChecked ? (
        <main className="flex flex-1 items-center justify-center p-8 text-xs tracking-widest text-gray-400 uppercase">
          Verifying operator session...
        </main>
      ) : !user ? (
        <LoginView onSuccess={(authed) => setUser(authed)} />
      ) : (
        <div className="flex flex-1">
          <aside className="hidden lg:flex w-64 bg-[#0a0a0a] border-r border-white/5 flex-col justify-between p-5">
            <div className="space-y-6">
              <div className="pb-5 border-b border-white/5">
                <span className="text-lg font-bold tracking-tight text-white uppercase italic">
                  Guardian<span className="text-[#e99b63]">Vision</span>
                </span>
                <p className="text-[10px] font-bold text-[#e99b63] uppercase tracking-[0.2em] mt-1">
                  Crowd Safety Operations
                </p>
              </div>

              <div className="pb-5 border-b border-white/5">
                <div className="flex items-center gap-2 mb-1">
                  <div className="h-2 w-2 rounded-full bg-[#e99b63] shadow-[0_0_8px_#e99b63]" />
                  <span className="text-xs font-semibold text-gray-200">{user.name || "Operator"}</span>
                </div>
                {user.role && (
                  <p className="text-xs font-bold text-gray-500 ml-4 uppercase tracking-widest">
                    {user.role}
                  </p>
                )}
              </div>

              <nav className="flex flex-col gap-2" aria-label="Sidebar navigation">
                <p className="text-[10px] font-bold text-gray-600 uppercase tracking-widest px-3 mb-1">
                  Navigation
                </p>
                {navItems.map((item) => {
                  const isActive = tab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => setTab(item.id)}
                      className={`flex items-center justify-between px-4 py-3 rounded-xl text-left text-sm font-medium transition-all cursor-pointer ${
                        isActive
                          ? item.alert
                            ? "bg-gradient-to-r from-red-500/15 to-transparent border-l-2 border-red-500 text-red-400"
                            : "bg-gradient-to-r from-[#e99b63]/15 to-transparent border-l-2 border-[#e99b63] text-[#e99b63]"
                          : item.alert
                          ? "text-red-400/70 hover:text-red-400 hover:bg-red-500/5"
                          : "text-gray-400 hover:text-white hover:bg-white/5"
                      }`}
                    >
                      <span>{item.label}</span>
                      {item.alert && !isActive && (
                        <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
                      )}
                    </button>
                  );
                })}
              </nav>
            </div>

            <div className="pt-4 border-t border-white/5">
              <button
                type="button"
                onClick={handleSignOut}
                className="w-full flex items-center justify-between px-4 py-3 rounded-xl text-sm font-medium text-gray-400 hover:text-white hover:bg-white/5 transition-all cursor-pointer"
              >
                <span>Sign Out</span>
                <span className="text-xs text-gray-500">Exit</span>
              </button>
            </div>
          </aside>

          <main className="flex-1 p-6 lg:p-10 space-y-8 max-w-6xl">
            <section className="grid grid-cols-2 gap-4 md:grid-cols-4" aria-label="Operational KPIs">
              <KpiCard
                label="Estimated Crowd Count"
                value={metrics.crowdCount !== null ? `${metrics.crowdCount}` : "—"}
                sub={metrics.crowdCount !== null ? "people" : "Awaiting camera frame"}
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
                    ? "green"
                    : metrics.safetyStatus === "Elevated"
                    ? "amber"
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
                    ? "green"
                    : metrics.engineStatus === "Warming Up"
                    ? "amber"
                    : metrics.engineStatus === "Unavailable"
                    ? "red"
                    : "neutral"
                }
              />
            </section>

            {tab === "monitor" && (
              <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-6">
                <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <h1 className="text-xl font-semibold tracking-wide">
                      Live Monitor · <span className="text-[#e99b63]">Crowd Density Analysis</span>
                    </h1>
                    <p className="text-xs text-gray-400 mt-1">
                      Upload a camera frame to analyze crowd density and flow risk.
                    </p>
                  </div>
                  <label className="cursor-pointer rounded-xl bg-gradient-to-r from-[#e99b63] to-[#b46a3d] px-5 py-2.5 text-xs font-bold uppercase tracking-widest text-black hover:opacity-90 transition">
                    {loading ? "Analyzing..." : "Upload Camera Frame"}
                    <input
                      type="file"
                      accept="image/*"
                      onChange={handleFileChange}
                      className="hidden"
                      disabled={loading}
                    />
                  </label>
                </div>

                {error && (
                  <div role="alert" className="rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
                    {error}
                  </div>
                )}

                {previewUrl || heatmapB64 ? (
                  <div className="grid gap-6 md:grid-cols-2">
                    {previewUrl && (
                      <div className="space-y-2">
                        <p className="text-xs uppercase tracking-widest text-gray-400">Camera Feed</p>
                        <img
                          src={previewUrl}
                          alt="Uploaded camera frame"
                          className="w-full rounded-xl border border-white/10 object-contain"
                        />
                      </div>
                    )}
                    {heatmapB64 && (
                      <div className="space-y-2">
                        <p className="text-xs uppercase tracking-widest text-[#e99b63]">
                          Density Overlay · {metrics.crowdCount ?? "—"} people
                        </p>
                        <img
                          src={`data:image/png;base64,${heatmapB64}`}
                          alt="Crowd density heatmap overlay"
                          className="w-full rounded-xl border border-[#e99b63]/40 object-contain"
                        />
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="rounded-xl border border-dashed border-white/10 bg-[#050505] p-10 text-center text-xs text-gray-500">
                    No active feed. Upload a CCTV frame above to begin analysis.
                  </div>
                )}
              </section>
            )}

            {tab === "protocol" && (
              <section className="rounded-2xl border border-red-500/20 bg-[#0a0a0a] p-6 space-y-4">
                <h2 className="text-xl font-semibold tracking-wide text-red-400">
                  Response Protocol · Crowd Safety Guidance
                </h2>
                <div className="space-y-3 text-xs text-gray-300 leading-relaxed">
                  <p>
                    <strong>1. Elevated Occupancy:</strong> Monitor bottleneck entryways and open secondary egress routes when crowd count rises rapidly across consecutive frames.
                  </p>
                  <p>
                    <strong>2. High Density Zones:</strong> Dispatch stewards to high-concentration regions highlighted in the density overlay to prevent compression buildup.
                  </p>
                  <p>
                    <strong>3. Assessment Availability:</strong> Automated risk tiering requires calibrated zone thresholds; when unavailable, operators should review the density overlay directly.
                  </p>
                </div>
              </section>
            )}

            {tab === "analytics" && (
              <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-4">
                <h2 className="text-xl font-semibold tracking-wide">
                  Threat Analytics · <span className="text-[#e99b63]">Latest Frame Telemetry</span>
                </h2>
                <div className="grid gap-4 md:grid-cols-2 text-xs text-gray-300">
                  <div className="rounded-xl border border-white/10 bg-[#050505] p-4 space-y-2">
                    <p className="text-[#e99b63] font-semibold uppercase tracking-widest">Estimated Count</p>
                    <p>{metrics.crowdCount !== null ? `${metrics.crowdCount} people` : "No frame analyzed yet."}</p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#050505] p-4 space-y-2">
                    <p className="text-[#e99b63] font-semibold uppercase tracking-widest">Peak Zone Density</p>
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
              <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-4">
                <h2 className="text-xl font-semibold tracking-wide">
                  System Status · <span className="text-[#e99b63]">Service Health</span>
                </h2>
                <div className="space-y-2 text-xs text-gray-300">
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
  tone?: "neutral" | "green" | "amber" | "red";
}) {
  const valueColor =
    tone === "green"
      ? "text-emerald-400"
      : tone === "amber"
      ? "text-amber-400"
      : tone === "red"
      ? "text-red-400"
      : "text-white";
  return (
    <div className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-4">
      <p className="text-[11px] uppercase tracking-widest text-gray-400">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${valueColor}`}>{value}</p>
      <p className="mt-1 text-xs text-gray-500">{sub}</p>
    </div>
  );
}
