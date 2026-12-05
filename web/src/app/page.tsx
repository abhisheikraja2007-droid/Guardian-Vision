"use client";

import { ChangeEvent, useEffect, useState } from "react";

interface PredictResult {
  predicted_count: number;
  density_max: number;
  scale_mean: number;
  latency_ms: number;
  providers: string[];
  heatmap_png_base64: string;
}

type NavTab = "nexus" | "analytics" | "protocol" | "edge";

const DEFAULT_API = process.env.NEXT_PUBLIC_API_URL ?? "https://crowdflux-net-api.onrender.com";

export default function GuardianVisionPage() {
  const [tab, setTab] = useState<NavTab>("nexus");
  const [apiUrl, setApiUrl] = useState<string>(DEFAULT_API);
  const [opsOnline, setOpsOnline] = useState<boolean | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    let active = true;
    fetch(`${apiUrl.replace(/\/$/, "")}/health`)
      .then((r) => r.json())
      .then((d) => {
        if (active) setOpsOnline(Boolean(d?.model_loaded));
      })
      .catch(() => {
        if (active) setOpsOnline(false);
      });
    return () => {
      active = false;
    };
  }, [apiUrl]);

  async function handleFileChange(e: ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setPreviewUrl(URL.createObjectURL(file));
    setError(null);
    setResult(null);
    setLoading(true);
    try {
      const form = new FormData();
      form.append("image", file);
      const res = await fetch(`${apiUrl.replace(/\/$/, "")}/predict`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const msg = await res.text();
        throw new Error(`${res.status}: ${msg}`);
      }
      const data = (await res.json()) as PredictResult;
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Inference failed");
    } finally {
      setLoading(false);
    }
  }

  const navItems: { id: NavTab; label: string; alert?: boolean }[] = [
    { id: "nexus", label: "Global Nexus" },
    { id: "protocol", label: "Response Protocol", alert: true },
    { id: "analytics", label: "Threat Analytics" },
    { id: "edge", label: "AI Edge Node" },
  ];

  return (
    <div className="min-h-screen bg-[#050505] text-white flex flex-col">
      {/* Top Guardian Vision Header */}
      <header className="flex justify-between items-center py-4 px-6 lg:px-12 border-b border-white/5 bg-[#050505]">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-gradient-to-br from-[#e99b63] to-[#b46a3d] flex items-center justify-center shadow-[0_0_15px_rgba(233,155,99,0.3)]">
            <span className="text-black font-black text-sm">GV</span>
          </div>
          <span className="text-xl md:text-2xl font-semibold tracking-widest uppercase">
            GUARDIAN<span className="text-[#e99b63]">VISION</span>
          </span>
        </div>

        <nav className="hidden md:flex items-center gap-8">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`text-xs tracking-widest uppercase transition-colors cursor-pointer ${
                tab === item.id ? "text-[#e99b63] font-semibold" : "text-gray-400 hover:text-[#e99b63]"
              }`}
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-2 border border-white/10 bg-white/5 backdrop-blur-sm px-4 py-2 rounded-full">
          <span
            className={`h-2 w-2 rounded-full animate-pulse ${
              opsOnline === false ? "bg-amber-400" : "bg-emerald-400"
            }`}
          />
          <span className="text-xs tracking-widest text-gray-300 font-medium">
            {opsOnline === null ? "CHECKING OPS" : opsOnline ? "OPS ONLINE" : "WARMING UP"}
          </span>
        </div>
      </header>

      <div className="flex flex-1">
        {/* Guardian Vision Left Sidebar */}
        <aside className="hidden lg:flex w-64 bg-[#0a0a0a] border-r border-white/5 flex-col justify-between p-5">
          <div className="space-y-6">
            <div className="pb-5 border-b border-white/5">
              <span className="text-lg font-bold tracking-tight text-white uppercase italic">
                Crowd<span className="text-[#e99b63]">Flux-Net</span>
              </span>
              <p className="text-[10px] font-bold text-[#e99b63] uppercase tracking-[0.2em] mt-1">
                Crowd Safety v1.0
              </p>
            </div>

            <div className="pb-5 border-b border-white/5">
              <div className="flex items-center gap-2 mb-1">
                <div className="h-2 w-2 rounded-full bg-[#e99b63] shadow-[0_0_8px_#e99b63] animate-pulse" />
                <span className="text-xs font-semibold text-gray-300">Cmdr. Abhisheik Raja</span>
              </div>
              <p className="text-xs font-bold text-gray-500 ml-4 uppercase tracking-widest">
                Public Safety HQ
              </p>
            </div>

            <nav className="flex flex-col gap-2">
              <p className="text-[10px] font-bold text-gray-600 uppercase tracking-widest px-3 mb-1">
                Navigation
              </p>
              {navItems.map((item) => {
                const isActive = tab === item.id;
                return (
                  <button
                    key={item.id}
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
                      <span className="h-1.5 w-1.5 rounded-full bg-red-500 animate-pulse shadow-[0_0_6px_#ef4444]" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="pt-4 border-t border-white/5 space-y-2">
            <label className="text-[10px] uppercase tracking-widest text-gray-500" htmlFor="api-url">
              Render Inference Node
            </label>
            <input
              id="api-url"
              type="url"
              value={apiUrl}
              onChange={(e) => setApiUrl(e.target.value)}
              className="w-full rounded-lg border border-white/10 bg-[#050505] px-2.5 py-1.5 text-xs text-[#e99b63] focus:border-[#e99b63] focus:outline-none"
            />
          </div>
        </aside>

        {/* Main Content Area */}
        <main className="flex-1 p-6 lg:p-10 space-y-8 max-w-6xl">
          {/* Top KPI Strip */}
          <section className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <KpiCard label="Stage 1 · JHU Test" value="MAE 142.14" sub="Median AE 24.00 · 1,600 imgs" />
            <KpiCard label="Stage 2 · Exp1 Flow" value="2.83× FG/BG" sub="val_loss 0.0558 · -76% warp" />
            <KpiCard label="Stage 3 · Gate 4" value="0.44477 L1" sub="Beats 0.49000 persistence" />
            <KpiCard label="ORT CUDA FP16" value="48.62 FPS" sub="20.713 ms median (Stage 1)" highlight />
          </section>

          {tab === "nexus" && (
            <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-6">
              <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h1 className="text-xl font-bold tracking-wide uppercase">
                    Global Nexus · <span className="text-[#e99b63]">Live Spatial Inference</span>
                  </h1>
                  <p className="text-xs text-gray-400 mt-1">
                    Upload a CCTV frame (resized to 576×1024) to run Stage 1 ConvNeXt-Tiny ONNX inference on Render.
                  </p>
                </div>
                <label className="cursor-pointer rounded-xl bg-gradient-to-r from-[#e99b63] to-[#b46a3d] px-5 py-2.5 text-xs font-bold uppercase tracking-widest text-black hover:opacity-90 transition">
                  {loading ? "Analyzing..." : "Upload CCTV Frame"}
                  <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" disabled={loading} />
                </label>
              </div>

              {error && (
                <div className="rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-300">
                  {error}
                </div>
              )}

              {(previewUrl || result) ? (
                <div className="grid gap-6 md:grid-cols-2">
                  {previewUrl && (
                    <div className="space-y-2">
                      <p className="text-xs uppercase tracking-widest text-gray-400">Raw Feed Input</p>
                      <img src={previewUrl} alt="Input" className="w-full rounded-xl border border-white/10 object-contain" />
                    </div>
                  )}
                  {result && (
                    <div className="space-y-2">
                      <p className="text-xs uppercase tracking-widest text-[#e99b63]">
                        Density Map · Count: {result.predicted_count} · {result.latency_ms} ms
                      </p>
                      {result.heatmap_png_base64 && (
                        <img
                          src={`data:image/png;base64,${result.heatmap_png_base64}`}
                          alt="Density Heatmap"
                          className="w-full rounded-xl border border-[#e99b63]/40 object-contain"
                        />
                      )}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed border-white/10 bg-[#050505] p-10 text-center text-xs text-gray-500">
                  No active frame uploaded. Select an image above to stream density estimation from{" "}
                  <span className="text-[#e99b63]">{apiUrl}</span>.
                </div>
              )}
            </section>
          )}

          {tab === "analytics" && (
            <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-4">
              <h2 className="text-xl font-bold uppercase tracking-wide">
                Threat Analytics · <span className="text-[#e99b63]">Verified Benchmarks</span>
              </h2>
              <div className="grid gap-4 md:grid-cols-2 text-xs text-gray-300">
                <div className="rounded-xl border border-white/10 bg-[#050505] p-4 space-y-2">
                  <p className="text-[#e99b63] font-bold uppercase tracking-widest">Stage 2 Exp0 vs Exp1</p>
                  <p>Exp0 FPN unfreeze collapsed spatial variance 15.1× (0.3228 → 0.0213) with 0.0 backward-flow grads.</p>
                  <p>Exp1 froze Stage 1 FPN (0.32277 preserved), restored symmetric grads (0.02152), and achieved 2.83× FG/BG flow separation on HT21-01.</p>
                </div>
                <div className="rounded-xl border border-white/10 bg-[#050505] p-4 space-y-2">
                  <p className="text-[#e99b63] font-bold uppercase tracking-widest">Stage 3 Multi-Horizon GRU</p>
                  <p>Trained on cached 8-channel 16×16 causal physical grids (HT21-02/03 only).</p>
                  <p>Unseen HT21-01/04 (960 windows): GRU 0.44477 norm L1 vs Persistence 0.49000 & Constant-Velocity 0.49387 across 2.0s / 3.5s / 5.0s.</p>
                </div>
              </div>
            </section>
          )}

          {tab === "protocol" && (
            <section className="rounded-2xl border border-red-500/20 bg-[#0a0a0a] p-6 space-y-4">
              <h2 className="text-xl font-bold uppercase tracking-wide text-red-400">
                Response Protocol · Physical Crush & Qualitative Checks
              </h2>
              <div className="space-y-3 text-xs text-gray-300">
                <p>
                  <strong>PySocialForce Bottleneck Validation:</strong> <code>R_crush = rho * relu(-div_v)</code> vs simulator{" "}
                  <code>ObstacleForce</code> achieved <strong>r = 0.5782</strong> (95% CI [0.2110, 0.8875], 16 independent windows). This is a simulation proxy, not calibrated real-world N/m ground truth.
                </p>
                <p>
                  <strong>PETS 2009 Cross-Camera Check:</strong> Qualitative zero-shot stability check on <code>S2/L1/View_001</code> (120 frames) yielded mean count <code>4.0</code> and P90 divergence <code>1.4613</code>. ROC-AUC is not computable without independent binary anomaly labels.
                </p>
              </div>
            </section>
          )}

          {tab === "edge" && (
            <section className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-6 space-y-4">
              <h2 className="text-xl font-bold uppercase tracking-wide">
                AI Edge Node · <span className="text-[#e99b63]">ONNX Runtime & Deployment</span>
              </h2>
              <div className="space-y-2 text-xs text-gray-300">
                <p><strong>ONNX Runtime CUDA FP16 (Single-Frame Stage 1):</strong> 48.62 FPS (20.566 ms mean / 20.713 ms median), density max abs diff 2.5e-05, 0 NaNs.</p>
                <p><strong>PyTorch AMP FP16 (Two-Frame Stage 1+2 Pair):</strong> 53.555 ms mean (18.67 FPS), keeping <code>warp_grid_units</code> & <code>compute_jacobian_det</code> in float32.</p>
                <p><strong>Render Cloud API:</strong> CPUExecutionProvider serving <code>/health</code>, <code>/metrics</code>, and <code>/predict</code> from GitHub Release <code>v1.0.0-weights</code>.</p>
              </div>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}

function KpiCard({
  label,
  value,
  sub,
  highlight,
}: {
  label: string;
  value: string;
  sub: string;
  highlight?: boolean;
}) {
  return (
    <div className="rounded-2xl border border-white/10 bg-[#0a0a0a] p-4">
      <p className="text-[11px] uppercase tracking-widest text-gray-500">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${highlight ? "text-[#e99b63]" : "text-white"}`}>{value}</p>
      <p className="mt-1 text-xs text-gray-400">{sub}</p>
    </div>
  );
}
