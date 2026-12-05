"use client";

import { ChangeEvent, useState } from "react";

interface PredictResult {
  predicted_count: number;
  density_max: number;
  scale_mean: number;
  latency_ms: number;
  providers: string[];
  heatmap_png_base64: string;
}

const DEFAULT_API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export default function HomePage() {
  const [apiUrl, setApiUrl] = useState<string>(DEFAULT_API);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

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

  return (
    <main className="mx-auto max-w-6xl px-6 py-10 space-y-8">
      <header className="flex flex-col gap-3 border-b border-slate-800 pb-6 md:flex-row md:items-end md:justify-between">
        <div>
          <span className="inline-block rounded-full border border-cyan-500/40 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
            RELEASED_WITH_LIMITATIONS · ONNX Runtime + FastAPI
          </span>
          <h1 className="mt-3 text-3xl font-bold tracking-tight text-white">
            CrowdFlux-Net
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            ConvNeXt-Tiny FPN Density · Bidirectional Continuity Flow · 8-Channel Temporal GRU Forecasting
          </p>
        </div>
        <div className="flex flex-col gap-1">
          <label className="text-xs text-slate-400" htmlFor="api-url">
            Render Backend URL
          </label>
          <input
            id="api-url"
            type="url"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            className="w-72 rounded-lg border border-slate-700 bg-[#111827] px-3 py-1.5 text-sm text-cyan-200 focus:border-cyan-400 focus:outline-none"
          />
        </div>
      </header>

      <section className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <MetricCard label="Stage 1 JHU Test" value="MAE 142.14" sub="Median AE 24.00 · 1,600 imgs" accent="cyan" />
        <MetricCard label="Stage 2 Exp1" value="2.83× FG/BG" sub="val_loss 0.0558 · -76% warp err" accent="teal" />
        <MetricCard label="Stage 3 Gate 4" value="0.44477 L1" sub="Beats 0.49000 persistence" accent="cyan" />
        <MetricCard label="ORT CUDA FP16" value="48.62 FPS" sub="20.713 ms median (Stage 1)" accent="yellow" />
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#111827] p-6 space-y-5">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">Live Crowd Density Inference</h2>
            <p className="text-xs text-slate-400">
              Upload a CCTV frame (resized to 576×1024) to run Stage 1 ONNX inference on the Render backend.
            </p>
          </div>
          <label className="cursor-pointer rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-400 transition">
            {loading ? "Running..." : "Upload Frame"}
            <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" disabled={loading} />
          </label>
        </div>

        {error && (
          <div className="rounded-lg border border-yellow-500/40 bg-yellow-500/10 p-3 text-sm text-yellow-200">
            {error}
          </div>
        )}

        {(previewUrl || result) && (
          <div className="grid gap-6 md:grid-cols-2">
            {previewUrl && (
              <div className="space-y-2">
                <p className="text-xs font-medium text-slate-400">Input Frame</p>
                <img src={previewUrl} alt="Input" className="w-full rounded-lg border border-slate-800 object-contain" />
              </div>
            )}
            {result && (
              <div className="space-y-2">
                <p className="text-xs font-medium text-teal-300">
                  Density Overlay · Count: {result.predicted_count} · {result.latency_ms} ms
                </p>
                {result.heatmap_png_base64 && (
                  <img
                    src={`data:image/png;base64,${result.heatmap_png_base64}`}
                    alt="Density Heatmap"
                    className="w-full rounded-lg border border-teal-500/40 object-contain"
                  />
                )}
              </div>
            )}
          </div>
        )}
      </section>

      <section className="rounded-xl border border-slate-800 bg-[#111827] p-6 text-xs text-slate-400 space-y-2">
        <h3 className="text-sm font-semibold text-yellow-400">Scope & Limitations</h3>
        <p>• <strong>PETS 2009:</strong> Qualitative cross-camera stability check only (S2/L1/View_001: count 4.0, P90 div_v 1.4613); ROC-AUC is not computable without binary anomaly labels.</p>
        <p>• <strong>PySocialForce:</strong> ObstacleForce (r = 0.5782, 95% CI [0.211, 0.888]) is a simulation proxy, not calibrated real-world N/m ground truth.</p>
        <p>• <strong>Runtime Scope:</strong> ORT FP16 (48.62 FPS) measures single-frame Stage 1 inference; PyTorch AMP pair inference (Stage 1+2+warp+det_J) runs at 53.555 ms (18.67 FPS).</p>
      </section>
    </main>
  );
}

function MetricCard({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub: string;
  accent: "cyan" | "teal" | "yellow";
}) {
  const color =
    accent === "cyan" ? "text-cyan-400" : accent === "teal" ? "text-teal-400" : "text-yellow-400";
  return (
    <div className="rounded-xl border border-slate-800 bg-[#111827] p-4">
      <p className="text-xs text-slate-400">{label}</p>
      <p className={`mt-1 text-2xl font-bold ${color}`}>{value}</p>
      <p className="mt-1 text-xs text-slate-500">{sub}</p>
    </div>
  );
}
