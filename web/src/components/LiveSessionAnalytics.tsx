"use client";

import { useMemo } from "react";
import { computeSessionSummary, SessionFrameRecord } from "@/lib/sessionAnalytics";

interface LiveSessionAnalyticsProps {
  records: SessionFrameRecord[];
  selectedFrameId: string | null;
  onSelectFrame: (record: SessionFrameRecord) => void;
  onClearSession: () => void;
  loading?: boolean;
  error?: string | null;
}

export function LiveSessionAnalytics({
  records,
  selectedFrameId,
  onSelectFrame,
  onClearSession,
  loading = false,
  error = null,
}: LiveSessionAnalyticsProps) {
  const summary = useMemo(() => computeSessionSummary(records), [records]);

  const validPoints = useMemo(
    () =>
      records
        .map((r, index) => ({ ...r, index }))
        .filter((r): r is SessionFrameRecord & { index: number; count: number } => r.count !== null),
    [records],
  );

  const chartGeometry = useMemo(() => {
    if (validPoints.length === 0) return null;
    const width = 640;
    const height = 160;
    const padX = 28;
    const padY = 18;
    const innerW = width - padX * 2;
    const innerH = height - padY * 2;
    const counts = validPoints.map((p) => p.count);
    const maxVal = Math.max(1, ...counts);
    const minVal = Math.min(0, ...counts);
    const span = Math.max(1, maxVal - minVal);

    const coords = validPoints.map((pt, idx) => {
      const x =
        validPoints.length === 1
          ? padX + innerW / 2
          : padX + (idx / (validPoints.length - 1)) * innerW;
      const y = padY + innerH - ((pt.count - minVal) / span) * innerH;
      return { x, y, pt };
    });

    const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const areaPath =
      coords.length > 1
        ? `M ${coords[0].x.toFixed(1)},${(padY + innerH).toFixed(1)} L ${coords
            .map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`)
            .join(" L ")} L ${coords[coords.length - 1].x.toFixed(1)},${(padY + innerH).toFixed(1)} Z`
        : "";

    return { width, height, padX, padY, innerH, maxVal, minVal, coords, polyline, areaPath };
  }, [validPoints]);

  return (
    <section
      aria-label="Live Session Trend and History"
      className="space-y-5 rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-neutral-100">
            Session Trend &amp; Frame History
          </h2>
          <p className="text-xs text-neutral-400">
            Chronological crowd counts and bounded thumbnails from frames analyzed in this session.
          </p>
        </div>

        {records.length > 0 && (
          <button
            type="button"
            onClick={onClearSession}
            className="rounded-lg border border-[var(--gv-border)] bg-[var(--gv-surface-elevated)] px-3 py-1.5 text-xs font-medium text-neutral-300 transition hover:border-[var(--gv-amber)]/50 hover:text-[var(--gv-amber)]"
          >
            Reset Session
          </button>
        )}
      </div>

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <StatTile label="Session Frames" value={`${summary.totalFrames}`} />
        <StatTile
          label="Latest Frame Count"
          value={summary.latestCount !== null ? `${summary.latestCount}` : "—"}
        />
        <StatTile
          label="Session Peak"
          value={summary.peakCount !== null ? `${summary.peakCount}` : "—"}
        />
        <StatTile
          label="Session Average"
          value={summary.averageCount !== null ? `${summary.averageCount}` : "—"}
        />
        <StatTile
          label="Latest Latency"
          value={summary.latestLatencyMs !== null ? `${summary.latestLatencyMs} ms` : "—"}
        />
      </div>

      <div className="rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] p-4">
        <div className="mb-2 flex items-center justify-between text-xs text-neutral-400">
          <span className="font-medium uppercase tracking-wider text-[var(--gv-amber)]">
            Crowd Count Trend
          </span>
          {loading && <span className="text-neutral-300">Updating with latest frame...</span>}
          {!loading && error && <span className="text-[var(--gv-critical)]">{error}</span>}
        </div>

        {!chartGeometry ? (
          <div className="flex h-32 items-center justify-center text-xs text-neutral-500">
            Session trend will appear after frames are analyzed.
          </div>
        ) : (
          <div className="space-y-1.5">
            <svg
              viewBox={`0 0 ${chartGeometry.width} ${chartGeometry.height}`}
              className="h-40 w-full overflow-visible"
              role="img"
              aria-label="Estimated crowd count over time"
            >
              <line
                x1={chartGeometry.padX}
                y1={chartGeometry.padY}
                x2={chartGeometry.width - chartGeometry.padX}
                y2={chartGeometry.padY}
                stroke="rgba(255,255,255,0.06)"
                strokeDasharray="3 3"
              />
              <line
                x1={chartGeometry.padX}
                y1={chartGeometry.padY + chartGeometry.innerH}
                x2={chartGeometry.width - chartGeometry.padX}
                y2={chartGeometry.padY + chartGeometry.innerH}
                stroke="rgba(255,255,255,0.08)"
              />
              <text
                x={chartGeometry.padX - 6}
                y={chartGeometry.padY + 4}
                textAnchor="end"
                className="fill-neutral-500 text-[10px] font-mono"
              >
                {Math.round(chartGeometry.maxVal)}
              </text>
              <text
                x={chartGeometry.padX - 6}
                y={chartGeometry.padY + chartGeometry.innerH}
                textAnchor="end"
                className="fill-neutral-500 text-[10px] font-mono"
              >
                {Math.round(chartGeometry.minVal)}
              </text>

              {chartGeometry.areaPath && (
                <path d={chartGeometry.areaPath} fill="rgba(217, 155, 102, 0.14)" />
              )}
              {chartGeometry.coords.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#d99b66"
                  strokeWidth="2.2"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  points={chartGeometry.polyline}
                />
              )}

              {chartGeometry.coords.map((c) => {
                const isSelected = c.pt.id === selectedFrameId;
                return (
                  <g key={c.pt.id}>
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={isSelected ? 5 : 3.5}
                      fill={isSelected ? "#e0a46e" : "#d99b66"}
                      stroke="#070707"
                      strokeWidth="1.5"
                      className="cursor-pointer"
                      onClick={() => onSelectFrame(c.pt)}
                    >
                      <title>
                        {`${new Date(c.pt.timestamp).toLocaleTimeString()} · Count: ${c.pt.count}`}
                      </title>
                    </circle>
                  </g>
                );
              })}
            </svg>

            <div className="flex justify-between px-6 font-mono text-[10px] text-neutral-500">
              <span>{new Date(validPoints[0].timestamp).toLocaleTimeString()}</span>
              <span>
                {new Date(validPoints[validPoints.length - 1].timestamp).toLocaleTimeString()}
              </span>
            </div>
          </div>
        )}
      </div>

      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium uppercase tracking-wider text-neutral-400">
            Analyzed Frame History ({records.length}/24)
          </span>
          <span className="text-neutral-500">Select a frame to inspect</span>
        </div>

        {records.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-4 py-6 text-center text-xs text-neutral-500">
            No analyzed frames in this session yet.
          </div>
        ) : (
          <div className="flex gap-2.5 overflow-x-auto pb-1">
            {records
              .slice()
              .reverse()
              .map((rec) => {
                const selected = rec.id === selectedFrameId;
                return (
                  <button
                    key={rec.id}
                    type="button"
                    onClick={() => onSelectFrame(rec)}
                    className={`w-32 shrink-0 overflow-hidden rounded-xl border text-left transition ${
                      selected
                        ? "border-[var(--gv-amber)] bg-[var(--gv-amber-glow)]"
                        : "border-[var(--gv-border)] bg-[var(--gv-background-secondary)] hover:border-[var(--gv-amber)]/50"
                    }`}
                  >
                    <div className="aspect-video w-full bg-black">
                      {rec.thumbnailUrl ? (
                        <img
                          src={rec.thumbnailUrl}
                          alt={`Analyzed frame at ${new Date(rec.timestamp).toLocaleTimeString()}`}
                          className="h-full w-full object-cover"
                        />
                      ) : (
                        <div className="flex h-full items-center justify-center text-[10px] text-neutral-600">
                          No preview
                        </div>
                      )}
                    </div>
                    <div className="space-y-0.5 p-2 text-[11px]">
                      <p className="font-mono font-semibold text-[var(--gv-amber-bright)]">
                        {rec.count !== null ? `${rec.count} ppl` : "—"}
                      </p>
                      <p className="truncate font-mono text-[10px] text-neutral-500">
                        {new Date(rec.timestamp).toLocaleTimeString()}
                      </p>
                    </div>
                  </button>
                );
              })}
          </div>
        )}
      </div>
    </section>
  );
}

function StatTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-3 py-2.5">
      <p className="text-[10px] uppercase tracking-wider text-neutral-500">{label}</p>
      <p className="mt-1 font-mono text-sm font-semibold text-neutral-100">{value}</p>
    </div>
  );
}
