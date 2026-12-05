import assert from "node:assert/strict";
import { buildCsvFilename, escapeCsvCell, formatIncidentsCsv } from "../src/lib/csvExport.ts";
import {
  appendSessionRecord,
  computeSessionSummary,
  MAX_SESSION_HISTORY,
  type SessionFrameRecord,
} from "../src/lib/sessionAnalytics.ts";
import { DEFAULT_SOP_ITEMS, validateSopToggleInput } from "../src/lib/sop.ts";

assert.equal(escapeCsvCell("plain"), "plain");
assert.equal(escapeCsvCell('quote "here", comma\nline'), '"quote ""here"", comma\nline"');
assert.equal(escapeCsvCell(null), "");

const csv = formatIncidentsCsv([
  {
    id: "inc-1",
    createdAt: "2026-12-05T08:00:00.000Z",
    mode: "single_frame",
    count: 145,
    threshold: 120,
    level: "Critical",
    notes: 'Gate 3, "North" sector\nEscalated',
    roi: { xMin: 0.1, yMin: 0.2, xMax: 0.5, yMax: 0.6 },
    operatorName: "Lead Operator",
    operatorEmail: "op@guardian.vision",
  },
]);
assert.ok(csv.startsWith("Incident ID,Timestamp (UTC),Risk Level,"));
assert.ok(csv.includes('"Gate 3, ""North"" sector\nEscalated"'));
assert.ok(buildCsvFilename(new Date("2026-12-05T00:00:00Z")) === "guardian-vision-incidents-2026-12-05.csv");

const emptySummary = computeSessionSummary([]);
assert.deepEqual(emptySummary, {
  totalFrames: 0,
  latestCount: null,
  peakCount: null,
  averageCount: null,
  latestLatencyMs: null,
});

let records: SessionFrameRecord[] = [];
for (let i = 1; i <= 30; i += 1) {
  records = appendSessionRecord(records, {
    id: `f-${i}`,
    timestamp: `2026-12-05T08:00:${String(i).padStart(2, "0")}Z`,
    count: i * 10,
    peakDensity: 0.2,
    riskLevel: null,
    latencyMs: 50 + i,
    mode: "video_upload",
    thumbnailUrl: null,
    heatmapBase64: null,
  });
}
assert.equal(records.length, MAX_SESSION_HISTORY);
const summary = computeSessionSummary(records);
assert.equal(summary.totalFrames, 24);
assert.equal(summary.latestCount, 300);
assert.equal(summary.peakCount, 300);
assert.equal(summary.latestLatencyMs, 80);

assert.ok(DEFAULT_SOP_ITEMS.some((i) => i.tier === "Elevated"));
assert.ok(DEFAULT_SOP_ITEMS.some((i) => i.tier === "Critical"));
assert.equal(validateSopToggleInput({ itemId: "elev-notify-lead", checked: true, note: "Sent radio" }).ok, true);
assert.equal(validateSopToggleInput({ itemId: "", checked: true }).ok, false);

console.log("CONSOLIDATION_TESTS_PASSED");
