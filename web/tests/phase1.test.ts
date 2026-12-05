import assert from "node:assert/strict";
import {
  evaluateAlertLevel,
  shouldTriggerAudioChime,
  validateThresholds,
} from "../src/lib/alertLogic.ts";
import { validateIncidentPayload } from "../src/lib/incidents.ts";
import { mapPredictToOperationalMetrics } from "../src/lib/metricsAdapter.ts";
import {
  buildNormalizedROI,
  moveNormalizedROI,
  resizeNormalizedROI,
  roiToPixelRect,
} from "../src/lib/roiLogic.ts";

const metricsNoRisk = mapPredictToOperationalMetrics(
  { predicted_count: 142.5, density_max: 0.421, latency_ms: 88.2 },
  120,
);
assert.equal(metricsNoRisk.crowdCount, 142.5);
assert.equal(metricsNoRisk.peakDensity, 0.421);
assert.equal(metricsNoRisk.safetyStatus, "Assessment unavailable");
assert.equal(metricsNoRisk.engineStatus, "Online");
assert.equal(metricsNoRisk.latencyMs, 88.2);

assert.equal(validateThresholds({ elevatedThreshold: 100, criticalThreshold: 100 }).valid, false);
assert.equal(validateThresholds({ elevatedThreshold: 150, criticalThreshold: 100 }).valid, false);
assert.equal(validateThresholds({ elevatedThreshold: 0, criticalThreshold: 100 }).valid, false);
assert.equal(validateThresholds({ elevatedThreshold: 50, criticalThreshold: 120 }).valid, true);

assert.equal(
  evaluateAlertLevel(80, { elevatedThreshold: null, criticalThreshold: null }).level,
  "Unavailable",
);
assert.equal(
  evaluateAlertLevel(40, { elevatedThreshold: 50, criticalThreshold: 120 }).level,
  "Normal",
);
assert.equal(
  evaluateAlertLevel(75, { elevatedThreshold: 50, criticalThreshold: 120 }).level,
  "Elevated",
);
assert.equal(
  evaluateAlertLevel(120, { elevatedThreshold: 50, criticalThreshold: 120 }).level,
  "Critical",
);

assert.equal(shouldTriggerAudioChime("Normal", "Elevated", false, true), true);
assert.equal(shouldTriggerAudioChime("Elevated", "Elevated", false, true), false);
assert.equal(shouldTriggerAudioChime("Critical", "Elevated", false, true), false);
assert.equal(shouldTriggerAudioChime("Normal", "Critical", true, true), false);
assert.equal(shouldTriggerAudioChime("Normal", "Critical", false, false), false);

const roi = buildNormalizedROI(0.1, 0.2, 0.5, 0.6);
assert.ok(roi);
assert.deepEqual(roi, { xMin: 0.1, yMin: 0.2, xMax: 0.5, yMax: 0.6 });
assert.equal(buildNormalizedROI(0.1, 0.1, 0.105, 0.105), null);

const moved = moveNormalizedROI(roi, 0.9, 0.9);
assert.equal(moved.xMax, 1);
assert.equal(moved.yMax, 1);

const resized = resizeNormalizedROI(roi, "se", 0.8, 0.9);
assert.equal(resized.xMax, 0.8);
assert.equal(resized.yMax, 0.9);

const px = roiToPixelRect(roi, 1000, 500);
assert.deepEqual(px, { x: 100, y: 100, width: 400, height: 200, areaPct: 16 });

assert.equal(
  validateIncidentPayload({
    mode: "video_upload",
    count: 95,
    threshold: 80,
    level: "Elevated",
    notes: "North gate bottleneck",
    roi,
  }).ok,
  true,
);
assert.equal(
  validateIncidentPayload({
    mode: "invalid_mode",
    count: 95,
    threshold: 80,
    level: "Elevated",
    notes: "",
    roi: null,
  }).ok,
  false,
);

console.log("PHASE1_TESTS_PASSED");
