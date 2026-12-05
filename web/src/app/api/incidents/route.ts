import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { cookies } from "next/headers";
import { NextResponse } from "next/server";
import { SESSION_COOKIE_NAME, verifySessionToken } from "@/lib/auth";
import { IncidentRecord, validateIncidentPayload } from "@/lib/incidents";

const INCIDENT_STORE_PATH = path.join(os.tmpdir(), "guardian_vision_incidents.json");
const MAX_INCIDENTS = 200;

let memoryFallbackStore: IncidentRecord[] = [];

async function readIncidentStore(): Promise<{
  incidents: IncidentRecord[];
  storageMode: "ephemeral_tmp" | "memory_fallback";
}> {
  try {
    const raw = await fs.readFile(INCIDENT_STORE_PATH, "utf8");
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return { incidents: parsed as IncidentRecord[], storageMode: "ephemeral_tmp" };
    }
    return { incidents: [], storageMode: "ephemeral_tmp" };
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === "ENOENT") {
      return { incidents: [], storageMode: "ephemeral_tmp" };
    }
    return { incidents: memoryFallbackStore, storageMode: "memory_fallback" };
  }
}

async function writeIncidentStore(
  incidents: IncidentRecord[],
): Promise<"ephemeral_tmp" | "memory_fallback"> {
  const trimmed = incidents.slice(0, MAX_INCIDENTS);
  memoryFallbackStore = trimmed;
  try {
    await fs.writeFile(INCIDENT_STORE_PATH, JSON.stringify(trimmed), "utf8");
    return "ephemeral_tmp";
  } catch {
    return "memory_fallback";
  }
}

export async function GET() {
  const cookieStore = await cookies();
  const operator = verifySessionToken(cookieStore.get(SESSION_COOKIE_NAME)?.value);
  if (!operator) {
    return NextResponse.json({ error: "Authentication required" }, { status: 401 });
  }
  const { incidents, storageMode } = await readIncidentStore();
  return NextResponse.json({
    incidents,
    storageMode,
    storageNotice:
      "Incidents are stored in per-instance temporary storage and may reset across serverless cold starts.",
  });
}

export async function POST(request: Request) {
  const cookieStore = await cookies();
  const operator = verifySessionToken(cookieStore.get(SESSION_COOKIE_NAME)?.value);
  if (!operator) {
    return NextResponse.json({ error: "Authentication required" }, { status: 401 });
  }
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json({ error: "Malformed JSON body" }, { status: 400 });
  }
  const validated = validateIncidentPayload(body);
  if (!validated.ok) {
    return NextResponse.json({ error: validated.error }, { status: 400 });
  }
  const record: IncidentRecord = {
    id: crypto.randomUUID(),
    createdAt: new Date().toISOString(),
    mode: validated.data.mode,
    count: validated.data.count,
    threshold: validated.data.threshold,
    level: validated.data.level,
    notes: validated.data.notes,
    roi: validated.data.roi,
    operatorName: operator.name,
    operatorEmail: operator.email,
  };
  const { incidents } = await readIncidentStore();
  const updated = [record, ...incidents].slice(0, MAX_INCIDENTS);
  const storageMode = await writeIncidentStore(updated);
  return NextResponse.json(
    {
      incident: record,
      storageMode,
      storageNotice:
        "Incidents are stored in per-instance temporary storage and may reset across serverless cold starts.",
    },
    { status: 201 },
  );
}
