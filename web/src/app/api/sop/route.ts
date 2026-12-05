import crypto from "node:crypto";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { cookies } from "next/headers";
import { NextResponse } from "next/server";
import { SESSION_COOKIE_NAME, verifySessionToken } from "@/lib/auth";
import {
  DEFAULT_SOP_ITEMS,
  SopAuditEvent,
  SopChecklistItem,
  SopStatePayload,
  validateSopToggleInput,
} from "@/lib/sop";

const SOP_STORE_PATH = path.join(os.tmpdir(), "guardian_vision_sop.json");
const MAX_AUDIT_EVENTS = 200;

let memoryFallbackState: SopStatePayload = {
  items: DEFAULT_SOP_ITEMS.map((item) => ({ ...item })),
  auditLog: [],
};

async function readSopStore(): Promise<{
  state: SopStatePayload;
  storageMode: "ephemeral_tmp" | "memory_fallback";
}> {
  try {
    const raw = await fs.readFile(SOP_STORE_PATH, "utf8");
    const parsed = JSON.parse(raw) as Partial<SopStatePayload>;
    if (Array.isArray(parsed.items)) {
      return {
        state: {
          items: parsed.items as SopChecklistItem[],
          auditLog: Array.isArray(parsed.auditLog) ? (parsed.auditLog as SopAuditEvent[]) : [],
        },
        storageMode: "ephemeral_tmp",
      };
    }
    return { state: memoryFallbackState, storageMode: "ephemeral_tmp" };
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === "ENOENT") {
      return { state: memoryFallbackState, storageMode: "ephemeral_tmp" };
    }
    return { state: memoryFallbackState, storageMode: "memory_fallback" };
  }
}

async function writeSopStore(
  state: SopStatePayload,
): Promise<"ephemeral_tmp" | "memory_fallback"> {
  const trimmed: SopStatePayload = {
    items: state.items,
    auditLog: state.auditLog.slice(0, MAX_AUDIT_EVENTS),
  };
  memoryFallbackState = trimmed;
  try {
    await fs.writeFile(SOP_STORE_PATH, JSON.stringify(trimmed), "utf8");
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
  const { state, storageMode } = await readSopStore();
  return NextResponse.json({
    items: state.items,
    auditLog: state.auditLog,
    storageMode,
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
  const validated = validateSopToggleInput(body);
  if (!validated.ok) {
    return NextResponse.json({ error: validated.error }, { status: 400 });
  }

  const { state } = await readSopStore();
  const target = state.items.find((item) => item.id === validated.itemId);
  if (!target) {
    return NextResponse.json({ error: "Protocol action item not found." }, { status: 404 });
  }

  const nowIso = new Date().toISOString();
  const nextItems = state.items.map((item) =>
    item.id === validated.itemId
      ? {
          ...item,
          checked: validated.checked,
          updatedAt: nowIso,
          operatorName: operator.name,
          operatorEmail: operator.email,
          note: validated.note,
        }
      : item,
  );
  const event: SopAuditEvent = {
    id: crypto.randomUUID(),
    itemId: target.id,
    tier: target.tier,
    action: validated.checked ? "checked" : "unchecked",
    timestamp: nowIso,
    operatorName: operator.name,
    operatorEmail: operator.email,
    note: validated.note,
  };
  const nextState: SopStatePayload = {
    items: nextItems,
    auditLog: [event, ...state.auditLog].slice(0, MAX_AUDIT_EVENTS),
  };
  const storageMode = await writeSopStore(nextState);
  return NextResponse.json({
    items: nextState.items,
    auditLog: nextState.auditLog,
    storageMode,
  });
}
