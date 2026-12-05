export type ProtocolTier = "Elevated" | "Critical";

export interface SopChecklistItem {
  id: string;
  tier: ProtocolTier;
  label: string;
  checked: boolean;
  updatedAt: string | null;
  operatorName: string | null;
  operatorEmail: string | null;
  note: string;
}

export interface SopAuditEvent {
  id: string;
  itemId: string;
  tier: ProtocolTier;
  action: "checked" | "unchecked";
  timestamp: string;
  operatorName: string;
  operatorEmail: string;
  note: string;
}

export interface SopStatePayload {
  items: SopChecklistItem[];
  auditLog: SopAuditEvent[];
}

export const DEFAULT_SOP_ITEMS: SopChecklistItem[] = [
  {
    id: "elev-notify-lead",
    tier: "Elevated",
    label: "Notify Security Lead of rising crowd density",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
  {
    id: "elev-assess-flow",
    tier: "Elevated",
    label: "Assess entry-flow conditions on monitored feed",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
  {
    id: "elev-gate-control",
    tier: "Elevated",
    label: "Coordinate with Gate Control on human-led pacing",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
  {
    id: "crit-marshals",
    tier: "Critical",
    label: "Request additional crowd marshals to sector",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
  {
    id: "crit-medical",
    tier: "Critical",
    label: "Coordinate medical readiness and standby team",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
  {
    id: "crit-exit-capacity",
    tier: "Critical",
    label: "Review available exit capacity with venue supervisor",
    checked: false,
    updatedAt: null,
    operatorName: null,
    operatorEmail: null,
    note: "",
  },
];

export function validateSopToggleInput(
  body: unknown,
): { ok: true; itemId: string; checked: boolean; note: string } | { ok: false; error: string } {
  if (!body || typeof body !== "object") {
    return { ok: false, error: "Invalid request payload." };
  }
  const raw = body as Record<string, unknown>;
  if (typeof raw.itemId !== "string" || !raw.itemId.trim()) {
    return { ok: false, error: "Checklist itemId is required." };
  }
  if (typeof raw.checked !== "boolean") {
    return { ok: false, error: "Checked state must be boolean." };
  }
  const note = typeof raw.note === "string" ? raw.note.trim().slice(0, 500) : "";
  return { ok: true, itemId: raw.itemId.trim(), checked: raw.checked, note };
}
