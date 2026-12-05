import crypto from "crypto";

export interface AuthenticatedOperator {
  name: string;
  email: string;
  role?: string;
}

export const SESSION_COOKIE_NAME = "gv_session";
const SESSION_TTL_SEC = 60 * 60 * 8; // 8 hours

function getAuthSecret(): string | null {
  const secret = process.env.GUARDIAN_AUTH_SECRET?.trim();
  return secret && secret.length >= 16 ? secret : null;
}

export interface ConfiguredOperator {
  name: string;
  email: string;
  password: string;
  role?: string;
}

export function getConfiguredOperators(): ConfiguredOperator[] | null {
  const rawJson = process.env.GUARDIAN_AUTH_USERS?.trim();
  if (rawJson) {
    try {
      const parsed = JSON.parse(rawJson) as ConfiguredOperator[];
      if (Array.isArray(parsed) && parsed.length > 0) return parsed;
    } catch {
      return null;
    }
  }
  const email = process.env.GUARDIAN_OPERATOR_EMAIL?.trim();
  const password = process.env.GUARDIAN_OPERATOR_PASSWORD?.trim();
  if (email && password) {
    return [
      {
        name: process.env.GUARDIAN_OPERATOR_NAME?.trim() || "Operator",
        email,
        password,
        role: process.env.GUARDIAN_OPERATOR_ROLE?.trim() || undefined,
      },
    ];
  }
  return null;
}

export function verifyCredentials(email: string, password: string): AuthenticatedOperator | null {
  const users = getConfiguredOperators();
  if (!users) return null;
  const normalized = email.trim().toLowerCase();
  for (const u of users) {
    if (u.email.trim().toLowerCase() !== normalized) continue;
    const a = Buffer.from(u.password, "utf8");
    const b = Buffer.from(password, "utf8");
    if (a.length === b.length && crypto.timingSafeEqual(a, b)) {
      return { name: u.name || "Operator", email: u.email, role: u.role };
    }
  }
  return null;
}

export function signSessionToken(user: AuthenticatedOperator, nowSec = Math.floor(Date.now() / 1000)): string | null {
  const secret = getAuthSecret();
  if (!secret) return null;
  const payload = Buffer.from(
    JSON.stringify({ user, iat: nowSec, exp: nowSec + SESSION_TTL_SEC }),
    "utf8",
  ).toString("base64url");
  const sig = crypto.createHmac("sha256", secret).update(payload).digest("base64url");
  return `${payload}.${sig}`;
}

export function verifySessionTokenWithMeta(
  token: string | undefined,
  nowSec = Math.floor(Date.now() / 1000),
): { user: AuthenticatedOperator; issuedAt: string | null } | null {
  if (!token) return null;
  const secret = getAuthSecret();
  if (!secret) return null;
  const parts = token.split(".");
  if (parts.length !== 2) return null;
  const [payload, sig] = parts;
  const expected = crypto.createHmac("sha256", secret).update(payload).digest("base64url");
  const a = Buffer.from(sig, "utf8");
  const b = Buffer.from(expected, "utf8");
  if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return null;
  try {
    const decoded = JSON.parse(Buffer.from(payload, "base64url").toString("utf8")) as {
      user?: AuthenticatedOperator;
      iat?: number;
      exp?: number;
    };
    if (!decoded.user || typeof decoded.exp !== "number" || decoded.exp <= nowSec) {
      return null;
    }
    const issuedAt =
      typeof decoded.iat === "number" ? new Date(decoded.iat * 1000).toISOString() : null;
    return { user: decoded.user, issuedAt };
  } catch {
    return null;
  }
}

export function verifySessionToken(token: string | undefined, nowSec = Math.floor(Date.now() / 1000)): AuthenticatedOperator | null {
  return verifySessionTokenWithMeta(token, nowSec)?.user ?? null;
}
