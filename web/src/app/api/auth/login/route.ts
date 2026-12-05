import { NextRequest, NextResponse } from "next/server";
import {
  getConfiguredOperators,
  SESSION_COOKIE_NAME,
  signSessionToken,
  verifyCredentials,
} from "@/lib/auth";

export async function POST(req: NextRequest) {
  const operators = getConfiguredOperators();
  if (!operators) {
    return NextResponse.json(
      { error: "Authentication service is not configured on this server." },
      { status: 503 },
    );
  }

  let body: { email?: string; password?: string };
  try {
    body = (await req.json()) as { email?: string; password?: string };
  } catch {
    return NextResponse.json({ error: "Invalid request payload." }, { status: 400 });
  }

  const email = body.email?.trim() ?? "";
  const password = body.password ?? "";
  if (!email || !password) {
    return NextResponse.json({ error: "Personnel ID and Access Key are required." }, { status: 400 });
  }

  const user = verifyCredentials(email, password);
  if (!user) {
    return NextResponse.json({ error: "Invalid credentials." }, { status: 401 });
  }

  const token = signSessionToken(user);
  if (!token) {
    return NextResponse.json(
      { error: "Session signing secret is not configured." },
      { status: 503 },
    );
  }

  const res = NextResponse.json({ authenticated: true, user });
  res.cookies.set(SESSION_COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    maxAge: 60 * 60 * 8,
  });
  return res;
}
