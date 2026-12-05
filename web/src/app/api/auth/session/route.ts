import { NextRequest, NextResponse } from "next/server";
import { SESSION_COOKIE_NAME, verifySessionTokenWithMeta } from "@/lib/auth";

export async function GET(req: NextRequest) {
  const token = req.cookies.get(SESSION_COOKIE_NAME)?.value;
  const verified = verifySessionTokenWithMeta(token);
  if (!verified) {
    return NextResponse.json({ authenticated: false, user: null, sessionStartedAt: null }, { status: 401 });
  }
  return NextResponse.json({
    authenticated: true,
    user: verified.user,
    sessionStartedAt: verified.issuedAt,
  });
}
