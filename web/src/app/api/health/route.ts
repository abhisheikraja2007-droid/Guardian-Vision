import { NextRequest, NextResponse } from "next/server";
import { SESSION_COOKIE_NAME, verifySessionToken } from "@/lib/auth";

function getInferenceBaseUrl(): string | null {
  const url = (process.env.INFERENCE_API_URL || process.env.NEXT_PUBLIC_API_URL || "").trim();
  return url ? url.replace(/\/$/, "") : null;
}

export async function GET(req: NextRequest) {
  const user = verifySessionToken(req.cookies.get(SESSION_COOKIE_NAME)?.value);
  if (!user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const base = getInferenceBaseUrl();
  if (!base) {
    return NextResponse.json({ status: "unavailable", model_loaded: false }, { status: 503 });
  }

  try {
    const upstream = await fetch(`${base}/health`, { cache: "no-store" });
    const data = await upstream.json();
    return NextResponse.json(data, { status: upstream.status });
  } catch {
    return NextResponse.json({ status: "unavailable", model_loaded: false }, { status: 503 });
  }
}
