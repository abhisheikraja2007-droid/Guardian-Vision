import { NextRequest, NextResponse } from "next/server";
import { SESSION_COOKIE_NAME, verifySessionToken } from "@/lib/auth";

function getInferenceBaseUrl(): string | null {
  const url = (process.env.INFERENCE_API_URL || process.env.NEXT_PUBLIC_API_URL || "").trim();
  return url ? url.replace(/\/$/, "") : null;
}

export async function POST(req: NextRequest) {
  const user = verifySessionToken(req.cookies.get(SESSION_COOKIE_NAME)?.value);
  if (!user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const base = getInferenceBaseUrl();
  if (!base) {
    return NextResponse.json({ error: "Inference service is not configured." }, { status: 503 });
  }

  try {
    const incoming = await req.formData();
    const file = incoming.get("image");
    if (!file) {
      return NextResponse.json({ error: "Camera frame is required." }, { status: 400 });
    }
    const outbound = new FormData();
    outbound.append("image", file);

    const upstream = await fetch(`${base}/predict`, {
      method: "POST",
      body: outbound,
    });
    const text = await upstream.text();
    return new NextResponse(text, {
      status: upstream.status,
      headers: { "Content-Type": upstream.headers.get("Content-Type") || "application/json" },
    });
  } catch {
    return NextResponse.json({ error: "Inference request failed." }, { status: 502 });
  }
}
