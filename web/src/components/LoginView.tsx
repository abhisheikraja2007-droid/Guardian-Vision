"use client";

import dynamic from "next/dynamic";
import { Component, FormEvent, ReactNode, useEffect, useState } from "react";
import type { AuthenticatedOperator } from "@/lib/auth";

const SPLINE_SCENE_URL = "https://prod.spline.design/vQhTGITgeIC8RZBy/scene.splinecode";

const SplineScene = dynamic(() => import("@splinetool/react-spline"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full min-h-[500px] w-full items-center justify-center text-xs uppercase tracking-[0.2em] text-neutral-400">
      Loading 3D environment...
    </div>
  ),
});

class SplineErrorBoundary extends Component<
  { children: ReactNode; fallback: ReactNode },
  { hasError: boolean }
> {
  constructor(props: { children: ReactNode; fallback: ReactNode }) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): { hasError: boolean } {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError) {
      return this.props.fallback;
    }
    return this.props.children;
  }
}

function hasWebGLSupport(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      window.WebGLRenderingContext &&
        (canvas.getContext("webgl") || canvas.getContext("experimental-webgl")),
    );
  } catch {
    return false;
  }
}

interface LoginViewProps {
  onSuccess: (user: AuthenticatedOperator) => void;
}

export default function LoginView({ onSuccess }: LoginViewProps) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPass, setShowPass] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [displayText, setDisplayText] = useState("");
  const [webglReady, setWebglReady] = useState<boolean | null>(null);
  const [splineFailed, setSplineFailed] = useState(false);

  const fullTitle = "SIGN IN TO GUARDIAN VISION";

  useEffect(() => {
    setWebglReady(hasWebGLSupport());
  }, []);

  useEffect(() => {
    let i = 0;
    setDisplayText("");
    const timer = setInterval(() => {
      setDisplayText(fullTitle.slice(0, i + 1));
      i += 1;
      if (i >= fullTitle.length) clearInterval(timer);
    }, 35);
    return () => clearInterval(timer);
  }, []);

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();
    setError("");
    if (!email.trim() || !password) {
      setError("Personnel ID and Access Key are required.");
      return;
    }
    setLoading(true);
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email: email.trim(), password }),
      });
      const data = (await res.json()) as { user?: AuthenticatedOperator; error?: string };
      if (!res.ok || !data.user) {
        throw new Error(data.error || "Authentication failed.");
      }
      onSuccess(data.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  }

  const fallbackVisual = (
    <div className="flex h-full min-h-[500px] w-full flex-col items-center justify-center rounded-3xl border border-[var(--gv-border)] bg-[var(--gv-surface)] p-8 text-center">
      <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl border border-[var(--gv-amber)]/30 bg-[var(--gv-amber-glow)] text-lg font-black text-[var(--gv-amber)]">
        GV
      </div>
      <p className="text-xs font-semibold uppercase tracking-[0.22em] text-[var(--gv-amber)]">
        Guardian Vision Interactive Unit
      </p>
      <p className="mt-2 max-w-xs text-xs text-neutral-400">
        3D viewport unavailable in this browser session. Operator authentication remains active.
      </p>
    </div>
  );

  return (
    <main className="relative min-h-[calc(100vh-4.5rem)] overflow-x-hidden bg-[var(--gv-background)] px-6 py-10 lg:px-16">
      <div className="pointer-events-none absolute top-1/4 -left-20 h-[28rem] w-[28rem] rounded-full bg-[var(--gv-amber)]/5 blur-[140px]" />
      <div className="pointer-events-none absolute bottom-1/4 right-1/4 h-[32rem] w-[32rem] rounded-full bg-[var(--gv-amber)]/5 blur-[140px]" />

      <div className="relative z-10 mx-auto grid min-h-[calc(100vh-8rem)] max-w-7xl grid-cols-1 items-center gap-10 lg:grid-cols-2">
        <section className="w-full max-w-xl">
          <div className="mb-8 inline-flex items-center gap-2 rounded-full border border-[var(--gv-border)] bg-[var(--gv-surface)] px-5 py-2 text-[10px] font-bold uppercase tracking-[0.28em] text-[var(--gv-amber)] backdrop-blur-xl">
            <span className="h-2 w-2 rounded-full bg-[var(--gv-amber)] animate-pulse" />
            Guardian Vision Safety Ops
          </div>

          <h1 className="mb-8 text-4xl font-bold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-6xl">
            {displayText.split(" ").map((word, idx) => {
              const isHighlight = word === "GUARDIAN" || word === "VISION";
              return (
                <span key={idx} className={isHighlight ? "text-[var(--gv-amber)]" : ""}>
                  {word}{" "}
                </span>
              );
            })}
            <span className="ml-1 inline-block h-10 w-1.5 align-middle bg-[var(--gv-amber)] animate-pulse" />
          </h1>

          <div className="w-full max-w-lg rounded-[2rem] border border-[var(--gv-border)] border-t-[var(--gv-amber)]/30 bg-[var(--gv-surface)] p-8 shadow-[0_20px_80px_rgba(0,0,0,0.6)] backdrop-blur-2xl sm:p-10">
            <form className="flex flex-col gap-5" onSubmit={handleSubmit}>
              <div className="flex flex-col gap-2">
                <label
                  htmlFor="personnel-id"
                  className="ml-1 text-[10px] font-bold uppercase tracking-[0.2em] text-neutral-400"
                >
                  Personnel ID
                </label>
                <input
                  id="personnel-id"
                  name="email"
                  type="email"
                  autoComplete="username"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="operator@guardian.vision"
                  className="rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-5 py-3.5 text-sm text-white outline-none transition-all focus:border-[var(--gv-amber)]"
                />
              </div>

              <div className="flex flex-col gap-2">
                <label
                  htmlFor="access-key"
                  className="ml-1 text-[10px] font-bold uppercase tracking-[0.2em] text-neutral-400"
                >
                  Access Key
                </label>
                <div className="relative">
                  <input
                    id="access-key"
                    name="password"
                    type={showPass ? "text" : "password"}
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="••••••••"
                    className="w-full rounded-2xl border border-[var(--gv-border)] bg-[var(--gv-background-secondary)] px-5 py-3.5 pr-16 text-sm text-white outline-none transition-all focus:border-[var(--gv-amber)]"
                  />
                  <button
                    type="button"
                    onClick={() => setShowPass((p) => !p)}
                    aria-label={showPass ? "Hide access key" : "Show access key"}
                    className="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-medium text-neutral-400 hover:text-[var(--gv-amber)]"
                  >
                    {showPass ? "Hide" : "Show"}
                  </button>
                </div>
              </div>

              <button
                type="submit"
                disabled={loading}
                className="mt-2 cursor-pointer rounded-2xl bg-[var(--gv-amber)] px-8 py-4 text-[11px] font-bold uppercase tracking-[0.25em] text-[#1a120b] shadow-[0_10px_30px_rgba(217,155,102,0.2)] transition-all hover:bg-[var(--gv-amber-bright)] disabled:opacity-60"
              >
                {loading ? "Verifying..." : "Authorize Access"}
              </button>

              {error && (
                <p role="alert" className="text-center text-xs font-medium text-[var(--gv-critical)]">
                  {error}
                </p>
              )}
            </form>
          </div>
        </section>

        <section
          aria-label="Guardian Vision 3D Robot"
          className="relative flex h-[540px] w-full items-center justify-center overflow-hidden rounded-3xl lg:h-[640px]"
        >
          {webglReady === false || splineFailed ? (
            fallbackVisual
          ) : webglReady === true ? (
            <SplineErrorBoundary fallback={fallbackVisual}>
              <div className="h-[620px] w-full origin-top translate-y-12 scale-[1.55] lg:translate-y-16 lg:scale-[1.65] [&_a]:hidden">
                <SplineScene
                  scene={SPLINE_SCENE_URL}
                  onError={() => setSplineFailed(true)}
                  className="h-full w-full"
                />
              </div>
            </SplineErrorBoundary>
          ) : (
            <div className="flex h-full min-h-[500px] w-full items-center justify-center text-xs uppercase tracking-[0.2em] text-neutral-400">
              Initializing 3D viewport...
            </div>
          )}
        </section>
      </div>
    </main>
  );
}
