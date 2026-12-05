"use client";

import { FormEvent, useEffect, useState } from "react";
import type { AuthenticatedOperator } from "@/lib/auth";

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

  const fullTitle = "SIGN IN TO GUARDIAN VISION";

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

  return (
    <main className="relative flex min-h-[calc(100vh-4.5rem)] flex-col items-start justify-center overflow-hidden bg-[var(--gv-background)] px-6 py-12 lg:px-20">
      <div className="pointer-events-none absolute top-1/4 -left-20 h-[28rem] w-[28rem] rounded-full bg-[var(--gv-amber)]/5 blur-[140px]" />
      <div className="pointer-events-none absolute bottom-1/4 right-1/4 h-[32rem] w-[32rem] rounded-full bg-[var(--gv-amber)]/5 blur-[140px]" />

      <div className="relative z-10 w-full max-w-2xl">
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
                className="ml-1 text-[10px] font-bold uppercase tracking-[0.2em] text-gray-400"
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
                className="ml-1 text-[10px] font-bold uppercase tracking-[0.2em] text-gray-400"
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
                  className="w-full rounded-2xl border border-white/10 bg-white/5 px-5 py-3.5 pr-16 text-sm text-white outline-none transition-all focus:border-[#e99b63]/60"
                />
                <button
                  type="button"
                  onClick={() => setShowPass((p) => !p)}
                  aria-label={showPass ? "Hide access key" : "Show access key"}
                  className="absolute right-4 top-1/2 -translate-y-1/2 text-xs font-medium text-gray-400 hover:text-[#e99b63]"
                >
                  {showPass ? "Hide" : "Show"}
                </button>
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="mt-2 rounded-2xl bg-[#e99b63] px-8 py-4 text-[11px] font-bold uppercase tracking-[0.25em] text-black shadow-[0_10px_30px_rgba(233,155,99,0.2)] transition-all hover:bg-[#f5c89a] disabled:opacity-60 cursor-pointer"
            >
              {loading ? "Verifying..." : "Authorize Access"}
            </button>

            {error && (
              <p role="alert" className="text-center text-xs font-medium text-red-400">
                {error}
              </p>
            )}
          </form>
        </div>
      </div>
    </main>
  );
}
