"use client";

import { useEffect, useState } from "react";

export interface LiveClockSnapshot {
  utcTime: string;
  istTime: string;
  utcDate: string;
}

function formatClock(now: Date): LiveClockSnapshot {
  const utcTime = now.toLocaleTimeString("en-GB", {
    timeZone: "UTC",
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const istTime = now.toLocaleTimeString("en-GB", {
    timeZone: "Asia/Kolkata",
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const utcDate = now.toLocaleDateString("en-GB", {
    timeZone: "UTC",
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
  return { utcTime, istTime, utcDate };
}

export function useLiveClock(): LiveClockSnapshot {
  const [snapshot, setSnapshot] = useState<LiveClockSnapshot>(() => formatClock(new Date()));

  useEffect(() => {
    setSnapshot(formatClock(new Date()));
    const timer = window.setInterval(() => {
      setSnapshot(formatClock(new Date()));
    }, 1000);
    return () => window.clearInterval(timer);
  }, []);

  return snapshot;
}
