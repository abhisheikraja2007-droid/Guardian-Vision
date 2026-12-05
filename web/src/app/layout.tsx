import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CrowdFlux-Net | Physics-Grounded Crowd Forecasting",
  description: "Crowd density estimation, bidirectional continuity flow, and multi-horizon physical-state forecasting.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#0B0F17] text-slate-100 antialiased">{children}</body>
    </html>
  );
}
