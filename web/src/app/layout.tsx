import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Guardian Vision | Crowd Safety Operations",
  description: "Operator crowd-density monitoring, heatmap analysis, and safety status console.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#050505] text-white antialiased">{children}</body>
    </html>
  );
}
