import type { Metadata } from "next";
import "./globals.css";
import { QueryProvider } from "@/components/providers/QueryProvider";
import { AppShell } from "@/components/layout/AppShell";
import { RuntimeSetupGate } from "@/components/onboarding/RuntimeSetupGate";
import { AppErrorBoundary } from "@/components/system/AppErrorBoundary";
import { BootSplash } from "@/components/system/BootSplash";

export const metadata: Metadata = {
  title: "LLM Maker — Neural Research Workstation",
  description:
    "Advanced Local Neural Network & LLM Training Platform, Architecture Studio & Telemetry Console",
  icons: {
    icon: "/logo.png",
    shortcut: "/logo.png",
    apple: "/logo.png",
  },
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="h-full bg-[var(--bg-base)] text-[var(--text-primary)] overflow-hidden">
        {/* Painted by the exported HTML before React runs, so the window never
            shows a white/black rectangle during startup. */}
        <div id="boot-splash" aria-hidden="true">
          <img src="/logo.png" alt="" width={56} height={56} />
          <div className="boot-splash-title">LLM MAKER</div>
          <div className="boot-splash-sub">Starting the workstation…</div>
          <div className="boot-splash-bar"><span /></div>
        </div>
        <BootSplash />
        <AppErrorBoundary>
          <QueryProvider>
            <RuntimeSetupGate>
              <AppShell>{children}</AppShell>
            </RuntimeSetupGate>
          </QueryProvider>
        </AppErrorBoundary>
      </body>
    </html>
  );
}
