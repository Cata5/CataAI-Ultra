import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { QueryProvider } from "@/components/providers/QueryProvider";
import { AppShell } from "@/components/layout/AppShell";
import { RuntimeSetupGate } from "@/components/onboarding/RuntimeSetupGate";
import { AppErrorBoundary } from "@/components/system/AppErrorBoundary";
import { BootSplash } from "@/components/system/BootSplash";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-sans",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "NeuralFoundry — Neural Research Workstation",
  applicationName: "NeuralFoundry",
  description:
    "Build. Train. Evolve. A local-first neural network and LLM training workstation with a visual architecture studio and honest telemetry.",
};

export const viewport: Viewport = {
  themeColor: "#111214",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`dark h-full antialiased ${inter.variable} ${jetbrainsMono.variable}`}>
      <body className="h-full bg-[var(--bg-base)] text-[var(--text-primary)] overflow-hidden">
        {/* Painted by the exported HTML before React runs, so the window never
            shows a white/black rectangle during startup. */}
        <div id="boot-splash" aria-hidden="true">
          <img src="/branding/neuralfoundry-128.png" alt="" width={56} height={56} />
          <div className="boot-splash-title">NEURALFOUNDRY</div>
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
