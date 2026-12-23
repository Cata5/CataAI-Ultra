"use client";

import React from "react";
import { Sidebar } from "./Sidebar";
import { Topbar } from "./Topbar";
import { I18nProvider } from "@/i18n";
import { DatasetOperationsProvider } from "@/features/datasets/DatasetOperations";
import { AlertsProvider } from "@/components/system/AlertsProvider";
import { AgentProvider } from "@/features/agent/AgentContext";
import { AgentDrawer } from "@/features/agent/AgentDrawer";

interface AppShellProps {
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  return (
    <I18nProvider>
      <DatasetOperationsProvider>
        <AlertsProvider>
          <AgentProvider>
            <div className="flex h-screen w-screen overflow-hidden bg-[var(--bg-base)] text-[var(--text-primary)]">
              <Sidebar />
              <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
                <Topbar />
                <main className="flex-1 overflow-y-auto p-5 md:p-6 lg:p-7 relative bg-[var(--bg-base)]">
                  {children}
                </main>
              </div>
              <AgentDrawer />
            </div>
          </AgentProvider>
        </AlertsProvider>
      </DatasetOperationsProvider>
    </I18nProvider>
  );
};
