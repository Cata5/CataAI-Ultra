"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Boxes,
  Network,
  Database,
  Play,
  FlaskConical,
  History,
  Bookmark,
  BarChart2,
  Cpu,
  Settings,
  Terminal,
  GraduationCap,
  NotebookPen,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";
import { cn } from "@/lib/utils";

interface NavItem {
  name: string;
  href: string;
  icon: React.ComponentType<{ className?: string }>;
}

interface NavGroup {
  label: string;
  items: NavItem[];
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: "Build",
    items: [
      { name: "Overview", href: "/", icon: LayoutDashboard },
      { name: "Network Studio", href: "/studio", icon: Network },
      { name: "Datasets", href: "/datasets", icon: Database },
      { name: "Training", href: "/training", icon: Play },
    ],
  },
  {
    label: "Inspect",
    items: [
      { name: "Models", href: "/models", icon: Boxes },
      { name: "Experiments", href: "/runs", icon: History },
      { name: "Checkpoints", href: "/checkpoints", icon: Bookmark },
      { name: "Evaluation", href: "/evaluation", icon: FlaskConical },
      { name: "Analytics", href: "/analytics", icon: BarChart2 },
    ],
  },
  {
    label: "Learn",
    items: [
      { name: "Academy", href: "/academy", icon: GraduationCap },
      { name: "Playbook", href: "/playbook", icon: NotebookPen },
    ],
  },
];

const UTILITY_ITEMS: NavItem[] = [
  { name: "Hardware", href: "/hardware", icon: Cpu },
  { name: "Logs", href: "/logs", icon: Terminal },
  { name: "Settings", href: "/settings", icon: Settings },
];

export const Sidebar: React.FC = () => {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    if (window.matchMedia("(max-width: 767px)").matches) setCollapsed(true);
  }, []);

  return (
    <aside
      className={cn(
        "h-screen flex flex-col bg-[var(--bg-sidebar)] border-r border-[var(--border-default)] transition-all duration-200 z-30 select-none shrink-0",
        collapsed ? "w-16" : "w-60"
      )}
    >
      {/* Brand Header */}
      <div
        className={cn(
          "h-14 flex items-center border-b border-[var(--border-subtle)] px-4",
          collapsed ? "justify-center px-0" : "justify-between"
        )}
      >
        <Link href="/" className="flex items-center overflow-hidden group min-w-0">
          {collapsed ? (
            <img
              src="/branding/neuralfoundry-128.png"
              alt="NeuralFoundry"
              className="w-8 h-8 object-contain shrink-0"
            />
          ) : (
            <img
              src="/branding/neuralfoundry-wordmark.png"
              alt="NeuralFoundry"
              className="h-10 w-auto max-w-[196px] object-contain shrink-0"
            />
          )}
        </Link>

        {!collapsed && (
          <button
            onClick={() => setCollapsed(true)}
            className="p-1.5 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
            title="Collapse sidebar"
            aria-label="Collapse sidebar"
          >
            <PanelLeftClose className="w-4 h-4" />
          </button>
        )}
      </div>

      {/* Main Nav */}
      <nav className="flex-1 py-4 px-3 space-y-5 overflow-y-auto">
        {NAV_GROUPS.map((group) => (
          <div key={group.label} className="space-y-1">
            {!collapsed && (
              <div className="px-3 pb-1 text-[11px] font-medium text-[var(--text-muted)] tracking-wide">
                {group.label}
              </div>
            )}
            {group.items.map((item) => {
              const Icon = item.icon;
              const isActive =
                item.href === "/" ? pathname === "/" : pathname === item.href;

              return (
                <Link
                  key={item.name}
                  href={item.href}
                  className={cn(
                    "flex items-center gap-3 px-3 py-2 rounded-[10px] text-[13.5px] transition-colors group relative",
                    isActive
                      ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] font-medium"
                      : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]/60",
                    collapsed && "justify-center px-0"
                  )}
                  title={collapsed ? item.name : undefined}
                >
                  {isActive && !collapsed && (
                    <span className="absolute left-0 top-2 bottom-2 w-[3px] rounded-r-full bg-[var(--accent)]" />
                  )}
                  <Icon
                    className={cn(
                      "w-[17px] h-[17px] shrink-0 transition-colors",
                      isActive
                        ? "text-[var(--accent)]"
                        : "text-[var(--text-muted)] group-hover:text-[var(--text-primary)]"
                    )}
                  />
                  {!collapsed && <span className="truncate">{item.name}</span>}
                </Link>
              );
            })}
          </div>
        ))}
      </nav>

      {/* Utility Footer: Hardware, Logs, Settings */}
      <div className="p-3 border-t border-[var(--border-subtle)] bg-[var(--bg-sidebar)]">
        {collapsed ? (
          <div className="flex flex-col items-center gap-2">
            <button
              onClick={() => setCollapsed(false)}
              className="p-2 rounded-lg text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] transition-colors"
              title="Expand sidebar"
              aria-label="Expand sidebar"
            >
              <PanelLeftOpen className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-3 gap-1">
            {UTILITY_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.name}
                  href={item.href}
                  className={cn(
                    "flex flex-col items-center justify-center gap-1 py-2 px-1 rounded-[10px] text-[11.5px] transition-colors",
                    isActive
                      ? "bg-[var(--bg-elevated)] text-[var(--text-primary)] font-medium"
                      : "text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)]/60"
                  )}
                  title={item.name}
                >
                  <Icon
                    className={cn(
                      "w-4 h-4",
                      isActive ? "text-[var(--accent)]" : "text-current"
                    )}
                  />
                  <span className="truncate">{item.name}</span>
                </Link>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
};
