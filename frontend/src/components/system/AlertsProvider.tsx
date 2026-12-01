"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { Alert } from "@/types/api";
import { api } from "@/services/api";
import { AlertTriangle, BellRing, X } from "lucide-react";
import { cn } from "@/lib/utils";

const MUTE_KEY = "llmmaker.alerts.muted";
const MAX_TOASTS = 3;

interface AlertsContextValue {
  muted: boolean;
  setMuted: (muted: boolean) => void;
}

const AlertsContext = createContext<AlertsContextValue>({ muted: false, setMuted: () => {} });

export const useAlertsPreferences = () => useContext(AlertsContext);

function alertTime(alert: Alert): number {
  const raw = alert.created_at ?? alert.timestamp;
  if (!raw) return 0;
  const parsed = typeof raw === "number" ? raw : Date.parse(raw);
  return Number.isFinite(parsed) ? parsed : 0;
}

function playChime() {
  try {
    const AudioCtor = window.AudioContext || (window as any).webkitAudioContext;
    if (!AudioCtor) return;
    const ctx = new AudioCtor();
    const now = ctx.currentTime;
    [660, 880].forEach((frequency, index) => {
      const oscillator = ctx.createOscillator();
      const gain = ctx.createGain();
      oscillator.type = "sine";
      oscillator.frequency.value = frequency;
      const start = now + index * 0.14;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.exponentialRampToValueAtTime(0.08, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.22);
      oscillator.connect(gain);
      gain.connect(ctx.destination);
      oscillator.start(start);
      oscillator.stop(start + 0.24);
    });
    window.setTimeout(() => ctx.close().catch(() => {}), 700);
  } catch {
    // Audio is a nicety; never break alerting because of it.
  }
}

/**
 * Watches the alert table for new warnings/criticals, chimes once, and shows
 * a small in-app toast. There are deliberately no OS notifications.
 */
export const AlertsProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [muted, setMutedState] = useState(false);
  const [toasts, setToasts] = useState<Alert[]>([]);
  const lastSeen = useRef<number>(0);
  const seeded = useRef(false);

  useEffect(() => {
    try {
      setMutedState(localStorage.getItem(MUTE_KEY) === "1");
    } catch {
      // Storage can be unavailable; default to sound on.
    }
    const onMute = (event: Event) => {
      const detail = (event as CustomEvent<boolean>).detail;
      setMutedState(Boolean(detail));
    };
    window.addEventListener("llmmaker:alerts-muted", onMute);
    return () => window.removeEventListener("llmmaker:alerts-muted", onMute);
  }, []);

  const setMuted = useCallback((next: boolean) => {
    setMutedState(next);
    try {
      localStorage.setItem(MUTE_KEY, next ? "1" : "0");
    } catch {
      // Ignore storage failures.
    }
    window.dispatchEvent(new CustomEvent("llmmaker:alerts-muted", { detail: next }));
  }, []);

  const dismiss = useCallback((id: number) => {
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);

  const poll = useCallback(async () => {
    try {
      const alerts = await api.getAlerts(undefined, 60);
      const newest = alerts.reduce((max, alert) => Math.max(max, alertTime(alert)), 0);
      if (!seeded.current) {
        seeded.current = true;
        lastSeen.current = newest;
        return;
      }
      const fresh = alerts
        .filter((alert) => alertTime(alert) > lastSeen.current)
        .filter((alert) => alert.level === "WARNING" || alert.level === "CRITICAL" || alert.level === "ERROR")
        .sort((a, b) => alertTime(a) - alertTime(b));
      lastSeen.current = Math.max(lastSeen.current, newest);
      if (fresh.length === 0) return;
      if (!muted) playChime();
      setToasts((current) => [...current, ...fresh].slice(-MAX_TOASTS));
      for (const alert of fresh) {
        window.setTimeout(() => dismiss(alert.id), 9000);
      }
    } catch {
      // Alert polling is best-effort; the next tick retries.
    }
  }, [dismiss, muted]);

  useEffect(() => {
    poll();
    const timer = window.setInterval(poll, 5000);
    return () => window.clearInterval(timer);
  }, [poll]);

  const value = useMemo(() => ({ muted, setMuted }), [muted, setMuted]);

  return (
    <AlertsContext.Provider value={value}>
      {children}
      <div className="fixed bottom-4 right-4 z-[10000] flex w-[360px] max-w-[calc(100vw-2rem)] flex-col gap-2 font-mono">
        {toasts.map((toast) => {
          const danger = toast.level === "CRITICAL" || toast.level === "ERROR";
          return (
            <div
              key={toast.id}
              role="status"
              className={cn(
                "rounded-lg border bg-[#202020] p-3 shadow-2xl animate-in slide-in-from-bottom-2 fade-in duration-150",
                danger ? "border-rose-500/50" : "border-amber-500/45",
              )}
            >
              <div className="flex items-start gap-2">
                <span className={danger ? "text-rose-400 mt-0.5" : "text-amber-300 mt-0.5"}>
                  {danger ? <AlertTriangle className="w-4 h-4" /> : <BellRing className="w-4 h-4" />}
                </span>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-[#A3A3A3]">
                      {toast.category}
                    </span>
                    <span
                      className={cn(
                        "text-[9px] px-1 rounded border",
                        danger
                          ? "text-rose-300 border-rose-500/40 bg-rose-500/10"
                          : "text-amber-300 border-amber-500/40 bg-amber-500/10",
                      )}
                    >
                      {toast.level}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#F2F2F2] mt-1 break-words">{toast.message}</p>
                </div>
                <button
                  onClick={() => dismiss(toast.id)}
                  aria-label="Dismiss alert"
                  className="text-[#737373] hover:text-[#F2F2F2]"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </AlertsContext.Provider>
  );
};
