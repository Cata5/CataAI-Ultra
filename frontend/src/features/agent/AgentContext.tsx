"use client";

import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { usePathname, useRouter } from "next/navigation";
import { api } from "@/services/api";
import type { AgentUiAction } from "./agentApi";

type ActionHandler = (action: AgentUiAction) => void;

interface AgentContextValue {
  isOpen: boolean;
  setIsOpen: (open: boolean) => void;
  toggleOpen: () => void;
  pathname: string;
  getPageContext: () => Record<string, unknown>;
  setPageContextSection: (key: string, value: unknown) => void;
  registerActionHandler: (type: AgentUiAction["type"], handler: ActionHandler) => () => void;
  dispatchUiAction: (action: AgentUiAction) => void;
  lastToast: { id: number; message: string; undo?: () => void } | null;
  showToast: (message: string, undo?: () => void) => void;
  clearToast: () => void;
}

const AgentContext = createContext<AgentContextValue | null>(null);

const ACADEMY_LESSON_MAP: Record<string, string> = {
  classic_gpt2: "classic-transformer",
  modern_decoder: "modern-decoder",
  t5_encdec: "encoder-decoder",
};

const TRAINING_STORAGE_KEY = "llm_maker_training_config_v4";

export const AgentProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const pathname = usePathname() || "/";
  const router = useRouter();
  const [isOpen, setIsOpen] = useState(false);
  // Keep screen context in a ref so ReactFlow/form updates never trigger root AppShell re-renders.
  const sectionsRef = useRef<Record<string, unknown>>({});
  const pathnameRef = useRef(pathname);
  pathnameRef.current = pathname;
  const [lastToast, setLastToast] = useState<{ id: number; message: string; undo?: () => void } | null>(null);
  const handlersRef = useRef<Map<string, Set<ActionHandler>>>(new Map());

  const showToast = useCallback((message: string, undo?: () => void) => {
    setLastToast({ id: Date.now(), message, undo });
  }, []);

  const clearToast = useCallback(() => setLastToast(null), []);

  useEffect(() => {
    if (!lastToast) return;
    const timer = window.setTimeout(() => setLastToast(null), 6500);
    return () => window.clearTimeout(timer);
  }, [lastToast]);

  const toggleOpen = useCallback(() => setIsOpen((prev) => !prev), []);

  // Global Ctrl+I / Cmd+I shortcut to toggle the AI Assistant drawer
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && !event.shiftKey && event.key.toLowerCase() === "i") {
        const tag = (event.target as HTMLElement | null)?.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        event.preventDefault();
        setIsOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const setPageContextSection = useCallback((key: string, value: unknown) => {
    if (value === undefined) {
      delete sectionsRef.current[key];
    } else {
      sectionsRef.current[key] = value;
    }
  }, []);

  const getPageContext = useCallback(
    () => ({
      route: pathnameRef.current,
      ...sectionsRef.current,
    }),
    [],
  );

  const registerActionHandler = useCallback((type: AgentUiAction["type"], handler: ActionHandler) => {
    let set = handlersRef.current.get(type);
    if (!set) {
      set = new Set();
      handlersRef.current.set(type, set);
    }
    set.add(handler);
    return () => {
      set?.delete(handler);
    };
  }, []);

  const dispatchUiAction = useCallback(
    (action: AgentUiAction) => {
      if (action.type === "navigate_ui") {
        if (action.academy_lesson) {
          const mapped = ACADEMY_LESSON_MAP[action.academy_lesson] || action.academy_lesson;
          try {
            window.localStorage.setItem("nf_academy_module", mapped);
            window.dispatchEvent(
              new CustomEvent("nf:academy-navigate", {
                detail: { lesson: mapped, stage: action.academy_stage || null },
              }),
            );
          } catch {
            // ignore storage errors
          }
        }
        if (action.route && action.route !== pathname) {
          router.push(action.route);
        }
        showToast(`Navigated to ${action.route}`);
        return;
      }

      if (action.type === "configure_training_draft") {
        const fields = action.fields || {};
        try {
          const prevRaw = window.localStorage.getItem(TRAINING_STORAGE_KEY);
          const prev = prevRaw ? JSON.parse(prevRaw) : {};
          const next = { ...prev };
          if (fields.network_id !== undefined) next.selectedNetwork = String(fields.network_id);
          if (fields.lr !== undefined) next.peakLr = Number(fields.lr);
          if (fields.batch_size !== undefined) next.microBatchSize = Number(fields.batch_size);
          if (fields.grad_accum !== undefined) next.gradAccumSteps = Number(fields.grad_accum);
          if (fields.max_steps !== undefined) next.totalSteps = Number(fields.max_steps);
          if (fields.seq_len !== undefined) next.seqLen = Number(fields.seq_len);
          if (fields.dataset_id !== undefined) next.selectedDataset = String(fields.dataset_id);
          if (fields.task_type !== undefined) next.selectedTask = String(fields.task_type);
          window.localStorage.setItem(TRAINING_STORAGE_KEY, JSON.stringify(next));
          window.dispatchEvent(new CustomEvent("nf:training-draft-update", { detail: next }));
          if (pathnameRef.current !== "/training") {
            router.push("/training");
          }
          showToast("Updated Training form draft (not started)", () => {
            if (prevRaw) window.localStorage.setItem(TRAINING_STORAGE_KEY, prevRaw);
            window.dispatchEvent(new CustomEvent("nf:training-draft-update", { detail: prev }));
          });
        } catch {
          // ignore storage errors
        }
      }

      if (action.type === "execute_confirmed_action") {
        if (action.action === "stop_training") {
          api.stopRun("current").then(() => showToast("Training stop requested")).catch(() => {});
          return;
        }
        if (action.action === "start_training") {
          if (pathname !== "/training") router.push("/training");
          window.setTimeout(() => {
            window.dispatchEvent(new CustomEvent("nf:training-confirmed-start", { detail: action.params || {} }));
          }, pathname === "/training" ? 50 : 450);
          return;
        }
        if (action.action === "save_network") {
          const savedName = String((action.params as any)?.name || (action.params as any)?.network_id || "architecture");
          window.dispatchEvent(new CustomEvent("nf:studio-confirmed-save", { detail: action.params || {} }));
          showToast(`Saved "${savedName}" to your Networks list`);
          return;
        }
        if (action.action === "dataset_updated") {
          const params = (action.params || {}) as Record<string, unknown>;
          const op = String(params.operation || "updated");
          const label = String(params.name || params.dataset_id || "dataset");
          if (params.navigate && pathnameRef.current !== "/datasets") {
            router.push("/datasets");
          }
          window.dispatchEvent(new CustomEvent("nf:datasets-updated", { detail: params }));
          window.setTimeout(() => {
            window.dispatchEvent(new CustomEvent("nf:datasets-updated", { detail: params }));
          }, 350);
          const msg =
            op === "download"
              ? `Downloaded "${label}" into Datasets`
              : op === "clean"
                ? `Cleaned dataset "${label}"`
                : op === "tokenize"
                  ? `Tokenized dataset "${label}"`
                  : `Updated dataset "${label}"`;
          showToast(msg);
          return;
        }
      }

      const listeners = handlersRef.current.get(action.type);
      if (action.type === "edit_studio_draft") {
        if (pathnameRef.current === "/studio" && listeners && listeners.size > 0) {
          listeners.forEach((fn) => fn(action));
        } else {
          try {
            window.sessionStorage.setItem("nf_pending_studio_edit", JSON.stringify(action));
          } catch {
            // ignore
          }
          if (pathnameRef.current !== "/studio") {
            router.push("/studio");
          }
        }
        return;
      }
      if (listeners && listeners.size > 0) {
        listeners.forEach((fn) => fn(action));
      }
    },
    [pathname, router, showToast],
  );

  const value = useMemo<AgentContextValue>(
    () => ({
      isOpen,
      setIsOpen,
      toggleOpen,
      pathname,
      getPageContext,
      setPageContextSection,
      registerActionHandler,
      dispatchUiAction,
      lastToast,
      showToast,
      clearToast,
    }),
    [
      isOpen,
      toggleOpen,
      pathname,
      getPageContext,
      setPageContextSection,
      registerActionHandler,
      dispatchUiAction,
      lastToast,
      showToast,
      clearToast,
    ],
  );

  return <AgentContext.Provider value={value}>{children}</AgentContext.Provider>;
};

const NOOP_AGENT_CONTEXT: AgentContextValue = {
  isOpen: false,
  setIsOpen: () => {},
  toggleOpen: () => {},
  pathname: "/",
  getPageContext: () => ({ route: "/" }),
  setPageContextSection: () => {},
  registerActionHandler: () => () => {},
  dispatchUiAction: () => {},
  lastToast: null,
  showToast: () => {},
  clearToast: () => {},
};

export function useAgentContext(): AgentContextValue {
  const ctx = useContext(AgentContext);
  return ctx ?? NOOP_AGENT_CONTEXT;
}
