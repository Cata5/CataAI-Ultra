"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { explainerApi, type AcademyModuleId } from "./explainerApi";
import { DEFAULT_SAMPLING, type SamplingOptions } from "./sampling";
import type { ExplainerArchitecture, ExplainerCatalog, ExplainerPayload, Gpt2RuntimeStatus } from "./types";

export type ExplainerStatus = "idle" | "loading" | "ready" | "error";
export type ExplainerMode = "live" | "architecture" | "demo";

export interface RunRequest {
  prompt: string;
  targetPrompt?: string;
  networkId: string | null;
  checkpoint: string | null;
  layerIndex: number;
  headIndex: number;
  maxTokens?: number;
  vectorDims?: number;
}

export interface ExplainerState {
  catalog: ExplainerCatalog | null;
  architecture: ExplainerArchitecture | null;
  payload: ExplainerPayload | null;
  vocabulary: string[];
  status: ExplainerStatus;
  error: string | null;
  mode: ExplainerMode;
  sampling: SamplingOptions;
  lastRequest: RunRequest | null;
  runtimeStatus: Gpt2RuntimeStatus | null;
  setMode: (mode: ExplainerMode) => void;
  setSampling: (options: SamplingOptions) => void;
  run: (request: RunRequest) => Promise<ExplainerPayload | null>;
  rerunLayer: (layerIndex: number) => Promise<void>;
  rerunHead: (headIndex: number) => Promise<void>;
  loadArchitecture: (networkId: string | null, checkpoint: string | null) => Promise<void>;
  reloadCatalog: () => Promise<void>;
  refreshRuntimeStatus: () => Promise<void>;
  loadModel: () => Promise<void>;
  unloadModel: () => Promise<void>;
}

export function useExplainer(moduleId: AcademyModuleId = "classic-transformer"): ExplainerState {
  const [catalog, setCatalog] = useState<ExplainerCatalog | null>(null);
  const [architecture, setArchitecture] = useState<ExplainerArchitecture | null>(null);
  const [payload, setPayload] = useState<ExplainerPayload | null>(null);
  const [vocabulary, setVocabulary] = useState<string[]>([]);
  const [status, setStatus] = useState<ExplainerStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [mode, setModeState] = useState<ExplainerMode>(() => {
    if (typeof window === "undefined") return "live";
    const saved = window.localStorage.getItem("nf_academy_mode");
    return saved === "demo" || saved === "architecture" || saved === "live" ? saved : "live";
  });
  const setMode = useCallback((next: ExplainerMode) => {
    setModeState(next);
    try {
      window.localStorage.setItem("nf_academy_mode", next);
    } catch {
      // ignore storage errors
    }
  }, []);
  const [sampling, setSampling] = useState<SamplingOptions>(DEFAULT_SAMPLING);
  const [lastRequest, setLastRequest] = useState<RunRequest | null>(null);
  const [runtimeStatus, setRuntimeStatus] = useState<Gpt2RuntimeStatus | null>(null);
  const requestId = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      requestId.current += 1;
    };
  }, []);

  useEffect(() => {
    requestId.current += 1;
    setPayload(null);
    setArchitecture(null);
    setVocabulary([]);
    setLastRequest(null);
    setStatus("idle");
    setError(null);
  }, [moduleId]);

  const reloadCatalog = useCallback(async () => {
    try {
      const cat = await explainerApi.catalog(moduleId);
      setCatalog(cat);
      if ("runtime" in cat && (cat as unknown as { runtime?: Gpt2RuntimeStatus }).runtime) {
        setRuntimeStatus((cat as unknown as { runtime: Gpt2RuntimeStatus }).runtime);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "The explainer endpoints are unreachable.");
    }
  }, [moduleId]);

  const refreshRuntimeStatus = useCallback(async () => {
    try {
      const next = await explainerApi.runtimeStatus(moduleId);
      setRuntimeStatus(next);
    } catch {
      // Optional telemetry endpoint; do not fail if unavailable in unit test mocks.
    }
  }, [moduleId]);

  const loadModel = useCallback(async () => {
    setError(null);
    try {
      const next = await explainerApi.loadModel(moduleId);
      setRuntimeStatus(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load Academy model.");
    }
  }, [moduleId]);

  const unloadModel = useCallback(async () => {
    setError(null);
    try {
      const res = await explainerApi.unloadModel(moduleId);
      setRuntimeStatus(res.status);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not unload Academy model.");
    }
  }, [moduleId]);

  useEffect(() => {
    void reloadCatalog();
  }, [reloadCatalog]);

  const ensureVocabulary = useCallback(async () => {
    if (vocabulary.length) return vocabulary;
    const data = await explainerApi.vocabulary(moduleId);
    setVocabulary(data.tokens);
    return data.tokens;
  }, [vocabulary, moduleId]);

  const run = useCallback(async (request: RunRequest) => {
    const id = requestId.current + 1;
    requestId.current = id;
    setStatus("loading");
    setError(null);
    try {
      const next = await explainerApi.forward({
        prompt: request.prompt,
        network_id: request.networkId,
        checkpoint: request.checkpoint,
        layer_index: request.layerIndex,
        head_index: request.headIndex,
        ...(request.targetPrompt !== undefined ? { target_prompt: request.targetPrompt } : {}),
        ...(moduleId !== "classic-transformer" ? { module: moduleId } : {}),
        max_tokens: request.maxTokens ?? 16,
        vector_dims: request.vectorDims ?? 64,
      });
      if (!mountedRef.current || requestId.current !== id) return null;
      setPayload(next);
      if (next.runtime) setRuntimeStatus(next.runtime);
      setArchitecture(null);
      setLastRequest(request);
      setStatus("ready");
      void ensureVocabulary().catch(() => undefined);
      return next;
    } catch (err) {
      if (!mountedRef.current || requestId.current !== id) return null;
      setStatus("error");
      setError(err instanceof Error ? err.message : "The forward pass failed.");
      return null;
    }
  }, [ensureVocabulary, moduleId]);

  const rerunLayer = useCallback(async (layerIndex: number) => {
    if (!lastRequest) return;
    await run({ ...lastRequest, layerIndex });
  }, [lastRequest, run]);

  const rerunHead = useCallback(async (headIndex: number) => {
    if (!lastRequest) return;
    await run({ ...lastRequest, headIndex });
  }, [lastRequest, run]);

  const loadArchitecture = useCallback(async (networkId: string | null, checkpoint: string | null) => {
    const id = requestId.current + 1;
    requestId.current = id;
    setStatus("loading");
    setError(null);
    // Architecture mode must not keep showing the previous run's activations.
    setPayload(null);
    try {
      const data = await explainerApi.architecture({
        network_id: networkId,
        checkpoint,
        ...(moduleId !== "classic-transformer" ? { module: moduleId } : {}),
      });
      if (requestId.current !== id) return;
      setArchitecture(data);
      setStatus("ready");
    } catch (err) {
      if (requestId.current !== id) return;
      setStatus("error");
      setError(err instanceof Error ? err.message : "Could not read the architecture.");
    }
  }, []);

  return useMemo(() => ({
    catalog,
    architecture,
    payload,
    vocabulary,
    status,
    error,
    mode,
    sampling,
    lastRequest,
    runtimeStatus,
    setMode,
    setSampling,
    run,
    rerunLayer,
    rerunHead,
    loadArchitecture,
    reloadCatalog,
    refreshRuntimeStatus,
    loadModel,
    unloadModel,
  }), [catalog, architecture, payload, vocabulary, status, error, mode, sampling, lastRequest, runtimeStatus, run, rerunLayer, rerunHead, loadArchitecture, reloadCatalog, refreshRuntimeStatus, loadModel, unloadModel]);
}