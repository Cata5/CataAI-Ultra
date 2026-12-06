"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { explainerApi } from "./explainerApi";
import { DEFAULT_SAMPLING, type SamplingOptions } from "./sampling";
import type { ExplainerArchitecture, ExplainerCatalog, ExplainerPayload } from "./types";

export type ExplainerStatus = "idle" | "loading" | "ready" | "error";
export type ExplainerMode = "live" | "architecture" | "demo";

export interface RunRequest {
  prompt: string;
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
  setMode: (mode: ExplainerMode) => void;
  setSampling: (options: SamplingOptions) => void;
  run: (request: RunRequest) => Promise<ExplainerPayload | null>;
  rerunLayer: (layerIndex: number) => Promise<void>;
  rerunHead: (headIndex: number) => Promise<void>;
  loadArchitecture: (networkId: string | null, checkpoint: string | null) => Promise<void>;
  reloadCatalog: () => Promise<void>;
}

export function useExplainer(): ExplainerState {
  const [catalog, setCatalog] = useState<ExplainerCatalog | null>(null);
  const [architecture, setArchitecture] = useState<ExplainerArchitecture | null>(null);
  const [payload, setPayload] = useState<ExplainerPayload | null>(null);
  const [vocabulary, setVocabulary] = useState<string[]>([]);
  const [status, setStatus] = useState<ExplainerStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<ExplainerMode>("live");
  const [sampling, setSampling] = useState<SamplingOptions>(DEFAULT_SAMPLING);
  const [lastRequest, setLastRequest] = useState<RunRequest | null>(null);
  const requestId = useRef(0);

  const reloadCatalog = useCallback(async () => {
    try {
      setCatalog(await explainerApi.catalog());
    } catch (err) {
      setError(err instanceof Error ? err.message : "The explainer endpoints are unreachable.");
    }
  }, []);

  useEffect(() => {
    void reloadCatalog();
  }, [reloadCatalog]);

  const ensureVocabulary = useCallback(async () => {
    if (vocabulary.length) return vocabulary;
    const data = await explainerApi.vocabulary();
    setVocabulary(data.tokens);
    return data.tokens;
  }, [vocabulary]);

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
        max_tokens: request.maxTokens ?? 16,
        vector_dims: request.vectorDims ?? 64,
      });
      if (requestId.current !== id) return null;
      setPayload(next);
      setArchitecture(null);
      setLastRequest(request);
      setStatus("ready");
      void ensureVocabulary().catch(() => undefined);
      return next;
    } catch (err) {
      if (requestId.current !== id) return null;
      setStatus("error");
      setError(err instanceof Error ? err.message : "The forward pass failed.");
      return null;
    }
  }, [ensureVocabulary]);

  const rerunLayer = useCallback(async (layerIndex: number) => {
    if (!lastRequest) return;
    await run({ ...lastRequest, layerIndex });
  }, [lastRequest, run]);

  const rerunHead = useCallback(async (headIndex: number) => {
    if (!lastRequest) return;
    await run({ ...lastRequest, headIndex });
  }, [lastRequest, run]);

  const loadArchitecture = useCallback(async (networkId: string | null, checkpoint: string | null) => {
    setStatus("loading");
    setError(null);
    // Architecture mode must not keep showing the previous run's activations.
    setPayload(null);
    try {
      const data = await explainerApi.architecture({ network_id: networkId, checkpoint });
      setArchitecture(data);
      setStatus("ready");
    } catch (err) {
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
    setMode,
    setSampling,
    run,
    rerunLayer,
    rerunHead,
    loadArchitecture,
    reloadCatalog,
  }), [catalog, architecture, payload, vocabulary, status, error, mode, sampling, lastRequest, run, rerunLayer, rerunHead, loadArchitecture, reloadCatalog]);
}