import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/services/api";
import { normalizeArchitecture, type AcademyConfig, type NormalizedArchitecture } from "./architecture";

export interface AcademyData {
  templates: NormalizedArchitecture[];
  custom: NormalizedArchitecture[];
  loading: boolean;
  refreshing: boolean;
  error: string | null;
  unavailable: string[];
  refresh: () => Promise<void>;
}

async function fetchCustomDetails(summaries: AcademyConfig[]): Promise<{ arch: NormalizedArchitecture; summary: AcademyConfig }[]> {
  const loaded: { arch: NormalizedArchitecture; summary: AcademyConfig }[] = [];
  for (let start = 0; start < summaries.length; start += 6) {
    const batch = summaries.slice(start, start + 6);
    const details = await Promise.all(batch.map(async (summary) => {
      try {
        const detail = await api.getNetwork(String(summary.id));
        return { summary, detail };
      } catch {
        return { summary, detail: null };
      }
    }));
    details.forEach(({ summary, detail }) => {
      if (!detail) return;
      const merged = { ...summary, ...detail, total_parameters: detail.total_parameters ?? summary.total_parameters, total_params: detail.total_params ?? summary.total_params };
      if (merged.n_q === undefined || merged.d_model === undefined) return;
      loaded.push({ summary, arch: normalizeArchitecture(merged, { isCustom: true }) });
    });
  }
  return loaded;
}

export function useAcademyData(): AcademyData {
  const [templates, setTemplates] = useState<NormalizedArchitecture[]>([]);
  const [custom, setCustom] = useState<NormalizedArchitecture[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unavailable, setUnavailable] = useState<string[]>([]);
  const requestRef = useRef(0);
  const hasDataRef = useRef(false);

  const refresh = useCallback(async () => {
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    if (hasDataRef.current) setRefreshing(true); else setLoading(true);
    try {
      const [templateConfigs, summaries] = await Promise.all([api.getNetworkTemplates(), api.listNetworks()]);
      const templateIds = new Set(templateConfigs.map((config) => String(config.id)));
      const normalizedTemplates = templateConfigs.map((config) => normalizeArchitecture({ ...config, total_parameters: config.total_parameters ?? config.total_params }, { isCustom: false }));
      const customSummaries = (summaries as AcademyConfig[]).filter((summary) => !templateIds.has(String(summary.id)));
      const details = await fetchCustomDetails(customSummaries);
      if (requestRef.current !== requestId) return;
      const seen = new Set<string>();
      setTemplates(normalizedTemplates);
      setCustom(details.map((item) => item.arch).filter((arch) => {
        if (seen.has(arch.id)) return false;
        seen.add(arch.id);
        return true;
      }));
      setUnavailable(customSummaries.filter((summary) => !details.some((item) => item.summary.id === summary.id)).map((summary) => String(summary.name || summary.id)));
      setError(null);
      hasDataRef.current = true;
    } catch (err) {
      if (requestRef.current !== requestId) return;
      if (!hasDataRef.current) setError(err instanceof Error ? err.message : "Could not reach the architecture registry.");
    } finally {
      if (requestRef.current === requestId) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    void refresh();
    const interval = window.setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, 45000);
    const onFocus = () => void refresh();
    const onVisibility = () => { if (document.visibilityState === "visible") void refresh(); };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearInterval(interval);
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [refresh]);

  return { templates, custom, loading, refreshing, error, unavailable, refresh };
}
