import { useEffect, useRef, useState } from "react";
import { api } from "@/services/api";
import type { AttentionToken } from "./attentionMath";

interface TokenizeState {
  tokens: AttentionToken[];
  loading: boolean;
  approximate: boolean;
  error: string | null;
  retry: () => void;
}

const cache = new Map<string, AttentionToken[]>();

function fallbackTokens(text: string): AttentionToken[] {
  if (!text.trim()) return [];
  return text.trim().split(/\s+/).map((token) => ({ id: null, text: token }));
}

function parseTokens(response: any): AttentionToken[] {
  const raw = Array.isArray(response?.tokens) ? response.tokens : [];
  return raw.map((token: any) => ({
    id: token?.id === null || token?.id === undefined ? null : Number(token.id),
    text: String(token?.token ?? token?.text ?? ""),
  })).filter((token: AttentionToken) => token.text.length > 0);
}

export function useTokenizedText(text: string): TokenizeState {
  const [tokens, setTokens] = useState<AttentionToken[]>(() => cache.get(text) || fallbackTokens(text));
  const [loading, setLoading] = useState(false);
  const [approximate, setApproximate] = useState(!cache.has(text));
  const [error, setError] = useState<string | null>(null);
  const [retryKey, setRetryKey] = useState(0);
  const requestRef = useRef(0);

  useEffect(() => {
    const cached = cache.get(text);
    if (cached) {
      setTokens(cached);
      setApproximate(false);
      setError(null);
      setLoading(false);
      return;
    }
    if (!text.trim()) {
      setTokens([]);
      setApproximate(false);
      setError(null);
      setLoading(false);
      return;
    }
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    const timer = window.setTimeout(async () => {
      setLoading(true);
      setError(null);
      try {
        const response = await api.inspectTokenizer(text);
        if (requestRef.current !== requestId) return;
        const parsed = parseTokens(response);
        if (parsed.length > 0) {
          cache.set(text, parsed);
          setTokens(parsed);
          setApproximate(false);
        } else {
          setTokens(fallbackTokens(text));
          setApproximate(true);
          setError("The tokenizer returned no tokens. Showing a word split instead.");
        }
      } catch {
        if (requestRef.current !== requestId) return;
        setTokens(fallbackTokens(text));
        setApproximate(true);
        setError("Tokenizer backend is unavailable. Showing a word split, not real token IDs.");
      } finally {
        if (requestRef.current === requestId) setLoading(false);
      }
    }, 320);
    return () => {
      window.clearTimeout(timer);
    };
  }, [text, retryKey]);

  return { tokens, loading, approximate, error, retry: () => setRetryKey((value) => value + 1) };
}
